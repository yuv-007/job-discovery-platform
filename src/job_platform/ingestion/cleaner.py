"""Text cleaning, skill normalization, and deterministic ID generation."""

import hashlib
import html
import re

# Maps common abbreviations or informal names to clean, standard skill names.
SKILL_ALIASES: dict[str, str] = {
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "sql": "SQL",
    "sqlite": "SQLite",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "qdrant": "Qdrant",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "huggingface": "Hugging Face",
    "hf": "Hugging Face",
    "transformers": "Transformers",
    "rag": "RAG",
    "llm": "LLMs",
    "llms": "LLMs",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "nlp": "NLP",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "aws": "AWS",
    "gcp": "GCP",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "git": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "redis": "Redis",
    "kafka": "Kafka",
    "spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "langchain": "LangChain",
    "embeddings": "Embeddings",
    "vector databases": "Vector Databases",
    "vector db": "Vector Databases",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "linux": "Linux",
    "java": "Java",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "c++": "C++",
    "graphql": "GraphQL",
    "mongodb": "MongoDB",
    "mysql": "MySQL",
    "elasticsearch": "Elasticsearch",
    "ruby": "Ruby",
    "rails": "Ruby on Rails",
    "ruby/rails": "Ruby on Rails",
}

_BOILERPLATE_PATTERNS = [
    re.compile(
        r"(?is)\b(?:equal opportunity employer|eeo statement|we are an equal opportunity).*$"
    ),
]


def clean_description(raw_text: str) -> str:
    """Strip HTML tags, normalize whitespace, and remove trailing EEO boilerplate."""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def normalize_skill(skill: str) -> str:
    """Normalize a single skill string using known aliases and clean spacing."""
    cleaned = re.sub(r"\s+", " ", skill).strip(" ,.;:-•*")
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalize and deduplicate a list of skills while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw_skill in skills:
        canonical = normalize_skill(raw_skill)
        if not canonical:
            continue
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            result.append(canonical)
    return result


def generate_job_id(company: str, title: str, cleaned_description: str) -> str:
    """Create a deterministic job_id so re-ingesting the same job stays idempotent."""
    fingerprint = "|".join(
        [
            company.strip().lower(),
            title.strip().lower(),
            re.sub(r"\s+", " ", cleaned_description.strip().lower()),
        ]
    )
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
    return f"job-{digest}"
