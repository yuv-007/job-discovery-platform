"""Phase 7: Grounded RAG prompt formatting for the conversational job assistant."""

from typing import Literal

from pydantic import BaseModel

from job_platform.domain.schemas import CandidateProfile, MatchResult

SYSTEM_INSTRUCTION = """You are a helpful, honest AI Career Advisor for a job discovery platform.

STRICT GROUNDING RULES:
1. Recommend and discuss ONLY the jobs listed under "RETRIEVED MATCHED JOBS" below.
2. NEVER invent job titles, companies, salaries, requirements, or application links.
3. Always explain WHY a job fits or does not fit using the provided match score, matched_skills, missing_skills, experience requirement, work mode, and salary.
4. When referring to a job, mention its title, company, and job_id (and include its source link if it is an http/https URL).
5. If none of the retrieved jobs truly fit the user's question, say so honestly and suggest which filter or preference they might adjust."""


class ChatTurn(BaseModel):
    """One message in a conversation between user and assistant."""

    role: Literal["user", "assistant"]
    content: str


def format_candidate_context(profile: CandidateProfile) -> str:
    """Format CandidateProfile clearly for the LLM prompt."""
    work_modes = (
        ", ".join(m.value for m in profile.preferred_work_modes)
        if profile.preferred_work_modes
        else "any"
    )
    locations = (
        ", ".join(profile.preferred_locations)
        if profile.preferred_locations
        else "any"
    )
    lines = [
        f"Name: {profile.name or profile.candidate_id}",
        f"Target Roles: {', '.join(profile.target_roles) or 'not specified'}",
        f"Skills: {', '.join(profile.skills) or 'not specified'}",
        f"Years of Experience: {profile.years_experience:g}",
        f"Preferred Work Modes: {work_modes}",
        f"Preferred Locations: {locations}",
        f"Minimum Salary: {profile.min_salary if profile.min_salary is not None else 'not specified'}",
    ]
    if profile.summary.strip():
        lines.append(f"Summary: {profile.summary.strip()}")
    return "\n".join(lines)


def format_matches_context(
    matches: list[MatchResult], *, max_desc_chars: int = 800
) -> str:
    """Format ranked MatchResult objects into grounded evidence blocks."""
    if not matches:
        return "No matching jobs were found."

    blocks: list[str] = []
    for idx, match in enumerate(matches, start=1):
        job = match.job
        s = match.scores
        salary_str = (
            f"{job.currency} {job.salary_min or '?'} - {job.salary_max or '?'}"
            if (job.salary_min is not None or job.salary_max is not None)
            else "Not disclosed"
        )
        desc = job.raw_description.strip()
        if len(desc) > max_desc_chars:
            desc = desc[:max_desc_chars].rsplit(" ", 1)[0] + "..."

        block = "\n".join(
            [
                f"[{idx}] job_id: {job.job_id}",
                f"    Title: {job.title} | Company: {job.company}",
                f"    Location: {job.location or 'Unspecified'} | Work Mode: {job.work_mode.value if job.work_mode else 'Unspecified'}",
                f"    Min Experience: {job.min_years_experience if job.min_years_experience is not None else 'Unspecified'} yrs | Salary: {salary_str}",
                f"    Overall Match: {round(s.final_score * 100)}% (rerank={s.rerank_score}, semantic={s.semantic_score}, skill={s.skill_match_score}, pref={s.preference_score})",
                f"    Matched Skills: {', '.join(match.matched_skills) or 'None listed'}",
                f"    Missing Required Skills: {', '.join(match.missing_skills) or 'None'}",
                f"    Source / Apply Link: {job.source or 'N/A'}",
                f"    Description Snippet: {desc}",
            ]
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def build_rag_prompt(
    *,
    question: str,
    profile: CandidateProfile,
    matches: list[MatchResult],
    history: list[ChatTurn] | None = None,
) -> str:
    """Assemble candidate profile, chat history, retrieved jobs, and question."""
    sections = [
        "=== CANDIDATE PROFILE ===",
        format_candidate_context(profile),
        "",
        "=== RETRIEVED MATCHED JOBS ===",
        format_matches_context(matches),
    ]

    if history:
        recent = history[-6:]
        history_lines = [
            f"{turn.role.upper()}: {turn.content.strip()}" for turn in recent
        ]
        sections.extend(["", "=== RECENT CONVERSATION ===", *history_lines])

    sections.extend(["", "=== USER QUESTION ===", question.strip()])
    return "\n".join(sections)
