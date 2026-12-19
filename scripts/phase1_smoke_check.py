"""Phase 1 smoke check: validates config loading, SQLite init, and Qdrant connectivity."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.db.qdrant import check_qdrant_health, get_qdrant_client
from job_platform.db.sqlite import check_sqlite_health


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("phase1_smoke_check")

    logger.info("Environment: %s", settings.environment)
    sqlite_status = check_sqlite_health(settings.sqlite_db_path)
    logger.info("SQLite health: %s", sqlite_status)

    qdrant_client = get_qdrant_client(settings)
    qdrant_status = check_qdrant_health(qdrant_client)
    logger.info("Qdrant health (%s): %s", settings.qdrant_url, qdrant_status)


if __name__ == "__main__":
    main()
