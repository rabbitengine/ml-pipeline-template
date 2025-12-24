import logging

import polars as pl

from config import settings

logger = logging.getLogger(__name__)


def extract() -> dict[str, pl.DataFrame]:
    """Extract data from source CSVs."""
    events_path = settings.data_dir / settings.events_file
    users_path = settings.data_dir / settings.users_file

    events = pl.read_csv(events_path)
    users = pl.read_csv(users_path)

    logger.info(f"Extracted {len(events)} events, {len(users)} users")
    return {"events": events, "users": users}
