import logging

import polars as pl

logger = logging.getLogger(__name__)


def transform(data: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Transform data: aggregate events and engineer features."""
    events = data["events"]
    users = data["users"]

    # Aggregate events per user
    event_counts = (
        events.group_by(["user_id", "event_name"])
        .len()
        .pivot(on="event_name", index="user_id", values="len")
        .fill_null(0)
    )

    # Engagement time per user
    engagement = (
        events.group_by("user_id")
        .agg(pl.col("engagement_time_sec").sum().alias("total_engagement_sec"))
    )

    # Device category (mode per user, then one-hot)
    device = (
        events.group_by("user_id")
        .agg(pl.col("device_category").mode().first().alias("device_category"))
    )
    device = device.with_columns([
        (pl.col("device_category") == "desktop").cast(pl.Int8).alias("device_desktop"),
        (pl.col("device_category") == "mobile").cast(pl.Int8).alias("device_mobile"),
        (pl.col("device_category") == "tablet").cast(pl.Int8).alias("device_tablet"),
    ]).drop("device_category")

    # Traffic medium (mode per user, then one-hot)
    medium = (
        events.group_by("user_id")
        .agg(pl.col("traffic_medium").mode().first().alias("traffic_medium"))
    )
    medium = medium.with_columns([
        (pl.col("traffic_medium") == "cpc").cast(pl.Int8).alias("medium_cpc"),
        (pl.col("traffic_medium") == "organic").cast(pl.Int8).alias("medium_organic"),
    ]).drop("traffic_medium")

    # Join all features
    features = (
        event_counts
        .join(engagement, on="user_id", how="left")
        .join(device, on="user_id", how="left")
        .join(medium, on="user_id", how="left")
    )

    # Join with users to get target
    df = users.join(features, on="user_id", how="left").fill_null(0)

    logger.info(f"Transformed {len(df)} users, {len(df.columns)} features")
    return df
