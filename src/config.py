from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = Field(default=Path("data"))
    output_dir: Path = Field(default=Path("output"))

    # Pipeline settings
    events_file: str = Field(default="events.csv")
    users_file: str = Field(default="users.csv")
    output_file: str = Field(default="predictions.parquet")
    model_file: str = Field(default="model.pkl")

    # Model settings
    target_column: str = Field(default="revenue_60_day")
    test_size: float = Field(default=0.2)
    random_state: int = Field(default=42)


settings = Settings()
