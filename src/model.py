import logging
import pickle

import polars as pl
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from config import settings

logger = logging.getLogger(__name__)


def train(df: pl.DataFrame) -> RandomForestRegressor:
    """Train model and return fitted regressor."""
    # Prepare features and target
    exclude_cols = [settings.target_column, "user_id", "country", "signup_date"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df.select(feature_cols).to_numpy()
    y = df.select(settings.target_column).to_numpy().ravel()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.test_size, random_state=settings.random_state
    )

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=settings.random_state)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    logger.info(f"Model RMSE: ${rmse:.2f}")

    return model


def predict(df: pl.DataFrame, model: RandomForestRegressor) -> pl.DataFrame:
    """Add predictions to dataframe."""
    exclude_cols = [settings.target_column, "user_id", "country", "signup_date"]
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df.select(feature_cols).to_numpy()

    predictions = model.predict(X)

    df = df.with_columns([
        pl.Series("predicted_revenue", predictions).round(2),
    ])
    logger.info(f"Generated predictions for {len(df)} users")
    return df


def save_model(model: RandomForestRegressor) -> None:
    """Save trained model to disk."""
    settings.output_dir.mkdir(exist_ok=True)
    path = settings.output_dir / settings.model_file
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {path}")
