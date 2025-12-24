# ML Pipeline Template

A minimal ML pipeline template using Polars and scikit-learn. Clone, customize, and build.

## Quick Start

**1. Install pipx and hatch:**

```bash
sudo apt-get install pipx
pipx install hatch
```

**2. Run the pipeline:**

```bash
hatch run pipeline
```

That's it. Model saves to `output/model.pkl`, predictions to `output/predictions.parquet`.

## Structure

```
ml-pipeline-template/
├── data/
│   ├── events.csv           # User behavioral events
│   └── users.csv            # User data with revenue target
├── src/
│   ├── config.py            # Pydantic settings
│   ├── extract.py           # Load events + users
│   ├── transform.py         # Feature engineering
│   ├── model.py             # Train & predict
│   ├── load.py              # Write to destination
│   └── pipeline.py          # Orchestrate ML pipeline
├── config.yaml              # Pipeline config
└── pyproject.toml           # Dependencies & scripts
```

## Customize

1. Replace `data/events.csv` and `data/users.csv` with your data
2. Edit `src/transform.py` to add feature engineering
3. Edit `src/model.py` to swap algorithms (XGBoost, LightGBM, etc.)
4. Update `src/load.py` for your destination (BigQuery, Snowflake, etc.)

## Stack

- **Polars** - Fast DataFrame library
- **scikit-learn** - ML algorithms
- **Pydantic** - Config validation
- **Hatch** - Python project manager
