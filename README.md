# Badminton Match Duration Predictor (CatBoost + Web UI)

Predicts BWF21 badminton singles match duration (in minutes) using pre-match symmetric player features, tournament metadata, and strictly causal historical player/matchup statistics.

## Model Benchmark (80/20 Split, Same Feature Set)

| Model | Loss | Validation MAE | R² Score |
| :--- | :--- | :---: | :---: |
| **CatBoost (Winner)** | `MAE` | **8.4220 min** | **0.3276** |
| LightGBM | `regression_l1` | 8.5175 min | 0.3138 |
| XGBoost | `reg:absoluteerror` | 8.5640 min | 0.3086 |
| Original Baseline (XGBoost) | `reg:squarederror` | ~9.4000 min | — |

## Setup

```bash
pip install -r requirements.txt
```

## Run the Web UI

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in your browser. The UI provides:
- Searchable **Player 1 & Player 2** selectors (filtered by `MS` / `WS`)
- **Automatic age detection** from `players.xlsx` birthdays
- **User-entered current world ranks** (since ranks change continuously)
- **Tournament tier, round, and country** selectors

## Retrain / Evaluate

- `python 1.py` — Trains and evaluates the CatBoost model from the Excel datasets.
- `python train_and_export.py` — Trains the model and exports `artifacts/catboost_duration.cbm` and `artifacts/lookup.pkl` for the UI.
