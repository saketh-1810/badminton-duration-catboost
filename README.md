# Badminton Match Duration Predictor (CatBoost)

Predicts BWF21 badminton singles match duration (in minutes) using `CatBoostRegressor` trained directly on `MAE` loss with pre-match symmetric player features, tournament metadata, and strictly causal historical player/matchup statistics.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python 1.py
```

## Results

- **Model**: `CatBoostRegressor` (`loss_function="MAE"`, `depth=7`, `learning_rate=0.06`, `l2_leaf_reg=5.0`)
- **Validation MAE**: ~8.42 minutes (improved from 9.40 minutes baseline)
- **R² Score**: ~0.328
