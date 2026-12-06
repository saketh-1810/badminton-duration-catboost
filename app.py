from datetime import date, datetime
import os
import pickle
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "catboost_duration.cbm")
LOOKUP_PATH = os.path.join(ARTIFACTS_DIR, "lookup.pkl")

model = CatBoostRegressor()
model.load_model(MODEL_PATH)

with open(LOOKUP_PATH, "rb") as f:
    lookup = pickle.load(f)

PLAYERS = lookup["players"]
H2H = lookup["h2h"]
LEVEL_TYPE_AVG = lookup["level_type_avg"]
TYPE_AVG = lookup["type_avg"]
FEATURE_COLUMNS = lookup["feature_columns"]
CATEGORICAL_FEATURES = lookup["categorical_features"]


def compute_age(birthday_str: str | None, ref_date: date) -> float | None:
    if not birthday_str:
        return None
    bday = datetime.strptime(birthday_str, "%Y-%m-%d").date()
    return round((ref_date - bday).days / 365.25, 1)


@app.route("/")
def index():
    return render_template(
        "index.html",
        rounds=lookup["rounds"],
        ranking_levels=lookup["ranking_levels"],
        countries=lookup["countries"],
        benchmarks=lookup["benchmarks"],
        today=date.today().strftime("%Y-%m-%d"),
    )


@app.route("/api/players")
def search_players():
    q = request.args.get("q", "").strip().lower()
    match_type = request.args.get("type", "MS").strip().upper()
    target_gender = "M" if match_type == "MS" else "F"
    ref_str = request.args.get("date", "")
    try:
        ref_date = datetime.strptime(ref_str, "%Y-%m-%d").date() if ref_str else date.today()
    except ValueError:
        ref_date = date.today()

    results = []
    for p in PLAYERS.values():
        if p["gender"] != target_gender:
            continue
        if q and q not in p["name"].lower() and q not in p["assoc"].lower():
            continue
        results.append(
            {
                "id": p["id"],
                "name": p["name"],
                "assoc": p["assoc"],
                "age": compute_age(p["birthday"], ref_date),
                "elo": p["elo"],
                "past_cnt": p["past_cnt"],
                "past_avg": p["past_avg"],
            }
        )

    # Sort by ELO descending so top players appear first
    results.sort(key=lambda x: (-x["elo"], x["name"]))
    return jsonify(results[:60])


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    p1_id = int(data["player1_id"])
    p2_id = int(data["player2_id"])
    if p1_id == p2_id:
        return jsonify({"error": "Please select two different players."}), 400

    p1 = PLAYERS.get(p1_id)
    p2 = PLAYERS.get(p2_id)
    if not p1 or not p2:
        return jsonify({"error": "Selected player not found."}), 404

    p1_rank = float(data["player1_rank"])
    p2_rank = float(data["player2_rank"])
    if p1_rank < 1 or p2_rank < 1:
        return jsonify({"error": "Player ranks must be >= 1."}), 400

    match_type = str(data.get("type", "MS"))
    ranking_level = str(data.get("ranking_level", "S500"))
    round_name = str(data.get("round", "Round 1"))
    tourn_country = str(data.get("tournament_country", "Malaysia"))

    ref_str = data.get("match_date", "")
    try:
        ref_date = datetime.strptime(ref_str, "%Y-%m-%d").date() if ref_str else date.today()
    except ValueError:
        ref_date = date.today()

    p1_age = compute_age(p1["birthday"], ref_date)
    p2_age = compute_age(p2["birthday"], ref_date)

    # Symmetric ordering: fav = higher ELO (tiebreak by player_id)
    p1_is_fav = (p1["elo"] > p2["elo"]) or (p1["elo"] == p2["elo"] and p1_id <= p2_id)
    fav, dog = (p1, p2) if p1_is_fav else (p2, p1)
    fav_rank, dog_rank = (p1_rank, p2_rank) if p1_is_fav else (p2_rank, p1_rank)
    fav_age, dog_age = (p1_age, p2_age) if p1_is_fav else (p2_age, p1_age)

    elo_diff = fav["elo"] - dog["elo"]
    elo_win_prob = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

    ages_valid = [a for a in (fav_age, dog_age) if a is not None]
    older_age = max(ages_valid) if ages_valid else np.nan
    younger_age = min(ages_valid) if ages_valid else np.nan
    age_diff = abs(fav_age - dog_age) if (fav_age is not None and dog_age is not None) else np.nan
    age_sum = (fav_age + dog_age) if (fav_age is not None and dog_age is not None) else np.nan

    pair = (p1_id, p2_id) if p1_id < p2_id else (p2_id, p1_id)
    h2h_cnt, h2h_avg = H2H.get(pair, (0, np.nan))
    tourn_avg = LEVEL_TYPE_AVG.get((ranking_level, match_type), TYPE_AVG.get(match_type, 36.0))

    def rest_days(last_str: str | None) -> float:
        if not last_str:
            return np.nan
        last_d = datetime.strptime(last_str, "%Y-%m-%d").date()
        return float(max(1, min(365, (ref_date - last_d).days)))

    row = {
        "fav_elo": fav["elo"],
        "dog_elo": dog["elo"],
        "elo_difference": elo_diff,
        "elo_sum": fav["elo"] + dog["elo"],
        "elo_ratio": fav["elo"] / max(1, dog["elo"]),
        "elo_win_prob": elo_win_prob,
        "fav_rank": fav_rank,
        "dog_rank": dog_rank,
        "rank_difference": abs(fav_rank - dog_rank),
        "log_fav_rank": np.log1p(fav_rank),
        "log_dog_rank": np.log1p(dog_rank),
        "log_rank_diff": abs(np.log1p(fav_rank) - np.log1p(dog_rank)),
        "fav_age": fav_age if fav_age is not None else np.nan,
        "dog_age": dog_age if dog_age is not None else np.nan,
        "older_age": older_age,
        "younger_age": younger_age,
        "age_difference": age_diff,
        "age_sum": age_sum,
        "match_year": ref_date.year,
        "match_month": ref_date.month,
        "match_dayofweek": ref_date.weekday(),
        "day_of_tournament": 2,
        "tournament_length_days": 5,
        "days_to_end": 3,
        "same_assoc": int(fav["assoc"] == dog["assoc"]),
        "fav_is_home": int(fav["assoc"] == tourn_country),
        "dog_is_home": int(dog["assoc"] == tourn_country),
        "fav_past_cnt": fav["past_cnt"],
        "dog_past_cnt": dog["past_cnt"],
        "fav_past_avg": fav["past_avg"],
        "dog_past_avg": dog["past_avg"],
        "fav_past_std": fav["past_std"],
        "dog_past_std": dog["past_std"],
        "fav_past_ewm": fav["past_ewm"],
        "dog_past_ewm": dog["past_ewm"],
        "fav_long_rate": fav["long_rate"],
        "dog_long_rate": dog["long_rate"],
        "fav_short_rate": fav["short_rate"],
        "dog_short_rate": dog["short_rate"],
        "combined_past_avg": 0.5 * (fav["past_avg"] + dog["past_avg"]),
        "combined_past_ewm": 0.5 * (fav["past_ewm"] + dog["past_ewm"]),
        "past_avg_diff": fav["past_avg"] - dog["past_avg"],
        "past_ewm_diff": fav["past_ewm"] - dog["past_ewm"],
        "fav_days_rest": rest_days(fav["last_date"]),
        "dog_days_rest": rest_days(dog["last_date"]),
        "fav_min_7d": 0.0,
        "dog_min_7d": 0.0,
        "fav_cnt_7d": 0.0,
        "dog_cnt_7d": 0.0,
        "h2h_past_cnt": h2h_cnt,
        "h2h_past_avg": h2h_avg,
        "tourn_past_avg": tourn_avg,
        "type": match_type,
        "ranking_level": ranking_level,
        "round": round_name,
        "tournament_id": "Missing",
        "tournament_country": tourn_country,
        "fav_assoc": fav["assoc"],
        "dog_assoc": dog["assoc"],
    }

    df = pd.DataFrame([row])[FEATURE_COLUMNS]
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Missing").astype(str)

    pred_minutes = float(model.predict(df)[0])
    return jsonify(
        {
            "predicted_duration": round(pred_minutes, 1),
            "player1": {"name": p1["name"], "age": p1_age, "elo": p1["elo"], "assoc": p1["assoc"], "past_avg": p1["past_avg"]},
            "player2": {"name": p2["name"], "age": p2_age, "elo": p2["elo"], "assoc": p2["assoc"], "past_avg": p2["past_avg"]},
            "fav_name": fav["name"],
            "fav_win_prob": round(elo_win_prob * 100, 1),
            "h2h_cnt": h2h_cnt,
            "h2h_avg": None if np.isnan(h2h_avg) else round(float(h2h_avg), 1),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
