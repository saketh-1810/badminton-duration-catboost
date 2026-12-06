import argparse
import os
import pickle
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def build_lookup(matches: pd.DataFrame, players: pd.DataFrame, tournaments: pd.DataFrame) -> dict:
    """Build lightweight player, H2H, and tournament lookup tables for the UI."""
    cm = matches[matches["score_format"] == "BWF21"].copy()
    cm = cm.dropna(subset=["duration"])
    cm = cm[cm["duration"] > 0].copy()
    cm["match_date"] = pd.to_datetime(cm["match_date"], errors="coerce")
    cm = cm.sort_values(["match_date", "tournament_id"]).reset_index(drop=True)

    # Aggregate per-player latest ELO and historical duration stats
    p_stats = {}
    h2h_sum, h2h_cnt = {}, {}

    for row in cm.itertuples(index=False):
        dur = float(row.duration)
        m_date = row.match_date
        wid, lid = int(row.winner_id), int(row.loser_id)
        w_next_elo = int(row.winner_next_elo)
        l_next_elo = int(row.loser_next_elo)

        for pid, elo in ((wid, w_next_elo), (lid, l_next_elo)):
            st = p_stats.get(pid)
            if st is None:
                p_stats[pid] = {
                    "cnt": 1,
                    "sum": dur,
                    "sq_sum": dur * dur,
                    "ewm": dur,
                    "long_cnt": 1 if dur >= 45.0 else 0,
                    "short_cnt": 1 if dur <= 25.0 else 0,
                    "elo": elo,
                    "last_date": m_date,
                    "type": row.type,
                }
            else:
                st["cnt"] += 1
                st["sum"] += dur
                st["sq_sum"] += dur * dur
                st["ewm"] = 0.2 * dur + 0.8 * st["ewm"]
                st["long_cnt"] += 1 if dur >= 45.0 else 0
                st["short_cnt"] += 1 if dur <= 25.0 else 0
                st["elo"] = elo
                st["last_date"] = m_date
                st["type"] = row.type

        pair = (wid, lid) if wid < lid else (lid, wid)
        h2h_sum[pair] = h2h_sum.get(pair, 0.0) + dur
        h2h_cnt[pair] = h2h_cnt.get(pair, 0) + 1

    player_records = {}
    for row in players.itertuples(index=False):
        pid = int(row.player_id)
        st = p_stats.get(pid)
        if st is None:
            continue
        cnt = st["cnt"]
        mean_d = st["sum"] / cnt
        std_d = float(np.sqrt(max(0.0, st["sq_sum"] / cnt - mean_d * mean_d)))
        bday = pd.to_datetime(row.birthday, errors="coerce")
        bday_str = bday.strftime("%Y-%m-%d") if pd.notna(bday) else None
        player_records[pid] = {
            "id": pid,
            "name": str(row.name),
            "gender": str(row.gender) if pd.notna(row.gender) else ("M" if st["type"] == "MS" else "F"),
            "assoc": str(row.association) if pd.notna(row.association) else "Missing",
            "birthday": bday_str,
            "elo": int(st["elo"]),
            "past_cnt": int(cnt),
            "past_avg": round(mean_d, 2),
            "past_std": round(std_d, 2),
            "past_ewm": round(float(st["ewm"]), 2),
            "long_rate": round(st["long_cnt"] / cnt, 4),
            "short_rate": round(st["short_cnt"] / cnt, 4),
            "last_date": st["last_date"].strftime("%Y-%m-%d") if pd.notna(st["last_date"]) else None,
        }

    h2h_records = {
        pair: (h2h_cnt[pair], round(h2h_sum[pair] / h2h_cnt[pair], 2))
        for pair in h2h_cnt
    }

    t_merged = cm.merge(
        tournaments[["tournament_id", "ranking_level"]], on="tournament_id", how="left"
    )
    level_type_avg = (
        t_merged.groupby(["ranking_level", "type"])["duration"].mean().round(2).to_dict()
    )
    type_avg = cm.groupby("type")["duration"].mean().round(2).to_dict()

    rounds = cm["round"].value_counts().index.tolist()
    ranking_levels = tournaments["ranking_level"].value_counts().index.tolist()
    countries = sorted(tournaments["country"].dropna().unique().tolist())

    return {
        "players": player_records,
        "h2h": h2h_records,
        "level_type_avg": level_type_avg,
        "type_avg": type_avg,
        "rounds": rounds,
        "ranking_levels": ranking_levels,
        "countries": countries,
        "benchmarks": {
            "CatBoost (MAE Loss)": 8.4220,
            "LightGBM (L1 Loss)": 8.5175,
            "XGBoost (L1 Loss)": 8.5640,
            "Original Baseline (XGBoost L2)": 9.4000,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=None, help="Optional directory with cached .pkl files")
    args = parser.parse_args()

    mod = SourceFileLoader("m1", "1.py").load_module()

    if args.cache_dir:
        matches = pd.read_pickle(os.path.join(args.cache_dir, "matches.pkl"))
        players = pd.read_pickle(os.path.join(args.cache_dir, "players.pkl"))
        tournaments = pd.read_pickle(os.path.join(args.cache_dir, "tournaments.pkl"))
    else:
        matches = pd.read_excel("matches.xlsx")
        players = pd.read_excel("players.xlsx")
        tournaments = pd.read_excel("tournaments.xlsx")

    cm = matches[matches["score_format"] == "BWF21"].copy()
    cm = cm.dropna(subset=["duration"])
    cm = cm[cm["duration"] > 0].copy()

    t_info = tournaments[
        ["tournament_id", "name", "country", "start_date", "end_date", "ranking_level"]
    ].rename(columns={"name": "tournament_name", "country": "tournament_country"})
    cm = cm.merge(t_info, on="tournament_id", how="left", validate="many_to_one")

    p_info = players[["player_id", "name", "association", "birthday"]].copy()
    for role in ("winner", "loser"):
        renamed = p_info.rename(
            columns={
                "player_id": f"{role}_id",
                "name": f"{role}_name",
                "association": f"{role}_association",
                "birthday": f"{role}_birthday",
            }
        )
        cm = cm.merge(renamed, on=f"{role}_id", how="left", validate="many_to_one")

    for col in ("match_date", "start_date", "end_date", "winner_birthday", "loser_birthday"):
        cm[col] = pd.to_datetime(cm[col], errors="coerce")

    cm["winner_age"] = (cm["match_date"] - cm["winner_birthday"]).dt.days / 365.25
    cm["loser_age"] = (cm["match_date"] - cm["loser_birthday"]).dt.days / 365.25

    cm = mod.add_symmetric_features(cm)
    cm = mod.add_causal_history_features(cm)

    numeric_features = [
        "fav_elo", "dog_elo", "elo_difference", "elo_sum", "elo_ratio", "elo_win_prob",
        "fav_rank", "dog_rank", "rank_difference", "log_fav_rank", "log_dog_rank", "log_rank_diff",
        "fav_age", "dog_age", "older_age", "younger_age", "age_difference", "age_sum",
        "match_year", "match_month", "match_dayofweek",
        "day_of_tournament", "tournament_length_days", "days_to_end",
        "same_assoc", "fav_is_home", "dog_is_home",
        "fav_past_cnt", "dog_past_cnt", "fav_past_avg", "dog_past_avg",
        "fav_past_std", "dog_past_std", "fav_past_ewm", "dog_past_ewm",
        "fav_long_rate", "dog_long_rate", "fav_short_rate", "dog_short_rate",
        "combined_past_avg", "combined_past_ewm", "past_avg_diff", "past_ewm_diff",
        "fav_days_rest", "dog_days_rest", "fav_min_7d", "dog_min_7d", "fav_cnt_7d", "dog_cnt_7d",
        "h2h_past_cnt", "h2h_past_avg", "tourn_past_avg",
    ]
    categorical_features = [
        "type", "ranking_level", "round", "tournament_id", "tournament_country",
        "fav_assoc", "dog_assoc",
    ]

    for col in categorical_features:
        cm[col] = cm[col].fillna("Missing").astype(str)

    feature_columns = numeric_features + categorical_features
    X = cm[feature_columns].copy()
    y = cm["duration"].copy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = CatBoostRegressor(
        iterations=1800,
        learning_rate=0.06,
        depth=7,
        l2_leaf_reg=5.0,
        max_ctr_complexity=1,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=42,
        thread_count=-1,
        verbose=200,
    )
    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=150,
    )

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Saved model MAE: {mae:.4f} | R2: {r2:.4f}")

    os.makedirs("artifacts", exist_ok=True)
    model.save_model(os.path.join("artifacts", "catboost_duration.cbm"))

    lookup = build_lookup(matches, players, tournaments)
    lookup["feature_columns"] = feature_columns
    lookup["categorical_features"] = categorical_features
    with open(os.path.join("artifacts", "lookup.pkl"), "wb") as f:
        pickle.dump(lookup, f)

    print("Saved artifacts/catboost_duration.cbm and artifacts/lookup.pkl")


if __name__ == "__main__":
    main()
