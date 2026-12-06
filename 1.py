from collections import deque
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def load_and_merge_data() -> pd.DataFrame:
    """Load Excel datasets, filter to BWF21 matches with valid duration, and merge metadata."""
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
    return cm


def add_symmetric_features(cm: pd.DataFrame) -> pd.DataFrame:
    """Order players symmetrically by pre-match ELO (favorite vs underdog) and build static features."""
    w_is_fav = (cm["winner_elo"] > cm["loser_elo"]) | (
        (cm["winner_elo"] == cm["loser_elo"]) & (cm["winner_id"] <= cm["loser_id"])
    )

    paired_cols = [
        ("id", "winner_id", "loser_id"),
        ("elo", "winner_elo", "loser_elo"),
        ("rank", "winner_rank", "loser_rank"),
        ("age", "winner_age", "loser_age"),
        ("assoc", "winner_association", "loser_association"),
    ]
    for name, w_col, l_col in paired_cols:
        cm[f"fav_{name}"] = np.where(w_is_fav, cm[w_col], cm[l_col])
        cm[f"dog_{name}"] = np.where(w_is_fav, cm[l_col], cm[w_col])

    cm["fav_id"] = cm["fav_id"].astype(np.int64)
    cm["dog_id"] = cm["dog_id"].astype(np.int64)

    cm["elo_difference"] = cm["fav_elo"] - cm["dog_elo"]
    cm["elo_sum"] = cm["fav_elo"] + cm["dog_elo"]
    cm["elo_ratio"] = cm["fav_elo"] / cm["dog_elo"].clip(lower=1)
    cm["elo_win_prob"] = 1.0 / (1.0 + 10.0 ** (-cm["elo_difference"] / 400.0))

    cm["rank_difference"] = (cm["fav_rank"] - cm["dog_rank"]).abs()
    cm["log_fav_rank"] = np.log1p(cm["fav_rank"])
    cm["log_dog_rank"] = np.log1p(cm["dog_rank"])
    cm["log_rank_diff"] = (cm["log_fav_rank"] - cm["log_dog_rank"]).abs()

    cm["older_age"] = cm[["fav_age", "dog_age"]].max(axis=1)
    cm["younger_age"] = cm[["fav_age", "dog_age"]].min(axis=1)
    cm["age_difference"] = (cm["fav_age"] - cm["dog_age"]).abs()
    cm["age_sum"] = cm["fav_age"] + cm["dog_age"]

    cm["match_year"] = cm["match_date"].dt.year
    cm["match_month"] = cm["match_date"].dt.month
    cm["match_dayofweek"] = cm["match_date"].dt.dayofweek
    cm["day_of_tournament"] = (cm["match_date"] - cm["start_date"]).dt.days
    cm["tournament_length_days"] = (cm["end_date"] - cm["start_date"]).dt.days
    cm["days_to_end"] = (cm["end_date"] - cm["match_date"]).dt.days

    cm["same_assoc"] = (cm["fav_assoc"] == cm["dog_assoc"]).astype(int)
    cm["fav_is_home"] = (cm["fav_assoc"] == cm["tournament_country"]).astype(int)
    cm["dog_is_home"] = (cm["dog_assoc"] == cm["tournament_country"]).astype(int)
    return cm


def add_causal_history_features(cm: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only (prior match_date) player, H2H, and tournament duration stats."""
    cm["_orig_idx"] = np.arange(len(cm))
    cm = cm.sort_values(["match_date", "tournament_id", "_orig_idx"]).reset_index(drop=True)

    p_dur_sum, p_dur_sq_sum, p_dur_cnt, p_dur_ewm = {}, {}, {}, {}
    p_long_cnt, p_short_cnt, p_last_date, p_recent = {}, {}, {}, {}
    h2h_sum, h2h_cnt, t_dur_sum, t_dur_cnt = {}, {}, {}, {}

    n = len(cm)
    fav_past_cnt = np.zeros(n, dtype=np.float32)
    dog_past_cnt = np.zeros(n, dtype=np.float32)
    fav_past_avg = np.full(n, np.nan, dtype=np.float32)
    dog_past_avg = np.full(n, np.nan, dtype=np.float32)
    fav_past_std = np.full(n, np.nan, dtype=np.float32)
    dog_past_std = np.full(n, np.nan, dtype=np.float32)
    fav_past_ewm = np.full(n, np.nan, dtype=np.float32)
    dog_past_ewm = np.full(n, np.nan, dtype=np.float32)
    fav_long_rate = np.full(n, np.nan, dtype=np.float32)
    dog_long_rate = np.full(n, np.nan, dtype=np.float32)
    fav_short_rate = np.full(n, np.nan, dtype=np.float32)
    dog_short_rate = np.full(n, np.nan, dtype=np.float32)
    fav_days_rest = np.full(n, np.nan, dtype=np.float32)
    dog_days_rest = np.full(n, np.nan, dtype=np.float32)
    fav_min_7d = np.zeros(n, dtype=np.float32)
    dog_min_7d = np.zeros(n, dtype=np.float32)
    fav_cnt_7d = np.zeros(n, dtype=np.float32)
    dog_cnt_7d = np.zeros(n, dtype=np.float32)
    h2h_past_cnt = np.zeros(n, dtype=np.float32)
    h2h_past_avg = np.full(n, np.nan, dtype=np.float32)
    tourn_past_avg = np.full(n, np.nan, dtype=np.float32)

    date_days = (
        cm["match_date"].values.astype("datetime64[D]") - np.datetime64("1970-01-01")
    ).astype(np.int64)
    favs = cm["fav_id"].values
    dogs = cm["dog_id"].values
    tids = cm["tournament_id"].values
    types = cm["type"].values
    durs = cm["duration"].values

    def read_player_stats(pid: int, cur_day: int):
        cnt = p_dur_cnt.get(pid, 0)
        if cnt == 0:
            return 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0.0
        mean_d = p_dur_sum[pid] / cnt
        std_d = np.sqrt(max(0.0, p_dur_sq_sum[pid] / cnt - mean_d * mean_d))
        dq = p_recent[pid]
        while dq and cur_day - dq[0][0] > 7:
            dq.popleft()
        return (
            cnt,
            mean_d,
            std_d,
            p_dur_ewm[pid],
            p_long_cnt[pid] / cnt,
            p_short_cnt[pid] / cnt,
            cur_day - p_last_date[pid],
            len(dq),
            sum(x[1] for x in dq),
        )

    i = 0
    while i < n:
        cur_day = date_days[i]
        j = i
        while j < n and date_days[j] == cur_day:
            j += 1

        for k in range(i, j):
            f, d = int(favs[k]), int(dogs[k])
            t_key = (int(tids[k]), types[k])
            pair = (f, d) if f < d else (d, f)

            (
                fav_past_cnt[k], fav_past_avg[k], fav_past_std[k], fav_past_ewm[k],
                fav_long_rate[k], fav_short_rate[k], fav_days_rest[k],
                fav_cnt_7d[k], fav_min_7d[k],
            ) = read_player_stats(f, cur_day)
            (
                dog_past_cnt[k], dog_past_avg[k], dog_past_std[k], dog_past_ewm[k],
                dog_long_rate[k], dog_short_rate[k], dog_days_rest[k],
                dog_cnt_7d[k], dog_min_7d[k],
            ) = read_player_stats(d, cur_day)

            hc = h2h_cnt.get(pair, 0)
            h2h_past_cnt[k] = hc
            if hc > 0:
                h2h_past_avg[k] = h2h_sum[pair] / hc

            tc = t_dur_cnt.get(t_key, 0)
            if tc > 0:
                tourn_past_avg[k] = t_dur_sum[t_key] / tc

        for k in range(i, j):
            f, d = int(favs[k]), int(dogs[k])
            t_key = (int(tids[k]), types[k])
            pair = (f, d) if f < d else (d, f)
            dur = float(durs[k])
            for p in (f, d):
                p_dur_sum[p] = p_dur_sum.get(p, 0.0) + dur
                p_dur_sq_sum[p] = p_dur_sq_sum.get(p, 0.0) + dur * dur
                p_dur_cnt[p] = p_dur_cnt.get(p, 0) + 1
                p_dur_ewm[p] = 0.2 * dur + 0.8 * p_dur_ewm.get(p, dur)
                p_long_cnt[p] = p_long_cnt.get(p, 0) + (1 if dur >= 45.0 else 0)
                p_short_cnt[p] = p_short_cnt.get(p, 0) + (1 if dur <= 25.0 else 0)
                p_last_date[p] = cur_day
                p_recent.setdefault(p, deque()).append((cur_day, dur))
            h2h_sum[pair] = h2h_sum.get(pair, 0.0) + dur
            h2h_cnt[pair] = h2h_cnt.get(pair, 0) + 1
            t_dur_sum[t_key] = t_dur_sum.get(t_key, 0.0) + dur
            t_dur_cnt[t_key] = t_dur_cnt.get(t_key, 0) + 1
        i = j

    cm["fav_past_cnt"] = fav_past_cnt
    cm["dog_past_cnt"] = dog_past_cnt
    cm["fav_past_avg"] = fav_past_avg
    cm["dog_past_avg"] = dog_past_avg
    cm["fav_past_std"] = fav_past_std
    cm["dog_past_std"] = dog_past_std
    cm["fav_past_ewm"] = fav_past_ewm
    cm["dog_past_ewm"] = dog_past_ewm
    cm["fav_long_rate"] = fav_long_rate
    cm["dog_long_rate"] = dog_long_rate
    cm["fav_short_rate"] = fav_short_rate
    cm["dog_short_rate"] = dog_short_rate
    cm["combined_past_avg"] = 0.5 * (cm["fav_past_avg"] + cm["dog_past_avg"])
    cm["combined_past_ewm"] = 0.5 * (cm["fav_past_ewm"] + cm["dog_past_ewm"])
    cm["past_avg_diff"] = cm["fav_past_avg"] - cm["dog_past_avg"]
    cm["past_ewm_diff"] = cm["fav_past_ewm"] - cm["dog_past_ewm"]
    cm["fav_days_rest"] = fav_days_rest
    cm["dog_days_rest"] = dog_days_rest
    cm["fav_min_7d"] = fav_min_7d
    cm["dog_min_7d"] = dog_min_7d
    cm["fav_cnt_7d"] = fav_cnt_7d
    cm["dog_cnt_7d"] = dog_cnt_7d
    cm["h2h_past_cnt"] = h2h_past_cnt
    cm["h2h_past_avg"] = h2h_past_avg
    cm["tourn_past_avg"] = tourn_past_avg

    return cm.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)


def main():
    clean_matches = load_and_merge_data()
    clean_matches = add_symmetric_features(clean_matches)
    clean_matches = add_causal_history_features(clean_matches)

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
        clean_matches[col] = clean_matches[col].fillna("Missing").astype(str)

    feature_columns = numeric_features + categorical_features
    X = clean_matches[feature_columns].copy()
    y = clean_matches["duration"].copy()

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

    predictions = model.predict(X_test)
    print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
    print("R² score:", r2_score(y_test, predictions))

    comparison = pd.DataFrame(
        {"Actual duration": y_test.iloc[:10].values, "Predicted duration": predictions[:10].round(1)}
    )
    print(comparison)


if __name__ == "__main__":
    main()
