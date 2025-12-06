from joblib import load
import json
from steamp import (
    load_cookies, fetch_price_history, to_daily, drop_low_volume_days,
    add_horizon_features_robust, add_spike_flag, clip_extremes
)

def model_paths(horizon_days: int):
    return (f"data/cs2_model_{horizon_days}d.pkl",
            f"data/cs2_model_{horizon_days}d.meta.json")

def predict_direction(item_name: str, horizon_days: int):
    model_pkl, meta_json = model_paths(horizon_days)
    pipe = load(model_pkl)
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    feat_cols = meta["feature_cols"]
    thr       = meta["threshold"]
    min_vol   = meta.get("min_vol", 3)

    cookies = load_cookies("steam_cookies.txt")
    raw   = fetch_price_history(item_name, cookies=cookies)
    daily = to_daily(raw)
    daily = drop_low_volume_days(daily, min_vol=min_vol)
    last_date = str(daily["date"].iloc[-1])
    print(f"Model trained up to: {meta['train_end_date']}  |  Latest data: {last_date}")
    feats = add_horizon_features_robust(daily)
    feats = add_spike_flag(feats, thresh=0.5)
    feats = clip_extremes(feats)
    tail = feats.iloc[-10:].copy()
    P = pipe.predict_proba(tail[meta["feature_cols"]].values)[:,1]
    print("\nLast 10 days probs:")
    for dt, p in zip(tail["date"], P): print(f"  {dt.date()}: {p:.3f}")


    latest = feats.iloc[-1]
        # Enforce that we're predicting strictly after the training window
    train_end_date = meta.get("train_end_date")  # string
    # Use the latest available date from the raw daily data
    latest_date = str(daily["date"].iloc[-1])

    if train_end_date and latest_date <= train_end_date:
        raise RuntimeError(
            f"Latest data ({latest_date}) is not after train_end_date ({train_end_date}). "
            "Fetch newer prices or retrain the model (buffer prevents overlap)."
        )

    X = latest[feat_cols].values.reshape(1, -1)

    prob_up = float(pipe.predict_proba(X)[:, 1][0])
    pred = "UP" if prob_up >= thr else "DOWN"

    print(f"\n📈 {item_name} — horizon {horizon_days}d")
    print(f"Prob UP: {prob_up:.3f}   Threshold: {thr:.3f}   →  {pred}")



if __name__ == "__main__":
    # change item here to test a different skin
    item = "AK-47 | Neon Rider (Field-Tested)"
    predict_direction(item, 1)   # tomorrow
    predict_direction(item, 7)   # next week
    predict_direction(item, 30)  # next month

