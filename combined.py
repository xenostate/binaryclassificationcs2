import time
import numpy as np
import pandas as pd
import requests
import json
import os
from urllib.parse import quote

from joblib import dump, load
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

# ---------------- Auth / HTTP ----------------

def load_cookies(path="steam_cookies.txt"):
    cookies = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                k, v = line.split("=", 1)
                cookies[k.strip()] = v.strip()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Cookie file '{path}' not found. Create it with steamLoginSecure=... and sessionid=..."
        )
    if "steamLoginSecure" not in cookies or "sessionid" not in cookies:
        raise ValueError("Cookie file must contain steamLoginSecure and sessionid.")
    return cookies

def browser_headers(item_name: str):
    qname = quote(item_name, safe="")
    return {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": f"https://steamcommunity.com/market/listings/730/{qname}",
        "Accept-Language": "en-US,en;q=0.9",
    }

def fetch_price_history(item_name: str, cookies=None, max_retries=3, pause=1.5):
    """
    Returns a dataframe with columns: date, price, volume.
    """
    url = "https://steamcommunity.com/market/pricehistory/"
    params = {"appid": "730", "market_hash_name": item_name}
    headers = browser_headers(item_name)

    last_exc = None
    for attempt in range(1, max_retries + 1):
        r = requests.get(url, params=params, headers=headers, cookies=cookies, timeout=30)
        print("GET", r.url, r.status_code)

        # transient server errors → backoff & retry
        if r.status_code >= 500:
            last_exc = requests.HTTPError(f"{r.status_code} {r.reason}")
            time.sleep(pause * attempt)
            continue
        # other errors → show body & raise
        if r.status_code != 200:
            print(r.text[:500])
            r.raise_for_status()

        js = r.json()
        if js.get("success") and js.get("prices"):
            rows = js["prices"]  # [ "Aug 07 2020 01: +0", price, "qty" ]
            df = pd.DataFrame(rows, columns=["date", "price", "volume"])
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("Int64")

            # clean timestamps
            df["date"] = df["date"].str.replace(r": \+0$", "", regex=True)
            df["date"] = pd.to_datetime(df["date"], format="%b %d %Y %H", errors="coerce")
            mask = df["date"].isna()
            if mask.any():
                df.loc[mask, "date"] = pd.to_datetime(
                    df.loc[mask, "date"], format="%b %d %Y", errors="coerce"
                )

            df = df.dropna(subset=["date", "price"]).sort_values("date").reset_index(drop=True)
            return df

        # success:false or no prices → very likely cookies expired / not logged in
        print(
            "\n⚠️  Steam returned no data (success=false or empty prices). "
            "Your cookies may be expired. Update steamLoginSecure + sessionid in steam_cookies.txt.\n"
        )
        time.sleep(pause * attempt)

    if last_exc:
        raise last_exc
    raise RuntimeError("Failed to fetch price history after retries.")

# ---------------- Resample / Clean ----------------

def to_daily(df):
    """
    Normalize mixed hourly/daily source to daily median price & total volume.
    """
    daily = (
        df.set_index("date")
          .resample("D")
          .agg(price=("price", "median"), volume=("volume", "sum"))
          .reset_index()
    )
    daily["volume"] = daily["volume"].fillna(0)
    return daily

def drop_low_volume_days(daily, min_vol=3):
    """
    Drop days where median can be unreliable (too few sales).
    """
    d = daily.copy()
    return d[d["volume"] >= min_vol].reset_index(drop=True)

# ---------------- Features (robust) ----------------

def add_horizon_features_robust(daily):
    """
    Robust features:
    - log-returns instead of pct_change (tames outliers)
    - volatility of log-returns
    - MA ratio (median-based) + z-score on log-price
    - volume level (mean) + log volume & log-volume change
    """
    d = daily.copy()
    d["logp"] = np.log(d["price"])

    # log returns
    d["lr1"]  = d["logp"].diff(1)
    d["lr3"]  = d["logp"].diff(3)
    d["lr5"]  = d["logp"].diff(5)
    d["lr7"]  = d["logp"].diff(7)
    d["lr14"] = d["logp"].diff(14)
    d["lr21"] = d["logp"].diff(21)
    d["lr30"] = d["logp"].diff(30)

    # volatility (std of daily log-returns)
    d["lvol5"]  = d["lr1"].rolling(5).std()
    d["lvol10"] = d["lr1"].rolling(10).std()
    d["lvol20"] = d["lr1"].rolling(20).std()

    # trend & mean reversion
    d["ma5"]  = d["price"].rolling(5).median()
    d["ma20"] = d["price"].rolling(20).median()
    d["ma_ratio_5_20"] = d["ma5"] / d["ma20"]
    d["zscore_10"] = (d["logp"] - d["logp"].rolling(10).mean()) / (d["logp"].rolling(10).std())

    # volume dynamics (robust)
    d["vol_mean_7"] = d["volume"].rolling(7).mean()
    d["log_vol"] = np.log1p(d["volume"])
    d["log_vol_chg1"] = d["log_vol"].diff(1)

    d["zscore_10"] = (d["logp"] - d["logp"].rolling(10).mean()) / (d["logp"].rolling(10).std())
    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    d = d.dropna().reset_index(drop=True)

    return d

def add_spike_flag(df, thresh=0.5):
    """
    Flag extreme daily log-return days (|lr1| > thresh ~ e^0.5 ≈ 1.65x move).
    """
    d = df.copy()
    d["spike_flag"] = (d["lr1"].abs() > thresh).astype(int)
    return d

def clip_extremes(df):
    """
    Winsorize extreme feature values to reduce outlier influence.
    """
    d = df.copy()
    for c in ["lr1","lr3","lr5","lr7","lr14","lr21","lr30","zscore_10"]:
        if c in d:
            d[c] = d[c].clip(-3.0, 3.0)
    for c in ["lvol5","lvol10","lvol20","log_vol_chg1"]:
        if c in d:
            d[c] = d[c].clip(-3.0, 3.0)
    if "ma_ratio_5_20" in d:
        d["ma_ratio_5_20"] = d["ma_ratio_5_20"].clip(0.5, 1.5)
    return d

# ---------------- Targets & Threshold ----------------

def add_targets_with_band(df, horizons=(1, 7, 30), eps=0.03):
    """
    Label 1 (up) if future return > +eps; 0 (down) if < -eps; drop small moves.
    """
    out = df.copy()
    for h in horizons:
        fut = out["price"].shift(-h)
        ret = (fut - out["price"]) / out["price"]
        out[f"ret_{h}d_ahead"] = ret
        out[f"target_up_{h}d"] = np.where(
            ret > eps, 1,
            np.where(ret < -eps, 0, np.nan)
        )
    out = out.dropna().reset_index(drop=True)
    return out

def best_threshold(y_true, y_prob, metric="f1"):
    """
    Search threshold that maximizes F1 (default) or balanced accuracy.
    """
    thresholds = np.linspace(0.2, 0.8, 61)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        y_hat = (y_prob >= t).astype(int)
        if metric == "f1":
            s = f1_score(y_true, y_hat, zero_division=0)
        else:
            tp = np.sum((y_true == 1) & (y_hat == 1))
            fn = np.sum((y_true == 1) & (y_hat == 0))
            tn = np.sum((y_true == 0) & (y_hat == 0))
            fp = np.sum((y_true == 0) & (y_hat == 1))
            recall_pos = tp / (tp + fn + 1e-9)
            recall_neg = tn / (tn + fp + 1e-9)
            s = (recall_pos + recall_neg) / 2
        if s > best_score:
            best_score, best_t = s, t
    return best_t

# ---------------- Train / Evaluate ----------------

def train_eval_time_series(df, feature_cols, target_col, n_splits=5):
    """
    Walk-forward CV with robust scaling & logistic regression.
    """
    X = df[feature_cols].values
    y = df[target_col].values
    tscv = TimeSeriesSplit(n_splits=n_splits)

    accs, f1s, aucs = [], [], []

    pipe = Pipeline(steps=[
        ("scaler", RobustScaler(quantile_range=(10, 90))),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            penalty="l2",
            solver="liblinear",
            C=0.5
        ))
    ])

    for fold, (tr, te) in enumerate(tscv.split(X, y), 1):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        pipe.fit(Xtr, ytr)

        yprob = pipe.predict_proba(Xte)[:, 1]
        t = best_threshold(yte, yprob, metric="f1")
        yhat = (yprob >= t).astype(int)
        print(f"Best threshold for this fold: {t:.3f}")

        acc = accuracy_score(yte, yhat)
        f1  = f1_score(yte, yhat, zero_division=0)
        try:
            auc = roc_auc_score(yte, yprob)
        except ValueError:
            auc = np.nan

        accs.append(acc); f1s.append(f1); aucs.append(auc)
        print(f"\nFold {fold} — {target_col}")
        print("Accuracy:", round(acc, 3), " F1:", round(f1, 3),
              " AUC:", (None if np.isnan(auc) else round(auc, 3)))
        print("Confusion matrix:\n", confusion_matrix(yte, yhat))
        print(classification_report(yte, yhat, digits=3))

    print(f"== Overall ({target_col}) ==")
    print("Accuracy:", round(np.nanmean(accs), 3),
          "F1:", round(np.nanmean(f1s), 3),
          "AUC:", (None if np.isnan(np.nanmean(aucs)) else round(np.nanmean(aucs), 3)))

# ---------------- Model paths + Prediction ----------------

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
    print(f"\nModel trained up to: {meta['train_end_date']}  |  Latest data: {last_date}")
    feats = add_horizon_features_robust(daily)
    feats = add_spike_flag(feats, thresh=0.5)
    feats = clip_extremes(feats)

    tail = feats.iloc[-10:].copy()
    P = pipe.predict_proba(tail[feat_cols].values)[:, 1]
    print("\nLast 10 days probs:")
    for dt, p in zip(tail["date"], P):
        print(f"  {dt.date()}: {p:.3f}")

    latest = feats.iloc[-1]

    # Enforce that we're predicting strictly after the training window
    train_end_date = meta.get("train_end_date")  # string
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

# ---------------- Main: Train + Predict ----------------

if __name__ == "__main__":
    # Ask user for item name
    item_name = input("Enter full Steam Market item name (e.g. 'AK-47 | Neon Rider (Field-Tested)'): ").strip()

    EPS = 0.041       # label dead-zone
    MIN_VOL = 3       # drop days with < MIN_VOL sales as too noisy
    horizons = (1, 7, 30)

    print(f"\n🔄 Fetching history and training models for: {item_name}\n")

    cookies = load_cookies("steam_cookies.txt")
    raw = fetch_price_history(item_name, cookies=cookies)

    daily = to_daily(raw)
    daily = drop_low_volume_days(daily, min_vol=MIN_VOL)

    feats = add_horizon_features_robust(daily)
    feats = add_spike_flag(feats, thresh=0.5)
    feats = clip_extremes(feats)

    data = add_targets_with_band(feats, horizons=horizons, eps=EPS)

    # Class balance check
    for h in horizons:
        target = f"target_up_{h}d"
        if target in data:
            t = data[target]
            print(f"{h}d class balance: up={t.mean():.3f}, n={t.shape[0]}")

    feature_cols = [
        "lr1","lr3","lr5","lr7","lr14","lr21","lr30",
        "lvol5","lvol10","lvol20",
        "ma_ratio_5_20","zscore_10",
        "vol_mean_7","log_vol","log_vol_chg1",
        "spike_flag"
    ]

    # (Optional) show fold date ranges for 1d target
    tscv = TimeSeriesSplit(n_splits=5)
    dates = data["date"]
    if "target_up_1d" in data:
        for fold, (tr, te) in enumerate(tscv.split(data, data["target_up_1d"]), 1):
            print(f"\nFold {fold}:")
            print(f"  Train: {dates.iloc[tr[0]]} → {dates.iloc[tr[-1]]}")
            print(f"  Test : {dates.iloc[te[0]]} → {dates.iloc[te[-1]]}")

    print("\nRows available:", len(data))
    for horizon in horizons:
        target = f"target_up_{horizon}d"
        if data[target].nunique() < 2:
            print(f"Skipping {target} (only one class present).")
            continue
        train_eval_time_series(data, feature_cols, target, n_splits=5)

    # --- Final training + save models ---
    os.makedirs("data", exist_ok=True)

    for horizon in horizons:
        target = f"target_up_{horizon}d"
        if data[target].nunique() < 2:
            print(f"\nSkipping {target} (only one class present).")
            continue

        print(f"\n=== Training FINAL model for horizon {horizon}d ===")

        X = data[feature_cols].values
        y = data[target].values
        tscv = TimeSeriesSplit(n_splits=5)

        pipe = Pipeline(steps=[
            ("scaler", RobustScaler(quantile_range=(10, 90))),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                penalty="l2",
                solver="liblinear",
                C=0.5
            ))
        ])

        thresholds, aucs = [], []
        for fold, (tr, te) in enumerate(tscv.split(X, y), 1):
            pipe.fit(X[tr], y[tr])
            yprob = pipe.predict_proba(X[te])[:, 1]
            t = best_threshold(y[te], yprob, metric="f1")
            thresholds.append(t)
            try:
                aucs.append(roc_auc_score(y[te], yprob))
            except Exception:
                aucs.append(np.nan)

        best_thr = float(np.nanmean(thresholds))
        avg_auc = float(np.nanmean(aucs))
        print(f"Mean best threshold = {best_thr:.3f}  AUC = {avg_auc:.3f}")

        # Leave a buffer so you don't train on the dates you'll predict on
        BUFFER = 7  # days of holdout at the end
        cutoff = len(data) - BUFFER
        X_tr, y_tr = X[:cutoff], y[:cutoff]

        pipe.fit(X_tr, y_tr)
        train_end_date = str(data["date"].iloc[cutoff - 1])

        model_path, meta_path = model_paths(horizon)
        dump(pipe, model_path)
        meta = {
            "item_name": item_name,
            "horizon_days": horizon,
            "threshold": float(best_thr),
            "auc_cv": float(avg_auc),
            "feature_cols": feature_cols,
            "eps": float(EPS),
            "min_vol": int(MIN_VOL),
            "spike_flag_thresh": 0.5,
            "scaler": "RobustScaler(10,90)",
            "penalty": "l2", "solver": "liblinear", "C": 0.5,
            "train_end_date": train_end_date,
            "buffer_days": BUFFER
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"✅ Saved {model_path} and {meta_path}")

    # --- Run predictions using the freshly trained models ---
    print("\n\n================= PREDICTIONS =================\n")
    for horizon in horizons:
        try:
            predict_direction(item_name, horizon)
        except Exception as e:
            print(f"\nSkipping prediction for horizon {horizon}d due to error: {e}")
