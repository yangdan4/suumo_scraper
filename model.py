"""
Price valuation model for SUUMO 中古マンション listings.

Key design decisions:
- OOF predictions: deal scores are computed on held-out folds (no in-sample bias)
- Quantile regression P10/P90: honest uncertainty bounds per listing
- Monotonic constraints: area↑, age↓, walk↓ prevents nonsense predictions
- Spatial features: distance to Tokyo/Shinjuku/Shibuya for smooth geography
- Target-encode station/ward on train fold only (no leakage into val)
- Persist per-listing predictions to model_predictions table
"""

import math
import os
import sqlite3
import warnings
import pandas as pd
import numpy as np
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore")
DB_PATH = Path(os.environ.get("DATA_DIR", Path(__file__).parent)) / "listings.db"

_HUBS = {
    "tokyo":    (35.6812, 139.7671),
    "shinjuku": (35.6896, 139.7006),
    "shibuya":  (35.6580, 139.7016),
}


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlng / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def init_prediction_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_predictions (
            suumo_id      TEXT PRIMARY KEY,
            predicted_man REAL,
            p10_man       REAL,
            p90_man       REAL,
            residual_man  REAL,
            residual_pct  REAL,
            is_oof        INTEGER DEFAULT 0,
            updated_on    TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_status (
            key TEXT PRIMARY KEY, value TEXT, updated_on TEXT
        )
    """)
    conn.commit()


def load_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load active (non-delisted) listings for the dashboard and price model."""
    return pd.read_sql("""
        SELECT l.suumo_id, l.price_man, l.area_m2, l.walk_min,
               l.built_year, l.built_month, l.layout, l.address,
               l.station_name, l.station_line, l.balcony_m2,
               l.first_seen, l.last_seen, l.url, l.name,
               d.floor_num, d.total_floors, d.structure, d.total_units,
               d.mgmt_fee_man, d.repair_fee_man, d.direction, d.is_shakuchi,
               g.lat, g.lng
        FROM listings l
        LEFT JOIN details d ON l.suumo_id = d.suumo_id
        LEFT JOIN geocodes g ON l.suumo_id = g.suumo_id
        WHERE l.price_man IS NOT NULL
          AND l.area_m2 IS NOT NULL
          AND COALESCE(l.is_active, 1) = 1
    """, conn)


def load_outcome_df(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load all listings including delisted — used to train the survival model."""
    return pd.read_sql("""
        SELECT l.suumo_id, l.price_man, l.area_m2, l.walk_min,
               l.built_year, l.layout, l.address, l.station_name, l.balcony_m2,
               l.first_seen, l.last_seen, l.delisted_on, l.is_active,
               d.floor_num, d.total_floors, d.structure, d.is_shakuchi,
               g.lat, g.lng
        FROM listings l
        LEFT JOIN details d ON l.suumo_id = d.suumo_id
        LEFT JOIN geocodes g ON l.suumo_id = g.suumo_id
        WHERE l.price_man IS NOT NULL AND l.area_m2 IS NOT NULL
    """, conn)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    current_year = date.today().year

    df["age_years"]   = df["built_year"].apply(lambda y: current_year - y if pd.notna(y) else None)
    df["price_per_m2"] = df["price_man"] / df["area_m2"]
    df["ward"]         = df["address"].str.extract(r"東京都(.{2,4}区)")
    df["room_count"]   = df["layout"].str.extract(r"(\d+)").astype(float)
    df["pre_1981"]     = (df["built_year"] < 1981).astype(int)
    df["pre_2000"]     = (df["built_year"] < 2000).astype(int)

    df["walk_bucket"] = pd.cut(
        df["walk_min"].fillna(20), bins=[0, 5, 10, 15, 30, 999], labels=[0, 1, 2, 3, 4]
    ).astype(float)

    df["has_balcony"] = (df["balcony_m2"].fillna(0) > 0).astype(int)
    df["area_bucket"] = pd.cut(
        df["area_m2"], bins=[0, 40, 60, 80, 999], labels=[0, 1, 2, 3]
    ).astype(float)

    if "floor_num" in df.columns and "total_floors" in df.columns:
        df["floor_ratio"] = np.where(
            df["total_floors"].notna() & df["floor_num"].notna() & (df["total_floors"] > 0),
            df["floor_num"] / df["total_floors"], np.nan,
        )
    else:
        df["floor_ratio"] = np.nan

    if "structure" in df.columns:
        df["is_rc_src"] = df["structure"].isin(["RC", "SRC"]).astype(float)
        df["is_rc_src"] = df["is_rc_src"].where(df["structure"].notna(), np.nan)
    else:
        df["is_rc_src"] = np.nan

    df["is_south"] = (
        df["direction"].str.contains("南", na=False).astype(float)
        if "direction" in df.columns else np.nan
    )
    df["is_shakuchi"] = df.get("is_shakuchi", pd.Series(0, index=df.index)).fillna(0).astype(float)

    df["repair_per_m2"] = (
        df["repair_fee_man"] / df["area_m2"] if "repair_fee_man" in df.columns else np.nan
    )
    df["log_total_units"] = (
        np.log1p(df["total_units"].fillna(0).replace(0, np.nan))
        if "total_units" in df.columns else np.nan
    )

    # Spatial: distances to major price hubs
    has_geo = "lat" in df.columns and "lng" in df.columns
    for hub, (hlat, hlng) in _HUBS.items():
        if has_geo:
            df[f"dist_{hub}"] = df.apply(
                lambda r: _haversine_km(r["lat"], r["lng"], hlat, hlng)
                if pd.notna(r.get("lat")) and pd.notna(r.get("lng")) else np.nan,
                axis=1,
            )
        else:
            df[f"dist_{hub}"] = np.nan

    return df


def _target_encode(train: pd.DataFrame, val: pd.DataFrame, col: str, target: str, smoothing: int = 20):
    global_mean = train[target].mean()
    stats = train.groupby(col)[target].agg(["mean", "count"])
    stats["smoothed"] = (
        (stats["mean"] * stats["count"] + global_mean * smoothing)
        / (stats["count"] + smoothing)
    )
    return val[col].map(stats["smoothed"]).fillna(global_mean)


FEATURES = [
    "area_m2", "age_years", "walk_min", "walk_bucket", "room_count",
    "pre_1981", "pre_2000", "has_balcony", "area_bucket", "balcony_m2",
    "station_te", "ward_te",
    "dist_tokyo", "dist_shinjuku", "dist_shibuya",
    "floor_ratio", "is_rc_src", "is_south", "is_shakuchi",
    "repair_per_m2", "log_total_units",
]

# 1 = monotone increasing, -1 = decreasing, 0 = unconstrained
_MONOTONE = {
    "area_m2": 1, "age_years": -1, "walk_min": -1, "walk_bucket": -1,
    "room_count": 1, "pre_1981": -1, "pre_2000": -1,
    "has_balcony": 1, "area_bucket": 0, "balcony_m2": 1,
    "station_te": 0, "ward_te": 0,
    "dist_tokyo": 0, "dist_shinjuku": 0, "dist_shibuya": 0,
    "floor_ratio": 1, "is_rc_src": 1, "is_south": 1, "is_shakuchi": -1,
    "repair_per_m2": 0, "log_total_units": 0,
}


def _build_X(train_df: pd.DataFrame, val_df: pd.DataFrame, log_target: bool = True):
    """Build feature matrices with target encoding fitted on train only. Returns (X_tr, X_va, cols)."""
    target_col = "log_price" if log_target else "price_man"
    if log_target:
        train_df = train_df.copy()
        train_df["log_price"] = np.log(train_df["price_man"])

    val_df = val_df.copy()
    train_df["station_te"] = _target_encode(train_df, train_df, "station_name", target_col)
    val_df["station_te"]   = _target_encode(train_df, val_df,   "station_name", target_col)
    train_df["ward_te"]    = _target_encode(train_df, train_df, "ward", target_col)
    val_df["ward_te"]      = _target_encode(train_df, val_df,   "ward", target_col)

    cols = [f for f in FEATURES if f in train_df.columns]
    return train_df[cols], val_df[cols], cols


def _monotone_list(cols: list) -> list:
    return [_MONOTONE.get(c, 0) for c in cols]


def train(df: pd.DataFrame, conn: sqlite3.Connection = None):
    """
    5-fold CV → OOF deal scores (no in-sample bias) + quantile P10/P90.
    Persists per-listing predictions to model_predictions table.
    Returns (final_model, enriched_df_with_oof_predictions).
    """
    try:
        import lightgbm as lgb
        from sklearn.model_selection import KFold
    except ImportError:
        print("lightgbm not installed.")
        return None, None

    df = enrich(df)
    complete = df.dropna(subset=["price_man", "area_m2", "age_years"]).copy()
    complete = complete[complete["price_man"] > 0].copy()

    if len(complete) < 50:
        print(f"Only {len(complete)} rows after filtering — need more data.")
        return None, df

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    n = len(complete)
    oof_pred = np.full(n, np.nan)
    oof_p10  = np.full(n, np.nan)
    oof_p90  = np.full(n, np.nan)

    for tr_idx, va_idx in kf.split(complete):
        tr, va = complete.iloc[tr_idx].copy(), complete.iloc[va_idx].copy()
        X_tr, X_va, cols = _build_X(tr, va, log_target=True)
        mc = _monotone_list(cols)

        # Median model (log price)
        m = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.03, num_leaves=63,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1, random_state=42, verbose=-1,
            monotone_constraints=mc,
        )
        m.fit(
            X_tr, np.log(tr["price_man"]),
            eval_set=[(X_va, np.log(va["price_man"]))],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_pred[va_idx] = m.predict(X_va)

        # P10 quantile
        m10 = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
            objective="quantile", alpha=0.1, random_state=42, verbose=-1,
        )
        m10.fit(X_tr, np.log(tr["price_man"]))
        oof_p10[va_idx] = m10.predict(X_va)

        # P90 quantile
        m90 = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
            objective="quantile", alpha=0.9, random_state=42, verbose=-1,
        )
        m90.fit(X_tr, np.log(tr["price_man"]))
        oof_p90[va_idx] = m90.predict(X_va)

    # OOF RMSE (honest — no in-sample predictions)
    oof_price = np.exp(oof_pred)
    rmse = np.sqrt(np.mean((oof_price - complete["price_man"].values) ** 2))
    mean_price = complete["price_man"].mean()
    print(f"OOF RMSE: {rmse:.0f}万円 ({rmse/mean_price*100:.1f}% of mean {mean_price:.0f}万円)")

    # Attach OOF predictions (not in-sample — these are the honest deal scores)
    complete = complete.copy()
    complete["predicted_price_man"] = np.exp(oof_pred).round()
    complete["p10_price_man"]       = np.exp(oof_p10).round()
    complete["p90_price_man"]       = np.exp(oof_p90).round()
    complete["residual_man"]        = (complete["price_man"] - complete["predicted_price_man"]).round()
    complete["residual_pct"]        = (complete["residual_man"] / complete["predicted_price_man"] * 100).round(1)

    # Persist to DB
    if conn is not None:
        init_prediction_table(conn)
        today = date.today().isoformat()
        rows = [
            (row["suumo_id"], row["predicted_price_man"], row["p10_price_man"],
             row["p90_price_man"], row["residual_man"], row["residual_pct"], 1, today)
            for _, row in complete.iterrows()
        ]
        conn.executemany(
            """INSERT OR REPLACE INTO model_predictions
               (suumo_id, predicted_man, p10_man, p90_man, residual_man, residual_pct, is_oof, updated_on)
               VALUES (?,?,?,?,?,?,?,?)""",
            rows,
        )
        for k, v in {"model_rmse": f"{rmse:.0f}", "model_listings": str(len(complete))}.items():
            conn.execute(
                "INSERT OR REPLACE INTO pipeline_status VALUES (?,?,?)", (k, v, today)
            )
        conn.commit()

    # Refit final model on all data for scoring listings added after this run
    X_all, _, cols = _build_X(complete.copy(), complete.iloc[:1].copy(), log_target=True)
    final_model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.03, num_leaves=63,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, random_state=42, verbose=-1,
        monotone_constraints=_monotone_list(cols),
    )
    final_model.fit(X_all, np.log(complete["price_man"]))

    return final_model, complete


def get_comps(row: pd.Series, df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """Return up to n comparable listings: same ward, ±25% area, ±10yr age."""
    area_lo = row["area_m2"] * 0.75
    area_hi = row["area_m2"] * 1.30
    age     = float(row.get("age_years") or 0)
    ward    = row.get("ward")

    mask = (
        (df["suumo_id"] != row["suumo_id"])
        & (df["ward"] == ward)
        & df["area_m2"].between(area_lo, area_hi)
        & df["age_years"].between(max(0, age - 10), age + 10)
        & df["price_man"].notna()
    )
    comps = df[mask]

    if len(comps) < 3:
        # Widen search: same ward, just area band
        mask2 = (
            (df["suumo_id"] != row["suumo_id"])
            & (df["ward"] == ward)
            & df["area_m2"].between(area_lo * 0.8, area_hi * 1.2)
            & df["price_man"].notna()
        )
        comps = df[mask2]

    comps = comps.copy()
    comps["price_per_m2"] = comps["price_man"] / comps["area_m2"]
    keep = ["suumo_id", "name", "price_man", "area_m2", "age_years", "walk_min", "price_per_m2", "url"]
    return comps[keep].nsmallest(n, "area_m2").reset_index(drop=True)


def train_survival_model(conn: sqlite3.Connection) -> tuple:
    """
    Train a quick-sale probability model using delisted listings as labelled outcomes.
    Target: P(listing delisted within 30 days) — proxy for "genuinely sold fast".

    Requires 100+ delisted listings to activate. Returns (model, feature_cols) or (None, None).
    Persists per-listing P(quick_sale) to survival_predictions table.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        return None, None

    conn.execute("""
        CREATE TABLE IF NOT EXISTS survival_predictions (
            suumo_id     TEXT PRIMARY KEY,
            p_quick_sale REAL,
            updated_on   TEXT
        )
    """)
    conn.commit()

    df = load_outcome_df(conn)
    if df.empty:
        return None, None

    df = enrich(df)

    delisted = df[df["delisted_on"].notna()].copy()
    n_delisted = len(delisted)

    if n_delisted < 100:
        print(f"Survival model: {n_delisted} delisted listings (need 100+). Skipping.")
        return None, None

    # Load price-model residuals — underpriced listings should sell faster
    try:
        preds = pd.read_sql("SELECT suumo_id, residual_pct FROM model_predictions", conn)
        delisted = delisted.merge(preds, on="suumo_id", how="left")
    except Exception:
        delisted["residual_pct"] = np.nan

    # Label: sold within 30 days (likely genuine deal; slow = probably overpriced or problematic)
    delisted["days_to_delist"] = (
        pd.to_datetime(delisted["delisted_on"]) - pd.to_datetime(delisted["first_seen"])
    ).dt.days
    delisted["sold_fast"] = (delisted["days_to_delist"] <= 30).astype(int)

    feat_cols = [
        f for f in [
            "area_m2", "age_years", "walk_min", "pre_1981", "pre_2000",
            "floor_ratio", "is_rc_src", "is_south", "is_shakuchi",
            "dist_tokyo", "dist_shinjuku", "dist_shibuya", "residual_pct",
        ] if f in delisted.columns
    ]

    X = delisted[feat_cols].copy()
    y = delisted["sold_fast"].values

    model = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        min_child_samples=10, random_state=42, verbose=-1,
    )
    model.fit(X, y)

    quick_sale_rate = y.mean()
    print(f"Survival model trained: {n_delisted} delisted, {quick_sale_rate*100:.1f}% sold within 30 days")

    # Score all currently active listings
    active = df[df["is_active"].fillna(1) == 1].copy()
    try:
        preds_active = pd.read_sql("SELECT suumo_id, residual_pct FROM model_predictions", conn)
        active = active.merge(preds_active, on="suumo_id", how="left")
    except Exception:
        active["residual_pct"] = np.nan

    if not active.empty:
        X_active = active[[c for c in feat_cols if c in active.columns]].copy()
        for c in feat_cols:
            if c not in X_active.columns:
                X_active[c] = np.nan
        X_active = X_active[feat_cols]
        active["p_quick_sale"] = model.predict_proba(X_active)[:, 1]

        today = date.today().isoformat()
        rows = [(row["suumo_id"], round(row["p_quick_sale"], 4), today)
                for _, row in active.iterrows()]
        conn.executemany(
            "INSERT OR REPLACE INTO survival_predictions VALUES (?,?,?)", rows
        )
        conn.commit()
        print(f"Survival predictions saved for {len(rows)} active listings")

    return model, feat_cols


def get_enriched_df() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = load_df(conn)

    if df.empty:
        conn.close()
        return df

    df = enrich(df)

    # Fast path: load precomputed predictions from previous pipeline run
    try:
        init_prediction_table(conn)
        preds = pd.read_sql(
            """SELECT mp.suumo_id,
                      mp.predicted_man AS predicted_price_man,
                      mp.p10_man       AS p10_price_man,
                      mp.p90_man       AS p90_price_man,
                      mp.residual_man, mp.residual_pct,
                      sp.p_quick_sale
               FROM model_predictions mp
               LEFT JOIN survival_predictions sp ON mp.suumo_id = sp.suumo_id""",
            conn,
        )
        if not preds.empty:
            df = df.merge(preds, on="suumo_id", how="left")
            conn.close()
            return df
    except Exception:
        pass

    conn.close()

    # Slow path: train on-the-fly (first run, no precomputed predictions)
    conn2 = sqlite3.connect(DB_PATH)
    raw = load_df(conn2)
    _, df_model = train(raw, conn=conn2)
    conn2.close()
    return df_model if df_model is not None else df
