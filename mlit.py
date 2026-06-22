"""
MLIT (国土交通省) 不動産取引価格情報 ingestion.
Downloads actual closed transaction prices for Tokyo 23 wards.
Source: https://www.land.mlit.go.jp/webland/api/TradeListSearch

Unlike SUUMO (asking prices), MLIT records are *real sale prices* — letting us
ground "underpriced" in actual market outcomes rather than asking-price comparisons.
"""

import os
import re
import sqlite3
import time
import logging
import unicodedata
from datetime import date
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

log = logging.getLogger(__name__)
DB_PATH = Path(os.environ.get("DATA_DIR", Path(__file__).parent)) / "listings.db"

MLIT_API = "https://www.land.mlit.go.jp/webland/api/TradeListSearch"

# Tokyo 23 ward codes
WARD_CODES = [
    "13101", "13102", "13103", "13104", "13105", "13106", "13107", "13108",
    "13109", "13110", "13111", "13112", "13113", "13114", "13115", "13116",
    "13117", "13118", "13119", "13120", "13121", "13122", "13123",
]

# Japanese era offset (era year 1 = this western year)
_ERA_BASE = {"明治": 1867, "大正": 1911, "昭和": 1925, "平成": 1988, "令和": 2018}

# Remarks indicating non-arm's-length or distressed transactions → exclude from stats
_DISTRESSED = re.compile(r"競売|調停|一括取引|取壊し|瑕疵|事件")


def _norm(text) -> str:
    """NFKC normalize (full-width → ASCII) and strip."""
    if not text:
        return ""
    return unicodedata.normalize("NFKC", str(text)).strip()


def _parse_era_year(text: str) -> Optional[int]:
    text = _norm(text)
    if not text:
        return None
    m = re.match(r"(\d{4})年", text)
    if m:
        return int(m.group(1))
    for era, base in _ERA_BASE.items():
        m = re.match(rf"{era}(\d+)年", text)
        if m:
            return base + int(m.group(1))
    return None


def _parse_walk_min(text: str) -> Optional[int]:
    text = _norm(text)
    if not text or "バス" in text:
        return None
    m = re.match(r"(\d+)分以内", text)
    if m:
        return int(m.group(1))
    m = re.match(r"(\d+)～(\d+)分", text)
    if m:
        return (int(m.group(1)) + int(m.group(2))) // 2
    if "30分以上" in text:
        return 35
    m = re.match(r"(\d+)分", text)
    if m:
        return int(m.group(1))
    return None


def _parse_period_year(text: str) -> Optional[int]:
    m = re.match(r"(\d{4})年", _norm(text or ""))
    return int(m.group(1)) if m else None


def init_mlit_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mlit_transactions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            period       TEXT,
            period_year  INTEGER,
            ward         TEXT,
            station_name TEXT,
            walk_min     INTEGER,
            area_m2      REAL,
            price_man    INTEGER,
            price_per_m2 REAL,
            floor_plan   TEXT,
            built_year   INTEGER,
            structure    TEXT,
            is_renovated INTEGER DEFAULT 0,
            remarks      TEXT,
            fetched_on   TEXT
        )
    """)
    # Tracks which (city, quarter) combinations have already been ingested
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mlit_fetch_log (
            city_code  TEXT,
            period_key TEXT,
            PRIMARY KEY (city_code, period_key)
        )
    """)
    conn.commit()


def _quarter_keys(years_back: int) -> list[str]:
    """Return period keys like '20211', '20212', … up to the current quarter."""
    today = date.today()
    current_q = (today.month - 1) // 3 + 1
    keys = []
    for y in range(today.year - years_back, today.year + 1):
        for q in range(1, 5):
            if y == today.year and q > current_q:
                break
            keys.append(f"{y}{q}")
    return keys


def ingest_mlit(conn: sqlite3.Connection, years_back: int = 5, delay: float = 0.6) -> int:
    """
    Download MLIT 中古マンション actual sale-price records for all Tokyo wards.
    Idempotent: skips (city, quarter) pairs already fetched.
    Returns number of new rows inserted.
    """
    init_mlit_tables(conn)

    already_fetched = {
        (r[0], r[1])
        for r in conn.execute("SELECT city_code, period_key FROM mlit_fetch_log")
    }

    all_periods = _quarter_keys(years_back)
    total_inserted = 0

    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for city_code in WARD_CODES:
            missing = [p for p in all_periods if (city_code, p) not in already_fetched]
            if not missing:
                continue
            log.info(f"MLIT city {city_code}: fetching {len(missing)} periods")

            for period_key in missing:
                try:
                    resp = client.get(
                        MLIT_API,
                        params={"from": period_key, "to": period_key, "city": city_code},
                    )
                    resp.raise_for_status()
                    payload = resp.json()

                    if payload.get("status") != "OK":
                        log.warning(f"MLIT non-OK for {city_code}/{period_key}: {payload.get('status')}")
                    else:
                        records = [
                            r for r in payload.get("data", [])
                            if r.get("Type") == "中古マンション等"
                        ]
                        rows = []
                        for r in records:
                            remarks = _norm(r.get("Remarks"))
                            if _DISTRESSED.search(remarks):
                                continue

                            try:
                                trade_yen = int(_norm(r.get("TradePrice") or ""))
                                area_m2   = float(_norm(r.get("Area") or ""))
                            except (ValueError, TypeError):
                                continue

                            if trade_yen <= 0 or area_m2 <= 0:
                                continue

                            price_man    = trade_yen // 10000
                            price_per_m2 = price_man / area_m2
                            period_str   = r.get("Period") or ""
                            renovation   = _norm(r.get("Renovation"))
                            is_renovated = 1 if ("改装" in renovation or "リノベ" in renovation) else 0

                            rows.append((
                                period_str,
                                _parse_period_year(period_str),
                                r.get("Municipality"),
                                r.get("NearestStation"),
                                _parse_walk_min(r.get("TimeToNearestStation")),
                                area_m2, price_man, price_per_m2,
                                r.get("FloorPlan"),
                                _parse_era_year(r.get("BuildingYear")),
                                _norm(r.get("Structure")),
                                is_renovated,
                                remarks or None,
                                date.today().isoformat(),
                            ))

                        if rows:
                            conn.executemany("""
                                INSERT INTO mlit_transactions
                                (period, period_year, ward, station_name, walk_min,
                                 area_m2, price_man, price_per_m2, floor_plan, built_year,
                                 structure, is_renovated, remarks, fetched_on)
                                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                            """, rows)
                            total_inserted += len(rows)

                    # Mark as fetched regardless of whether records were found
                    conn.execute(
                        "INSERT OR IGNORE INTO mlit_fetch_log VALUES (?,?)",
                        (city_code, period_key),
                    )
                    conn.commit()
                    time.sleep(delay)

                except httpx.HTTPError as e:
                    log.error(f"HTTP error {city_code}/{period_key}: {e}")
                    time.sleep(5)
                except Exception as e:
                    log.error(f"Error {city_code}/{period_key}: {e}")
                    time.sleep(2)

    log.info(f"MLIT ingestion done: {total_inserted} new transactions inserted")
    return total_inserted


def get_mlit_comps(
    ward: str,
    area_m2: float,
    built_year: int,
    conn: sqlite3.Connection,
    years_back: int = 3,
) -> dict:
    """
    Return actual-sale price statistics for comparable MLIT transactions.
    Excludes renovated units (they trade at a premium) and distressed sales.

    Returns a dict with keys: n, median_per_m2, p25_per_m2, p75_per_m2,
    median_total, years_range. Empty dict if no comparable data.
    """
    if not ward or not area_m2:
        return {}

    cutoff_year = date.today().year - years_back
    area_lo = area_m2 * 0.70
    area_hi = area_m2 * 1.40
    age_lo  = (built_year - 10) if built_year else 0
    age_hi  = (built_year + 10) if built_year else 9999

    try:
        df = pd.read_sql("""
            SELECT price_man, price_per_m2
            FROM mlit_transactions
            WHERE ward = ?
              AND area_m2 BETWEEN ? AND ?
              AND (built_year IS NULL OR built_year BETWEEN ? AND ?)
              AND period_year >= ?
              AND price_man IS NOT NULL
              AND is_renovated = 0
        """, conn, params=(ward, area_lo, area_hi, age_lo, age_hi, cutoff_year))
    except Exception:
        return {}

    if df.empty:
        return {}

    return {
        "n":            len(df),
        "median_per_m2": round(df["price_per_m2"].median(), 1),
        "p25_per_m2":    round(df["price_per_m2"].quantile(0.25), 1),
        "p75_per_m2":    round(df["price_per_m2"].quantile(0.75), 1),
        "median_total":  int(df["price_man"].median()),
        "years_range":   f"{cutoff_year}–{date.today().year}",
    }


def get_asking_sale_ratio(conn: sqlite3.Connection) -> dict:
    """
    Estimate the typical asking→sale price ratio per ward by comparing
    SUUMO median asking prices to MLIT median sale prices.
    Returns dict of ward → ratio (e.g., 1.05 means asking is 5% above sale).
    """
    try:
        suumo = pd.read_sql("""
            SELECT ward, AVG(price_man / area_m2) AS ask_per_m2
            FROM listings
            WHERE is_active = 1 AND price_man IS NOT NULL AND area_m2 IS NOT NULL
            GROUP BY ward HAVING COUNT(*) >= 10
        """, conn)

        cutoff = date.today().year - 2
        mlit = pd.read_sql("""
            SELECT ward, AVG(price_per_m2) AS sale_per_m2
            FROM mlit_transactions
            WHERE period_year >= ? AND is_renovated = 0
              AND price_per_m2 IS NOT NULL
            GROUP BY ward HAVING COUNT(*) >= 10
        """, conn, params=(cutoff,))

        merged = suumo.merge(mlit, on="ward", how="inner")
        merged["ratio"] = merged["ask_per_m2"] / merged["sale_per_m2"]
        return dict(zip(merged["ward"], merged["ratio"].round(3)))
    except Exception:
        return {}


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = sqlite3.connect(DB_PATH)
    ingest_mlit(conn)
    ratio = get_asking_sale_ratio(conn)
    if ratio:
        print("\nAsking/sale price ratios by ward:")
        for ward, r in sorted(ratio.items(), key=lambda x: x[1]):
            print(f"  {ward}: {r:.3f} ({(r-1)*100:+.1f}% premium)")
    conn.close()
