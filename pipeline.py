"""
End-to-end data pipeline: scrape → detail-scrape → geocode → train → MLIT.
Run on a schedule (e.g., nightly cron) so the dashboard is always fresh.

Usage:
  python pipeline.py                   # full run (scrape + geocode + train + MLIT)
  python pipeline.py --skip-scrape     # detail + geocode + train + MLIT
  python pipeline.py --only-train      # retrain model on existing data
  python pipeline.py --only-mlit       # refresh MLIT transaction data only
"""

import argparse
import logging
import os
import sqlite3
from datetime import date
from pathlib import Path

log = logging.getLogger(__name__)
DB_PATH = Path(os.environ.get("DATA_DIR", Path(__file__).parent)) / "listings.db"


def _set_status(conn: sqlite3.Connection, key: str, value) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_status (
            key TEXT PRIMARY KEY, value TEXT, updated_on TEXT
        )
    """)
    conn.execute(
        "INSERT OR REPLACE INTO pipeline_status VALUES (?,?,?)",
        (key, str(value), date.today().isoformat()),
    )
    conn.commit()


def run_pipeline(
    skip_scrape: bool = False,
    skip_details: bool = False,
    skip_geocode: bool = False,
    skip_train: bool = False,
    skip_mlit: bool = False,
) -> None:
    from scraper import init_db, scrape_all, scrape_details, finalize_delistings
    from geocoder import init_geocode_tables, geocode_stations, derive_listing_geocodes
    from model import load_df, train, init_prediction_table, train_survival_model
    from mlit import init_mlit_tables, ingest_mlit

    # Ensure base schema exists
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    init_mlit_tables(conn)
    conn.close()

    # Step 1: scrape listing pages + detect delistings
    if not skip_scrape:
        log.info("Step 1/5 — scraping listing pages…")
        total = scrape_all()
        log.info(f"Listing scrape done: {total} active listings.")
    else:
        log.info("Step 1/5 — skipped (--skip-scrape).")

    # Step 2: scrape detail pages for listings missing them
    if not skip_details:
        log.info("Step 2/5 — scraping detail pages…")
        scrape_details()
        log.info("Detail scrape complete.")
    else:
        log.info("Step 2/5 — skipped (--skip-details).")

    # Step 3: geocode stations and derive listing coordinates
    if not skip_geocode:
        log.info("Step 3/5 — geocoding stations…")
        conn = sqlite3.connect(DB_PATH)
        init_geocode_tables(conn)
        geocode_stations(conn)
        derive_listing_geocodes(conn)
        conn.close()
        log.info("Geocoding complete.")
    else:
        log.info("Step 3/5 — skipped (--skip-geocode).")

    # Step 4: train price model + survival model, persist predictions
    if not skip_train:
        log.info("Step 4/5 — training price model…")
        conn = sqlite3.connect(DB_PATH)
        init_prediction_table(conn)
        df = load_df(conn)

        if df.empty:
            log.warning("No active listings — skipping model step.")
        else:
            train(df, conn=conn)
            log.info("Price model complete. Training survival model…")
            train_survival_model(conn)

        # Record metadata
        today = date.today().isoformat()
        active_count   = conn.execute("SELECT COUNT(*) FROM listings WHERE COALESCE(is_active,1)=1").fetchone()[0]
        delisted_count = conn.execute("SELECT COUNT(*) FROM listings WHERE is_active=0").fetchone()[0]
        detail_count   = conn.execute("SELECT COUNT(*) FROM details").fetchone()[0]
        detail_pct     = round(100 * detail_count / active_count) if active_count else 0

        _set_status(conn, "last_run",       today)
        _set_status(conn, "listing_count",  active_count)
        _set_status(conn, "delisted_count", delisted_count)
        _set_status(conn, "detail_pct",     detail_pct)
        conn.close()
        log.info("Model training complete.")
    else:
        log.info("Step 4/5 — skipped (--skip-train).")

    # Step 5: ingest MLIT actual transaction data
    if not skip_mlit:
        log.info("Step 5/5 — ingesting MLIT transaction data…")
        conn = sqlite3.connect(DB_PATH)
        inserted = ingest_mlit(conn)
        mlit_total = conn.execute("SELECT COUNT(*) FROM mlit_transactions").fetchone()[0]
        _set_status(conn, "mlit_transactions", mlit_total)
        conn.close()
        log.info(f"MLIT done: {inserted} new transactions, {mlit_total} total.")
    else:
        log.info("Step 5/5 — skipped (--skip-mlit).")

    log.info("Pipeline finished.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="SUUMO data pipeline")
    parser.add_argument("--skip-scrape",   action="store_true")
    parser.add_argument("--skip-details",  action="store_true")
    parser.add_argument("--skip-geocode",  action="store_true")
    parser.add_argument("--skip-train",    action="store_true")
    parser.add_argument("--skip-mlit",     action="store_true")
    parser.add_argument("--only-train",    action="store_true", help="Retrain model only")
    parser.add_argument("--only-mlit",     action="store_true", help="Refresh MLIT data only")
    args = parser.parse_args()

    if args.only_train:
        run_pipeline(skip_scrape=True, skip_details=True, skip_geocode=True,
                     skip_train=False, skip_mlit=True)
    elif args.only_mlit:
        run_pipeline(skip_scrape=True, skip_details=True, skip_geocode=True,
                     skip_train=True, skip_mlit=False)
    else:
        run_pipeline(
            skip_scrape=args.skip_scrape,
            skip_details=args.skip_details,
            skip_geocode=args.skip_geocode,
            skip_train=args.skip_train,
            skip_mlit=args.skip_mlit,
        )
