"""
Geocoding for SUUMO listings.

Strategy: geocode unique stations (322) rather than individual addresses (4,500+).
Each listing's coordinates are derived from its station + walk_min offset
in a deterministic random direction (seeded by suumo_id so it's stable).

Nominatim rate limit: 1 req/s.
"""

import math
import os
import sqlite3
import time
import hashlib
import logging
from pathlib import Path

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

log = logging.getLogger(__name__)
DB_PATH = Path(os.environ.get("DATA_DIR", Path(__file__).parent)) / "listings.db"

# walking speed ~80m/min in straight line (accounts for street detours)
WALK_SPEED_M_PER_MIN = 80
EARTH_RADIUS_M = 6_371_000

geo = Nominatim(user_agent="suumo_analyzer/1.0")


def init_geocode_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS station_coords (
            station_name TEXT PRIMARY KEY,
            lat REAL,
            lng REAL,
            geocoded_on TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS geocodes (
            suumo_id TEXT PRIMARY KEY,
            lat REAL,
            lng REAL,
            geocoded_on TEXT
        )
    """)
    conn.commit()


def _offset_coords(lat: float, lng: float, distance_m: float, bearing_deg: float):
    """Move a point by distance_m in direction bearing_deg (0=N, 90=E)."""
    bearing = math.radians(bearing_deg)
    lat_r = math.radians(lat)
    lng_r = math.radians(lng)
    d = distance_m / EARTH_RADIUS_M
    new_lat = math.asin(
        math.sin(lat_r) * math.cos(d) +
        math.cos(lat_r) * math.sin(d) * math.cos(bearing)
    )
    new_lng = lng_r + math.atan2(
        math.sin(bearing) * math.sin(d) * math.cos(lat_r),
        math.cos(d) - math.sin(lat_r) * math.sin(new_lat)
    )
    return math.degrees(new_lat), math.degrees(new_lng)


def _stable_bearing(suumo_id: str) -> float:
    """Deterministic bearing angle seeded by listing ID."""
    h = int(hashlib.md5(suumo_id.encode()).hexdigest()[:8], 16)
    return (h % 360)


def geocode_stations(conn: sqlite3.Connection, delay: float = 1.1) -> int:
    """Geocode all unique stations not yet in station_coords."""
    already = {r[0] for r in conn.execute("SELECT station_name FROM station_coords")}
    missing = conn.execute("""
        SELECT DISTINCT station_name FROM listings
        WHERE station_name IS NOT NULL AND station_name != ''
    """).fetchall()
    missing = [r[0] for r in missing if r[0] not in already]

    log.info(f"Geocoding {len(missing)} stations...")
    ok = 0
    for station in missing:
        query = f"{station}駅 東京"
        try:
            result = geo.geocode(query, timeout=10)
            if result:
                conn.execute(
                    "INSERT OR REPLACE INTO station_coords VALUES (?,?,?,date('now'))",
                    (station, result.latitude, result.longitude)
                )
                conn.commit()
                ok += 1
            else:
                log.warning(f"No result for station: {station}")
            time.sleep(delay)
        except (GeocoderTimedOut, GeocoderServiceError) as e:
            log.error(f"Geocoder error for {station}: {e}")
            time.sleep(5)

    log.info(f"Geocoded {ok}/{len(missing)} stations")
    return ok


def derive_listing_geocodes(conn: sqlite3.Connection) -> int:
    """
    For each listing with a geocoded station, compute a lat/lng offset by walk_min.
    Stored in geocodes table. Fast — no network calls.
    """
    station_map = {
        r[0]: (r[1], r[2]) for r in conn.execute("SELECT station_name, lat, lng FROM station_coords")
    }
    already = {r[0] for r in conn.execute("SELECT suumo_id FROM geocodes")}

    rows = conn.execute(
        "SELECT suumo_id, station_name, walk_min FROM listings WHERE station_name IS NOT NULL"
    ).fetchall()

    new_count = 0
    for suumo_id, station, walk_min in rows:
        if suumo_id in already:
            continue
        if station not in station_map:
            continue
        s_lat, s_lng = station_map[station]
        dist_m = (walk_min or 10) * WALK_SPEED_M_PER_MIN
        bearing = _stable_bearing(suumo_id)
        lat, lng = _offset_coords(s_lat, s_lng, dist_m, bearing)
        conn.execute(
            "INSERT OR REPLACE INTO geocodes VALUES (?,?,?,date('now'))",
            (suumo_id, lat, lng)
        )
        new_count += 1

    conn.commit()
    log.info(f"Derived geocodes for {new_count} listings")
    return new_count


def run_geocoding() -> None:
    conn = sqlite3.connect(DB_PATH)
    init_geocode_tables(conn)
    geocode_stations(conn)
    derive_listing_geocodes(conn)
    conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_geocoding()
