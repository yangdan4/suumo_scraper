"""
SUUMO 中古マンション scraper.
Fetches listings for Tokyo wards, stores them in SQLite.
"""

import os
import re
import time
import sqlite3
import logging
from datetime import date
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import httpx
from selectolax.parser import HTMLParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DB_PATH = Path(os.environ.get("DATA_DIR", Path(__file__).parent)) / "listings.db"

BASE_URL = "https://suumo.jp/jj/bukken/ichiran/JJ010FJ001/"

# Tokyo ward codes (sc= params). Add/remove to taste.
WARD_CODES = [
    13101, 13102, 13103, 13104, 13105, 13106, 13107, 13108,
    13109, 13110, 13111, 13112, 13113, 13114, 13115, 13116,
    13117, 13118, 13119, 13120, 13121, 13122, 13123,
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en;q=0.9",
}


@dataclass
class Listing:
    suumo_id: str          # nc_XXXXXXXX from URL
    url: str
    name: str
    price_man: Optional[int]      # 万円
    address: str
    station_line: str
    station_name: str
    walk_min: Optional[int]
    area_m2: Optional[float]
    layout: str
    balcony_m2: Optional[float]
    built_year: Optional[int]
    built_month: Optional[int]
    first_seen: str
    last_seen: str


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS listings (
            suumo_id    TEXT PRIMARY KEY,
            url         TEXT,
            name        TEXT,
            price_man   INTEGER,
            address     TEXT,
            station_line TEXT,
            station_name TEXT,
            walk_min    INTEGER,
            area_m2     REAL,
            layout      TEXT,
            balcony_m2  REAL,
            built_year  INTEGER,
            built_month INTEGER,
            first_seen  TEXT,
            last_seen   TEXT,
            is_active   INTEGER DEFAULT 1,
            delisted_on TEXT
        )
    """)
    # Safe migration for databases created before delisting support
    for ddl in [
        "ALTER TABLE listings ADD COLUMN is_active INTEGER DEFAULT 1",
        "ALTER TABLE listings ADD COLUMN delisted_on TEXT",
    ]:
        try:
            conn.execute(ddl)
        except Exception:
            pass  # column already exists
    conn.execute("UPDATE listings SET is_active = 1 WHERE is_active IS NULL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_history (
            suumo_id    TEXT,
            observed_on TEXT,
            price_man   INTEGER,
            PRIMARY KEY (suumo_id, observed_on)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS details (
            suumo_id        TEXT PRIMARY KEY,
            floor_num       INTEGER,
            total_floors    INTEGER,
            structure       TEXT,
            total_units     INTEGER,
            mgmt_fee_man    REAL,
            repair_fee_man  REAL,
            direction       TEXT,
            land_rights     TEXT,
            is_shakuchi     INTEGER,
            fetched_on      TEXT
        )
    """)
    conn.commit()


def upsert_listing(conn: sqlite3.Connection, l: Listing) -> None:
    existing = conn.execute(
        "SELECT price_man, first_seen FROM listings WHERE suumo_id = ?", (l.suumo_id,)
    ).fetchone()

    if existing:
        old_price, first_seen = existing
        conn.execute(
            """UPDATE listings SET url=?, name=?, price_man=?, address=?, station_line=?,
               station_name=?, walk_min=?, area_m2=?, layout=?, balcony_m2=?,
               built_year=?, built_month=?, last_seen=?, is_active=1, delisted_on=NULL
               WHERE suumo_id=?""",
            (l.url, l.name, l.price_man, l.address, l.station_line,
             l.station_name, l.walk_min, l.area_m2, l.layout, l.balcony_m2,
             l.built_year, l.built_month, l.last_seen, l.suumo_id),
        )
    else:
        first_seen = l.first_seen
        d = asdict(l)
        conn.execute(
            """INSERT INTO listings
               (suumo_id, url, name, price_man, address, station_line, station_name,
                walk_min, area_m2, layout, balcony_m2, built_year, built_month,
                first_seen, last_seen)
               VALUES
               (:suumo_id,:url,:name,:price_man,:address,:station_line,:station_name,
                :walk_min,:area_m2,:layout,:balcony_m2,:built_year,:built_month,
                :first_seen,:last_seen)""",
            d,
        )

    if l.price_man is not None:
        conn.execute(
            "INSERT OR IGNORE INTO price_history VALUES (?,?,?)",
            (l.suumo_id, l.last_seen, l.price_man),
        )
    conn.commit()


def parse_price(text: str) -> Optional[int]:
    m = re.search(r"([\d,]+)万円", text)
    if m:
        return int(m.group(1).replace(",", ""))
    return None


def parse_area(text: str) -> Optional[float]:
    m = re.search(r"([\d.]+)\s*m", text)
    if m:
        return float(m.group(1))
    return None


def parse_walk(text: str) -> Optional[int]:
    m = re.search(r"徒歩\s*(\d+)\s*分", text)
    if m:
        return int(m.group(1))
    return None


def parse_station(text: str):
    """Returns (line, station, walk_min) from e.g. '都営大江戸線「落合南長崎」徒歩10分'"""
    line, station = "", ""
    m = re.search(r"^(.+?)「(.+?)」", text)
    if m:
        line = m.group(1).strip()
        station = m.group(2).strip()
    walk = parse_walk(text)
    return line, station, walk


def parse_built(text: str):
    """Returns (year, month) from '1967年6月'"""
    m = re.search(r"(\d{4})年(\d{1,2})月", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def parse_unit(node) -> Optional[Listing]:
    today = date.today().isoformat()

    # Listing URL and ID
    a = node.css_first("h2 a")
    if not a:
        return None
    href = a.attributes.get("href", "")
    m = re.search(r"/nc_(\d+)/", href)
    if not m:
        return None
    suumo_id = m.group(1)
    url = "https://suumo.jp" + href

    def get_dd(label: str) -> str:
        for dl in node.css("dl"):
            dt = dl.css_first("dt")
            dd = dl.css_first("dd")
            if dt and dd and label in dt.text():
                return dd.text(strip=True)
        return ""

    name = get_dd("物件名")
    price_text = get_dd("販売価格")
    address = get_dd("所在地")
    station_text = get_dd("沿線・駅")
    area_text = get_dd("専有面積")
    layout = get_dd("間取り")
    balcony_text = get_dd("バルコニー")
    built_text = get_dd("築年月")

    line, station, walk = parse_station(station_text)
    built_year, built_month = parse_built(built_text)

    return Listing(
        suumo_id=suumo_id,
        url=url,
        name=name,
        price_man=parse_price(price_text),
        address=address,
        station_line=line,
        station_name=station,
        walk_min=walk,
        area_m2=parse_area(area_text),
        layout=layout,
        balcony_m2=parse_area(balcony_text),
        built_year=built_year,
        built_month=built_month,
        first_seen=today,
        last_seen=today,
    )


def build_search_url(page: int, max_price_man: int = 6000, min_area_m2: int = 50) -> str:
    sc_params = "&".join(f"sc={c}" for c in WARD_CODES)
    return (
        f"{BASE_URL}?ar=030&bs=011&ta=13&{sc_params}"
        f"&kb=1&kt={max_price_man}&mb={min_area_m2}&mt=9999999"
        f"&sOrderBy=Money&page={page}"
    )


def scrape_page(client: httpx.Client, page: int) -> tuple[list[Listing], bool]:
    url = build_search_url(page)
    log.info(f"Fetching page {page}: {url}")
    resp = client.get(url)
    resp.raise_for_status()

    tree = HTMLParser(resp.text)
    units = tree.css("div.property_unit")

    listings = []
    for u in units:
        l = parse_unit(u)
        if l:
            listings.append(l)

    # Check if there's a next page
    has_next = tree.css_first("a.pagination-parts:last-child") is not None
    # Simpler: check if we got any results
    has_next = len(units) > 0 and page < 100  # safety cap

    return listings, has_next


def finalize_delistings(conn: sqlite3.Connection) -> int:
    """
    Mark active listings not seen in today's scrape as delisted.
    Call after a complete scrape_all() run.
    """
    today = date.today().isoformat()
    cur = conn.execute("""
        UPDATE listings SET is_active = 0, delisted_on = ?
        WHERE is_active = 1 AND last_seen < ?
    """, (today, today))
    conn.commit()
    count = cur.rowcount
    if count:
        log.info(f"Delisting check: {count} listings marked as gone (not seen today)")
    return count


def scrape_all(max_pages: int = 200, delay: float = 2.0) -> int:
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    total = 0
    with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
        for page in range(1, max_pages + 1):
            try:
                listings, has_next = scrape_page(client, page)
                for l in listings:
                    upsert_listing(conn, l)
                total += len(listings)
                log.info(f"Page {page}: {len(listings)} listings (total so far: {total})")

                if not listings:
                    log.info("No listings on page, stopping.")
                    break

                time.sleep(delay)
            except httpx.HTTPError as e:
                log.error(f"HTTP error on page {page}: {e}")
                time.sleep(10)
                continue

    delisted = finalize_delistings(conn)
    conn.close()
    log.info(f"Done. {total} listings stored, {delisted} newly delisted.")
    return total


@dataclass
class Details:
    suumo_id: str
    floor_num: Optional[int]
    total_floors: Optional[int]
    structure: str           # RC / SRC / 木造 / 鉄骨 etc.
    total_units: Optional[int]
    mgmt_fee_man: Optional[float]
    repair_fee_man: Optional[float]
    direction: str           # 南 / 南東 / etc.
    land_rights: str         # 所有権 / 借地権 etc.
    is_shakuchi: int         # 1 if 借地権 (leasehold land — big discount)
    fetched_on: str


def _table_map(html: str) -> dict:
    """Extract all th->td pairs from a detail page into a flat dict."""
    tree = HTMLParser(html)
    data: dict = {}
    for row in tree.css("tr"):
        ths = row.css("th")
        tds = row.css("td")
        for th, td in zip(ths, tds):
            key = th.text(strip=True).replace("ヒント", "").strip()
            val = td.text(strip=True)
            if key:
                data[key] = val
    return data


def _parse_fee_man(text: str) -> Optional[float]:
    """Parse '1万3000円／月' -> 1.3, '2万円／月' -> 2.0, '9800円／月' -> 0.098"""
    if not text or text == "-":
        return None
    # Must have 万 to be a 万円 amount
    man = re.search(r"(\d+)万(\d+)?円", text)
    if man:
        man_part = int(man.group(1))
        en_part = int(man.group(2)) if man.group(2) else 0
        return man_part + en_part / 10000
    # Pure 円 amount (no 万)
    en = re.search(r"(\d+)円", text)
    if en and "万" not in text:
        return int(en.group(1)) / 10000
    return None


def _parse_floor_structure(text: str):
    """Parse '3階/RC10階建' -> (floor=3, structure='RC', total_floors=10)"""
    floor, total_floors, structure = None, None, ""
    # floor number
    m = re.match(r"(\d+)階", text)
    if m:
        floor = int(m.group(1))
    # structure + total floors e.g. RC5階建 / SRC12階建 / 木造2階建
    m2 = re.search(r"(RC|SRC|木造|鉄骨|軽量鉄骨|鉄筋|その他)(\d+)階建", text)
    if m2:
        structure = m2.group(1)
        total_floors = int(m2.group(2))
    return floor, structure, total_floors


def parse_details(suumo_id: str, html: str) -> Details:
    today = date.today().isoformat()
    d = _table_map(html)

    # Floor / structure: "3階/RC10階建" in 所在階/構造・階建 or separate fields
    floor_struct_text = d.get("所在階/構造・階建") or d.get("所在階") or ""
    # Also check separate 構造・階建て
    struct_only = d.get("構造・階建て") or ""
    combined = f"{floor_struct_text} {struct_only}"
    floor_num, structure, total_floors = _parse_floor_structure(combined)

    # If floor not found in combined, check standalone 所在階
    if floor_num is None and "所在階" in d:
        m = re.match(r"(\d+)階", d["所在階"])
        if m:
            floor_num = int(m.group(1))

    # Total units: "29戸" from 総戸数
    total_units = None
    units_text = d.get("総戸数") or ""
    m = re.search(r"(\d+)戸", units_text)
    if m:
        total_units = int(m.group(1))

    mgmt_fee_man = _parse_fee_man(d.get("管理費") or "")
    repair_fee_man = _parse_fee_man(d.get("修繕積立金") or "")
    direction = d.get("向き") or ""
    land_rights = d.get("敷地の権利形態") or "所有権"
    is_shakuchi = 1 if "借地" in land_rights else 0

    return Details(
        suumo_id=suumo_id,
        floor_num=floor_num,
        total_floors=total_floors,
        structure=structure,
        total_units=total_units,
        mgmt_fee_man=mgmt_fee_man,
        repair_fee_man=repair_fee_man,
        direction=direction,
        land_rights=land_rights,
        is_shakuchi=is_shakuchi,
        fetched_on=today,
    )


def upsert_details(conn: sqlite3.Connection, det: Details) -> None:
    d = asdict(det)
    conn.execute(
        """INSERT OR REPLACE INTO details VALUES
           (:suumo_id,:floor_num,:total_floors,:structure,:total_units,
            :mgmt_fee_man,:repair_fee_man,:direction,:land_rights,:is_shakuchi,:fetched_on)""",
        d,
    )
    conn.commit()


def scrape_details(delay: float = 2.0) -> None:
    """Fetch detail pages for all listings that don't have details yet."""
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    missing = conn.execute("""
        SELECT l.suumo_id, l.url FROM listings l
        LEFT JOIN details d ON l.suumo_id = d.suumo_id
        WHERE d.suumo_id IS NULL
    """).fetchall()

    log.info(f"Fetching details for {len(missing)} listings")

    with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
        for i, (suumo_id, url) in enumerate(missing):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                det = parse_details(suumo_id, resp.text)
                upsert_details(conn, det)
                if (i + 1) % 50 == 0:
                    log.info(f"  {i + 1}/{len(missing)} detail pages fetched")
                time.sleep(delay)
            except httpx.HTTPError as e:
                log.error(f"HTTP error for {suumo_id}: {e}")
                time.sleep(10)

    conn.close()
    log.info("Detail scrape complete.")


if __name__ == "__main__":
    import sys
    if "details" in sys.argv:
        scrape_details()
    else:
        scrape_all()
