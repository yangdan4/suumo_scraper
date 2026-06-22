"""
Tests for scraper.py and model.py.
Run: python3 tests.py
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from model import enrich, load_df

import pandas as pd

from scraper import (
    parse_price, parse_area, parse_walk, parse_station, parse_built,
    parse_unit, init_db, upsert_listing, Listing, build_search_url,
    _parse_fee_man, _parse_floor_structure, parse_details, upsert_details,
)


# ── Parser unit tests ─────────────────────────────────────────────────────────

class TestParsers(unittest.TestCase):

    def test_parse_price_basic(self):
        self.assertEqual(parse_price("3580万円"), 3580)

    def test_parse_price_with_commas(self):
        self.assertEqual(parse_price("1,200万円"), 1200)

    def test_parse_price_none(self):
        self.assertIsNone(parse_price("価格未定"))

    def test_parse_area_m2(self):
        self.assertAlmostEqual(parse_area("57.6m2（17.42坪）"), 57.6)

    def test_parse_area_no_match(self):
        self.assertIsNone(parse_area("—"))

    def test_parse_walk_basic(self):
        self.assertEqual(parse_walk("徒歩10分"), 10)

    def test_parse_walk_none(self):
        self.assertIsNone(parse_walk("バス5分"))

    def test_parse_station_full(self):
        line, station, walk = parse_station("都営大江戸線「落合南長崎」徒歩10分")
        self.assertEqual(line, "都営大江戸線")
        self.assertEqual(station, "落合南長崎")
        self.assertEqual(walk, 10)

    def test_parse_station_no_walk(self):
        line, station, walk = parse_station("JR山手線「渋谷」")
        self.assertEqual(station, "渋谷")
        self.assertIsNone(walk)

    def test_parse_built(self):
        self.assertEqual(parse_built("1967年6月"), (1967, 6))
        self.assertEqual(parse_built("2010年12月"), (2010, 12))

    def test_parse_built_none(self):
        self.assertEqual(parse_built("築年不詳"), (None, None))

    def test_build_search_url_contains_params(self):
        url = build_search_url(3)
        self.assertIn("page=3", url)
        self.assertIn("kt=6000", url)
        self.assertIn("mb=50", url)


# ── HTML parsing test ─────────────────────────────────────────────────────────

SAMPLE_UNIT_HTML = """
<div class="property_unit">
  <div class="property_unit-content">
    <h2 class="property_unit-title">
      <a href="/ms/chuko/tokyo/sc_shinjuku/nc_12345678/">テストマンション</a>
    </h2>
    <div class="ui-media-body property_unit-info">
      <div class="dottable dottable--cassette">
        <div class="dottable-line"><dl><dt class="dottable-vm">物件名</dt><dd class="dottable-vm">テストマンション</dd></dl></div>
        <div class="dottable-line"><dl><dt class="dottable-vm">販売価格</dt><dd class="dottable-vm"><span class="dottable-value">5000万円</span></dd></dl></div>
        <div class="dottable-line">
          <dl><dt>所在地</dt><dd>東京都渋谷区道玄坂1-1-1</dd></dl>
          <dl><dt>沿線・駅</dt><dd>東急東横線「渋谷」徒歩5分</dd></dl>
        </div>
        <div class="dottable-line">
          <table class="dottable-fix"><tbody><tr>
            <td><dl><dt>専有面積</dt><dd>65.0m<sup>2</sup>（19.66坪）</dd></dl></td>
            <td><dl><dt>間取り</dt><dd>2LDK</dd></dl></td>
          </tr></tbody></table>
        </div>
        <div class="dottable-line">
          <table class="dottable-fix"><tbody><tr>
            <td><dl><dt>バルコニー</dt><dd>8.5m<sup>2</sup></dd></dl></td>
            <td><dl><dt>築年月</dt><dd>2005年3月</dd></dl></td>
          </tr></tbody></table>
        </div>
      </div>
    </div>
  </div>
</div>
"""


class TestParseUnit(unittest.TestCase):

    def _get_node(self):
        from selectolax.parser import HTMLParser
        tree = HTMLParser(SAMPLE_UNIT_HTML)
        return tree.css_first("div.property_unit")

    def test_parse_unit_returns_listing(self):
        node = self._get_node()
        l = parse_unit(node)
        self.assertIsNotNone(l)

    def test_parse_unit_id(self):
        l = parse_unit(self._get_node())
        self.assertEqual(l.suumo_id, "12345678")

    def test_parse_unit_url(self):
        l = parse_unit(self._get_node())
        self.assertIn("/nc_12345678/", l.url)

    def test_parse_unit_price(self):
        l = parse_unit(self._get_node())
        self.assertEqual(l.price_man, 5000)

    def test_parse_unit_area(self):
        l = parse_unit(self._get_node())
        self.assertAlmostEqual(l.area_m2, 65.0)

    def test_parse_unit_layout(self):
        l = parse_unit(self._get_node())
        self.assertEqual(l.layout, "2LDK")

    def test_parse_unit_station(self):
        l = parse_unit(self._get_node())
        self.assertEqual(l.station_name, "渋谷")
        self.assertEqual(l.walk_min, 5)

    def test_parse_unit_built(self):
        l = parse_unit(self._get_node())
        self.assertEqual(l.built_year, 2005)
        self.assertEqual(l.built_month, 3)

    def test_parse_unit_balcony(self):
        l = parse_unit(self._get_node())
        self.assertAlmostEqual(l.balcony_m2, 8.5)


# ── Database tests ────────────────────────────────────────────────────────────

def make_listing(**kwargs) -> Listing:
    defaults = dict(
        suumo_id="99999999", url="https://suumo.jp/test/",
        name="テスト", price_man=4000, address="東京都渋谷区1-1",
        station_line="JR", station_name="渋谷", walk_min=5,
        area_m2=60.0, layout="2LDK", balcony_m2=6.0,
        built_year=2000, built_month=1,
        first_seen="2026-01-01", last_seen="2026-01-01",
    )
    defaults.update(kwargs)
    return Listing(**defaults)


class TestDatabase(unittest.TestCase):

    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        init_db(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_init_creates_tables(self):
        tables = {r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        self.assertIn("listings", tables)
        self.assertIn("price_history", tables)

    def test_upsert_insert(self):
        upsert_listing(self.conn, make_listing())
        count = self.conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
        self.assertEqual(count, 1)

    def test_upsert_updates_price(self):
        upsert_listing(self.conn, make_listing(price_man=4000, last_seen="2026-01-01"))
        upsert_listing(self.conn, make_listing(price_man=3800, last_seen="2026-01-02"))
        row = self.conn.execute("SELECT price_man FROM listings WHERE suumo_id='99999999'").fetchone()
        self.assertEqual(row[0], 3800)

    def test_upsert_preserves_first_seen(self):
        upsert_listing(self.conn, make_listing(first_seen="2026-01-01", last_seen="2026-01-01"))
        upsert_listing(self.conn, make_listing(first_seen="2026-01-02", last_seen="2026-01-02"))
        row = self.conn.execute("SELECT first_seen FROM listings WHERE suumo_id='99999999'").fetchone()
        self.assertEqual(row[0], "2026-01-01")

    def test_price_history_recorded(self):
        upsert_listing(self.conn, make_listing(price_man=4000, last_seen="2026-01-01"))
        upsert_listing(self.conn, make_listing(price_man=3800, last_seen="2026-01-02"))
        rows = self.conn.execute(
            "SELECT price_man FROM price_history WHERE suumo_id='99999999' ORDER BY observed_on"
        ).fetchall()
        self.assertEqual([r[0] for r in rows], [4000, 3800])

    def test_price_history_no_duplicate_date(self):
        upsert_listing(self.conn, make_listing(price_man=4000, last_seen="2026-01-01"))
        upsert_listing(self.conn, make_listing(price_man=4000, last_seen="2026-01-01"))
        count = self.conn.execute("SELECT COUNT(*) FROM price_history").fetchone()[0]
        self.assertEqual(count, 1)


# ── Model / enrichment tests ──────────────────────────────────────────────────

class TestEnrich(unittest.TestCase):

    def _sample_df(self):
        return pd.DataFrame([{
            "suumo_id": "1", "price_man": 5000, "area_m2": 70.0,
            "walk_min": 8, "built_year": 2000, "layout": "3LDK",
            "address": "東京都渋谷区道玄坂1-1", "station_name": "渋谷",
            "station_line": "東急東横線", "first_seen": "2026-01-01",
            "last_seen": "2026-01-01", "url": "https://suumo.jp/x/",
            "name": "テスト",
        }])

    def test_enrich_adds_age(self):
        df = enrich(self._sample_df())
        self.assertIn("age_years", df.columns)
        self.assertGreater(df.iloc[0]["age_years"], 0)

    def test_enrich_price_per_m2(self):
        df = enrich(self._sample_df())
        self.assertAlmostEqual(df.iloc[0]["price_per_m2"], 5000 / 70.0)

    def test_enrich_extracts_ward(self):
        df = enrich(self._sample_df())
        self.assertEqual(df.iloc[0]["ward"], "渋谷区")

    def test_enrich_room_count(self):
        df = enrich(self._sample_df())
        self.assertEqual(df.iloc[0]["room_count"], 3.0)

    def test_enrich_pre_1981_flag(self):
        df = enrich(self._sample_df())
        self.assertEqual(df.iloc[0]["pre_1981"], 0)   # built 2000
        old = self._sample_df().copy()
        old["built_year"] = 1975
        df_old = enrich(old)
        self.assertEqual(df_old.iloc[0]["pre_1981"], 1)

    def test_enrich_pre_2000_flag(self):
        df = enrich(self._sample_df())
        self.assertEqual(df.iloc[0]["pre_2000"], 0)   # built 2000 (not <2000)
        pre = self._sample_df().copy()
        pre["built_year"] = 1995
        self.assertEqual(enrich(pre).iloc[0]["pre_2000"], 1)

    def _sample_df_with_details(self):
        base = self._sample_df().copy()
        base["floor_num"] = 5
        base["total_floors"] = 10
        base["structure"] = "RC"
        base["total_units"] = 80
        base["mgmt_fee_man"] = 1.5
        base["repair_fee_man"] = 0.9
        base["direction"] = "南"
        base["is_shakuchi"] = 0
        base["balcony_m2"] = 8.0
        return base

    def test_enrich_floor_ratio(self):
        df = enrich(self._sample_df_with_details())
        self.assertAlmostEqual(df.iloc[0]["floor_ratio"], 0.5)

    def test_enrich_is_rc_src(self):
        df = enrich(self._sample_df_with_details())
        self.assertEqual(df.iloc[0]["is_rc_src"], 1.0)

    def test_enrich_is_south(self):
        df = enrich(self._sample_df_with_details())
        self.assertEqual(df.iloc[0]["is_south"], 1.0)

    def test_enrich_is_shakuchi(self):
        base = self._sample_df_with_details()
        base["is_shakuchi"] = 1
        df = enrich(base)
        self.assertEqual(df.iloc[0]["is_shakuchi"], 1.0)

    def test_enrich_repair_per_m2(self):
        df = enrich(self._sample_df_with_details())
        self.assertAlmostEqual(df.iloc[0]["repair_per_m2"], 0.9 / 70.0)

    def test_enrich_log_total_units(self):
        import numpy as np
        df = enrich(self._sample_df_with_details())
        self.assertAlmostEqual(df.iloc[0]["log_total_units"], np.log1p(80))


# ── Detail parser tests ───────────────────────────────────────────────────────

class TestFeeParser(unittest.TestCase):

    def test_man_en(self):
        self.assertAlmostEqual(_parse_fee_man("1万3000円／月"), 1.3)

    def test_man_only(self):
        self.assertAlmostEqual(_parse_fee_man("2万円／月"), 2.0)

    def test_en_only(self):
        # 9800円 = 0.98万円
        self.assertAlmostEqual(_parse_fee_man("9800円／月"), 0.98, places=4)

    def test_dash(self):
        self.assertIsNone(_parse_fee_man("-"))

    def test_empty(self):
        self.assertIsNone(_parse_fee_man(""))


class TestFloorStructureParser(unittest.TestCase):

    def test_full(self):
        floor, structure, total = _parse_floor_structure("3階/RC10階建")
        self.assertEqual(floor, 3)
        self.assertEqual(structure, "RC")
        self.assertEqual(total, 10)

    def test_src(self):
        _, structure, _ = _parse_floor_structure("12階/SRC20階建")
        self.assertEqual(structure, "SRC")

    def test_mokuzou(self):
        _, structure, total = _parse_floor_structure("木造2階建")
        self.assertEqual(structure, "木造")
        self.assertEqual(total, 2)

    def test_no_floor(self):
        floor, structure, total = _parse_floor_structure("RC5階建")
        self.assertIsNone(floor)
        self.assertEqual(structure, "RC")
        self.assertEqual(total, 5)


SAMPLE_DETAIL_HTML = """
<html><body>
<table>
  <tr><th>販売スケジュールヒント</th><td>-</td></tr>
  <tr><th>管理費ヒント</th><td>1万3000円／月（委託）</td></tr>
  <tr><th>修繕積立金ヒント</th><td>1万8700円／月</td></tr>
  <tr><th>所在階ヒント</th><td>3階</td></tr>
  <tr><th>向きヒント</th><td>南東</td></tr>
</table>
<table>
  <tr><th>総戸数ヒント</th><td>29戸</td></tr>
  <tr><th>構造・階建てヒント</th><td>RC10階建</td></tr>
  <tr><th>敷地の権利形態ヒント</th><td>所有権</td></tr>
</table>
</body></html>
"""


class TestParseDetails(unittest.TestCase):

    def setUp(self):
        self.det = parse_details("12345678", SAMPLE_DETAIL_HTML)

    def test_suumo_id(self):
        self.assertEqual(self.det.suumo_id, "12345678")

    def test_floor_num(self):
        self.assertEqual(self.det.floor_num, 3)

    def test_total_floors(self):
        self.assertEqual(self.det.total_floors, 10)

    def test_structure(self):
        self.assertEqual(self.det.structure, "RC")

    def test_total_units(self):
        self.assertEqual(self.det.total_units, 29)

    def test_mgmt_fee(self):
        self.assertAlmostEqual(self.det.mgmt_fee_man, 1.3)

    def test_repair_fee(self):
        self.assertAlmostEqual(self.det.repair_fee_man, 1.87)

    def test_direction(self):
        self.assertEqual(self.det.direction, "南東")

    def test_not_shakuchi(self):
        self.assertEqual(self.det.is_shakuchi, 0)

    def test_shakuchi_detection(self):
        html = SAMPLE_DETAIL_HTML.replace("所有権", "借地権（旧）")
        det = parse_details("x", html)
        self.assertEqual(det.is_shakuchi, 1)


class TestDetailsDatabase(unittest.TestCase):

    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        init_db(self.conn)
        # Insert a parent listing first
        upsert_listing(self.conn, make_listing())

    def tearDown(self):
        self.conn.close()

    def _make_details(self, **kwargs):
        from scraper import Details
        defaults = dict(
            suumo_id="99999999", floor_num=3, total_floors=10,
            structure="RC", total_units=50, mgmt_fee_man=1.5,
            repair_fee_man=1.0, direction="南", land_rights="所有権",
            is_shakuchi=0, fetched_on="2026-01-01",
        )
        defaults.update(kwargs)
        return Details(**defaults)

    def test_details_table_exists(self):
        tables = {r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        self.assertIn("details", tables)

    def test_upsert_details_insert(self):
        upsert_details(self.conn, self._make_details())
        count = self.conn.execute("SELECT COUNT(*) FROM details").fetchone()[0]
        self.assertEqual(count, 1)

    def test_upsert_details_replace(self):
        upsert_details(self.conn, self._make_details(floor_num=3))
        upsert_details(self.conn, self._make_details(floor_num=5))
        row = self.conn.execute("SELECT floor_num FROM details WHERE suumo_id='99999999'").fetchone()
        self.assertEqual(row[0], 5)

    def test_shakuchi_stored(self):
        upsert_details(self.conn, self._make_details(is_shakuchi=1, land_rights="借地権"))
        row = self.conn.execute("SELECT is_shakuchi FROM details WHERE suumo_id='99999999'").fetchone()
        self.assertEqual(row[0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
