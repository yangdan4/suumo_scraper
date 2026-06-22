"""
Streamlit dashboard for exploring and filtering SUUMO listings.
Run: streamlit run dashboard.py
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).parent))
from model import get_enriched_df, get_comps, DB_PATH
from geocoder import init_geocode_tables, derive_listing_geocodes
from mlit import get_mlit_comps, init_mlit_tables

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="SUUMO Analyzer", layout="wide", initial_sidebar_state="expanded")


# ── DB helpers ────────────────────────────────────────────────────────────────
def _db() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def _init_app_tables() -> None:
    conn = _db()
    init_mlit_tables(conn)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS saved_searches (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL UNIQUE,
            filters_json TEXT NOT NULL,
            created_at   TEXT DEFAULT (date('now'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS watchlist (
            suumo_id TEXT PRIMARY KEY,
            added_on TEXT DEFAULT (date('now')),
            notes    TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_status (
            key TEXT PRIMARY KEY, value TEXT, updated_on TEXT
        )
    """)
    conn.commit()
    conn.close()


def _get_status() -> dict:
    try:
        conn = _db()
        rows = conn.execute("SELECT key, value FROM pipeline_status").fetchall()
        conn.close()
        return {k: v for k, v in rows}
    except Exception:
        return {}


def _load_saved_searches() -> list:
    try:
        conn = _db()
        rows = conn.execute(
            "SELECT id, name, filters_json FROM saved_searches ORDER BY name"
        ).fetchall()
        conn.close()
        return [{"id": r[0], "name": r[1], "filters_json": r[2]} for r in rows]
    except Exception:
        return []


def _save_search(name: str, filters_json: str) -> None:
    conn = _db()
    conn.execute(
        "INSERT OR REPLACE INTO saved_searches (name, filters_json) VALUES (?,?)",
        (name, filters_json),
    )
    conn.commit()
    conn.close()


def _delete_search(search_id: int) -> None:
    conn = _db()
    conn.execute("DELETE FROM saved_searches WHERE id=?", (search_id,))
    conn.commit()
    conn.close()


def _load_watchlist() -> set:
    try:
        conn = _db()
        rows = conn.execute("SELECT suumo_id FROM watchlist").fetchall()
        conn.close()
        return {r[0] for r in rows}
    except Exception:
        return set()


def _add_to_watchlist(suumo_id: str) -> None:
    conn = _db()
    conn.execute("INSERT OR IGNORE INTO watchlist (suumo_id) VALUES (?)", (suumo_id,))
    conn.commit()
    conn.close()


def _remove_from_watchlist(suumo_id: str) -> None:
    conn = _db()
    conn.execute("DELETE FROM watchlist WHERE suumo_id=?", (suumo_id,))
    conn.commit()
    conn.close()


def _get_price_history(suumo_id: str) -> pd.DataFrame:
    conn = _db()
    hist = pd.read_sql(
        "SELECT observed_on, price_man FROM price_history WHERE suumo_id=? ORDER BY observed_on",
        conn, params=(suumo_id,),
    )
    conn.close()
    return hist


# ── Init ──────────────────────────────────────────────────────────────────────
_init_app_tables()
status = _get_status()

# ── Title and status line ─────────────────────────────────────────────────────
st.title("🏠 SUUMO 中古マンション Analyzer")

last_run       = status.get("last_run", "never")
listing_count  = status.get("listing_count", "—")
delisted_count = status.get("delisted_count")
detail_pct     = status.get("detail_pct", "—")
model_rmse     = status.get("model_rmse")
mlit_count     = status.get("mlit_transactions")

status_parts = [
    f"**{listing_count}** active listings",
    f"updated **{last_run}**",
    f"**{detail_pct}%** with full details",
]
if delisted_count:
    status_parts.append(f"**{delisted_count}** delisted (sold/removed)")
if model_rmse:
    status_parts.append(f"model ±**{model_rmse}**万円")
if mlit_count:
    status_parts.append(f"**{mlit_count}** MLIT actual-sale records")
st.caption("  ·  ".join(status_parts))


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load() -> pd.DataFrame:
    return get_enriched_df()


@st.cache_data(ttl=3600)
def load_mlit_comps(ward: str, area_m2: float, built_year: int) -> dict:
    conn = _db()
    result = get_mlit_comps(ward, area_m2, built_year, conn)
    conn.close()
    return result


@st.cache_data(ttl=300)
def load_geocodes() -> pd.DataFrame:
    conn = _db()
    init_geocode_tables(conn)
    derive_listing_geocodes(conn)
    gdf = pd.read_sql("SELECT suumo_id, lat, lng FROM geocodes", conn)
    conn.close()
    return gdf


df = load()

if df.empty:
    st.warning("No data yet. Use the pipeline to fetch listings: `python pipeline.py`")
    with st.expander("⚙️ Admin: run pipeline manually"):
        if st.button("▶ Run full pipeline (scrape + train)", type="primary"):
            with st.spinner("Running pipeline… (several minutes)"):
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).parent / "pipeline.py")],
                    capture_output=True, text=True,
                )
            if result.returncode == 0:
                st.success("Done!")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(result.stderr[-600:])
    st.stop()

# Derived option lists (needed before sidebar so saved search loading can validate)
def _layout_bucket(l) -> str:
    if pd.isna(l) or l == "":
        return "Other"
    if "ワンルーム" in l or l.startswith("1K") or l.startswith("1R"):
        return "1K / 1R"
    if l.startswith("1LDK") or l.startswith("1DK"):
        return "1LDK / 1DK"
    if l.startswith("2LDK") or l.startswith("2DK"):
        return "2LDK / 2DK"
    if l.startswith("3LDK") or l.startswith("3DK"):
        return "3LDK / 3DK"
    if l.startswith("4") or l.startswith("5"):
        return "4LDK+"
    return "Other"

df["layout_bucket"] = df["layout"].apply(_layout_bucket)

today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
df["days_listed"] = (pd.to_datetime(today_str) - pd.to_datetime(df["first_seen"])).dt.days

all_wards      = sorted(df["ward"].dropna().unique())
all_buckets    = ["1K / 1R", "1LDK / 1DK", "2LDK / 2DK", "3LDK / 3DK", "4LDK+", "Other"]
all_buckets    = [b for b in all_buckets if b in df["layout_bucket"].values]
all_structures = sorted(s for s in df["structure"].dropna().unique() if s) if "structure" in df.columns else []
has_model      = "residual_pct" in df.columns

# ── Apply pending saved-search filter values (before widgets render) ───────────
if st.session_state.get("_pending_filters"):
    pf = st.session_state.pop("_pending_filters")
    for k, v in pf.items():
        # Validate multiselects against current options
        if k == "fw_wards":
            v = [w for w in v if w in all_wards] or all_wards
        elif k == "fw_layouts":
            v = [b for b in v if b in all_buckets] or all_buckets
        elif k == "fw_structures":
            v = [s for s in v if s in all_structures] or all_structures
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

# ── Saved searches ────────────────────────────────────────────────────────────
st.sidebar.header("Filters")
with st.sidebar.expander("💾 Saved searches", expanded=True):
    searches    = _load_saved_searches()
    search_map  = {s["name"]: s for s in searches}
    search_names = list(search_map.keys())

    selected = st.selectbox(
        "Load a saved search", ["— select —"] + search_names, key="saved_search_select"
    )
    c_load, c_del = st.columns(2)
    if c_load.button("Load", disabled=(selected == "— select —"), use_container_width=True):
        s = search_map[selected]
        st.session_state["_pending_filters"] = json.loads(s["filters_json"])
        st.rerun()
    if c_del.button("Delete", disabled=(selected == "— select —"), use_container_width=True):
        _delete_search(search_map[selected]["id"])
        st.rerun()

    st.divider()
    save_name = st.text_input("Save current filters as…", placeholder="e.g. Shinjuku 2LDK <5000万")
    if st.button("💾 Save", disabled=not save_name.strip(), use_container_width=True):
        current = {k: st.session_state.get(k) for k in [
            "fw_price", "fw_area", "fw_wards", "fw_walk", "fw_layouts",
            "fw_age", "fw_structures", "fw_min_floor", "fw_south_only",
            "fw_exclude_shakuchi", "fw_mgmt_max", "fw_repair_max",
            "fw_total_fee_max", "fw_max_days", "fw_new_only", "fw_residual_max",
        ] if st.session_state.get(k) is not None}
        _save_search(save_name.strip(), json.dumps(current))
        st.success(f"Saved '{save_name.strip()}'")
        st.rerun()

# ── Widget defaults (only set if not already in session state) ────────────────
_fw_defaults: dict = {
    "fw_price": (0, 6000),
    "fw_area": (50, 200),
    "fw_wards": all_wards,
    "fw_walk": 15,
    "fw_layouts": all_buckets,
    "fw_age": 50,
    "fw_structures": all_structures,
    "fw_min_floor": 0,
    "fw_south_only": False,
    "fw_exclude_shakuchi": True,
    "fw_mgmt_max": 5.0,
    "fw_repair_max": 5.0,
    "fw_total_fee_max": 8.0,
    "fw_max_days": 180,
    "fw_new_only": False,
    "fw_residual_max": 20,
}
for _k, _v in _fw_defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Price & size ──────────────────────────────────────────────────────────────
st.sidebar.subheader("Price & Size")
price_range = st.sidebar.slider("Price (万円)", 0, 12000, key="fw_price", step=100)
area_range  = st.sidebar.slider("Area (m²)", 0, 200, key="fw_area", step=5)

# ── Location ──────────────────────────────────────────────────────────────────
st.sidebar.subheader("Location")
selected_wards = st.sidebar.multiselect("Ward (区)", all_wards, key="fw_wards")
walk_max = st.sidebar.slider("Max walk to station (min)", 1, 30, key="fw_walk")

# ── Layout ────────────────────────────────────────────────────────────────────
st.sidebar.subheader("Layout")
selected_buckets = st.sidebar.multiselect("Layout", all_buckets, key="fw_layouts")

# ── Building ──────────────────────────────────────────────────────────────────
st.sidebar.subheader("Building")
age_max = st.sidebar.slider("Max building age (years)", 1, 60, key="fw_age")
if all_structures:
    selected_structures = st.sidebar.multiselect(
        "Structure (構造)", all_structures, key="fw_structures",
        help="Only available for listings with detail data",
    )
else:
    selected_structures = []
min_floor = st.sidebar.number_input("Min floor (階以上)", min_value=0, max_value=20, step=1, key="fw_min_floor")

all_directions = sorted(d for d in df["direction"].dropna().unique() if d) if "direction" in df.columns else []
south_only = st.sidebar.checkbox("South-facing only (南向き)", key="fw_south_only") if all_directions else False
exclude_shakuchi = st.sidebar.checkbox(
    "Exclude 借地権 (leasehold land)", key="fw_exclude_shakuchi",
    help="借地権 properties carry financing and renewal risk",
)

# ── Monthly costs ─────────────────────────────────────────────────────────────
st.sidebar.subheader("Monthly Costs")
mgmt_max      = st.sidebar.slider("Max management fee (管理費, 万/月)", 0.0, 5.0, step=0.1, key="fw_mgmt_max")
repair_max    = st.sidebar.slider("Max repair reserve (修繕, 万/月)", 0.0, 5.0, step=0.1, key="fw_repair_max")
total_fee_max = st.sidebar.slider("Max combined fees (管理+修繕, 万/月)", 0.0, 8.0, step=0.1, key="fw_total_fee_max")

# ── Listing age ───────────────────────────────────────────────────────────────
st.sidebar.subheader("Listing Age")
max_days = st.sidebar.slider("Max days on market", 1, 180, key="fw_max_days")
new_only = st.sidebar.checkbox("New listings only (seen today)", key="fw_new_only")

# ── Valuation ─────────────────────────────────────────────────────────────────
st.sidebar.subheader("Valuation (Model)")
if has_model:
    residual_max = st.sidebar.slider(
        "Max overpricing vs model (%)", -50, 50, key="fw_residual_max",
        help="Negative = cheaper than model predicts. −10 shows potentially underpriced listings.",
    )
else:
    residual_max = 100
    st.sidebar.caption("Model predictions not yet available. Run `python pipeline.py` to train.")

# ── Admin (hidden) ────────────────────────────────────────────────────────────
with st.sidebar.expander("⚙️ Admin"):
    st.caption("The pipeline runs automatically. Use these buttons only for manual refreshes.")
    if st.button("▶ Refresh listings only"):
        with st.spinner("Scraping listings…"):
            subprocess.run([sys.executable, str(Path(__file__).parent / "pipeline.py"),
                            "--skip-details", "--skip-geocode", "--skip-train"], check=False)
        st.cache_data.clear()
        st.rerun()
    if st.button("▶ Full pipeline (scrape + train)"):
        with st.spinner("Running full pipeline… (several minutes)"):
            subprocess.run([sys.executable, str(Path(__file__).parent / "pipeline.py")], check=False)
        st.cache_data.clear()
        st.rerun()
    if st.button("▶ Retrain model only"):
        with st.spinner("Training…"):
            subprocess.run([sys.executable, str(Path(__file__).parent / "pipeline.py"), "--only-train"], check=False)
        st.cache_data.clear()
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# APPLY FILTERS
# ══════════════════════════════════════════════════════════════════════════════
price_min, price_max = price_range
area_min,  area_max  = area_range

mask = (
    df["price_man"].between(price_min, price_max)
    & df["area_m2"].between(area_min, area_max)
    & (df["walk_min"].fillna(99) <= walk_max)
    & (df["age_years"].fillna(99) <= age_max)
    & (df["days_listed"].fillna(999) <= max_days)
)
if selected_wards:
    mask &= df["ward"].isin(selected_wards)
if selected_buckets:
    mask &= df["layout_bucket"].isin(selected_buckets)
if all_structures and selected_structures:
    has_struct = df["structure"].notna() & (df["structure"] != "")
    mask &= (~has_struct) | df["structure"].isin(selected_structures)
if min_floor > 0 and "floor_num" in df.columns:
    has_floor = df["floor_num"].notna()
    mask &= (~has_floor) | (df["floor_num"] >= min_floor)
if south_only and "direction" in df.columns:
    has_dir = df["direction"].notna() & (df["direction"] != "")
    mask &= (~has_dir) | df["direction"].str.contains("南", na=False)
if exclude_shakuchi and "is_shakuchi" in df.columns:
    mask &= df["is_shakuchi"].fillna(0) == 0
if "mgmt_fee_man" in df.columns:
    has_mgmt = df["mgmt_fee_man"].notna()
    mask &= (~has_mgmt) | (df["mgmt_fee_man"] <= mgmt_max)
if "repair_fee_man" in df.columns:
    has_repair = df["repair_fee_man"].notna()
    mask &= (~has_repair) | (df["repair_fee_man"] <= repair_max)
if "mgmt_fee_man" in df.columns and "repair_fee_man" in df.columns:
    has_both  = df["mgmt_fee_man"].notna() & df["repair_fee_man"].notna()
    total_fee = df["mgmt_fee_man"].fillna(0) + df["repair_fee_man"].fillna(0)
    mask &= (~has_both) | (total_fee <= total_fee_max)
if new_only:
    mask &= df["first_seen"] == today_str
if has_model:
    mask &= df["residual_pct"].fillna(0) <= residual_max

filtered = df[mask].copy()

# ── Sort ──────────────────────────────────────────────────────────────────────
sort_options = {
    "Price (low→high)":       ("price_man",    True),
    "Price per m² (low→high)":("price_per_m2", True),
    "Area (large→small)":     ("area_m2",      False),
    "Newest building":        ("age_years",    True),
    "Walk time (short→long)": ("walk_min",     True),
    "Newest listing":         ("first_seen",   False),
    "Longest on market":      ("days_listed",  False),
}
if has_model:
    sort_options["Most underpriced (model)"] = ("residual_pct", True)

col_sort, col_count = st.columns([2, 3])
with col_sort:
    sort_by = st.selectbox("Sort by", list(sort_options.keys()))
with col_count:
    st.markdown(f"### {len(filtered):,} listings match")

sort_col, sort_asc = sort_options[sort_by]
if sort_col in filtered.columns:
    filtered = filtered.sort_values(sort_col, ascending=sort_asc, na_position="last")

# ── Display columns ───────────────────────────────────────────────────────────
display_cols = [
    "price_man", "price_per_m2", "area_m2", "layout",
    "ward", "station_name", "walk_min", "age_years",
    "floor_num", "structure", "direction",
    "mgmt_fee_man", "repair_fee_man",
    "is_shakuchi", "days_listed", "name", "first_seen",
]
if has_model:
    display_cols = ["residual_pct", "predicted_price_man"] + display_cols
display_cols = [c for c in display_cols if c in filtered.columns]

column_config = {
    "price_man":           st.column_config.NumberColumn("Price (万円)", format="%d"),
    "predicted_price_man": st.column_config.NumberColumn("Model (万円)", format="%d"),
    "residual_pct":        st.column_config.NumberColumn("vs Model", format="%+.1f%%"),
    "price_per_m2":        st.column_config.NumberColumn("万/m²", format="%.1f"),
    "area_m2":             st.column_config.NumberColumn("m²", format="%.1f"),
    "walk_min":            st.column_config.NumberColumn("Walk", format="%d min"),
    "age_years":           st.column_config.NumberColumn("Age", format="%d yr"),
    "floor_num":           st.column_config.NumberColumn("Floor", format="%d F"),
    "mgmt_fee_man":        st.column_config.NumberColumn("管理費", format="%.2f万"),
    "repair_fee_man":      st.column_config.NumberColumn("修繕積立", format="%.2f万"),
    "is_shakuchi":         st.column_config.CheckboxColumn("借地権"),
    "days_listed":         st.column_config.NumberColumn("Days listed", format="%d"),
}

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_list, tab_map, tab_charts, tab_watchlist = st.tabs(["📋 Listings", "🗺 Map", "📊 Charts", "❤️ Watchlist"])


# ═══ TAB 1 — Listings ════════════════════════════════════════════════════════
with tab_list:
    # Reload watchlist in case user just modified it
    current_watchlist = _load_watchlist()

    table_df = filtered[display_cols].reset_index(drop=True).copy()
    if "is_shakuchi" in table_df.columns:
        table_df["is_shakuchi"] = table_df["is_shakuchi"].fillna(0).astype(bool)

    st.dataframe(table_df, column_config=column_config,
                 use_container_width=True, height=380, hide_index=True)

    # ── Detail panel ──────────────────────────────────────────────────────────
    sel_name = st.selectbox(
        "Select a listing to see full details",
        options=["—"] + list(filtered["name"].fillna("(no name)")),
        index=0, key="detail_select",
    )
    if sel_name != "—":
        row = filtered[filtered["name"].fillna("(no name)") == sel_name].iloc[0]
        st.divider()

        # Header row
        hcol1, hcol2 = st.columns([4, 1])
        with hcol1:
            st.markdown(f"### {row['name']}")
            st.markdown(
                f"📍 {row.address}　｜　"
                f"🚉 {row.get('station_line', '')}「{row.station_name}」徒歩{int(row.walk_min or 0)}分　｜　"
                f"[Open on SUUMO ↗]({row.url})"
            )
        with hcol2:
            in_wl = row["suumo_id"] in current_watchlist
            if in_wl:
                if st.button("❤️ Remove from watchlist", use_container_width=True):
                    _remove_from_watchlist(row["suumo_id"])
                    st.rerun()
            else:
                if st.button("🤍 Add to watchlist", use_container_width=True):
                    _add_to_watchlist(row["suumo_id"])
                    st.rerun()

        # Key metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Price", f"{row.price_man:,}万円")
        c2.metric("Area", f"{row.area_m2:.1f} m²")
        c3.metric("Price/m²", f"{row.price_per_m2:.1f}万")
        c4.metric("Layout", str(row.layout))
        c5.metric("Building age", f"{int(row.age_years or 0)} yr" if pd.notna(row.age_years) else "—")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Floor",
                  f"{int(row.floor_num)}F / {int(row.total_floors)}F"
                  if pd.notna(row.get("floor_num")) and pd.notna(row.get("total_floors")) else "—")
        c2.metric("Structure", str(row.get("structure") or "—"))
        c3.metric("Direction", str(row.get("direction") or "—"))
        c4.metric("管理費", f"{row.mgmt_fee_man:.2f}万/月" if pd.notna(row.get("mgmt_fee_man")) else "—")
        c5.metric("修繕積立", f"{row.repair_fee_man:.2f}万/月" if pd.notna(row.get("repair_fee_man")) else "—")

        # ── Valuation block ───────────────────────────────────────────────────
        if has_model and pd.notna(row.get("residual_pct")):
            st.divider()
            v1, v2, v3, v4 = st.columns(4)

            v1.metric(
                "Fair value (asking comps)",
                f"{row.predicted_price_man:,.0f}万円",
                delta=f"{row.residual_man:+,.0f}万円 vs asking",
                delta_color="inverse",
            )

            p10 = row.get("p10_price_man")
            p90 = row.get("p90_price_man")
            if pd.notna(p10) and pd.notna(p90):
                v2.metric("Expected range (P10–P90)", f"{p10:,.0f} – {p90:,.0f}万円")
                if row.price_man < p10:
                    v3.success("✅ Below P10 — unusually cheap")
                elif row.price_man <= p90:
                    pct_in_band = int(100 * (row.price_man - p10) / (p90 - p10))
                    v3.info(f"📊 Typical range (P{pct_in_band})")
                else:
                    v3.warning("⚠️ Above P90 — expensive end")

            # Survival score (P(quick sale)) — appears once enough delisted data exists
            p_qs = row.get("p_quick_sale")
            if pd.notna(p_qs):
                pct = int(p_qs * 100)
                if pct >= 60:
                    v4.success(f"🔥 {pct}% chance sells fast")
                elif pct >= 35:
                    v4.info(f"📈 {pct}% chance sells fast")
                else:
                    v4.caption(f"Sells fast: {pct}%")

            if row.get("is_shakuchi") == 1:
                st.warning("⚠️ 借地権 (leasehold land) — model discount may understate financing risk")

        # ── Price history ─────────────────────────────────────────────────────
        hist = _get_price_history(row.suumo_id)
        if len(hist) > 1:
            first_p = hist.iloc[0]["price_man"]
            last_p  = hist.iloc[-1]["price_man"]
            if last_p < first_p:
                cut_pct = (first_p - last_p) / first_p * 100
                st.info(f"📉 Price cut: {first_p:,}万 → {last_p:,}万 (−{cut_pct:.1f}% since first seen)")
            st.caption("Price history")
            st.line_chart(hist.set_index("observed_on")["price_man"], use_container_width=True, height=120)

        # ── Monthly cost summary ──────────────────────────────────────────────
        mgmt      = float(row["mgmt_fee_man"])   if pd.notna(row.get("mgmt_fee_man"))   else 0.0
        repair_fee = float(row["repair_fee_man"]) if pd.notna(row.get("repair_fee_man")) else 0.0
        if mgmt or repair_fee:
            st.caption(
                f"Monthly fees: 管理費 {mgmt:.2f}万 + 修繕積立 {repair_fee:.2f}万 "
                f"= **{mgmt + repair_fee:.2f}万円/月**"
            )

        # ── Comparable listings (SUUMO asking prices) ────────────────────────
        st.divider()
        comps = get_comps(row, df)
        if not comps.empty:
            med_per_m2 = comps["price_per_m2"].median()
            st.caption(
                f"**{len(comps)} comparable active listings** in {row.get('ward', 'same ward')} · "
                f"median {med_per_m2:.1f}万/m²  ·  this listing: **{row.price_per_m2:.1f}万/m²**"
            )
            comp_disp = comps[["name", "price_man", "area_m2", "age_years", "walk_min", "price_per_m2"]].copy()
            comp_disp.columns = ["Building", "Price (万)", "m²", "Age (yr)", "Walk", "万/m²"]
            comp_disp["万/m²"] = comp_disp["万/m²"].round(1)
            st.dataframe(comp_disp, use_container_width=True, hide_index=True, height=220)
        else:
            st.caption("No close comparables found in this ward with similar specs.")

        # ── MLIT actual sale prices (ground truth) ────────────────────────────
        ward      = row.get("ward")
        area_m2_v = float(row.get("area_m2") or 0)
        byr       = int(row.get("built_year") or 0)
        if ward and area_m2_v and byr:
            mlit = load_mlit_comps(ward, area_m2_v, byr)
            if mlit:
                st.caption(
                    f"**Actual sale prices** (MLIT {mlit['years_range']}, {mlit['n']} comparable transactions, "
                    f"excl. renovated & distressed)  ·  "
                    f"P25–P75: **{mlit['p25_per_m2']:.1f}–{mlit['p75_per_m2']:.1f}万/m²**  ·  "
                    f"median: **{mlit['median_per_m2']:.1f}万/m²**  ·  "
                    f"this listing: **{row.price_per_m2:.1f}万/m²** (asking)"
                )
                # Flag if asking/sale gap is large
                ask_to_sale = row.price_per_m2 / mlit["median_per_m2"] if mlit["median_per_m2"] else None
                if ask_to_sale:
                    if ask_to_sale < 0.90:
                        st.success(f"✅ Asking {(1-ask_to_sale)*100:.0f}% below median actual sale — genuinely cheap vs closed transactions")
                    elif ask_to_sale > 1.15:
                        st.warning(f"⚠️ Asking {(ask_to_sale-1)*100:.0f}% above median actual sale — premium vs what comparable units actually closed at")
            else:
                st.caption("No MLIT transaction data yet for this ward/spec. Run `python pipeline.py --only-mlit` to ingest.")


# ═══ TAB 2 — Map ═════════════════════════════════════════════════════════════
with tab_map:
    geocodes    = load_geocodes()
    geo_coverage = len(geocodes)

    if geo_coverage == 0:
        st.warning("No geocode data yet. Run `python pipeline.py` to geocode stations.")
    else:
        st.caption(f"{geo_coverage:,} listings with map coordinates")

    map_df = filtered.merge(geocodes, on="suumo_id", how="inner")

    dest_col, hint_col = st.columns([2, 3])
    with dest_col:
        dest_addr = st.text_input(
            "Destination", placeholder="e.g. 渋谷駅, 東京駅…", key="destination_input",
        )
    with hint_col:
        st.markdown("")
        st.markdown("")
        st.caption("Click map to set a destination. Watchlisted listings show transit links.")

    if "map_dest" not in st.session_state:
        st.session_state["map_dest"] = None

    # Build Folium map
    m = folium.Map(location=[35.69, 139.70], zoom_start=12, tiles="CartoDB positron")

    wl_ids = _load_watchlist()
    for _, row in map_df.iterrows():
        if pd.isna(row.get("lat")) or pd.isna(row.get("lng")):
            continue
        is_wl  = row["suumo_id"] in wl_ids
        color  = "#e63946" if is_wl else "#457b9d"
        radius = 10 if is_wl else 6

        deal_str = ""
        if has_model and pd.notna(row.get("residual_pct")):
            deal_str = f"<br>vs model: <b>{row.residual_pct:+.1f}%</b>"

        popup_html = f"""
        <div style="font-family:sans-serif;min-width:200px">
          <b>{row['name']}</b><br>
          💴 {int(row['price_man']):,}万円 &nbsp;|&nbsp; {row['area_m2']:.0f}m² &nbsp;|&nbsp; {row['layout']}<br>
          🚉 {row['station_name']} 徒歩{int(row['walk_min'] or 0)}分<br>
          🏢 築{int(row['age_years'] or 0)}年{deal_str}<br>
          <a href="{row['url']}" target="_blank">Open on SUUMO ↗</a>
        </div>"""

        folium.CircleMarker(
            location=[row["lat"], row["lng"]], radius=radius,
            color=color, fill=True, fill_color=color,
            fill_opacity=1.0 if is_wl else 0.6, weight=3 if is_wl else 1,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{row['name']} | {int(row['price_man']):,}万",
        ).add_to(m)

    # Destination geocoding
    dest_lat, dest_lng = None, None
    if dest_addr.strip():
        try:
            from geopy.geocoders import Nominatim as _Nom
            _geo = _Nom(user_agent="suumo_analyzer/1.0")
            _res = _geo.geocode(dest_addr + " Tokyo Japan", timeout=8)
            if _res:
                dest_lat, dest_lng = _res.latitude, _res.longitude
                st.session_state["map_dest"] = (dest_lat, dest_lng)
        except Exception:
            pass

    if st.session_state.get("map_dest") and not dest_addr.strip():
        dest_lat, dest_lng = st.session_state["map_dest"]

    if dest_lat and dest_lng:
        folium.Marker([dest_lat, dest_lng], tooltip="Destination",
                      icon=folium.Icon(color="green", icon="home")).add_to(m)
        for _, row in map_df[map_df["suumo_id"].isin(wl_ids)].iterrows():
            folium.PolyLine(
                [(row["lat"], row["lng"]), (dest_lat, dest_lng)],
                color="#e63946", weight=1.5, opacity=0.5, dash_array="6",
            ).add_to(m)

    map_result = st_folium(m, use_container_width=True, height=540, returned_objects=["last_clicked"])

    if map_result and map_result.get("last_clicked"):
        click = map_result["last_clicked"]
        st.session_state["map_dest"] = (click["lat"], click["lng"])
        st.rerun()

    # Transit links for watchlisted listings
    pinned_rows = map_df[map_df["suumo_id"].isin(wl_ids)]
    if not pinned_rows.empty:
        st.subheader(f"Watchlist ({len(pinned_rows)})")
        for _, row in pinned_rows.iterrows():
            with st.expander(f"❤️ {row['name']} — {int(row['price_man']):,}万円"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Price", f"{int(row['price_man']):,}万円")
                c2.metric("Area", f"{row['area_m2']:.0f} m²")
                c3.metric("Walk", f"{int(row.walk_min or 0)} min")
                origin = f"{row['lat']},{row['lng']}"
                links = [
                    f"[🚃 Transit from here](https://www.google.com/maps/dir/?api=1&origin={origin}&travelmode=transit)"
                ]
                if dest_lat and dest_lng:
                    dest = f"{dest_lat},{dest_lng}"
                    links += [
                        f"[🗺 Transit to destination](https://www.google.com/maps/dir/?api=1&origin={origin}&destination={dest}&travelmode=transit)",
                        f"[🚶 Walking route](https://www.google.com/maps/dir/?api=1&origin={origin}&destination={dest}&travelmode=walking)",
                    ]
                    import math as _math
                    dlat = _math.radians(dest_lat - row["lat"])
                    dlng = _math.radians(dest_lng - row["lng"])
                    a = (_math.sin(dlat/2)**2 +
                         _math.cos(_math.radians(row["lat"])) *
                         _math.cos(_math.radians(dest_lat)) *
                         _math.sin(dlng/2)**2)
                    dist_km = 6371 * 2 * _math.atan2(_math.sqrt(a), _math.sqrt(1-a))
                    st.caption(f"Straight-line to destination: {dist_km:.1f} km")
                st.markdown("  ·  ".join(links))
                st.markdown(f"[Open on SUUMO ↗]({row.url})")


# ═══ TAB 3 — Charts ══════════════════════════════════════════════════════════
with tab_charts:
    def _hist(series, bins=25):
        s = series.dropna()
        if len(s) == 0:
            return pd.Series(dtype=int)
        counts = pd.cut(s, bins=bins).value_counts().sort_index()
        counts.index = counts.index.astype(str)
        return counts.rename("count")

    c1, c2 = st.columns(2)
    with c1:
        st.write("Price distribution (万円)")
        st.bar_chart(_hist(filtered["price_man"]))
    with c2:
        st.write("Price per m² (万円/m²)")
        st.bar_chart(_hist(filtered["price_per_m2"]))

    c3, c4 = st.columns(2)
    with c3:
        st.write("Building age (years)")
        st.bar_chart(_hist(filtered["age_years"], bins=20))
    with c4:
        st.write("Walk to station (min)")
        st.bar_chart(filtered["walk_min"].dropna().value_counts().sort_index().rename("count"))

    if has_model and "residual_pct" in filtered.columns:
        st.write("Deal score distribution (% vs model) — left = underpriced")
        st.bar_chart(_hist(filtered["residual_pct"], bins=30))

    st.write("Listings by ward")
    ward_counts = (
        filtered.groupby("ward")["price_per_m2"]
        .agg(count="count", avg_price_per_m2="mean")
        .sort_values("count", ascending=False)
        .reset_index()
    )
    ward_counts.columns = ["Ward", "Count", "Avg 万/m²"]
    ward_counts["Avg 万/m²"] = ward_counts["Avg 万/m²"].round(1)
    st.dataframe(ward_counts, use_container_width=True, hide_index=True)


# ═══ TAB 4 — Watchlist ═══════════════════════════════════════════════════════
with tab_watchlist:
    wl_ids_fresh = _load_watchlist()

    if not wl_ids_fresh:
        st.info("Your watchlist is empty. Add listings from the 📋 Listings tab.")
    else:
        wl_df = df[df["suumo_id"].isin(wl_ids_fresh)].copy()
        if has_model:
            wl_df = wl_df.sort_values("residual_pct", ascending=True, na_position="last")

        st.markdown(f"**{len(wl_df)} saved listings**")

        wl_display = [
            "price_man", "price_per_m2", "area_m2", "layout",
            "ward", "station_name", "walk_min", "age_years",
            "days_listed", "name",
        ]
        if has_model:
            wl_display = ["residual_pct", "predicted_price_man"] + wl_display
        wl_display = [c for c in wl_display if c in wl_df.columns]

        st.dataframe(
            wl_df[wl_display].reset_index(drop=True),
            column_config=column_config,
            use_container_width=True, height=350, hide_index=True,
        )

        # Per-listing actions
        st.divider()
        remove_name = st.selectbox(
            "Remove a listing from watchlist",
            ["—"] + list(wl_df["name"].fillna("(no name)")),
        )
        if remove_name != "—":
            matched = wl_df[wl_df["name"].fillna("(no name)") == remove_name]
            if not matched.empty and st.button(f"Remove '{remove_name}'"):
                _remove_from_watchlist(matched.iloc[0]["suumo_id"])
                st.rerun()

        if st.button("Clear entire watchlist", type="secondary"):
            conn = _db()
            conn.execute("DELETE FROM watchlist")
            conn.commit()
            conn.close()
            st.rerun()
