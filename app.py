import streamlit as st
import pandas as pd
import numpy as np

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚡ Electrical Estimator",
    page_icon="⚡",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a73e8;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #333;
        margin-top: 0.5rem;
    }
    .stMetric { background: #f0f4ff; border-radius: 10px; padding: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
DATA_FILE = "Electrical_Materials_Inventory.xlsx"

FEATURE_COLS  = ["Area (m2)", "Rooms"]
OUTPUT_COLS   = [
    "Wire 1.5 (Roll)", "Wire 2.5 (Roll)",
    "Wire 12", "Wire 16",
    "Two-Way Switch", "Double Switch", "Single Switch",
    "Junction Boxes (BD)",
    "Sockets (L+N+T)", "Standard Sockets (L+N)",
    "Spot Lights", "Standard Lamps",
]

# ── Helper: load & clean data ──────────────────────────────────────────────────
import re as _re

def _clean_cell(val):
    """Extract the first number from a cell, e.g. '11m' → 11, '02 Roll' → 2."""
    if pd.isna(val):
        return np.nan
    m = _re.match(r"[\d]+\.?[\d]*", str(val).strip())
    return float(m.group()) if m else np.nan

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()

    for col in FEATURE_COLS + OUTPUT_COLS:
        if col in df.columns:
            df[col] = df[col].apply(_clean_cell)

    df.dropna(subset=FEATURE_COLS, inplace=True)   # must have area & rooms
    df.fillna(0, inplace=True)                      # missing outputs → 0
    df.reset_index(drop=True, inplace=True)
    return df


# ── Helper: nearest-neighbour estimate ────────────────────────────────────────
def estimate(df: pd.DataFrame, area: float, rooms: int) -> dict:
    # Work on a clean copy with no NaN in feature columns
    df = df.dropna(subset=["Area (m2)", "Rooms"]).copy()
    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError("No valid rows in the dataset after cleaning.")

    area_min   = df["Area (m2)"].min()
    area_max   = df["Area (m2)"].max()
    rooms_min  = df["Rooms"].min()
    rooms_max  = df["Rooms"].max()

    area_range  = (area_max  - area_min)  if (area_max  - area_min)  > 0 else 1
    rooms_range = (rooms_max - rooms_min) if (rooms_max - rooms_min) > 0 else 1

    user_area_n  = (area  - area_min)  / area_range
    user_rooms_n = (rooms - rooms_min) / rooms_range

    df_norm_area  = (df["Area (m2)"] - area_min)  / area_range
    df_norm_rooms = (df["Rooms"]     - rooms_min) / rooms_range

    distances = np.sqrt(
        (df_norm_area  - user_area_n)  ** 2 +
        (df_norm_rooms - user_rooms_n) ** 2
    )

    # Drop any remaining NaN distances before finding minimum
    distances = distances.dropna()
    if distances.empty:
        raise ValueError("Could not compute distances — check your Excel data.")

    best_idx = distances.idxmin()
    ref      = df.loc[best_idx]

    # Proportional scaling
    area_ratio  = area  / ref["Area (m2)"]  if ref["Area (m2)"]  > 0 else 1
    rooms_ratio = rooms / ref["Rooms"]       if ref["Rooms"]       > 0 else 1
    avg_ratio   = (area_ratio + rooms_ratio) / 2

    results = {}
    for col in OUTPUT_COLS:
        raw = ref[col] * avg_ratio
        results[col] = round(raw, 2)

    results["_ref_area"]  = ref["Area (m2)"]
    results["_ref_rooms"] = ref["Rooms"]
    results["_distance"]  = round(distances[best_idx], 4)
    return results


# ── Helper: distribution board size ───────────────────────────────────────────
def board_size(rooms: int, total_sockets: int) -> int:
    circuits = rooms + (total_sockets // 4)
    if circuits <= 6:
        return 8
    elif circuits <= 10:
        return 12
    else:
        return 24


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR – Pricing panel
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("💰 Pricing Settings")
    st.info("Adjust prices to reflect current market rates. Results update automatically.")

    st.subheader("🔌 Sockets")
    price_socket_lnt = st.number_input("Socket (L+N+T) price", min_value=0.0, value=350.0, step=10.0)
    price_socket_ln  = st.number_input("Socket (L+N) price",   min_value=0.0, value=250.0, step=10.0)

    st.subheader("💡 Lighting")
    price_spot      = st.number_input("Spot Light price",     min_value=0.0, value=200.0, step=10.0)
    price_std_lamp  = st.number_input("Standard Lamp price",  min_value=0.0, value=150.0, step=10.0)

    st.subheader("🔀 Switches")
    price_twoway    = st.number_input("Two-Way Switch price",  min_value=0.0, value=180.0, step=10.0)
    price_double    = st.number_input("Double Switch price",   min_value=0.0, value=200.0, step=10.0)
    price_single    = st.number_input("Single Switch price",   min_value=0.0, value=120.0, step=10.0)

    st.subheader("📦 Wire (per roll)")
    price_wire15    = st.number_input("Wire 1.5mm price",  min_value=0.0, value=1200.0, step=50.0)
    price_wire25    = st.number_input("Wire 2.5mm price",  min_value=0.0, value=1500.0, step=50.0)
    price_wire12    = st.number_input("Wire 12mm price",   min_value=0.0, value=800.0,  step=50.0)
    price_wire16    = st.number_input("Wire 16mm price",   min_value=0.0, value=950.0,  step=50.0)

    st.subheader("🗂️ Distribution Board")
    price_board8    = st.number_input("Board  8P price",  min_value=0.0, value=2500.0, step=100.0)
    price_board12   = st.number_input("Board 12P price",  min_value=0.0, value=3500.0, step=100.0)
    price_board24   = st.number_input("Board 24P price",  min_value=0.0, value=5500.0, step=100.0)

    st.subheader("🔩 Junction Boxes")
    price_jbox      = st.number_input("Junction Box price", min_value=0.0, value=80.0, step=5.0)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">⚡ Electrical Materials Estimator</p>', unsafe_allow_html=True)
st.caption("Data-driven estimation using nearest-neighbour matching from your project history.")

# ── Load data ──────────────────────────────────────────────────────────────────
try:
    df = load_data(DATA_FILE)
    st.success(f"✅ Knowledge base loaded — {len(df)} reference projects found.")
except FileNotFoundError:
    st.error(f"❌ Could not find **{DATA_FILE}**. Place it in the same folder as app.py.")
    st.stop()

st.divider()

# ── Input form ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header">🏗️ Project Details</p>', unsafe_allow_html=True)

with st.form("project_form"):
    col1, col2 = st.columns(2)

    with col1:
        area  = st.number_input("Total Area (m²)", min_value=1.0,  value=80.0,  step=1.0)
        rooms = st.number_input("Number of Rooms", min_value=1,    value=3,     step=1)

    with col2:
        st.markdown("**Socket Types**")
        sockets_lnt = st.number_input("Sockets (L+N+T) – Grounded",   min_value=0, value=6, step=1)
        sockets_ln  = st.number_input("Standard Sockets (L+N)",        min_value=0, value=4, step=1)

        st.markdown("**Lighting Types**")
        spotlights  = st.number_input("Spot Lights",     min_value=0, value=8, step=1)
        std_lamps   = st.number_input("Standard Lamps",  min_value=0, value=4, step=1)

    submitted = st.form_submit_button("⚡ Calculate Estimate", use_container_width=True)

# ── Results ────────────────────────────────────────────────────────────────────
if submitted:
    est = estimate(df, float(area), int(rooms))

    st.divider()
    st.markdown('<p class="section-header">📊 Material Quantities (Estimated)</p>', unsafe_allow_html=True)
    st.caption(
        f"Reference project: **{est['_ref_area']} m²**, "
        f"**{int(est['_ref_rooms'])} rooms** "
        f"(similarity distance: {est['_distance']})"
    )

    # ── Wire metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔵 Wire 1.5mm (rolls)", est["Wire 1.5 (Roll)"])
    c2.metric("🟠 Wire 2.5mm (rolls)", est["Wire 2.5 (Roll)"])
    c3.metric("🔴 Wire 12mm (rolls)",  est["Wire 12"])
    c4.metric("🟣 Wire 16mm (rolls)",  est["Wire 16"])

    # ── Switch & junction metrics
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("🔀 Two-Way Switches", est["Two-Way Switch"])
    c6.metric("🔲 Double Switches",  est["Double Switch"])
    c7.metric("▪️ Single Switches",  est["Single Switch"])
    c8.metric("📦 Junction Boxes",   est["Junction Boxes (BD)"])

    st.divider()
    st.markdown('<p class="section-header">💰 Cost Estimation</p>', unsafe_allow_html=True)

    # Use user-supplied socket/lighting counts for pricing (more accurate)
    total_sockets = sockets_lnt + sockets_ln
    bsize = board_size(int(rooms), total_sockets)
    board_prices = {8: price_board8, 12: price_board12, 24: price_board24}
    board_cost   = board_prices[bsize]

    cost_breakdown = {
        "Wire 1.5mm":         est["Wire 1.5 (Roll)"] * price_wire15,
        "Wire 2.5mm":         est["Wire 2.5 (Roll)"] * price_wire25,
        "Wire 12mm":          est["Wire 12"]          * price_wire12,
        "Wire 16mm":          est["Wire 16"]          * price_wire16,
        "Two-Way Switches":   est["Two-Way Switch"]   * price_twoway,
        "Double Switches":    est["Double Switch"]    * price_double,
        "Single Switches":    est["Single Switch"]    * price_single,
        "Junction Boxes":     est["Junction Boxes (BD)"] * price_jbox,
        "Sockets (L+N+T)":   sockets_lnt             * price_socket_lnt,
        "Standard Sockets":  sockets_ln               * price_socket_ln,
        "Spot Lights":        spotlights               * price_spot,
        "Standard Lamps":     std_lamps                * price_std_lamp,
        f"Board {bsize}P":    board_cost,
    }

    total_cost = sum(cost_breakdown.values())

    # Board info
    st.info(f"🗂️ Recommended distribution board: **{bsize}-breaker panel** (based on {rooms} rooms + {total_sockets} sockets)")

    # Cost table
    cost_df = pd.DataFrame(
        [(k, f"{v:,.0f}") for k, v in cost_breakdown.items()],
        columns=["Item", "Cost (DA)"]
    )
    st.dataframe(cost_df, use_container_width=True, hide_index=True)

    # Total
    st.metric("💵 Total Estimated Cost", f"{total_cost:,.0f} DA")

    st.divider()
    st.warning(
        "⚠️ **Disclaimer:** This is an experimental estimate based on similar past projects. "
        "Always verify quantities on-site before issuing a final devis."
    )
