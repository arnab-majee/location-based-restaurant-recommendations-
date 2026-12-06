import math
from urllib.parse import quote_plus

import folium  # pyright: ignore[reportMissingImports]
import pandas as pd  # type: ignore[reportMissingImports]
import streamlit as st # pyright: ignore[reportMissingImports]
from streamlit_folium import st_folium # pyright: ignore[reportMissingImports]

st.set_page_config(
    page_title="Restaurant Location & Google Maps Pathways",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    section[data-testid="stSidebar"] {
        background-color: #161920;
    }
    .rest-card {
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
        background-color: #12151c;
    }
    .rest-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .rest-muted {
        color: #9ca3af;
        font-size: 0.9rem;
        margin-bottom: 8px;
    }
    .rest-line {
        font-size: 0.94rem;
        color: #e5e7eb;
        margin-bottom: 5px;
    }
    .btn-pin, .btn-route {
        display: block;
        width: 100%;
        text-align: center;
        text-decoration: none !important;
        padding: 9px 12px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.92rem;
        box-sizing: border-box;
    }
    .btn-pin {
        border: 1px solid #3c424f;
        color: #f3f4f6 !important;
        background-color: #161920;
        margin-bottom: 8px;
    }
    .btn-pin:hover {
        border-color: #ff4b4b;
    }
    .btn-route {
        border: 1px solid #ff4b4b;
        color: #ffffff !important;
        background-color: #ff4b4b;
    }
    .btn-route:hover {
        background-color: #e03e3e;
    }
    .app-footer {
        margin-top: 24px;
        text-align: center;
        font-size: 0.72rem;
        color: #6b7280;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def pick_col(df, candidates):
    lookup = {c.lower().strip(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def to_bool(series):
    if series is None:
        return pd.Series(False, index=pd.RangeIndex(0))
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "true", "yes", "y"])
    )


def haversine_km(lat1, lon1, lat2_series, lon2_series):
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = lat2_series.map(math.radians)
    dp = (lat2_series - lat1).map(math.radians)
    dl = (lon2_series - lon1).map(math.radians)
    a = (
        (dp / 2).map(math.sin) ** 2
        + math.cos(p1) * p2.map(math.cos) * (dl / 2).map(math.sin) ** 2
    )
    return 2 * r * a.map(lambda x: math.asin(min(1.0, math.sqrt(max(0.0, x)))))


def rating_label(rating):
    if rating >= 4.5:
        return "Excellent"
    if rating >= 4.0:
        return "Very Good"
    if rating >= 3.5:
        return "Good"
    return "Average"


def estimate_minutes(dist_km, mode):
    speed_kmh = {
        "driving": 28.0,
        "walking": 4.8,
        "bicycling": 15.0,
        "transit": 20.0,
    }.get(mode, 28.0)
    return int(round((dist_km / speed_kmh) * 60))


def load_data(csv_path="restaurant_clean.csv"):
    raw = pd.read_csv(csv_path)

    name_col = pick_col(raw, ["Restaurant Name", "name", "restaurant_name"])
    city_col = pick_col(raw, ["City", "city"])
    loc_col = pick_col(raw, ["Locality", "Locality Verbose", "locality"])
    addr_col = pick_col(raw, ["Address", "address", "Locality Verbose"])
    cuis_col = pick_col(raw, ["Cuisines", "cuisines"])
    lat_col = pick_col(raw, ["Latitude", "latitude", "lat"])
    lon_col = pick_col(raw, ["Longitude", "longitude", "lon", "lng"])
    rate_col = pick_col(raw, ["Aggregate rating", "rating", "aggregate_rating"])
    vote_col = pick_col(raw, ["Votes", "votes"])
    price_col = pick_col(raw, ["Price range", "price_range", "price_tier"])
    cost_col = pick_col(raw, ["Average Cost for two", "average_cost_for_two", "cost_for_two"])
    curr_col = pick_col(raw, ["Currency", "currency"])
    deliv_col = pick_col(raw, ["Has Online delivery", "has_online_delivery", "online_delivery"])
    book_col = pick_col(raw, ["Has Table booking", "has_table_booking", "table_booking"])

    needed = [name_col, city_col, lat_col, lon_col]
    if any(c is None for c in needed):
        raise ValueError(f"Missing required columns. Found: {list(raw.columns)}")

    df = pd.DataFrame()
    df["name"] = raw[name_col].fillna("Unnamed Restaurant").astype(str).str.strip()
    df["city"] = raw[city_col].fillna("Unknown").astype(str).str.strip()
    df["locality"] = (
        raw[loc_col].fillna(df["city"]).astype(str).str.strip()
        if loc_col
        else df["city"]
    )
    df["address"] = (
        raw[addr_col].fillna(df["locality"]).astype(str).str.strip()
        if addr_col
        else df["locality"]
    )
    df["cuisines"] = (
        raw[cuis_col].fillna("Not listed").astype(str).str.strip()
        if cuis_col
        else "Not listed"
    )
    df["lat"] = pd.to_numeric(raw[lat_col], errors="coerce")
    df["lon"] = pd.to_numeric(raw[lon_col], errors="coerce")
    df["rating"] = pd.to_numeric(raw[rate_col], errors="coerce").fillna(0.0) if rate_col else 0.0
    df["votes"] = pd.to_numeric(raw[vote_col], errors="coerce").fillna(0).astype(int) if vote_col else 0
    df["price_tier"] = (
        pd.to_numeric(raw[price_col], errors="coerce").fillna(2).clip(1, 4).astype(int)
        if price_col
        else 2
    )
    df["cost_for_two"] = (
        pd.to_numeric(raw[cost_col], errors="coerce").fillna(0).astype(int)
        if cost_col
        else 0
    )
    df["currency"] = (
        raw[curr_col].fillna("Indian Rupees(Rs.)").astype(str).str.strip()
        if curr_col
        else "Indian Rupees(Rs.)"
    )
    df["online_delivery"] = to_bool(raw[deliv_col]) if deliv_col else False
    df["table_booking"] = to_bool(raw[book_col]) if book_col else False

    df = df.dropna(subset=["lat", "lon"])
    df = df[(df["lat"] != 0) & (df["lon"] != 0)].reset_index(drop=True)
    return df


try:
    df = load_data("restaurant_clean.csv")
except Exception as err:
    st.error(f"Could not load restaurant_clean.csv: {err}")
    st.stop()

HUB_PRESETS = {
    "Kolkata - Park Street": (22.5535, 88.3525),
    "Kolkata - Ballygunge": (22.5280, 88.3659),
    "Siliguri - Sevoke Road": (26.7322, 88.4316),
    "New Delhi - Connaught Place": (28.6315, 77.2167),
    "Mumbai - Bandra West": (19.0596, 72.8295),
    "Bengaluru - Indiranagar": (12.9784, 77.6408),
}

with st.sidebar:
    start_mode = st.radio(
        "How would you like to set your starting location?",
        ["Pick City & Locality", "Famous Hub Preset", "Custom Lat / Lon"],
    )

    cities = sorted(df["city"].unique().tolist())
    default_city_idx = cities.index("Kolkata") if "Kolkata" in cities else 0

    if start_mode == "Pick City & Locality":
        selected_city = st.selectbox("City", cities, index=default_city_idx)
        city_df = df[df["city"] == selected_city].copy()

        localities = ["<City Center (Median)>"] + sorted(city_df["locality"].unique().tolist())
        selected_locality = st.selectbox("Locality", localities)

        if selected_locality == "<City Center (Median)>":
            start_lat = float(city_df["lat"].median())
            start_lon = float(city_df["lon"].median())
        else:
            loc_df = city_df[city_df["locality"] == selected_locality]
            start_lat = float(loc_df["lat"].median())
            start_lon = float(loc_df["lon"].median())

    elif start_mode == "Famous Hub Preset":
        hub_name = st.selectbox("Hub Preset", list(HUB_PRESETS.keys()))
        start_lat, start_lon = HUB_PRESETS[hub_name]
        city_df = df.copy()

    else:
        start_lat = st.number_input("Starting Latitude", value=22.5280, format="%.6f")
        start_lon = st.number_input("Starting Longitude", value=88.3659, format="%.6f")
        city_df = df.copy()

    cuisine_set = set()
    for text in city_df["cuisines"]:
        for part in str(text).split(","):
            item = part.strip()
            if item and item.lower() != "not listed":
                cuisine_set.add(item)

    cuisine_choice = st.selectbox("Cuisine Filter", ["All"] + sorted(cuisine_set))
    radius_km = st.slider("Search Radius (km)", 0.5, 25.0, 4.0, 0.25)
    min_rating = st.slider("Minimum Rating", 0.0, 5.0, 3.8, 0.1)
    max_price = st.slider("Maximum Price Tier (1-4)", 1, 4, 4, 1)
    travel_mode = st.selectbox(
        "Google Maps Travel Mode",
        ["driving", "walking", "bicycling", "transit"],
    )
    rank_by = st.selectbox(
        "Rank Results By",
        [
            "Smart Score (Rating + Proximity)",
            "Nearest First",
            "Highest Rating",
            "Most Votes",
        ],
    )
    max_results = st.slider("Max Results", 1, 30, 10, 1)
    only_delivery = st.checkbox("Online Delivery Available Only")
    only_booking = st.checkbox("Table Booking Available Only")

work = city_df.copy()
work["distance_km"] = haversine_km(start_lat, start_lon, work["lat"], work["lon"])
work = work[work["distance_km"] <= radius_km]
work = work[work["rating"] >= min_rating]
work = work[work["price_tier"] <= max_price]

if cuisine_choice != "All":
    pattern = cuisine_choice.lower()
    work = work[
        work["cuisines"].str.lower().apply(
            lambda x: pattern in [c.strip() for c in x.split(",")]
        )
    ]

if only_delivery:
    work = work[work["online_delivery"]]

if only_booking:
    work = work[work["table_booking"]]

if not work.empty:
    work["smart_score"] = (
        work["rating"] * 1.4
        + work["votes"].clip(0, 3000) / 3000.0 * 0.8
        - work["distance_km"] * 0.35
    )

    if rank_by == "Smart Score (Rating + Proximity)":
        work = work.sort_values(
            by=["smart_score", "rating", "votes"],
            ascending=[False, False, False],
        )
    elif rank_by == "Nearest First":
        work = work.sort_values(by=["distance_km", "rating"], ascending=[True, False])
    elif rank_by == "Highest Rating":
        work = work.sort_values(by=["rating", "votes"], ascending=[False, False])
    else:
        work = work.sort_values(by=["votes", "rating"], ascending=[False, False])

results = work.head(max_results).reset_index(drop=True)

m = folium.Map(location=[start_lat, start_lon], zoom_start=13, tiles="OpenStreetMap")
folium.Marker(
    [start_lat, start_lon],
    tooltip="Starting Point",
    icon=folium.Icon(color="red", icon="home", prefix="fa"),
).add_to(m)

for idx, row in results.iterrows():
    folium.Marker(
        [row["lat"], row["lon"]],
        tooltip=f"#{idx + 1} · {row['name']} ({row['rating']:.1f})",
        popup=f"<b>{row['name']}</b><br>{row['cuisines']}<br>{row['distance_km']:.2f} km",
        icon=folium.Icon(color="green", icon="cutlery", prefix="fa"),
    ).add_to(m)

st_folium(m, width=None, height=420, returned_objects=[])

st.subheader("🍽️ Recommended Restaurants & Direct Google Maps Pathways")

if results.empty:
    st.info("No restaurants matched these filters. Try widening the radius or lowering the minimum rating.")
else:
    for idx, row in results.iterrows():
        mins = estimate_minutes(row["distance_km"], travel_mode)
        pin_query = quote_plus(f"{row['name']}, {row['address']}")
        pin_url = f"https://www.google.com/maps/search/?api=1&query={pin_query}"
        route_url = (
            f"https://www.google.com/maps/dir/?api=1"
            f"&origin={start_lat:.6f},{start_lon:.6f}"
            f"&destination={row['lat']:.6f},{row['lon']:.6f}"
            f"&travelmode={travel_mode}"
        )

        full_address = row["address"]
        if row["locality"].lower() not in full_address.lower():
            full_address = f"{full_address} | {row['locality']}, {row['city']}"

        st.markdown('<div class="rest-card">', unsafe_allow_html=True)
        col_left, col_mid, col_right = st.columns([2.5, 1.5, 1.2])

        with col_left:
            st.markdown(
                f"""
                <div class="rest-title">#{idx + 1} · {row['name']}</div>
                <div class="rest-muted">{full_address}</div>
                <div class="rest-line">🍴 <b>Cuisines:</b> {row['cuisines']}</div>
                """,
                unsafe_allow_html=True,
            )

        with col_mid:
            st.markdown(
                f"""
                <div class="rest-line">⭐ <b>{row['rating']:.1f} ({rating_label(row['rating'])})</b> · {row['votes']:,} votes</div>
                <div class="rest-line">📏 <b>{row['distance_km']:.2f} km</b> · ⏱️ ~{mins} min</div>
                <div class="rest-line">💲 <b>Tier {row['price_tier']}</b> · Cost for 2: {row['cost_for_two']:,} {row['currency']}</div>
                """,
                unsafe_allow_html=True,
            )

        with col_right:
            st.markdown(
                f"""
                <a class="btn-pin" href="{pin_url}" target="_blank">📍 Open Pin</a>
                <a class="btn-route" href="{route_url}" target="_blank">🧭 Pathway ({travel_mode})</a>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="app-footer">develop by ARNAB MAJEE</div>', unsafe_allow_html=True)