"""Geospatial cleaning, feature engineering, clustering, and Google Maps pathway utilities."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import folium
from folium.plugins import Fullscreen, HeatMap, MarkerCluster, MiniMap
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088

COUNTRY_MAP: dict[int, str] = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States",
}

CITY_FIXES: dict[str, str] = {
    "Bras_lia": "Brasília",
    "So Paulo": "São Paulo",
    "stanbul": "İstanbul",
}

CURRENCY_FIXES: dict[str, str] = {
    "Pounds()": "Pounds(£)",
}

RATING_COLOR_HEX: dict[str, str] = {
    "Dark Green": "#1b5e20",
    "Green": "#2e7d32",
    "Yellow": "#f9a825",
    "Orange": "#ef6c00",
    "Red": "#c62828",
    "White": "#607d8b",
}

FOLIUM_ICON_COLOR: dict[str, str] = {
    "Dark Green": "darkgreen",
    "Green": "green",
    "Yellow": "orange",
    "Orange": "lightred",
    "Red": "red",
    "White": "gray",
}

TRAVEL_SPEED_KMH: dict[str, float] = {
    "driving": 28.0,
    "walking": 4.8,
    "bicycling": 15.0,
    "transit": 22.0,
}


def load_and_clean_data(
    csv_path: str | Path = "restaurant_clean.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load restaurant dataset, normalize text encodings, and audit geospatial coordinates.

    Returns:
        full_df: All records with normalized fields and coordinate validity flags.
        geo_df: Spatially valid records (excluding (0, 0) and extreme city-median outliers).
        audit: Dictionary summarizing coordinate audit counts.
    """
    df = pd.read_csv(csv_path)
    df["Country"] = df["Country Code"].map(COUNTRY_MAP).fillna("Unknown")
    df["City_Clean"] = df["City"].replace(CITY_FIXES)
    df["Currency_Clean"] = df["Currency"].replace(CURRENCY_FIXES)

    df["Cuisines"] = df["Cuisines"].fillna("Unknown").astype(str)
    df["Primary_Cuisine"] = df["Cuisines"].str.split(",").str[0].str.strip()
    df["Cuisine_Count"] = df["Cuisines"].apply(
        lambda x: 0 if x == "Unknown" else len([c for c in x.split(",") if c.strip()])
    )
    df["Is_Rated"] = df["Aggregate rating"] > 0
    df["Has_Table_Booking_Bin"] = (df["Has Table booking"] == "Yes").astype(int)
    df["Has_Online_Delivery_Bin"] = (df["Has Online delivery"] == "Yes").astype(int)

    nonzero_mask = (df["Latitude"] != 0.0) & (df["Longitude"] != 0.0)
    nonzero_df = df.loc[nonzero_mask].copy()
    city_medians = nonzero_df.groupby("City_Clean")[["Latitude", "Longitude"]].transform(
        "median"
    )
    dist_deg = np.sqrt(
        (nonzero_df["Latitude"] - city_medians["Latitude"]) ** 2
        + (nonzero_df["Longitude"] - city_medians["Longitude"]) ** 2
    )
    df["Coord_Dist_From_City_Deg"] = np.nan
    df.loc[nonzero_mask, "Coord_Dist_From_City_Deg"] = dist_deg

    outlier_mask = nonzero_mask & (df["Coord_Dist_From_City_Deg"] > 10.0)
    df["Has_Valid_Coords"] = nonzero_mask & (~outlier_mask)

    geo_df = df.loc[df["Has_Valid_Coords"]].copy().reset_index(drop=True)

    audit = {
        "total_rows": int(len(df)),
        "zero_coord_rows": int((~nonzero_mask).sum()),
        "spatial_outlier_rows": int(outlier_mask.sum()),
        "valid_geo_rows": int(len(geo_df)),
        "total_countries": int(df["Country"].nunique()),
        "total_cities": int(df["City_Clean"].nunique()),
        "total_localities": int(df["Locality"].nunique()),
        "valid_localities": int(geo_df["Locality"].nunique()),
    }
    return df, geo_df, audit


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Compute vectorized great-circle distance in kilometers."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def engineer_spatial_features(
    geo_df: pd.DataFrame,
    dbscan_eps_km: float = 1.5,
    dbscan_min_samples: int = 15,
) -> pd.DataFrame:
    """Add Haversine neighborhood density, spatial lag statistics, and DBSCAN hotspot IDs."""
    out = geo_df.copy()
    coords_rad = np.radians(out[["Latitude", "Longitude"]].to_numpy())
    tree = BallTree(coords_rad, metric="haversine")

    # Distance to nearest neighbor (k=2 because index 0 is self)
    dists_rad, _ = tree.query(coords_rad, k=2)
    out["Nearest_Neighbor_km"] = dists_rad[:, 1] * EARTH_RADIUS_KM

    # Neighborhood counts within 0.5 km, 1 km, and 3 km (excluding self)
    for label, radius_km in [("500m", 0.5), ("1km", 1.0), ("3km", 3.0)]:
        counts = tree.query_radius(
            coords_rad, r=radius_km / EARTH_RADIUS_KM, count_only=True
        )
        out[f"Neighbors_{label}"] = np.maximum(counts - 1, 0)

    # Distance to city median center
    city_centers = out.groupby("City_Clean")[["Latitude", "Longitude"]].transform("median")
    out["Dist_To_City_Center_km"] = haversine_km(
        out["Latitude"].to_numpy(),
        out["Longitude"].to_numpy(),
        city_centers["Latitude"].to_numpy(),
        city_centers["Longitude"].to_numpy(),
    )

    # Leave-one-out local spatial averages within 1 km
    neighbors_1km_idx = tree.query_radius(coords_rad, r=1.0 / EARTH_RADIUS_KM)
    prices = out["Price range"].to_numpy(dtype=float)
    ratings = out["Aggregate rating"].to_numpy(dtype=float)
    is_rated = out["Is_Rated"].to_numpy(dtype=bool)

    city_price_mean = out.groupby("City_Clean")["Price range"].transform("mean").to_numpy()
    rated_city_means = (
        out.loc[out["Is_Rated"]].groupby("City_Clean")["Aggregate rating"].mean()
    )
    global_rated_mean = float(out.loc[out["Is_Rated"], "Aggregate rating"].mean())
    city_rated_fallback = (
        out["City_Clean"].map(rated_city_means).fillna(global_rated_mean).to_numpy()
    )

    local_avg_price = np.empty(len(out), dtype=float)
    local_avg_rating = np.empty(len(out), dtype=float)
    local_rated_ratio = np.empty(len(out), dtype=float)

    for i, idxs in enumerate(neighbors_1km_idx):
        other = idxs[idxs != i]
        if len(other) == 0:
            local_avg_price[i] = city_price_mean[i]
            local_avg_rating[i] = city_rated_fallback[i]
            local_rated_ratio[i] = 0.0
        else:
            local_avg_price[i] = float(prices[other].mean())
            rated_other = other[is_rated[other]]
            local_rated_ratio[i] = float(len(rated_other) / len(other))
            local_avg_rating[i] = (
                float(ratings[rated_other].mean())
                if len(rated_other) > 0
                else city_rated_fallback[i]
            )

    out["Local_Avg_Price_1km"] = local_avg_price
    out["Local_Avg_Rating_1km"] = local_avg_rating
    out["Local_Rated_Ratio_1km"] = local_rated_ratio

    # DBSCAN spatial hotspot clustering
    db = DBSCAN(
        eps=dbscan_eps_km / EARTH_RADIUS_KM,
        min_samples=dbscan_min_samples,
        metric="haversine",
    )
    out["Spatial_Cluster_ID"] = db.fit_predict(coords_rad)
    return out


def google_maps_pin_url(lat: float, lon: float) -> str:
    """Return a Google Maps URL pointing directly to the exact latitude/longitude pin."""
    return f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}"


def google_maps_directions_url(
    dest_lat: float,
    dest_lon: float,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    travel_mode: str = "driving",
) -> str:
    """Return a Google Maps Directions URL so users can immediately navigate the pathway."""
    mode = travel_mode if travel_mode in TRAVEL_SPEED_KMH else "driving"
    params: dict[str, str] = {
        "api": "1",
        "destination": f"{dest_lat:.6f},{dest_lon:.6f}",
        "travelmode": mode,
    }
    if origin_lat is not None and origin_lon is not None:
        params["origin"] = f"{origin_lat:.6f},{origin_lon:.6f}"
    return f"https://www.google.com/maps/dir/?{urlencode(params)}"


def order_waypoints_nearest_neighbor(
    start_lat: float,
    start_lon: float,
    points: list[tuple[float, float]],
) -> list[int]:
    """Order point indices greedily by nearest Haversine neighbor for a clean pathway."""
    remaining = list(range(len(points)))
    ordered: list[int] = []
    cur_lat, cur_lon = start_lat, start_lon
    while remaining:
        best_idx = min(
            remaining,
            key=lambda idx: float(
                haversine_km(cur_lat, cur_lon, points[idx][0], points[idx][1])
            ),
        )
        ordered.append(best_idx)
        cur_lat, cur_lon = points[best_idx]
        remaining.remove(best_idx)
    return ordered


def google_maps_trail_url(
    stops_latlon: list[tuple[float, float]],
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    travel_mode: str = "driving",
) -> str | None:
    """Return a multi-stop Google Maps pathway URL connecting up to 9 stops."""
    if not stops_latlon:
        return None
    stops = stops_latlon[:9]
    mode = travel_mode if travel_mode in TRAVEL_SPEED_KMH else "driving"
    if len(stops) == 1:
        return google_maps_directions_url(
            stops[0][0], stops[0][1], origin_lat, origin_lon, travel_mode=mode
        )
    dest_lat, dest_lon = stops[-1]
    waypoints = stops[:-1]
    params: dict[str, str] = {
        "api": "1",
        "destination": f"{dest_lat:.6f},{dest_lon:.6f}",
        "waypoints": "|".join(f"{lat:.6f},{lon:.6f}" for lat, lon in waypoints),
        "travelmode": mode,
    }
    if origin_lat is not None and origin_lon is not None:
        params["origin"] = f"{origin_lat:.6f},{origin_lon:.6f}"
    return f"https://www.google.com/maps/dir/?{urlencode(params)}"


def find_nearby_restaurants(
    geo_df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    radius_km: float = 5.0,
    cuisine: str | None = None,
    min_rating: float = 0.0,
    max_price: int = 4,
    only_online_delivery: bool = False,
    only_table_booking: bool = False,
    travel_mode: str = "driving",
    top_n: int = 10,
    sort_by: str = "smart_score",
) -> tuple[pd.DataFrame, str | None]:
    """Find matching nearby restaurants with distance, ETA, and Google Maps pathway URLs."""
    work = geo_df.copy()
    work["Distance_km"] = haversine_km(
        origin_lat, origin_lon, work["Latitude"].to_numpy(), work["Longitude"].to_numpy()
    )
    mask = (
        (work["Distance_km"] <= radius_km)
        & (work["Aggregate rating"] >= min_rating)
        & (work["Price range"] <= max_price)
    )
    if cuisine and cuisine.strip().lower() != "all":
        mask &= work["Cuisines"].str.contains(cuisine.strip(), case=False, na=False)
    if only_online_delivery:
        mask &= work["Has Online delivery"] == "Yes"
    if only_table_booking:
        mask &= work["Has Table booking"] == "Yes"

    results = work.loc[mask].copy()
    if results.empty:
        return results, None

    speed = TRAVEL_SPEED_KMH.get(travel_mode, 28.0)
    results["Est_Travel_Min"] = np.round((results["Distance_km"] / speed) * 60.0, 1)

    # Smart composite score: balances rating, vote confidence, and proximity
    vote_confidence = np.log1p(results["Votes"]) / np.log1p(max(results["Votes"].max(), 1))
    proximity_score = 1.0 - (results["Distance_km"] / max(radius_km, 0.1))
    results["Smart_Score"] = (
        0.55 * (results["Aggregate rating"] / 5.0)
        + 0.25 * proximity_score
        + 0.20 * vote_confidence
    )

    if sort_by == "distance":
        results = results.sort_values(["Distance_km", "Aggregate rating"], ascending=[True, False])
    elif sort_by == "rating":
        results = results.sort_values(["Aggregate rating", "Votes", "Distance_km"], ascending=[False, False, True])
    else:
        results = results.sort_values("Smart_Score", ascending=False)

    results = results.head(top_n).copy().reset_index(drop=True)
    results["GMaps_Pin_URL"] = [
        google_maps_pin_url(lat, lon)
        for lat, lon in zip(results["Latitude"], results["Longitude"])
    ]
    results["GMaps_Directions_URL"] = [
        google_maps_directions_url(
            lat, lon, origin_lat, origin_lon, travel_mode=travel_mode
        )
        for lat, lon in zip(results["Latitude"], results["Longitude"])
    ]

    stops = list(zip(results["Latitude"].head(5), results["Longitude"].head(5)))
    order = order_waypoints_nearest_neighbor(origin_lat, origin_lon, stops)
    ordered_stops = [stops[i] for i in order]
    trail_url = google_maps_trail_url(
        ordered_stops, origin_lat, origin_lon, travel_mode=travel_mode
    )
    return results, trail_url


def _popup_html(row: pd.Series, origin_lat: float | None = None, origin_lon: float | None = None) -> str:
    """Create a rich HTML popup with Google Maps pin and pathway buttons."""
    name = escape(str(row["Restaurant Name"]))
    locality = escape(str(row["Locality"]))
    city = escape(str(row["City_Clean"]))
    cuisines = escape(str(row["Cuisines"]))
    rating = row["Aggregate rating"]
    rating_text = escape(str(row["Rating text"]))
    votes = int(row["Votes"])
    price = int(row["Price range"])
    cost = int(row["Average Cost for two"])
    currency = escape(str(row["Currency_Clean"]))
    badge_color = RATING_COLOR_HEX.get(str(row["Rating color"]), "#455a64")

    pin_url = google_maps_pin_url(float(row["Latitude"]), float(row["Longitude"]))
    dir_url = google_maps_directions_url(
        float(row["Latitude"]),
        float(row["Longitude"]),
        origin_lat=origin_lat,
        origin_lon=origin_lon,
    )
    dist_line = ""
    if "Distance_km" in row and pd.notna(row["Distance_km"]):
        dist_line = (
            f"<div><b>Distance:</b> {row['Distance_km']:.2f} km "
            f"(~{row.get('Est_Travel_Min', 0):.0f} min)</div>"
        )

    return f"""
    <div style="font-family: 'Segoe UI', Arial, sans-serif; width: 270px; font-size: 12.5px; line-height: 1.45;">
      <div style="font-size: 14px; font-weight: 700; color: #1a202c; margin-bottom: 4px;">{name}</div>
      <div style="color: #4a5568; margin-bottom: 6px;">{locality}, {city}</div>
      <div style="margin-bottom: 6px;">
        <span style="background:{badge_color}; color:#fff; padding:2px 7px; border-radius:4px; font-weight:600;">
          ★ {rating:.1f} ({rating_text})
        </span>
        <span style="color:#4a5568; margin-left:6px;">{votes:,} votes</span>
      </div>
      <div><b>Cuisines:</b> {cuisines}</div>
      <div><b>Price Tier:</b> {'$' * price} &nbsp;|&nbsp; <b>Cost for 2:</b> {cost:,} {currency}</div>
      {dist_line}
      <div style="margin-top: 9px; display: flex; gap: 6px;">
        <a href="{pin_url}" target="_blank" rel="noopener noreferrer"
           style="flex:1; text-align:center; background:#1a73e8; color:#fff; text-decoration:none;
                  padding:6px 8px; border-radius:5px; font-weight:600; font-size:11.5px;">
          📍 Google Maps
        </a>
        <a href="{dir_url}" target="_blank" rel="noopener noreferrer"
           style="flex:1; text-align:center; background:#0f9d58; color:#fff; text-decoration:none;
                  padding:6px 8px; border-radius:5px; font-weight:600; font-size:11.5px;">
          🧭 Pathway
        </a>
      </div>
    </div>
    """


def build_folium_cluster_map(
    geo_df: pd.DataFrame,
    output_html: str | Path | None = None,
    center: tuple[float, float] = (20.0, 20.0),
    zoom_start: int = 2,
    include_heatmap: bool = True,
) -> folium.Map:
    """Build an interactive Folium map with MarkerCluster, HeatMap, and Google Maps popups."""
    fmap = folium.Map(
        location=list(center),
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    cluster_group = folium.FeatureGroup(name="Restaurants (Clustered)", show=True)
    marker_cluster = MarkerCluster(name="Restaurant Clusters").add_to(cluster_group)

    for _, row in geo_df.iterrows():
        icon_color = FOLIUM_ICON_COLOR.get(str(row["Rating color"]), "blue")
        folium.Marker(
            location=[float(row["Latitude"]), float(row["Longitude"])],
            tooltip=f"{row['Restaurant Name']} ({row['Aggregate rating']:.1f}★)",
            popup=folium.Popup(_popup_html(row), max_width=300),
            icon=folium.Icon(color=icon_color, icon="cutlery", prefix="fa"),
        ).add_to(marker_cluster)

    cluster_group.add_to(fmap)

    if include_heatmap and len(geo_df) > 0:
        heat_data = geo_df[["Latitude", "Longitude"]].values.tolist()
        heat_layer = folium.FeatureGroup(name="Density Heatmap", show=False)
        HeatMap(heat_data, radius=12, blur=16, min_opacity=0.35).add_to(heat_layer)
        heat_layer.add_to(fmap)

    Fullscreen().add_to(fmap)
    MiniMap(toggle_display=True).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    if output_html is not None:
        fmap.save(str(output_html))
    return fmap


def build_pathway_map(
    results_df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    origin_label: str = "Your Starting Location",
    output_html: str | Path | None = None,
) -> folium.Map:
    """Build an interactive Folium map showing origin, nearby restaurants, and pathway lines."""
    fmap = folium.Map(
        location=[origin_lat, origin_lon],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.Marker(
        location=[origin_lat, origin_lon],
        tooltip=origin_label,
        popup=folium.Popup(
            f"<b>{escape(origin_label)}</b><br>"
            f"({origin_lat:.5f}, {origin_lon:.5f})<br>"
            f"<a href='{google_maps_pin_url(origin_lat, origin_lon)}' target='_blank'>Open Origin in Google Maps</a>",
            max_width=240,
        ),
        icon=folium.Icon(color="blue", icon="street-view", prefix="fa"),
    ).add_to(fmap)

    if results_df.empty:
        if output_html is not None:
            fmap.save(str(output_html))
        return fmap

    # Draw straight-line pathway vectors to each recommended destination
    for idx, row in results_df.iterrows():
        dest_lat, dest_lon = float(row["Latitude"]), float(row["Longitude"])
        icon_color = FOLIUM_ICON_COLOR.get(str(row["Rating color"]), "green")
        folium.PolyLine(
            locations=[[origin_lat, origin_lon], [dest_lat, dest_lon]],
            color="#1a73e8",
            weight=2.5,
            opacity=0.65,
            dash_array="6, 6",
            tooltip=f"Pathway #{idx + 1} to {row['Restaurant Name']} ({row['Distance_km']:.2f} km)",
        ).add_to(fmap)
        folium.Marker(
            location=[dest_lat, dest_lon],
            tooltip=f"#{idx + 1}: {row['Restaurant Name']} ({row['Aggregate rating']:.1f}★, {row['Distance_km']:.2f} km)",
            popup=folium.Popup(
                _popup_html(row, origin_lat=origin_lat, origin_lon=origin_lon),
                max_width=300,
            ),
            icon=folium.Icon(color=icon_color, icon="cutlery", prefix="fa"),
        ).add_to(fmap)

    # Also draw nearest-neighbor multi-stop trail connecting top 5
    top5 = results_df.head(5)
    stops = list(zip(top5["Latitude"], top5["Longitude"]))
    order = order_waypoints_nearest_neighbor(origin_lat, origin_lon, stops)
    trail_coords = [[origin_lat, origin_lon]] + [
        [float(stops[i][0]), float(stops[i][1])] for i in order
    ]
    folium.PolyLine(
        locations=trail_coords,
        color="#0f9d58",
        weight=4,
        opacity=0.85,
        tooltip="Suggested Multi-Stop Culinary Pathway (Top 5)",
    ).add_to(fmap)

    Fullscreen().add_to(fmap)
    if output_html is not None:
        fmap.save(str(output_html))
    return fmap
