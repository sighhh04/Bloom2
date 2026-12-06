"""
Two Clocks — 1 · Climate clock: spring warming stripes.

Each bar is one spring (March–June average temperature). Bars are colored by how
much warmer (red) or cooler (blue) that spring was than the 1950–1979 average,
first per site and then averaged across the sites in the chosen region. The baseline
years themselves aren't drawn: the bars start in 1980.
The page covers the four eastern regions where most of the flower data is.

Run on its own with:   streamlit run pages/1_Climate_clock.py
Needs:                 pip install streamlit pandas numpy plotly
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline
import plotly.utils
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
import streamlit as st

# --------------------------------------------------------------------------
# Settings — change these to match your files
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_final_combined 2.csv"     # Name, Longitude, Latitude, Year, Month, tmin_F, tmean_F, tmax_F
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"       # USA-NPN download (which sites to show, and their state)
MAP_COMPONENT_DIR = Path(__file__).resolve().parent / "region_map"   # the map's HTML (index.html), next to this file
OUTLINES_JSON = DATA_DIR / "region_outlines.json"          # outer border of each region, as lists of [lon, lat] lines

SPRING_MONTHS = [3, 4, 5, 6]         # March, April, May, June
BASELINE_YEARS = (1950, 1979)        # each site's "normal" spring (30 years)
BASELINE_LABEL = f"{BASELINE_YEARS[0]}–{BASELINE_YEARS[1]}"   # used in every label on the page
SHOW_YEARS = (BASELINE_YEARS[1] + 1, 2025)   # the springs drawn as bars: everything after the baseline
SHOW_LABEL = f"{SHOW_YEARS[0]}–{SHOW_YEARS[1]}"
COLOR_LIMIT_F = 3.0                  # anomalies beyond ±3 °F get the darkest color
TREND_LIMIT_F = 0.8                  # map: trends beyond ±0.8 °F/decade get the darkest color
DOT_OUTLINE_WIDTH = 0.75             # map: slight gray outline on every dot
DOT_OUTLINE_COLOR = "#A9B2AD"        #      (the hovered dot gets the dark outline below instead)
DOT_SIZE = 10                        # map: dot size when one region is chosen
DOT_SIZE_ALL = 7                     # map: smaller dots for the "All regions" view, where sites crowd together
HOVER_OUTLINE = "#000000"            # map: outline of the dot under the mouse
HOVER_OUTLINE_WIDTH = 3
HOVER_SIZE = 14
MAP_HEIGHT = 720                     # map: height in pixels; taller than it is wide (about the height of the strips beside it)
STRIP_ROW_HEIGHT = 168               # "every region" chart: height of each region's row, title included
MAP_PADDING_DEG = 0.6                # map: margin (in degrees) around the region it opens on
MAX_ZOOM = 8                         # map: how far the user can zoom in, relative to the opening view
# (Zooming out stops when all four regions fill the map; see region_map/index.html.)

# Hover boxes: plain white with dark text, instead of taking the color of the bar or dot
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color="#16201B", size=13))
HIGHLIGHT_FILL = "#E2E8E4"            # map: fill for the selected region's states
HIGHLIGHT_LINE = "#3D4842"            # map: outline for the selected region's states
FAINT_OUTLINE = "#98A29C"             # map: thin outline around the regions that aren't selected
FAINT_OUTLINE_WIDTH = 1.2
LAND_COLOR = "#F5F6F3"                # map: fill for the states in the four regions
STATE_LINE_COLOR = "#C9D0CB"          # map: thin lines between states
OUTSIDE_LAND_COLOR = "#E9E8E1"        # map: land outside the four regions (other states, Canada, Mexico)
OCEAN_COLOR = "#D9E7F0"               # map: oceans and the Great Lakes

# The four NOAA NCEI U.S. climate regions with most of the flower data.
# Sites in any other state are left out of the page.
REGIONS = {
    "Upper Midwest": ["MN", "WI", "MI", "IA"],
    "Ohio Valley": ["IL", "IN", "OH", "KY", "TN", "WV", "MO"],
    "Northeast": ["ME", "NH", "VT", "NY", "MA", "RI", "CT", "NJ", "PA", "DE", "MD", "DC"],
    "Southeast": ["AL", "GA", "FL", "SC", "NC", "VA"],
}
ALL = "All regions"                  # label of the tab that shows all four regions
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}
MAP_STATES = [s for states in REGIONS.values() for s in states if s != "DC"]   # the states drawn on the map
# The other lower-48 states, drawn very faintly around the four regions so a wide map has context
LOWER_48 = ["AL", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "ID", "IL", "IN", "IA", "KS", "KY", "LA",
            "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND",
            "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"]
CONTEXT_STATES = [s for s in LOWER_48 if s not in MAP_STATES]

# State labels on the map: (name shown, longitude, latitude) at a spot inside each state.
# Small states get their abbreviation so the labels don't crowd each other.
STATE_LABELS = {
    "MN": ("Minnesota", -94.3, 46.3), "WI": ("Wisconsin", -89.8, 44.6), "MI": ("Michigan", -84.7, 43.4),
    "IA": ("Iowa", -93.5, 42.0), "IL": ("Illinois", -89.2, 40.0), "IN": ("Indiana", -86.3, 39.9),
    "OH": ("Ohio", -82.8, 40.3), "KY": ("Kentucky", -85.3, 37.5), "TN": ("Tennessee", -86.3, 35.85),
    "WV": ("W. Va.", -80.6, 38.6), "MO": ("Missouri", -92.5, 38.4), "ME": ("Maine", -69.2, 45.3),
    "NH": ("NH", -71.6, 43.6), "VT": ("VT", -72.7, 44.1), "NY": ("New York", -75.3, 42.9),
    "MA": ("MA", -71.9, 42.35), "RI": ("RI", -71.5, 41.65), "CT": ("CT", -72.7, 41.6),
    "NJ": ("NJ", -74.5, 40.1), "PA": ("Pennsylvania", -77.6, 40.9), "DE": ("DE", -75.5, 38.95),
    "MD": ("MD", -76.9, 39.2), "AL": ("Alabama", -86.8, 32.7), "GA": ("Georgia", -83.4, 32.6),
    "FL": ("Florida", -81.6, 28.3), "SC": ("S. Carolina", -80.9, 33.85), "NC": ("N. Carolina", -79.3, 35.55),
    "VA": ("Virginia", -78.7, 37.5),
}
SHOW_STATE_LABELS = True
STATE_LABEL_COLOR = "#2F3833"        # dark, so the names read clearly on top of the dots

# Diverging blue–gray–red scale (cool → neutral → warm)
COLORSCALE = [
    [0.000, "#1E4E8C"], [0.125, "#3B73B9"], [0.250, "#79A3D6"], [0.375, "#BBD0EA"],
    [0.500, "#ECECEA"],
    [0.625, "#F3C1A8"], [0.750, "#E68A60"], [0.875, "#C8541F"], [1.000, "#93320F"],
]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data
def load_spring_anomalies() -> pd.DataFrame:
    """One row per site and year: spring temperature and its difference from the site's baseline."""
    temps = pd.read_csv(TEMPERATURE_CSV)
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)  # "S63" -> 63

    # Spring = average of March through June; keep only years with all of those months
    spring = (
        temps[temps["Month"].isin(SPRING_MONTHS)]
        .groupby(["Site_ID", "Year"])["tmean_F"]
        .agg(["mean", "count"])
        .reset_index()
    )
    spring = spring[spring["count"] == len(SPRING_MONTHS)].rename(columns={"mean": "spring_F"})

    # Each site's own baseline, then the anomaly for every year
    in_base = spring["Year"].between(*BASELINE_YEARS)
    baseline = spring[in_base].groupby("Site_ID")["spring_F"].mean().rename("baseline_F")
    spring = spring.join(baseline, on="Site_ID")
    spring["anomaly_F"] = spring["spring_F"] - spring["baseline_F"]

    # Attach each site's state and region from the flower data
    sites = (
        pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "State"])
        .drop_duplicates("Site_ID")
    )
    spring = spring.merge(sites, on="Site_ID", how="inner")      # only sites in the flower file
    spring["Region"] = spring["State"].map(STATE_TO_REGION)
    spring = spring.dropna(subset=["Region", "anomaly_F"])         # only the four regions
    return spring[["Site_ID", "State", "Region", "Year", "spring_F", "anomaly_F"]].reset_index(drop=True)


@st.cache_data
def load_site_trends(spring: pd.DataFrame) -> pd.DataFrame:
    """One row per site: location, species observed there, and its spring warming trend."""
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Longitude", "Latitude"]).drop_duplicates("Name")
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)

    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "Common_Name"])
    species = (
        flowers.groupby("Site_ID")["Common_Name"]
        .agg(lambda names: ", ".join(sorted(set(names))))
        .rename("Species")
    )

    # Least-squares slope of spring temperature over the shown years, per site (°F per decade)
    spring = spring[spring["Year"].between(*SHOW_YEARS)]
    year_dev = spring["Year"] - spring.groupby("Site_ID")["Year"].transform("mean")
    temp_dev = spring["spring_F"] - spring.groupby("Site_ID")["spring_F"].transform("mean")
    trends = (
        (year_dev * temp_dev).groupby(spring["Site_ID"]).sum()
        / (year_dev ** 2).groupby(spring["Site_ID"]).sum()
        * 10
    ).rename("trend_F_per_decade")
    info = spring.drop_duplicates("Site_ID").set_index("Site_ID")[["State", "Region"]]
    return (
        temps.loc[temps["Site_ID"].isin(info.index), ["Site_ID", "Name", "Longitude", "Latitude"]]
        .join(info, on="Site_ID")
        .join(species, on="Site_ID")
        .join(trends, on="Site_ID")
    )


def signed(value: float, decimals: int = 1) -> str:
    """Format a temperature change with its sign: +1.2, -0.4, and plain 0.0 for no change."""
    rounded = round(value, decimals)
    return f"{0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def region_series(spring: pd.DataFrame, region: str) -> pd.DataFrame:
    """Average anomaly per shown year across the sites in a region (or all sites)."""
    subset = spring if region == ALL else spring[spring["Region"] == region]
    subset = subset[subset["Year"].between(*SHOW_YEARS)]
    return (
        subset.groupby("Year")
        .agg(anomaly_F=("anomaly_F", "mean"), n_sites=("Site_ID", "nunique"))
        .reset_index()
    )


def trend_per_decade(series: pd.DataFrame) -> float:
    """Least-squares slope of the anomaly over time, in °F per decade."""
    slope_per_year = np.polyfit(series["Year"], series["anomaly_F"], 1)[0]
    return slope_per_year * 10


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def stripes_figure(series: pd.DataFrame, region: str, label: str = "") -> go.Figure:
    years = series["Year"].tolist()
    anomalies = series["anomaly_F"].round(2).tolist()
    sites = series["n_sites"].tolist()

    fig = go.Figure(
        go.Heatmap(
            x=years,
            y=[region],
            z=[anomalies],
            customdata=[sites],
            text=[series["anomaly_F"].map(signed).tolist()],   # sign written out, e.g. "+1.2"
            colorscale=COLORSCALE,
            zmin=-COLOR_LIMIT_F,
            zmax=COLOR_LIMIT_F,
            zmid=0,
            xgap=0,
            showscale=True,
            colorbar=dict(
                title=dict(text=f"Change in °F vs {BASELINE_LABEL} average", side="top"),
                orientation="h", y=1.04, yanchor="bottom", x=1, xanchor="right",
                len=0.26, thickness=10,
                tickvals=[-3, -2, -1, 0, 1, 2, 3],
            ),
            hovertemplate=(
                "<b>Spring %{x}</b><br>"
                "%{text} °F vs " + BASELINE_LABEL + "<br>"
                "%{customdata} sites<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=238,
        margin=dict(l=24, r=24, t=78, b=30, autoexpand=False),
        hoverlabel=HOVER_LABEL,
        plot_bgcolor="white",
        xaxis=dict(
            tickvals=sorted(set(range(1990, years[-1] + 1, 10)) | {years[0], years[-1]}),
            ticks="outside", showgrid=False, fixedrange=True,
        ),
        yaxis=dict(visible=False, fixedrange=True),
    )
    # Label on the left, level with the color legend on the right
    fig.add_annotation(
        text=label, xref="paper", yref="paper", x=0, y=1.2,
        xanchor="left", yanchor="bottom", showarrow=False,
        font=dict(size=14, color="#16201B"),
    )
    return fig


def all_regions_figure(spring: pd.DataFrame, regions: list[str]) -> go.Figure:
    """Every region's stripes stacked in one column, sharing one color scale and one year axis."""
    titles = []
    for r in regions:
        n_sites = spring.loc[spring["Region"] == r, "Site_ID"].nunique()
        titles.append(f"<b>{r}</b>  {trend_per_decade(region_series(spring, r)):+.2f} °F/decade · {n_sites} sites")
    fig = make_subplots(
        rows=len(regions), cols=1, subplot_titles=titles, shared_xaxes=True,
        vertical_spacing=0.32 / len(regions),
    )
    for i, r in enumerate(regions):
        series = region_series(spring, r)
        fig.add_trace(
            go.Heatmap(
                x=series["Year"], y=[r], z=[series["anomaly_F"].round(2)],
                text=[series["anomaly_F"].map(signed)],   # e.g. "+1.2" / "-0.4", with the sign written out
                colorscale=COLORSCALE, zmin=-COLOR_LIMIT_F, zmax=COLOR_LIMIT_F, zmid=0,
                showscale=False,
                hovertemplate="<b>" + r + ", spring %{x}</b><br>%{text} °F vs " + BASELINE_LABEL + "<extra></extra>",
            ),
            row=i + 1, col=1,
        )
    # Titles sit at the left edge, just above each strip
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=13), x=0, xanchor="left")
    # Years are labeled once, under the bottom strip
    years = region_series(spring, ALL)["Year"]
    fig.update_xaxes(showticklabels=False, ticks="", showgrid=False, fixedrange=True)
    fig.update_xaxes(
        showticklabels=True, ticks="outside",
        tickvals=sorted(set(range(1990, int(years.max()) + 1, 10)) | {int(years.min()), int(years.max())}),
        row=len(regions), col=1,
    )
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(
        height=STRIP_ROW_HEIGHT * len(regions) + 30,
        margin=dict(l=16, r=16, t=26, b=30), plot_bgcolor="white", hoverlabel=HOVER_LABEL,
    )
    return fig


@st.cache_data
def load_region_outlines() -> dict:
    """Outer border of each region (internal state lines removed), precomputed from U.S. state shapes."""
    with open(OUTLINES_JSON) as f:
        return json.load(f)


def map_view(region: str) -> dict:
    """Opening view of the map: a box around the chosen region (or all four regions).

    The box comes from the region outlines, plus a little padding. The map opens with that
    box filling the frame; from there the user can zoom and pan freely.
    """
    outlines = load_region_outlines()
    names = list(REGIONS) if region == ALL else [region]
    lons = [pt[0] for name in names for line in outlines.get(name, []) for pt in line]
    lats = [pt[1] for name in names for line in outlines.get(name, []) for pt in line]
    lon_range = [min(lons) - MAP_PADDING_DEG, max(lons) + MAP_PADDING_DEG]
    lat_range = [min(lats) - MAP_PADDING_DEG, max(lats) + MAP_PADDING_DEG]
    center_lon, center_lat = sum(lon_range) / 2, sum(lat_range) / 2
    return dict(
        lonaxis=dict(range=lon_range), lataxis=dict(range=lat_range),
        center=dict(lon=center_lon, lat=center_lat),
        projection=dict(
            type="albers", parallels=[lat_range[0] + 0.25 * (lat_range[1] - lat_range[0]),
                                      lat_range[0] + 0.75 * (lat_range[1] - lat_range[0])],
            rotation=dict(lon=center_lon), scale=1, maxscale=MAX_ZOOM,
        ),
    )


def site_map_figure(site_trends: pd.DataFrame, region: str) -> go.Figure:
    """Each site colored by its spring warming trend; sites outside the chosen region are faded."""
    in_region = (site_trends["Region"] == region) if region != ALL else pd.Series(True, index=site_trends.index)
    fig = go.Figure()

    # Context: the states outside the four regions, in the same muted color as the rest of the land
    fig.add_trace(
        go.Choropleth(
            locations=CONTEXT_STATES, locationmode="USA-states", z=[0] * len(CONTEXT_STATES),
            colorscale=[[0, OUTSIDE_LAND_COLOR], [1, OUTSIDE_LAND_COLOR]], showscale=False,
            marker_line_color="#D6D5CD", marker_line_width=0.5,
            hoverinfo="skip",
        )
    )
    # Base map: the states in the four regions
    fig.add_trace(
        go.Choropleth(
            locations=MAP_STATES, locationmode="USA-states", z=[0] * len(MAP_STATES),
            colorscale=[[0, LAND_COLOR], [1, LAND_COLOR]], showscale=False,
            marker_line_color=STATE_LINE_COLOR, marker_line_width=0.5,
            hoverinfo="skip",
        )
    )
    # A faint outline around each region that isn't selected (all four on "All regions")
    for other in REGIONS:
        if other == region:
            continue
        lons, lats = [], []
        for line in load_region_outlines().get(other, []):
            lons += [pt[0] for pt in line] + [None]
            lats += [pt[1] for pt in line] + [None]
        fig.add_trace(
            go.Scattergeo(
                lon=lons, lat=lats, mode="lines",
                line=dict(width=FAINT_OUTLINE_WIDTH, color=FAINT_OUTLINE),
                hoverinfo="skip", showlegend=False,
            )
        )

    # Shade the selected region's states (thin borders), then draw the region's outer edge in bold
    if region != ALL:
        states = REGIONS[region]
        fig.add_trace(
            go.Choropleth(
                locations=states, locationmode="USA-states",
                z=[1] * len(states),
                colorscale=[[0, HIGHLIGHT_FILL], [1, HIGHLIGHT_FILL]], showscale=False,
                marker_line_color="#C9D0CB", marker_line_width=0.5,
                hoverinfo="skip",
            )
        )
        lons, lats = [], []
        for line in load_region_outlines().get(region, []):
            lons += [pt[0] for pt in line] + [None]   # None breaks the line between pieces
            lats += [pt[1] for pt in line] + [None]
        fig.add_trace(
            go.Scattergeo(
                lon=lons, lat=lats, mode="lines",
                line=dict(width=2.5, color=HIGHLIGHT_LINE),
                hoverinfo="skip", showlegend=False,
            )
        )
    for selected, opacity in [(False, 0.18), (True, 0.95)]:
        d = site_trends[in_region == selected].sort_values("trend_F_per_decade", ascending=False)  # cooling sites drawn on top
        if d.empty:
            continue
        fig.add_trace(
            go.Scattergeo(
                lon=d["Longitude"].tolist(), lat=d["Latitude"].tolist(),   # plain lists, so the hover script can index them
                mode="markers",
                marker=dict(
                    size=DOT_SIZE_ALL if region == ALL else DOT_SIZE,
                    color=d["trend_F_per_decade"].tolist(), opacity=opacity,
                    colorscale=COLORSCALE, cmin=-TREND_LIMIT_F, cmax=TREND_LIMIT_F, cmid=0,
                    line=dict(width=DOT_OUTLINE_WIDTH, color=DOT_OUTLINE_COLOR),
                    showscale=selected,
                    colorbar=dict(
                        title=dict(text="Change in °F per decade", side="right"),
                        orientation="h", y=-0.02, yanchor="top", len=0.6, thickness=10,
                    ),
                ),
                customdata=np.stack([d["Name"], d["State"], d["Region"].fillna("—"), d["Species"].fillna("—"),
                                     d["trend_F_per_decade"].map("{:+.4f}".format)], axis=-1).tolist(),
                hovertemplate=(
                    "<b>Site %{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]})<br>"
                    "Spring trend: %{customdata[4]} °F per decade<br>"
                    "Species: %{customdata[3]}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    # State names, drawn on top of the dots so they stay readable (they ignore the mouse,
    # so hovering still reaches the dots underneath)
    if SHOW_STATE_LABELS:
        codes = [c for c in MAP_STATES if c in STATE_LABELS]
        fig.add_trace(
            go.Scattergeo(
                lon=[STATE_LABELS[c][1] for c in codes], lat=[STATE_LABELS[c][2] for c in codes],
                text=[f"<b>{STATE_LABELS[c][0]}</b>" for c in codes], mode="text",
                textfont=dict(size=11, color=STATE_LABEL_COLOR),
                textposition="middle center",
                hoverinfo="skip", showlegend=False,
            )
        )
    fig.update_geos(
        # A conic (Albers) projection that opens on a box around the chosen region (see
        # map_view). "north america" scope is used because scope="usa" only works with the
        # "albers usa" projection, which can't zoom in this far. Land, ocean and lakes come
        # from the built-in map; the states are drawn on top by the traces above.
        scope="north america",
        showland=True, landcolor=OUTSIDE_LAND_COLOR,
        showocean=True, oceancolor=OCEAN_COLOR,
        showlakes=True, lakecolor=OCEAN_COLOR,
        showcountries=True, countrycolor="#D6D5CD", countrywidth=0.6,
        showcoastlines=True, coastlinecolor="#C3CDD3", coastlinewidth=0.5,
        showsubunits=False, showframe=False, bgcolor=OCEAN_COLOR,
        **map_view(region),
    )
    fig.update_layout(height=MAP_HEIGHT, margin=dict(l=0, r=0, t=0, b=40), dragmode="pan", hoverlabel=HOVER_LABEL)
    return fig


# The map is a small Streamlit component: region_map/index.html draws it with plotly.js
# (zooming, the hover outline and the zoom-out limit live there). Unlike a plain HTML
# block, it keeps the user's zoom when the page reruns for other reasons.
_region_map = components.declare_component("region_map", path=str(MAP_COMPONENT_DIR))


def show_region_map(fig: go.Figure) -> None:
    """Draw the map."""
    all_view = map_view(ALL)
    _region_map(
        fig=json.dumps(fig.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder),
        all_box=dict(lon=all_view["lonaxis"]["range"], lat=all_view["lataxis"]["range"]),
        height=MAP_HEIGHT,
        plotly_url=f"https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}.min.js",
        hover_outline=dict(color=HOVER_OUTLINE, width=HOVER_OUTLINE_WIDTH, grow=HOVER_SIZE / DOT_SIZE),
        key="region_map", default=None,
    )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Climate clock", layout="wide")

st.caption("STEP 1 · THE CLIMATE CLOCK")
st.title("Is spring actually warming here?")
st.write(
    "Each bar is one spring's average temperature (March–June), compared with the "
    f"{BASELINE_LABEL} average at the same sites: blue is cooler, red is warmer. "
    f"The bars start in {SHOW_YEARS[0]}, after the baseline years. "
    f"It covers the {len(REGIONS)} eastern regions where most of our flower sites are: "
    + ", ".join(REGIONS) + "."
)

spring = load_spring_anomalies()

# The stripes (with their color legend on top) come first on the page, the region
# buttons below them. Streamlit runs top to bottom, so we reserve a slot for the
# stripes now and fill it once the buttons have told us which region is chosen.
stripes_slot = st.container()

# Region buttons: only regions that have sites, plus "All regions"
present = [r for r in REGIONS if r in set(spring["Region"].dropna())]
options = [ALL] + present


def _fall_back_to_all() -> None:
    """If the user clicks the selected tab again (unselecting it), select "All regions"."""
    if st.session_state.get("region") is None:
        st.session_state["region"] = ALL


if "region" not in st.session_state:        # start on "All regions"
    st.session_state["region"] = ALL

st.markdown(
    """
    <style>
    .st-key-region [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

if hasattr(st, "segmented_control"):
    region = st.segmented_control(
        "**Region**", options, key="region", on_change=_fall_back_to_all
    ) or ALL
else:
    region = st.radio("**Region**", options, horizontal=True, key="region")

series = region_series(spring, region)
trend = trend_per_decade(series)
n_sites = spring.loc[spring["Region"] == region, "Site_ID"].nunique() if region != ALL else spring["Site_ID"].nunique()

with stripes_slot:
    label = f"<b>{region} · trend {trend:+.2f} °F per decade since {SHOW_YEARS[0]}</b> · {n_sites} sites"
    st.plotly_chart(stripes_figure(series, region, label), use_container_width=True, config={"displayModeBar": False})

# ---- Every region side by side, and the map --------------------------------
left, right = st.columns(2, gap="large")          # equal widths; the map is taller than it is wide

with left:
    st.subheader("Every region side by side")
    st.plotly_chart(all_regions_figure(spring, present), use_container_width=True, config={"displayModeBar": False})
    st.caption(f"{SHOW_LABEL}. Blue springs were cooler than the {BASELINE_LABEL} average, red springs warmer.")

with right:
    st.subheader("Warming trend at each site" + ("" if region == ALL else f" · {region}"))
    site_trends = load_site_trends(spring)
    show_region_map(site_map_figure(site_trends, region))
    st.caption(
        f"Spring (March–June) trend {series['Year'].min()}–{series['Year'].max()} at each of "
        f"{len(site_trends)} sites. Hover over a dot for details. Scroll or use + / − to zoom, "
        "drag to move the map, and the reset button to go back."
    )