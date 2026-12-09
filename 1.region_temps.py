"""
Two Clocks — 1 · Spring warming.

Each bar is one spring (March–June average temperature). Bars are colored by how
much warmer (red) or cooler (blue) that spring was than the 1950–1979 average,
first per site and then averaged across the sites in the chosen region. The baseline
years themselves aren't drawn: the bars start in 1980.
The page covers the four eastern regions where most of the flower data is.

Part of the Two Clocks site: start it with   streamlit run app.py
Needs:                 pip install streamlit pandas numpy plotly
"""

from __future__ import annotations

import json
import sys
import types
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

# The species in the project. Sites are shown only if one of these was observed there, and
# the map's hover box lists only these (keys must match Common_Name in the flower file).
SPECIES = {
    "common lilac": "Common lilac",
    "red maple": "Red maple",
    "flowering dogwood": "Flowering dogwood",
    "eastern redbud": "Eastern redbud",
    "northern red oak": "Northern red oak",
    "black cherry": "Black cherry",
    "forsythia": "Forsythia",
    "silver maple": "Silver maple",
    "American beech": "American beech",
}

SPRING_MONTHS = [3, 4, 5, 6]         # March, April, May, June
BASELINE_YEARS = (1950, 1979)        # each site's "normal" spring (30 years)
BASELINE_LABEL = f"{BASELINE_YEARS[0]}–{BASELINE_YEARS[1]}"   # used in every label on the page
SHOW_YEARS = (BASELINE_YEARS[1] + 1, 2025)   # the springs drawn as bars: everything after the baseline
SHOW_LABEL = f"{SHOW_YEARS[0]}–{SHOW_YEARS[1]}"
FLOWER_YEARS = (2009, 2025)          # the years with flower records: ΔT compares these springs with the baseline
FLOWER_LABEL = f"{FLOWER_YEARS[0]}–{FLOWER_YEARS[1]}"
MIN_FLOWER_YEARS = 10                # a site needs this many springs in FLOWER_YEARS to count toward ΔT
NEXT_PAGE = "2.plant_sensitivity.py"       # the "next" link at the bottom of the page (file name, in this folder)
# Choices shared by all three pages. Streamlit forgets a widget's value when you leave its page,
# so each page copies its choice into these plain keys, and reads them back when it opens.
SHARED_REGION = "shared_region"      # Region: pages 1, 2 and 3
SHARED_SPECIES = "shared_species"    # Species: pages 2 and 3

COLOR_LIMIT_F = 3.0                  # anomalies beyond ±3 °F get the darkest color
SITE_DT_LIMIT_F = 2.5                # map: site ΔT beyond ±2.5 °F gets the darkest color
DOT_OUTLINE_WIDTH = 0.75             # map: slight gray outline on every dot
DOT_OUTLINE_COLOR = "#A9B2AD"        #      (the hovered dot gets the dark outline below instead)
DOT_SIZE = 10                        # map: dot size when one region is chosen
DOT_SIZE_ALL = 7                     # map: smaller dots for the "All regions" view, where sites crowd together
HOVER_OUTLINE = "#000000"            # map: outline of the dot under the mouse
HOVER_OUTLINE_WIDTH = 3
HOVER_SIZE = 14
MAP_HEIGHT = 645                     # map: height in pixels; its map area lines up with the four strips
                                     # beside it, and the color legend sits just below them
STRIP_ROW_HEIGHT = 142               # "every region" chart: height of each region's row, title included
FADED_STRIP_OPACITY = 0.3            # "every region" chart: the strips of regions that aren't selected
MAP_PADDING_DEG = 0.6                # map: margin (in degrees) around the region it opens on
MAX_ZOOM = 8                         # map: how far the user can zoom in, relative to the opening view
# (Zooming out stops when all four regions fill the map; see region_map/index.html.)

# Hover boxes: plain white with dark text, instead of taking the color of the bar or dot
# HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color="#16201B", size=13))
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color="#16201B", size=13), align="left")
HIGHLIGHT_FILL = "#E2E8E4"            # map: fill for the selected region's states
# HIGHLIGHT_LINE = "#3D4842"            # map: outline for the selected region's states
HIGHLIGHT_LINE = "#2E7D4F"  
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
    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "State", "Common_Name"])
    sites = (
        flowers[flowers["Common_Name"].isin(SPECIES)]       # only sites with one of our species
        .drop_duplicates("Site_ID")[["Site_ID", "State"]]
    )
    spring = spring.merge(sites, on="Site_ID", how="inner")      # only sites in the flower file
    spring["Region"] = spring["State"].map(STATE_TO_REGION)
    spring = spring.dropna(subset=["Region", "anomaly_F"])         # only the four regions
    return spring[["Site_ID", "State", "Region", "Year", "spring_F", "anomaly_F"]].reset_index(drop=True)


@st.cache_data
def load_site_trends(spring: pd.DataFrame) -> pd.DataFrame:
    """One row per site: location, species observed there, and its ΔT (flower years vs baseline)."""
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Longitude", "Latitude"]).drop_duplicates("Name")
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)

    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "Common_Name"])
    flowers = flowers[flowers["Common_Name"].isin(SPECIES)]      # only our species in the hover box
    species = (
        flowers.groupby("Site_ID")["Common_Name"]
        .agg(lambda names: ", ".join(sorted({SPECIES[n] for n in names})))
        .rename("Species")
    )

    # ΔT per site: its average spring anomaly over the flower years (each anomaly is already
    # "this spring minus the site's own baseline average"). Sites with too few springs in
    # those years are left off the map, the same rule as the ΔT in the equation.
    recent = spring[spring["Year"].between(*FLOWER_YEARS)].groupby("Site_ID")["anomaly_F"].agg(["mean", "count"])
    site_dt = recent.loc[recent["count"] >= MIN_FLOWER_YEARS, "mean"].rename("delta_t_F")
    info = spring.drop_duplicates("Site_ID").set_index("Site_ID")[["State", "Region"]]
    return (
        temps.loc[temps["Site_ID"].isin(info.index), ["Site_ID", "Name", "Longitude", "Latitude"]]
        .join(info, on="Site_ID")
        .join(species, on="Site_ID")
        .join(site_dt, on="Site_ID", how="inner")
    )


def vs_benchmark(value: float) -> str:
    """Hover text for one spring: "1.8 °F warmer than benchmark", or cooler, or the same."""
    if round(value, 1) == 0:
        return "same as benchmark"
    return f"{abs(value):.1f} °F {'warmer' if value > 0 else 'cooler'} than benchmark"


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


def delta_t(spring: pd.DataFrame, region: str) -> tuple[float, int]:
    """ΔT: how much warmer spring was in the flower years than in the baseline, at the same sites.

    For each site: its average spring anomaly over FLOWER_YEARS (each anomaly is already
    "this spring minus the site's own 1950–1979 average"). Then the average across the
    sites in the region. Returns (ΔT in °F, number of sites used).
    """
    subset = spring if region == ALL else spring[spring["Region"] == region]
    recent = subset[subset["Year"].between(*FLOWER_YEARS)].groupby("Site_ID")["anomaly_F"].agg(["mean", "count"])
    recent = recent[recent["count"] >= MIN_FLOWER_YEARS]
    return recent["mean"].mean(), len(recent)


# --------------------------------------------------------------------------
# Equation strip and next-page link
# --------------------------------------------------------------------------
# EQUATION_CSS = """
# <style>
# .eq { display: grid; grid-template-columns: 1fr 40px 1fr 40px 1fr; align-items: stretch;
#       border: 1px solid #E1E5E1; border-radius: 14px; padding: 10px 12px; background: #FFFFFF; }
# .eq-box { border-radius: 10px; padding: 10px 14px; display: flex; flex-direction: column; gap: 2px; }
# .eq-on { border: 2px solid #16201B; }
# .eq-todo { border: 1px dashed #CBD2CD; background: #F5F6F3; opacity: 0.8; }
# .eq-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5B6660; }
# .eq-on .eq-lab { color: #2E7D4F; }
# .eq-v { font-size: 1.6rem; font-weight: 700; line-height: 1.2; color: #16201B; }
# .eq-cap { font-size: 0.82rem; color: #4A554F; }
# .eq-op { display: flex; align-items: center; justify-content: center; font-size: 1.6rem; color: #7A847E; }
# /* Keep the equation strip pinned below Streamlit's top bar while the page scrolls.
#    (Two selectors because Streamlit versions wrap containers differently.) */
# div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
# div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
# .st-key-equation { position: sticky; top: 3.75rem; z-index: 999; background: #FFFFFF; }
# .st-key-equation { padding: 6px 0 8px; }
# .next { display: flex; flex-direction: column; gap: 4px; background: #16201B; color: #FFFFFF;
#         border-radius: 14px; padding: 16px 22px; margin-top: 8px; }
# .next-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #A3CDB0; }
# .next-q { font-size: 1.05rem; line-height: 1.5; }
# </style>
# """


# def equation_html(dt: float, region: str, n_sites: int) -> str:
#     """The site's equation, with page 1's piece (ΔT) filled in and the other two still to come."""
#     where = "the four regions" if region == ALL else f"the {region}"
#     return f"""
# <div class="eq" role="group" aria-label="The equation this site builds">
#   <div class="eq-box eq-on">
#     <span class="eq-lab">1 · Climate clock: ΔT</span>
#     <span class="eq-v">{signed(dt, 1)} °F</span>
#     <span class="eq-cap">Spring {FLOWER_LABEL} vs {BASELINE_LABEL}, {where} ({n_sites} sites)</span>
#   </div>
#   <span class="eq-op" aria-hidden="true">×</span>
#   <div class="eq-box eq-todo">
#     <span class="eq-lab">2 · Plant clock: sensitivity</span>
#     <span class="eq-v">? days per °F</span>
#     <span class="eq-cap">How much earlier a species blooms per 1 °F · page 2</span>
#   </div>
#   <span class="eq-op" aria-hidden="true">=</span>
#   <div class="eq-box eq-todo">
#     <span class="eq-lab">3 · Bloom shift</span>
#     <span class="eq-v">? days earlier</span>
#     <span class="eq-cap">Blooms now vs a {BASELINE_LABEL} climate · page 3</span>
#   </div>
# </div>
# """

# --------------------------------------------------------------------------
# Change in temperature block under the regions
# --------------------------------------------------------------------------
TILE_CSS = """
<style>
.tile { background: #EEF7F1; border: 2px solid #2E7D4F; border-radius: 16px; padding: 14px 20px 16px;
        box-shadow: 0 2px 10px rgba(22, 32, 27, 0.08); }
.tile-row { display: flex; align-items: center; gap: 16px; margin-top: 4px; }
.tile-lab { display: block; line-height: 1.3; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #2E7D4F; }
.tile-num { font-size: 2.4rem; font-weight: 800; line-height: 1.1; color: #16201B; white-space: nowrap; }
.tile-txt { font-size: 0.88rem; color: #4A554F; line-height: 1.4; }
.tile-txt span { display: inline; }
</style>
"""


def summary_tile_html(dt: float, region: str, n_sites: int) -> str:
    where = "the four regions" if region == ALL else f"the {region}"
    warmer = "warmer" if dt >= 0 else "cooler"
    return f"""
<div class="tile" role="group" aria-label="Spring warming, the first number in the equation">
  <span class="tile-lab">🌡️ Spring warming</span>
  <div class="tile-row">
    <span class="tile-num">{signed(dt, 1)} °F</span>
    <span class="tile-txt"><span>Spring in {where} was {abs(dt):.1f} °F {warmer}</span>
      <span>in {FLOWER_LABEL} than in {BASELINE_LABEL}</span></span>
  </div>
</div>
"""


def next_page_html(dt: float, region: str) -> str:
    warmer = "warmer" if dt >= 0 else "cooler"
    return f"""
<div class="next">
  <span class="next-lab">Next question</span>
  <span class="next-q">What does {abs(dt):.1f} °F {warmer} mean for a flower?</span>
</div>
"""


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def stripes_figure(series: pd.DataFrame, region: str, title: str = "", subtitle: str = "") -> go.Figure:
    """One bar per spring. The title and subtitle sit at the top left, level with the color legend."""
    years = series["Year"].tolist()
    anomalies = series["anomaly_F"].round(2).tolist()
    sites = series["n_sites"].tolist()

    fig = go.Figure(
        go.Heatmap(
            x=years,
            y=[region],
            z=[anomalies],
            customdata=[sites],
            text=[series["anomaly_F"].map(vs_benchmark).tolist()],   # e.g. "1.2 °F warmer than benchmark"
            colorscale=COLORSCALE,
            zmin=-COLOR_LIMIT_F,
            zmax=COLOR_LIMIT_F,
            zmid=0,
            xgap=0,
            showscale=True,
            colorbar=dict(
                title=dict(text="Cooler or warmer than the benchmark (°F)", side="top", font=dict(size=12)),
                orientation="h", y=1.06, yanchor="bottom", x=1, xanchor="right",
                len=0.3, thickness=10,
                tickvals=[-3, -2, -1, 0, 1, 2, 3], ticktext=["−3", "−2", "−1", "0", "+1", "+2", "+3"],
            ),
            hovertemplate=(
                "<b>Spring %{x}</b><br>"
                "%{text}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=235,
        margin=dict(l=24, r=24, t=80, b=30, autoexpand=False),
        hoverlabel=HOVER_LABEL,
        plot_bgcolor="white",
        xaxis=dict(
            tickvals=sorted(set(range(1990, years[-1] + 1, 10)) | {years[0], years[-1]}),
            ticks="outside", showgrid=False, fixedrange=True,
        ),
        yaxis=dict(visible=False, fixedrange=True),
    )
    # Title and subtitle on the left, level with the color legend on the right
    fig.add_annotation(
        text=f"<b>{title}</b>", xref="paper", yref="paper", x=0, y=1, yshift=34,
        xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=20, color="#16201B"),
    )
    fig.add_annotation(
        text=subtitle, xref="paper", yref="paper", x=0, y=1, yshift=12,
        xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=13, color="#5B6660"),
    )
    return fig


def all_regions_figure(spring: pd.DataFrame, regions: list[str], selected: str = ALL) -> go.Figure:
    """Every region's stripes stacked in one column, sharing one color scale and one year axis.

    When a region is selected, its strip keeps full color and gets a dark outline (the same
    color as its outline on the map), and the other strips fade. On "All regions" every
    strip is shown normally.
    """
    titles = []
    for r in regions:
        n_sites = spring.loc[spring["Region"] == r, "Site_ID"].nunique()
        dim = selected != ALL and r != selected
        color = "#9AA39E" if dim else "#16201B"
        titles.append(
            f"<span style='color:{color}'><b>{r}</b>  "
            f"{trend_per_decade(region_series(spring, r)):+.1f} °F per decade · {n_sites} sites</span>"
        )
    fig = make_subplots(
        rows=len(regions), cols=1, subplot_titles=titles, shared_xaxes=True,
        vertical_spacing=0.32 / len(regions),
    )
    for i, r in enumerate(regions):
        series = region_series(spring, r)
        dim = selected != ALL and r != selected
        fig.add_trace(
            go.Heatmap(
                x=series["Year"], y=[r], z=[series["anomaly_F"].round(2)],
                text=[series["anomaly_F"].map(vs_benchmark)],   # e.g. "1.2 °F warmer than benchmark"
                colorscale=COLORSCALE, zmin=-COLOR_LIMIT_F, zmax=COLOR_LIMIT_F, zmid=0,
                showscale=False, opacity=FADED_STRIP_OPACITY if dim else 1,
                hovertemplate="<b>" + r + ", spring %{x}</b><br>%{text}<extra></extra>",
            ),
            row=i + 1, col=1,
        )
        # if r == selected:
        #     axis = "" if i == 0 else str(i + 1)
        #     fig.add_shape(
        #         type="rect", xref=f"x{axis} domain", yref=f"y{axis} domain",
        #         x0=-0.006, x1=1.006, y0=-0.04, y1=1.04,
        #         line=dict(color=HIGHLIGHT_LINE, width=2.5), fillcolor="rgba(0,0,0,0)",
        #     )
        if r == selected:
            axis = "" if i == 0 else str(i + 1)
            fig.add_shape(
                type="rect", xref=f"x{axis} domain", yref=f"y{axis} domain",
                x0=-0.014, x1=-0.007, y0=0, y1=1,
                line=dict(width=0), fillcolor=HIGHLIGHT_LINE,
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
            rotation=dict(lon=center_lon), scale=1,
        ),
    )


def site_map_figure(site_trends: pd.DataFrame, region: str) -> go.Figure:
    """Each site colored by its ΔT (flower years vs baseline); sites outside the chosen region are faded."""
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
        d = site_trends[in_region == selected].sort_values("delta_t_F", ascending=False)  # cooler sites drawn on top
        if d.empty:
            continue
        fig.add_trace(
            go.Scattergeo(
                lon=d["Longitude"].tolist(), lat=d["Latitude"].tolist(),   # plain lists, so the hover script can index them
                mode="markers",
                marker=dict(
                    size=DOT_SIZE_ALL if region == ALL else DOT_SIZE,
                    color=d["delta_t_F"].tolist(), opacity=opacity,
                    colorscale=COLORSCALE, cmin=-SITE_DT_LIMIT_F, cmax=SITE_DT_LIMIT_F, cmid=0,
                    line=dict(width=DOT_OUTLINE_WIDTH, color=DOT_OUTLINE_COLOR),
                    showscale=selected,
                    colorbar=dict(
                        # title=dict(text=f"ΔT: spring {FLOWER_LABEL} vs {BASELINE_LABEL} (°F)", side="top"),
                        title=dict(text=f"°F, {FLOWER_LABEL} vs benchmark", side="top"),
                        orientation="h", y=-0.015, yanchor="top", x=0.5, xanchor="center",
                        len=0.6, thickness=10, tickvals=[-2, -1, 0, 1, 2],
                    ),
                ),
                # customdata=np.stack([d["Name"], d["State"], d["Region"].fillna("—"), d["Species"].fillna("—"),
                #                      d["delta_t_F"].map(lambda v: signed(v, 2))], axis=-1).tolist(),
                # hovertemplate=(
                #     "<b>Site %{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]})<br>"
                #     f"ΔT: %{{customdata[4]}} °F (spring {FLOWER_LABEL} vs {BASELINE_LABEL})<br>"
                #     "Species: %{customdata[3]}<extra></extra>"
                # ),
                customdata=np.stack([d["Name"].str[1:], d["State"], d["Region"].fillna("—"), d["Species"].fillna("—"),
                                     d["delta_t_F"].map(lambda v: f"{abs(v):.1f} °F {'warmer' if v >= 0 else 'cooler'}")], axis=-1).tolist(),
                hovertemplate=(
                    "<b>Site %{customdata[0]}</b> · %{customdata[1]} (%{customdata[2]})<br>"
                    f"Spring {FLOWER_LABEL}: %{{customdata[4]}} than benchmark<br>"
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
    fig.update_layout(height=MAP_HEIGHT, margin=dict(l=0, r=0, t=0, b=70), dragmode="pan", hoverlabel=HOVER_LABEL)
    return fig


# The map is a small Streamlit component: region_map/index.html draws it with plotly.js
# (zooming, the hover outline and the zoom-out limit live there). Unlike a plain HTML
# block, it keeps the user's zoom when the page reruns for other reasons.
# Streamlit names a component after the Python module that declares it. A page inside a
# multipage app isn't a normal module, so on some Python versions (3.13 for one) Streamlit
# can't find it and stops with "module is None". Registering this file under its own module
# name first fixes that, and changes nothing where it already worked.
if "two_clocks_page1" not in sys.modules:
    _this_page = types.ModuleType("two_clocks_page1")
    _this_page.__file__ = __file__
    sys.modules["two_clocks_page1"] = _this_page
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


# ---- Links between the pages ---------------------------------------------------
PAGE_LINK_CSS = """
<style>
div[data-testid="stPageLink"] a { border: 1px solid #C9D0CB; border-radius: 999px; padding: 6px 16px;
                                  background: #FFFFFF; width: fit-content; }
div[data-testid="stPageLink"] a:hover { border-color: #2E7D4F; background: #F1F7F3; }
div[data-testid="stPageLink"] a p { font-weight: 600; }
</style>
"""


def link_to(file_name: str, label: str) -> bool:
    """A button-like link to another page of the site. Tries, in order: the page as app.py
    registered it, its file name next to app.py, and its full path on disk.
    Returns False when no link could be made (for example when this page is run on its own)."""
    registered = st.session_state.get("two_clocks_pages", {}).get(file_name)
    here = Path(__file__).resolve().parent
    for target in (registered, file_name, str(here / file_name)):
        if target is None:
            continue
        try:
            st.page_link(target, label=label)
            return True
        except Exception:
            continue
    return False


def page_links(links: list[tuple[str, str]]) -> None:
    """A row of links at the bottom of the page, or a note on how to make them work."""
    st.markdown(PAGE_LINK_CSS, unsafe_allow_html=True)
    ok = True
    for col, (file_name, label) in zip(st.columns(len(links)), links):
        with col:
            ok = link_to(file_name, label) and ok
    if not ok:
        st.info("The links between pages work when the whole site is started with `streamlit run app.py` "
                "(app.py sits in the same folder as the three page files).")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Spring warming", layout="wide")

st.caption("STEP 1 · SPRING WARMING")
# No link icon beside headings (anchor=False, plus CSS for Streamlit versions that still show one)
st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"], [data-testid="stHeadingWithActionElements"] a[href^="#"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Has Spring Warmed in the Eastern United States?", anchor=False)
st.markdown(
    "The first step towards knowing when flowers bloom: how much warmer has spring become?\n\n"
    "- **Average spring temperature:** the mean temperature from March through June\n"
    f"- **Benchmark:** the average spring temeperature from {BASELINE_LABEL} at the same places\n"
    f"- **Coverage:** {', '.join(list(REGIONS)[:-1])} and {list(REGIONS)[-1]}"
)

spring = load_spring_anomalies()

# The equation strip sits at the top of the page, but depends on the region picked below,
# so its slot is reserved now and filled once the region is known.
# st.markdown(EQUATION_CSS, unsafe_allow_html=True)
# try:
#     equation_slot = st.container(key="equation")    # the key lets the CSS above pin it to the top
# except TypeError:                                    # older Streamlit: no key, so the strip just scrolls
#     equation_slot = st.container()

# The stripes (with their color legend on top) come first on the page, the region
# buttons below them. Streamlit runs top to bottom, so we reserve a slot for the
# stripes now and fill it once the buttons have told us which region is chosen.
stripes_slot = st.container()

# Region buttons: only regions that have sites, plus "All regions"
present = [r for r in REGIONS if r in set(spring["Region"].dropna())]
options = [ALL] + present


def _fall_back_to_all() -> None:
    """If the user clicks the selected tab again (unselecting it), select "All regions".
    Either way, remember the choice for pages 2 and 3."""
    if st.session_state.get("region") is None:
        st.session_state["region"] = ALL
    st.session_state[SHARED_REGION] = st.session_state["region"]


# Open on the region picked on any page (or "All regions" on a first visit)
shared = st.session_state.get(SHARED_REGION, ALL)
st.session_state["region"] = shared if shared in options else ALL

st.markdown(
    """
    <style>
    .st-key-region [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# The region buttons on the left, and spring warming for that region in a big box on the right
try:
    # same proportions as the charts below, so the box is exactly as wide as the map
    pick_col, value_col = st.columns([3, 2], gap="large", vertical_alignment="center")
except TypeError:            # older Streamlit: no vertical_alignment
    pick_col, value_col = st.columns([3, 2], gap="large")
with pick_col:
    if hasattr(st, "segmented_control"):
        region = st.segmented_control(
            "**Choose a region**", options, key="region", on_change=_fall_back_to_all
        ) or ALL
    else:
        region = st.radio("**Choose a region**", options, horizontal=True, key="region", on_change=_fall_back_to_all)
st.session_state[SHARED_REGION] = region

series = region_series(spring, region)
trend = trend_per_decade(series)
n_sites = spring.loc[spring["Region"] == region, "Site_ID"].nunique() if region != ALL else spring["Site_ID"].nunique()
dt, dt_sites = delta_t(spring, region)
with value_col:
    st.markdown(TILE_CSS + summary_tile_html(dt, region, dt_sites), unsafe_allow_html=True)
st.markdown("")

# with equation_slot:
#     st.markdown(equation_html(dt, region, dt_sites), unsafe_allow_html=True)

# with stripes_slot:
#     label = f"<b>{region} · trend {trend / 10:+.3f} °F per year since {SHOW_YEARS[0]}</b> · {n_sites} sites"
#     st.plotly_chart(stripes_figure(series, region, label), use_container_width=True, config={"displayModeBar": False})

with stripes_slot:
    all_series = region_series(spring, ALL)
    all_trend = trend_per_decade(all_series)
    all_sites = spring["Site_ID"].nunique()
    # label = f"<b>All regions · trend {all_trend:+.2f} °F per decade since {SHOW_YEARS[0]}</b> · {all_sites} sites"
    st.plotly_chart(
        stripes_figure(all_series, ALL,
                       title=f"Average spring temperature each year vs the benchmark, {SHOW_LABEL}",
                       subtitle=f"All four regions · warming trend {all_trend:+.1f} °F per decade"),
        use_container_width=True, config={"displayModeBar": False},
    )
    st.caption(
        f"Each bar is one spring, from {SHOW_YEARS[0]} (right after the benchmark) to {SHOW_YEARS[1]}. "
        "Red springs were warmer than the benchmark, blue cooler: look for the shift from left to right."
    )

# ---- Every region side by side, and the map --------------------------------
left, right = st.columns([3, 2], gap="large")     # narrower map column keeps the map about as tall as it is wide

with left:
    st.subheader("By region", anchor=False)
    st.plotly_chart(all_regions_figure(spring, present, region), use_container_width=True, config={"displayModeBar": False})

with right:
    st.subheader("By observation site" + ("" if region == ALL else f" · {region}"), anchor=False)
    site_trends = load_site_trends(spring)
    show_region_map(site_map_figure(site_trends, region))
    st.caption(
        f"Each dot is a flower observation site."
    )

# ---- Handoff to page 2 -------------------------------------------------------
st.markdown(next_page_html(dt, region), unsafe_allow_html=True)
page_links([(NEXT_PAGE, "Next: the Plant clock →")])