"""
Two Clocks — Introduction: what the site asks, how it answers, and where the data comes from.

Part of the Two Clocks site: start it with   streamlit run app.py
Needs:                 pip install streamlit pandas plotly
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Settings — the same files and choices as the three pages
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_spring.csv.gz"
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"               # USA-NPN flowering records

NEXT_PAGE = "1.region_temps.py"      # the "start" link (file name, in this folder)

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
REGIONS = {
    "Upper Midwest": ["MN", "WI", "MI", "IA"],
    "Ohio Valley": ["IL", "IN", "OH", "KY", "TN", "WV", "MO"],
    "Northeast": ["ME", "NH", "VT", "NY", "MA", "RI", "CT", "NJ", "PA", "DE", "MD", "DC"],
    "Southeast": ["AL", "GA", "FL", "SC", "NC", "VA"],
}
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}
# The same region colors as the other pages' charts
# Colorblind-safe: no red–green pair (checked for protan, deutan and tritan vision)
REGION_COLORS = {"Upper Midwest": "#2a78d6", "Ohio Valley": "#e08a00", "Northeast": "#a64ca6", "Southeast": "#5bb8e8"}
# Where each region's name sits on the map (longitude, latitude)
REGION_LABEL_AT = {"Upper Midwest": (-90.0, 45.6), "Ohio Valley": (-87.6, 37.9),
                   "Northeast": (-75.6, 42.4), "Southeast": (-83.4, 32.4)}

SPRING_MONTHS = "March–June"
BASELINE_LABEL = "1950–1979"
FLOWER_LABEL = "2009–2025"
INK = "#16201B"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))


# --------------------------------------------------------------------------
# Data: a few numbers about what the site covers
# --------------------------------------------------------------------------
@st.cache_data
def load_sites() -> pd.DataFrame:
    """One row per flower site of our species in the four regions, for the map."""
    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "Latitude", "Longitude", "State", "Common_Name"])
    flowers = flowers[flowers["Common_Name"].isin(SPECIES)]
    flowers["Region"] = flowers["State"].map(STATE_TO_REGION)
    return flowers.dropna(subset=["Region"]).drop_duplicates("Site_ID")[["Site_ID", "Latitude", "Longitude", "Region"]]


# --------------------------------------------------------------------------
# Pieces of the page
# --------------------------------------------------------------------------
PAGE_CSS = """
<style>
.hero { text-align: center; max-width: 900px; margin: 0.4rem auto 1.6rem; }
.hero-title { font-size: 2.3rem; font-weight: 800; line-height: 1.15; color: #16201B; margin: 0.35rem 0 0.6rem; }
.hero-sub { font-size: 1.08rem; line-height: 1.55; color: #4A554F; margin: 0; }

.eq-big { display: grid; grid-template-columns: 1fr 56px 1fr 56px 1fr; align-items: stretch; margin: 0.2rem 0 0.4rem; }
.eq-card { border: 1px solid #DCE1DE; border-radius: 18px; padding: 18px 16px 20px; background: #FFFFFF;
           text-align: center; display: flex; flex-direction: column; align-items: center; gap: 4px; }
.eq-card.p3 { background: #EEF7F1; border: 2px solid #2E7D4F; }   /* the result, green as on page 3 */
.eq-icon { font-size: 1.9rem; line-height: 1; margin-bottom: 4px; }
.eq-page { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; color: #7A847E; }
.eq-card.p3 .eq-page { color: #2E7D4F; }
.eq-term { font-size: 2.05rem; font-weight: 800; line-height: 1.15; color: #16201B; }
.eq-value { font-size: 1.65rem; font-weight: 700; line-height: 1.25; color: #16201B; margin: 4px 0; }   /* as on page 3 */
.eq-card.p3 .eq-value { color: #1F5F3A; }
.eq-means { font-size: 0.95rem; line-height: 1.4; color: #4A554F; max-width: 240px; }
.eq-sym { display: flex; align-items: center; justify-content: center; font-size: 2.6rem; font-weight: 300; color: #9AA39E; }

.plain-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4px 18px;
              margin: 2px 0 16px; font-size: 0.95rem; color: #16201B; }
.plain-list span { display: flex; align-items: center; }
.plain-list .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; flex: none; }
.plain-list .leaf { color: #2E7D4F; margin-right: 8px; font-size: 0.8rem; }
.mini-head { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; color: #7A847E; margin: 4px 0 6px; }
</style>
"""

PAGE_LINK_CSS = """
<style>
div[data-testid="stPageLink"] a { border: 1px solid #C9D0CB; border-radius: 999px; padding: 6px 16px;
                                  background: #FFFFFF; width: fit-content; }
div[data-testid="stPageLink"] a:hover { border-color: #2E7D4F; background: #F1F7F3; }
div[data-testid="stPageLink"] a p { font-weight: 600; }
/* The start button: solid green */
.st-key-start div[data-testid="stPageLink"] a { background: #2E7D4F; border-color: #2E7D4F; padding: 10px 24px; }
.st-key-start div[data-testid="stPageLink"] a:hover { background: #256B42; border-color: #256B42; }
.st-key-start div[data-testid="stPageLink"] a p,
.st-key-start div[data-testid="stPageLink"] a span { color: #FFFFFF; font-size: 1.05rem; }
</style>
"""


def link_to(file_name: str, label: str) -> bool:
    """A button-like link to another page of the site (same as on the other pages)."""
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


def equation_html() -> str:
    """The equation, big: the same words as page 3's equation cards, without the numbers."""
    def card(icon, page, term, value, means):
        return (f'<div class="eq-card p{page[-1]}"><span class="eq-icon">{icon}</span>'
                f'<span class="eq-page">{page}</span><span class="eq-term">{term}</span>'
                f'<span class="eq-value">{value}</span><span class="eq-means">{means}</span></div>')
    return (
        '<div class="eq-big" role="group" aria-label="Spring warming times sensitivity approximates bloom date shift">'
        + card("🌡️", "PAGE 1", "Spring Warming", "°F warmer", f"Spring {FLOWER_LABEL} vs {BASELINE_LABEL}")
        + '<span class="eq-sym" aria-hidden="true">×</span>'
        + card("🌸", "PAGE 2", "Sensitivity", "Days earlier per +1&nbsp;°F", "For each species and region")
        + '<span class="eq-sym" aria-label="approximately equals">≈</span>'
        + card("⏱️", "PAGE 3", "Bloom Date Shift", "Days earlier", f"Now vs a {BASELINE_LABEL} climate")
        + '</div>'
    )


def species_list_html() -> str:
    """The species as plain text in two columns (not buttons: they can't be clicked)."""
    items = "".join(f'<span><span class="leaf">•</span>{label}</span>' for label in sorted(SPECIES.values()))
    return f'<div class="plain-list">{items}</div>'


def region_list_html() -> str:
    """The four regions as a legend: a dot in each region's map color, then its name."""
    items = "".join(
        f'<span><i class="dot" style="background:{REGION_COLORS[r]}"></i>{r}</span>' for r in REGIONS
    )
    return f'<div class="plain-list">{items}</div>'


def regions_map(sites: pd.DataFrame) -> go.Figure:
    """The four regions in their chart colors, with every flower site as a small dot."""
    fig = go.Figure()
    for region, states in REGIONS.items():
        color = REGION_COLORS[region]
        fig.add_trace(go.Choropleth(
            locationmode="USA-states", locations=[s for s in states if s != "DC"], z=[1] * len(states),
            colorscale=[[0, color], [1, color]], showscale=False, marker=dict(opacity=0.28, line=dict(color="white", width=1)),
            hovertemplate=f"<b>{region}</b> · %{{location}}<extra></extra>", name=region,
        ))
    fig.add_trace(go.Scattergeo(
        lon=sites["Longitude"], lat=sites["Latitude"], mode="markers",
        marker=dict(size=5, color=[REGION_COLORS[r] for r in sites["Region"]], line=dict(color="white", width=0.6)),
        hovertemplate="Flower site · %{customdata}<extra></extra>", customdata=sites["Region"], name="sites",
    ))
    fig.add_trace(go.Scattergeo(
        lon=[REGION_LABEL_AT[r][0] for r in REGIONS], lat=[REGION_LABEL_AT[r][1] for r in REGIONS],
        mode="text", text=[f"<b>{r}</b>" for r in REGIONS], textfont=dict(size=14, color=INK),
        hoverinfo="skip",
    ))
    fig.update_geos(
        scope="north america", projection_type="albers", showcountries=True, countrycolor="#C9D0CB",
        showsubunits=True, subunitcolor="#DCE1DE", showland=True, landcolor="#F5F6F3",
        showocean=True, oceancolor="#E3EDF3", showlakes=True, lakecolor="#E3EDF3",
        lonaxis_range=[-101, -63], lataxis_range=[24.5, 49.5], showframe=False,
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      hoverlabel=HOVER_LABEL, dragmode=False)
    return fig


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Introduction", layout="wide")
st.markdown(PAGE_CSS + PAGE_LINK_CSS, unsafe_allow_html=True)
sites = load_sites()

st.markdown(
    '<div class="hero">'
    '<div class="hero-title">Are flowers blooming earlier as springs warm?</div>'
    '<p class="hero-sub">Flowers open earlier when spring is warm. Two numbers tell us how much earlier.</p></div>',
    unsafe_allow_html=True,
)

st.markdown(equation_html(), unsafe_allow_html=True)
st.markdown("")
left, right = st.columns([3, 2], gap="large")
with left:
    st.plotly_chart(regions_map(sites), use_container_width=True, config={"displayModeBar": False})
    st.caption("Each dot on the map is a place where volunteers recorded when flowers opened.")
with right:
    st.markdown('<div class="mini-head">4 REGIONS</div>' + region_list_html(), unsafe_allow_html=True)
    st.markdown(f'<div class="mini-head">{len(SPECIES)} SPECIES</div>' + species_list_html(), unsafe_allow_html=True)
    # A short note on where the data comes from, folded away until clicked
    with st.expander("How was this data collected?"):
        st.markdown(
            """
**Bloom dates.** Volunteers in *Nature's Notebook* (USA National Phenology Network) tag plants and check
them a few times a week, noting the first day each one has open flowers.

**Observation sites.** The spot where one volunteer watches their plants, like a backyard, park or schoolyard.

**Temperatures.** Monthly temperatures at each site come from PRISM (Oregon State University), which goes
back to 1895, so we know how warm 1950–1979 springs were there.
"""
        )
    with st.container(key="start"):
        if not link_to(NEXT_PAGE, "How much warmer have springs gotten? →"):
            st.info("The links between pages work when the whole site is started with `streamlit run app.py` "
                    "(app.py sits in the same folder as the page files).")