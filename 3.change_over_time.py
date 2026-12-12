"""
Two Clocks — 3 · Bloom shift: put the two clocks together.

    ΔT (page 1)  ×  sensitivity (page 2)  =  expected bloom shift

ΔT is how much warmer spring (March–June) was in the flower years (2009–2025) than in
1950–1979 at the same sites. Sensitivity is how many days earlier a species blooms per
1 °F warmer spring. Their product is how many days earlier that species is expected to
bloom now than it would in a 1950–1979 climate. The page then compares that shift across
regions (one species) or across species (one region): does region make a difference?

These are expected shifts. None of the species has bloom records from 1950–1979 in these
regions, so the shift can't be observed directly; it is worked out from the two clocks.

Part of the Two Clocks site: start it with   streamlit run app.py
Needs:                 pip install streamlit pandas numpy plotly
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from available_select import available_select
except ImportError:
    # available_select needs Streamlit's newer custom components (streamlit.components.v2, Streamlit 1.51+,
    # which needs Python 3.10+). On older Streamlit, use this stand-in instead: the same call and the
    # same results, built from a plain dropdown. Unavailable choices are grayed out and can't be clicked.
    def available_select(label, options, value, key, on_change=None):
        values = [o["value"] for o in options]
        names = {o["value"]: o["label"] for o in options}
        disabled = {o["value"] for o in options if o.get("disabled")}
        box_key = f"{key}_box"
        st.session_state[box_key] = value if value in values else values[0]

        def _changed():
            choice = st.session_state[box_key]
            if choice in disabled:                    # picked with the keyboard: go back
                st.session_state[box_key] = value
                return
            st.session_state[key] = {"value": choice}  # what the real component stores
            if on_change:
                on_change()

        picked = st.selectbox(label, values, format_func=names.get, key=box_key, on_change=_changed)
        # Gray out the unavailable choices while this dropdown is open (matched by their position)
        rules = [
            f'body:has(.st-key-{box_key} input[aria-expanded="true"]) [role="option"]:nth-child({k + 1})'
            " { opacity: 0.35; pointer-events: none; cursor: default; }"
            for k, v in enumerate(values) if v in disabled
        ]
        if rules:
            st.markdown("<style>" + "\n".join(rules) + "</style>", unsafe_allow_html=True)
        return picked

# --------------------------------------------------------------------------
# Settings — keep these the same as pages 1 and 2
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_spring.csv.gz"
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"    # USA-NPN individual phenometrics download

SPRING_MONTHS = [3, 4, 5, 6]         # March–June, the same "spring" as pages 1 and 2
BASELINE_YEARS = (1950, 1979)        # the "before" springs
FLOWER_YEARS = (2009, 2025)          # the years with flower records
MIN_FLOWER_YEARS = 10                # a site needs this many springs in FLOWER_YEARS to count toward ΔT
BASELINE_LABEL = f"{BASELINE_YEARS[0]}–{BASELINE_YEARS[1]}"
FLOWER_LABEL = f"{FLOWER_YEARS[0]}–{FLOWER_YEARS[1]}"

OPEN = ["Open flowers"]
SPECIES = {
    "common lilac": dict(
        label="Common lilac",
        phenophases=["Open flowers (lilac)", "First bloom (historic eastern lilac)", "First bloom (historic western lilac)"],
        months=SPRING_MONTHS,
    ),
    "red maple":              dict(label="Red maple",              phenophases=OPEN, months=SPRING_MONTHS),
    "flowering dogwood":      dict(label="Flowering dogwood",      phenophases=OPEN, months=SPRING_MONTHS),
    "eastern redbud":         dict(label="Eastern redbud",         phenophases=OPEN, months=SPRING_MONTHS),
    "northern red oak":       dict(label="Northern red oak",       phenophases=OPEN, months=SPRING_MONTHS),
    "black cherry":           dict(label="Black cherry",           phenophases=OPEN, months=SPRING_MONTHS),
    "forsythia":              dict(label="Forsythia",              phenophases=OPEN, months=SPRING_MONTHS),
    "silver maple":           dict(label="Silver maple",           phenophases=OPEN, months=SPRING_MONTHS),
    "American beech":         dict(label="American beech",         phenophases=OPEN, months=SPRING_MONTHS),
}
LATEST_BLOOM_DOY = 200       # first blooms after day 200 (mid-July) are late-season reblooms: left out
MIN_YEARS_PER_SITE = 3       # a site needs this many years with both a bloom date and temperatures
MIN_SITES_FOR_ESTIMATE = 3   # fewer sites than this: no estimate is shown

REGIONS = {
    "Upper Midwest": ["MN", "WI", "MI", "IA"],
    "Ohio Valley": ["IL", "IN", "OH", "KY", "TN", "WV", "MO"],
    "Northeast": ["ME", "NH", "VT", "NY", "MA", "RI", "CT", "NJ", "PA", "DE", "MD", "DC"],
    "Southeast": ["AL", "GA", "FL", "SC", "NC", "VA"],
}
ALL = "All regions"                  # all four regions together
PREV_PAGE = "2.plant_sensitivity.py"     # the "back" link at the bottom (file name, in this folder)
FIRST_PAGE = "1.region_temps.py"
# Choices shared by all three pages. Streamlit forgets a widget's value when you leave its page,
# so each page copies its choice into these plain keys, and reads them back when it opens.
SHARED_REGION = "shared_region"      # Region: pages 1, 2 and 3
SHARED_SPECIES = "shared_species"    # Species: pages 2 and 3

ALL_SPECIES = "All species"          # every species pooled into one estimate (as on page 2)
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}

# Look
GREEN = "#2E7D4F"
GREEN_LIGHT = "#A3CDB0"
GRAY = "#A9B2AD"
GRAY_LIGHT = "#DCE1DE"
INK = "#16201B"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))
RUNNING_YEARS = FLOWER_YEARS[1] - FLOWER_YEARS[0] + 1  # latest chart window matches the equation
# "Shift over time" chart: one fixed color per region (colorblind-safe categorical order)
# Colorblind-safe: no red–green pair (checked for protan, deutan and tritan vision)
REGION_COLORS = {"Upper Midwest": "#2a78d6", "Ohio Valley": "#e08a00", "Northeast": "#a64ca6", "Southeast": "#5bb8e8"}


# --------------------------------------------------------------------------
# Data: the climate clock (page 1)
# --------------------------------------------------------------------------
@st.cache_data
def load_spring_anomalies() -> pd.DataFrame:
    """One row per site and year: spring temperature minus the site's own 1950–1979 average.
    Only sites with one of our species, in one of the four regions (as on page 1)."""
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Year", "Month", "tmean_F"])
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)
    spring = (
        temps[temps["Month"].isin(SPRING_MONTHS)]
        .groupby(["Site_ID", "Year"])["tmean_F"].agg(["mean", "count"]).reset_index()
    )
    spring = spring[spring["count"] == len(SPRING_MONTHS)].rename(columns={"mean": "spring_F"})
    baseline = spring[spring["Year"].between(*BASELINE_YEARS)].groupby("Site_ID")["spring_F"].mean()
    spring["anomaly_F"] = spring["spring_F"] - spring["Site_ID"].map(baseline)

    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "State", "Common_Name"])
    sites = flowers[flowers["Common_Name"].isin(SPECIES)].drop_duplicates("Site_ID")[["Site_ID", "State"]]
    spring = spring.merge(sites, on="Site_ID")
    spring["Region"] = spring["State"].map(STATE_TO_REGION)
    return spring.dropna(subset=["Region", "anomaly_F"]).reset_index(drop=True)


def in_region(df: pd.DataFrame, region: str) -> pd.DataFrame:
    return df if region == ALL else df[df["Region"] == region]


def delta_t(spring: pd.DataFrame, region: str, years: tuple[int, int] = FLOWER_YEARS) -> tuple[float, int]:
    """ΔT: each eligible site's average anomaly over the period, then averaged across sites."""
    recent = in_region(spring, region)
    recent = recent[recent["Year"].between(*years)].groupby("Site_ID")["anomaly_F"].agg(["mean", "count"])
    recent = recent[recent["count"] >= MIN_FLOWER_YEARS]
    return (recent["mean"].mean() if len(recent) else float("nan")), len(recent)


def running_shift(spring: pd.DataFrame, region: str, sens: float) -> pd.DataFrame:
    """Use the equation's site averaging and eligibility for each 17-year window.

    The point at 2025 covers 2009–2025, exactly the equation's period.
    """
    regional = in_region(spring, region)
    if regional.empty:
        return pd.DataFrame(columns=["Year", "days"])
    years = range(int(regional["Year"].min()) + RUNNING_YEARS - 1,
                  int(regional["Year"].max()) + 1)
    rows = []
    for year in years:
        warming, _ = delta_t(regional, ALL, (year - RUNNING_YEARS + 1, year))
        if np.isfinite(warming):
            rows.append({"Year": year, "days": warming * sens})
    return pd.DataFrame(rows, columns=["Year", "days"])


# --------------------------------------------------------------------------
# Data: the plant clock (page 2, same code)
# --------------------------------------------------------------------------
@st.cache_data
def load_site_years() -> pd.DataFrame:
    """One row per species, site and year: first-bloom day and the pre-bloom temperature,
    each also as a difference from that site's own average."""
    flowers = pd.read_csv(
        FLOWERS_CSV,
        usecols=["Site_ID", "State", "Common_Name", "Individual_ID", "Phenophase_Description",
                 "First_Yes_Year", "First_Yes_DOY"],
    )
    # Keep only the "first bloom" phenophases for each species, and only spring blooms
    keep = pd.Series(False, index=flowers.index)
    for species, info in SPECIES.items():
        keep |= (flowers["Common_Name"] == species) & flowers["Phenophase_Description"].isin(info["phenophases"])
    flowers = flowers[keep & flowers["First_Yes_DOY"].between(1, LATEST_BLOOM_DOY)]

    # First bloom of each plant in each year, then averaged over the plants at a site
    per_plant = (
        flowers.groupby(["Common_Name", "Site_ID", "Individual_ID", "First_Yes_Year"], as_index=False)
        .agg(doy=("First_Yes_DOY", "min"), State=("State", "first"))
    )
    blooms = (
        per_plant.groupby(["Common_Name", "Site_ID", "First_Yes_Year"], as_index=False)
        .agg(bloom_doy=("doy", "mean"), n_plants=("doy", "size"), State=("State", "first"))
        .rename(columns={"Common_Name": "species", "First_Yes_Year": "Year"})
    )

    # Pre-bloom temperature for each species' own months (all months must be present)
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Year", "Month", "tmean_F"])
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)  # "S63" -> 63
    pieces = []
    for species, info in SPECIES.items():
        months = info["months"]
        t = (
            temps[temps["Month"].isin(months)]
            .groupby(["Site_ID", "Year"])["tmean_F"].agg(["mean", "count"]).reset_index()
        )
        t = t[t["count"] == len(months)].drop(columns="count").rename(columns={"mean": "temp_F"})
        t["species"] = species
        pieces.append(t)
    window_temps = pd.concat(pieces, ignore_index=True)

    df = blooms.merge(window_temps, on=["species", "Site_ID", "Year"], how="inner")

    # Keep sites with enough years, then compare each year with that site's own average
    years_per_site = df.groupby(["species", "Site_ID"])["Year"].transform("size")
    df = df[years_per_site >= MIN_YEARS_PER_SITE].copy()
    by_site = df.groupby(["species", "Site_ID"])
    df["site_mean_temp_F"] = by_site["temp_F"].transform("mean")
    df["site_mean_bloom_doy"] = by_site["bloom_doy"].transform("mean")
    df["temp_diff_F"] = df["temp_F"] - df["site_mean_temp_F"]
    df["bloom_diff_days"] = df["bloom_doy"] - df["site_mean_bloom_doy"]

    df["Region"] = df["State"].map(STATE_TO_REGION)
    df = df.dropna(subset=["Region"])               # only the four regions
    df["label"] = df["species"].map(lambda s: SPECIES[s]["label"])
    return df.reset_index(drop=True)


def sensitivity(d: pd.DataFrame) -> dict | None:
    """Days earlier per °F warmer, with a 95% range that allows for years at the same site
    being related (cluster-robust by site). Returns None if there is too little data."""
    n_sites = d["Site_ID"].nunique()
    if n_sites < MIN_SITES_FOR_ESTIMATE or len(d) < 10:
        return None
    x = d["temp_diff_F"].to_numpy()
    y = d["bloom_diff_days"].to_numpy()
    sxx = (x * x).sum()
    if sxx == 0:
        return None
    slope = (x * y).sum() / sxx                     # days later per °F (negative = earlier)
    resid = y - slope * x
    per_site = pd.Series(x * resid).groupby(d["Site_ID"].to_numpy()).sum()
    se = np.sqrt((per_site ** 2).sum() * n_sites / (n_sites - 1)) / sxx
    r = np.corrcoef(x, y)[0, 1]
    return dict(
        days_per_F=-slope,                           # positive = earlier when warmer
        low=-slope - 1.96 * se,
        high=-slope + 1.96 * se,
        slope=slope, r=r, n=len(d), n_sites=n_sites,
    )


# --------------------------------------------------------------------------
# Putting them together
# --------------------------------------------------------------------------
def bloom_shift(dt: float, res: dict | None) -> dict | None:
    """ΔT × sensitivity, with a range from the sensitivity's 95% range (ΔT is taken as known)."""
    if res is None or not np.isfinite(dt):
        return None
    lo, hi = sorted([dt * res["low"], dt * res["high"]])
    return dict(days=dt * res["days_per_F"], low=lo, high=hi, dt=dt, sens=res["days_per_F"], n_sites=res["n_sites"])


def signed(value: float, decimals: int = 1) -> str:
    rounded = round(value, decimals)
    return f"{0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def days_text(days: float) -> str:
    if round(days, 2) == 0:
        return "0.00 days (no change)"
    return f"{abs(days):.2f} days {'earlier' if days > 0 else 'later'}"

# --------------------------------------------------------------------------
# Page styles
# --------------------------------------------------------------------------
PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-left: 2rem; padding-right: 2rem; }
.eq-big { display: grid; grid-template-columns: 1fr 56px 1fr 56px 1fr; align-items: stretch; margin: 0.2rem 0 0.4rem; }
.eq-card { border: 1px solid #DCE1DE; border-radius: 18px; padding: 18px 16px 20px; background: #FFFFFF;
           text-align: center; display: flex; flex-direction: column; align-items: center; gap: 4px; }
.eq-card.result { background: #EEF7F1; border: 2px solid #2E7D4F; }
.eq-icon { font-size: 1.9rem; line-height: 1; margin-bottom: 4px; }
.eq-page { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; color: #7A847E; }
.eq-card.result .eq-page { color: #2E7D4F; }
.eq-term { font-size: 2.05rem; font-weight: 800; line-height: 1.15; color: #16201B; }
.eq-means { font-size: 0.95rem; line-height: 1.4; color: #4A554F; max-width: 240px; }
.eq-sym { display: flex; align-items: center; justify-content: center; font-size: 2.6rem; font-weight: 300; color: #9AA39E; }

.eq-value { font-size: 1.65rem; font-weight: 700; line-height: 1.25; color: #16201B; margin: 4px 0; }
.eq-card.result .eq-value { color: #1F5F3A; }
.st-key-bloom-filters { gap: 0.6rem !important; }
.st-key-bloom-filters .filters-head {
    font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #5B6660; margin-bottom: 0.6rem;
}
.st-key-compare3 [data-testid="stWidgetLabel"] p { font-size: 0.95rem; font-weight: 600; }

/* About the Data and Analysis expander */
div[data-testid="stExpander"] summary p {
    font-size: 1.2rem;
    font-weight: 600;
}

div[data-testid="stExpander"] {
    margin-top: 1.5rem !important;
    margin-bottom: 1.5rem !important;
}

div[data-testid="stExpander"] details {
    padding: 0;
}

div[data-testid="stExpander"] details > div {
    padding: 1rem 1.5rem;
}
</style>
"""


def equation_html(dt: float, dt_sites: int, res: dict | None, shift: dict | None,
                  region: str, species_label: str) -> str:
    """The intro page's equation cards, filled with the selected estimates."""
    where = "the four regions" if region == ALL else f"the {region}"
    temp_v = ("0.00 °F (no change)" if round(dt, 2) == 0 else
              f"{abs(dt):.2f} °F {'warmer' if dt > 0 else 'cooler'}")
    temp_title = "Spring Cooling" if round(dt, 2) < 0 else "Spring Warming"
    sens_v = "n/a" if res is None else f"{days_text(res['days_per_F'])} per 1 °F warmer"
    sens_cap = (f"Not enough {species_label.lower()} sites in {where}" if res is None
                else f"{species_label} in {where}")
    if shift is None:
        res_v, res_cap = "n/a", "Needs a sensitivity for this species and region"
    else:
        res_v = days_text(shift["days"])
        res_cap = f"{species_label} in {where} now vs a {BASELINE_LABEL} climate"

    def card(icon: str, page: str, term: str, value: str, means: str, result: bool = False) -> str:
        return (f'<div class="eq-card{" result" if result else ""}"><span class="eq-icon">{icon}</span>'
                f'<span class="eq-page">{page}</span><span class="eq-term">{term}</span>'
                f'<span class="eq-value">{value}</span><span class="eq-means">{means}</span></div>')

    return (
        '<div class="eq-big" role="group" aria-label="Spring warming times sensitivity approximates bloom shift">'
        + card("🌡️", "PAGE 1", temp_title, temp_v,
               f"Spring {FLOWER_LABEL} vs {BASELINE_LABEL}, {where}")
        + '<span class="eq-sym" aria-hidden="true">×</span>'
        + card("🌸", "PAGE 2", "Sensitivity", sens_v, sens_cap)
        + '<span class="eq-sym" aria-label="approximately equals" title="Calculated from unrounded estimates">≈</span>'
        + card("⏱️", "PAGE 3", "Bloom Date Shift", res_v, res_cap, result=True)
        + '</div>'
    )


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def shift_over_time_figure(lines: list[dict]) -> go.Figure:
    """Expected days earlier over time, one line per region or species.

    Each line dict: name, data (Year, days), color, width, label, and optional opacity.
    Highlighted lines are drawn last so they sit on top."""
    fig = go.Figure()
    for ln in sorted(lines, key=lambda l: l["width"]):
        d = ln["data"]
        fig.add_trace(go.Scatter(
            x=d["Year"], y=d["days"], mode="lines", name=ln["name"],
            line=dict(color=ln["color"], width=ln["width"], dash=ln.get("dash", "solid")),
            opacity=ln.get("opacity", 1),
            text=d["days"].map(days_text).tolist(),
            customdata=(d["Year"] - RUNNING_YEARS + 1).tolist(),
            hovertemplate=f"<b>{ln['name']}</b><br>%{{customdata}}–%{{x}} average<br>%{{text}}<extra></extra>",
            showlegend=False,
        ))
    # End labels for the highlighted lines, nudged apart so they don't overlap
    ends = sorted([(ln["data"]["days"].iloc[-1], ln) for ln in lines if ln["label"] and len(ln["data"])],
                  key=lambda e: e[0])
    all_y = pd.concat([ln["data"]["days"] for ln in lines if len(ln["data"])])
    all_years = pd.concat([ln["data"]["Year"] for ln in lines if len(ln["data"])])
    gap = max(0.07 * (all_y.max() - all_y.min()), 0.25)
    placed = []
    for y, ln in ends:
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        end_text = ("no change" if round(y, 1) == 0 else
                    f"{abs(y):.1f} d {'earlier' if y > 0 else 'later'}")
        fig.add_annotation(
            x=ln["data"]["Year"].iloc[-1], y=y_lab, xanchor="left", xshift=8, showarrow=False, align="left",
            text=f"<b>{ln['name']}</b> {end_text}", font=dict(size=12, color=INK),
            opacity=ln.get("label_opacity", 1),
        )
    # Use equal ranges either side of zero so the baseline always stays centered.
    # Keep signed coordinates, but label the distance from zero on both sides.
    low = min(float(all_y.min()), 0.0)
    high = max(float(all_y.max()), max(placed, default=0.0), 0.0)
    extent = max(abs(low), abs(high)) or 0.5
    raw_step = 2 * extent / 6
    magnitude = 10 ** np.floor(np.log10(raw_step))
    step = next(s * magnitude for s in (1, 2, 2.5, 5, 10) if s * magnitude >= raw_step)
    tick_count = int(np.ceil(extent / step))
    ticks = np.arange(-tick_count, tick_count + 1) * step
    padding = 2 * extent * 0.06
    fig.update_layout(
        height=480, margin=dict(l=90, r=230, t=25, b=60), plot_bgcolor="white",
        hoverlabel=HOVER_LABEL, hovermode="closest",
        xaxis=dict(title="Year", gridcolor="#EEF0EE", fixedrange=True, dtick=10,
                   range=[float(all_years.min()) - 0.5, float(all_years.max()) + 0.5]),
        yaxis=dict(title=dict(text="Expected Shift in Bloom Date (days)", standoff=12), automargin=True,
                   tickvals=ticks.tolist(), ticktext=[f"{abs(t):g}" for t in ticks],
                   range=[float(ticks[-1]) + padding, float(ticks[0]) - padding],
                   gridcolor="#EEF0EE",
                   zeroline=True, zerolinecolor="#9AA39E", zerolinewidth=1.5, fixedrange=True),
    )
    for text, y, anchor in (("↑ Later", 1, "bottom"), ("↓ Earlier", 0, "top")):
        fig.add_annotation(
            text=text,
            xref="paper", yref="paper", x=0, y=y, xshift=-16,
            xanchor="right", yanchor=anchor, showarrow=False,
            font=dict(size=12, color=INK),
        )
    return fig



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
st.set_page_config(page_title="Two Clocks · Bloom shift", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)

st.caption("STEP 3 · BLOOM SHIFTS")
st.title("How Far Have Bloom Dates Shifted Across Species and Regions?")
st.write(
    "Combine spring temperature change with bloom sensitivity to estimate "
    f"how many days earlier or later plants would bloom compared with a {BASELINE_LABEL} climate. "
    f"The equation shows the average bloom date shift for {FLOWER_LABEL}. The chart shows how the estimated "
    f"shift changes over time using {RUNNING_YEARS}-year averages. "
    "Use the filters to compare species and regions."
)

spring = load_spring_anomalies()
data = load_site_years()

# Species in the same order as page 2 (most sensitive first), only those with an estimate
national = {s: sensitivity(data[data["species"] == s]) for s in SPECIES}
species_order = sorted((s for s, r in national.items() if r is not None), key=lambda s: -national[s]["days_per_F"])
labels = {ALL_SPECIES: ALL_SPECIES} | {s: SPECIES[s]["label"] for s in species_order}
# The dropdown: "All species" (every species pooled, as on page 2) first, then A–Z
species_options = [ALL_SPECIES] + sorted(species_order, key=lambda s: labels[s])


def species_rows(df: pd.DataFrame, species_key: str) -> pd.DataFrame:
    """The site-years for one species, or for every species when "All species" is chosen."""
    return df if species_key == ALL_SPECIES else df[df["species"] == species_key]


def _keep_a_choice(key: str, fallback: str, shared_key: str | None = None) -> None:
    """If the selected tab is clicked again (unselecting it), go back to the fallback.
    For species and region, also remember the choice for the other pages."""
    if st.session_state.get(key) is None:
        st.session_state[key] = fallback
    if shared_key:
        st.session_state[shared_key] = st.session_state[key]


# Match page 2: filters in a narrow column beside the chart.
# Open on the species and region picked on any page (page 2 shares both, page 1 the region)
shared = st.session_state.get(SHARED_SPECIES)
st.session_state["species3"] = (shared if shared in species_options else
                                "common lilac" if "common lilac" in species_order else species_order[0])
regions_present = [r for r in REGIONS if r in set(spring["Region"])]
shared = st.session_state.get(SHARED_REGION, ALL)
st.session_state["region3"] = shared if shared in [ALL] + regions_present else ALL

# Use the same data requirements as the equation to disable unavailable pairs.
region_options = [ALL] + regions_present
warming_by_region = {r: delta_t(spring, r) for r in region_options}
estimates = {
    (s, r): sensitivity(species_rows(in_region(data, r), s))
    for s in species_options for r in region_options
}


def estimate_available(s: str, r: str) -> bool:
    return estimates.get((s, r)) is not None and np.isfinite(warming_by_region[r][0])


species, region = st.session_state["species3"], st.session_state["region3"]
if not estimate_available(species, region):
    # A selection carried over from another page may not meet this page's requirements.
    species = st.session_state["species3"] = ALL_SPECIES
    st.session_state[SHARED_SPECIES] = species


def _keep_available_choice(component_key: str, shared_key: str, allowed: list[str]) -> None:
    choice = st.session_state[component_key].get("value")
    if choice in allowed:
        st.session_state[shared_key] = choice


allowed_species = [s for s in species_options if estimate_available(s, region)]
allowed_regions = [r for r in region_options if estimate_available(species, r)]

# Reserve the equation above the filters, then fill it with their selected values.
equation_slot = st.empty()
st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)
filter_col, chart_col = st.columns([2, 10], gap="medium")
with filter_col.container(border=True, key="bloom-filters"):
    st.markdown('<div class="filters-head">Filters</div>', unsafe_allow_html=True)
    available_select(
        "Species", [dict(value=s, label=labels[s], disabled=s not in allowed_species)
                    for s in species_options], species, key="species_filter3",
        on_change=lambda: _keep_available_choice("species_filter3", SHARED_SPECIES, allowed_species),
    )
    available_select(
        "Region", [dict(value=r, label=r, disabled=r not in allowed_regions)
                   for r in region_options], region, key="region_filter3",
        on_change=lambda: _keep_available_choice("region_filter3", SHARED_REGION, allowed_regions),
    )
    if "compare3" not in st.session_state:
        st.session_state["compare3"] = "regions"
    compare = st.selectbox(
        "Compare", ["regions", "species"], key="compare3",
        format_func={"regions": "Regions", "species": "Species"}.get,
        on_change=_keep_a_choice, args=("compare3", "regions"),
    )
st.session_state[SHARED_SPECIES] = species
st.session_state[SHARED_REGION] = region

# Regional warming and sensitivity for the comparison charts.
dt, dt_sites = warming_by_region[region]
res = estimates[species, region]
equation_slot.markdown(
    equation_html(dt, dt_sites, res, bloom_shift(dt, res), region, labels[species]),
    unsafe_allow_html=True,
)

where = "the four regions" if region == ALL else f"the {region}"
# Sensitivity of the chosen species in each region (used by the charts below)
sens_rows = [dict(name=r, res=sensitivity(species_rows(data[data["Region"] == r], species))) for r in regions_present]
# ---- 2. Expected shift over time ---------------------------------------------------
with chart_col:
    st.subheader(
        f"Expected Bloom Shift Over Time · {labels[species]} in every region" if compare == "regions"
        else f"Expected Bloom Shift Over Time · every species in {where}",
        anchor=False,
    )
lines = []
if compare == "regions":
    for r in regions_present:
        r_res = next(x["res"] for x in sens_rows if x["name"] == r)
        if r_res is None:
            continue
        on = region == ALL or r == region
        lines.append(dict(
            name=r, data=running_shift(spring, r, r_res["days_per_F"]), color=REGION_COLORS.get(r, GRAY),
            width=4.5 if r == region else (2.2 if on else 1.6),
            opacity=1 if on else 0.6, label_opacity=1 if on else 0.7, label=True,
        ))
else:
    sub = in_region(data, region)
    for s_key in species_order:
        s_res = sensitivity(sub[sub["species"] == s_key])
        if s_res is None:
            continue
        on = s_key == species
        lines.append(dict(
            name=labels[s_key], data=running_shift(spring, region, s_res["days_per_F"]),
            color=GREEN if on else "#C9D0CB", width=3 if on else 1.5, label=on,
        ))
    if species == ALL_SPECIES and res is not None:
        lines.append(dict(name=ALL_SPECIES, data=running_shift(spring, region, res["days_per_F"]),
                          color=INK, width=3, label=True, dash="dash"))
with chart_col:
    if lines:
        st.plotly_chart(shift_over_time_figure(lines), use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("Not enough sites to draw this chart. Pick another species or region.")


with st.expander("About the Data and Analysis"):
    st.markdown(
        f"""
        #### 1. Spring temperature change
        - **Temperature difference (ΔT):** For each site, we calculate the average March–June temperature during {FLOWER_LABEL} and compare it with that site's average during {BASELINE_LABEL}. These differences are then averaged across sites within each region.
        - **Sites included:** We use sites with observations of the species included in this app, available benchmark temperature data, and at least {MIN_FLOWER_YEARS} complete March–June temperature records during the averaging period.

        #### 2. Bloom sensitivity
        - **Sensitivity estimate:** We estimate how many days bloom timing changes per 1°F warmer spring by comparing each site's yearly temperatures and first-bloom dates with its own averages. Each species at a site needs at least {MIN_YEARS_PER_SITE} paired years; an estimate requires at least {MIN_SITES_FOR_ESTIMATE} sites and 10 site-year observations.
        - **Comparisons:** Sensitivity is estimated separately for each species and region. Selecting "All species" pools the species' observations into one estimate; selecting "All regions" pools observations across the four regions.

        #### 3. Equation and chart
        - **Equation:** Temperature change × bloom sensitivity gives the estimated bloom shift for {FLOWER_LABEL} relative to a {BASELINE_LABEL} climate.
        - **Chart:** Each point uses the same calculation for a {RUNNING_YEARS}-year period ending in the displayed year, with the same site averaging and minimum temperature coverage. The 2025 point covers {FLOWER_LABEL}, so it matches the equation for the same species and region. Each line uses a fixed sensitivity estimate throughout.
        - **Reading the axis:** Below zero means earlier blooms; above zero means later blooms. Tick labels show the number of days in either direction.

        #### 4. What the estimates mean
        These are modeled shifts, not directly measured changes since {BASELINE_LABEL}: the selected species lack bloom records from that benchmark period in these regions. The calculation assumes the relationship between year-to-year temperature and bloom timing also applies to long-term warming. It does not establish that temperature alone causes the estimated shift.
        """
    )

# ---- Back to the other pages -------------------------------------------------
page_links([(PREV_PAGE, "← Back: Sensitivity")])