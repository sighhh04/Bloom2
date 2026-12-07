"""
Two Clocks — 2 · Plant clock: how strongly does each species respond to a warm spring?

For every species, site and year we take the first-bloom date and the average
temperature of the months leading up to bloom. Each is compared with that same
site's own average, so a dot means "this spring was X °F warmer than usual here,
and the flowers opened Y days earlier than usual here". The slope of the line
through all the dots is the species' sensitivity: days earlier per °F warmer.

Run on its own with:   streamlit run pages/2_Plant_clock.py
Needs:                 pip install streamlit pandas numpy plotly
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Settings — change these to match your files
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_final_combined 2.csv"     # Name, Longitude, Latitude, Year, Month, tmin_F, tmean_F, tmax_F
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"    # USA-NPN individual phenometrics download

SPRING_MONTHS = [3, 4, 5, 6]         # March–June, the same "spring" as page 1

# For the equation strip's first box (ΔT), worked out exactly as on page 1
BASELINE_YEARS = (1950, 1979)        # the "before" springs
FLOWER_YEARS = (2009, 2025)          # the years with flower records
MIN_FLOWER_YEARS = 10                # a site needs this many springs in FLOWER_YEARS to count toward ΔT
BASELINE_LABEL = f"{BASELINE_YEARS[0]}–{BASELINE_YEARS[1]}"
FLOWER_LABEL = f"{FLOWER_YEARS[0]}–{FLOWER_YEARS[1]}"
NEXT_PAGE = "pages/3_Keeping_pace.py"   # the "next" link at the bottom (path from the app's main folder)

# Each species: display name, which NPN phenophases count as "first bloom", and which
# months' temperature to use. All use March–June; give a species its own list to change it.
# The keys must match Common_Name in the flower file exactly (including capitals).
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
AXIS_LIMIT_DAYS = 45         # scatter: y axis runs ±45 days (points beyond are clipped to the edge)
AXIS_LIMIT_F = 6.0           # scatter: x axis runs ±6 °F

# The four NOAA NCEI U.S. climate regions with most of the flower data (same as page 1).
# Sites in any other state are left out of the page.
REGIONS = {
    "Upper Midwest": ["MN", "WI", "MI", "IA"],
    "Ohio Valley": ["IL", "IN", "OH", "KY", "TN", "WV", "MO"],
    "Northeast": ["ME", "NH", "VT", "NY", "MA", "RI", "CT", "NJ", "PA", "DE", "MD", "DC"],
    "Southeast": ["AL", "GA", "FL", "SC", "NC", "VA"],
}
ALL = "All regions"                  # all four regions together
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}

# Look
GREEN = "#2E7D4F"            # the selected species
GREEN_LIGHT = "#A9CDB7"      # its 95% range
GRAY = "#A9B2AD"             # the other species
GRAY_LIGHT = "#DCE1DE"
INK = "#16201B"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))


# --------------------------------------------------------------------------
# Data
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


@st.cache_data
def load_region_delta_t() -> dict:
    """ΔT for each region and for all four together, the same way page 1 works it out.

    Per site: its average spring (March–June) temperature in FLOWER_YEARS minus its own
    BASELINE_YEARS average, for sites with one of our species in one of the four regions.
    Then the average over a region's sites. Returns {region: (ΔT in °F, number of sites)}.
    """
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Year", "Month", "tmean_F"])
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)
    spring = (
        temps[temps["Month"].isin(SPRING_MONTHS)]
        .groupby(["Site_ID", "Year"])["tmean_F"].agg(["mean", "count"]).reset_index()
    )
    spring = spring[spring["count"] == len(SPRING_MONTHS)]
    base = spring[spring["Year"].between(*BASELINE_YEARS)].groupby("Site_ID")["mean"].mean()
    recent = spring[spring["Year"].between(*FLOWER_YEARS)].groupby("Site_ID")["mean"].agg(["mean", "count"])
    recent = recent[recent["count"] >= MIN_FLOWER_YEARS]
    site_dt = (recent["mean"] - base).dropna().rename("dt").reset_index()

    flowers = pd.read_csv(FLOWERS_CSV, usecols=["Site_ID", "State", "Common_Name"])
    sites = flowers[flowers["Common_Name"].isin(SPECIES)].drop_duplicates("Site_ID")[["Site_ID", "State"]]
    site_dt = site_dt.merge(sites, on="Site_ID")
    site_dt["Region"] = site_dt["State"].map(STATE_TO_REGION)
    site_dt = site_dt.dropna(subset=["Region"])

    out = {ALL: (site_dt["dt"].mean(), len(site_dt))}
    for r, g in site_dt.groupby("Region"):
        out[r] = (g["dt"].mean(), len(g))
    return out


def doy_to_date(doy: float) -> str:
    """Day of year -> 'May 7' (using a non-leap year)."""
    d = date(2025, 1, 1) + timedelta(days=int(round(doy)) - 1)
    return f"{d:%b} {d.day}"


def months_label(months: list[int]) -> str:
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return f"{names[months[0] - 1]}–{names[months[-1] - 1]}"


# --------------------------------------------------------------------------
# Equation strip and next-page link (same look as page 1)
# --------------------------------------------------------------------------
EQUATION_CSS = """
<style>
.eq { display: grid; grid-template-columns: 1fr 40px 1fr 40px 1fr; align-items: stretch;
      border: 1px solid #E1E5E1; border-radius: 14px; padding: 10px 12px; background: #FFFFFF; }
.eq-box { border-radius: 10px; padding: 10px 14px; display: flex; flex-direction: column; gap: 2px; }
.eq-on { border: 2px solid #16201B; }
.eq-done { border: 1px solid #E1E5E1; background: #F5F6F3; }
.eq-todo { border: 1px dashed #CBD2CD; background: #F5F6F3; opacity: 0.8; }
.eq-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5B6660; }
.eq-on .eq-lab { color: #2E7D4F; }
.eq-v { font-size: 1.6rem; font-weight: 700; line-height: 1.2; color: #16201B; }
.eq-cap { font-size: 0.82rem; color: #4A554F; }
.eq-op { display: flex; align-items: center; justify-content: center; font-size: 1.6rem; color: #7A847E; }
/* Keep the equation strip pinned below Streamlit's top bar while the page scrolls */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
.st-key-equation { position: sticky; top: 3.75rem; z-index: 999; background: #FFFFFF; }
.st-key-equation { padding: 6px 0 8px; }
.next { display: flex; flex-direction: column; gap: 4px; background: #16201B; color: #FFFFFF;
        border-radius: 14px; padding: 16px 22px; margin-top: 8px; }
.next-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #A3CDB0; }
.next-q { font-size: 1.05rem; line-height: 1.5; }
</style>
"""


def signed(value: float, decimals: int = 1) -> str:
    rounded = round(value, decimals)
    return f"{0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def equation_html(dt: float, dt_sites: int, region: str, species_label: str, res: dict | None) -> str:
    """Page 1's ΔT filled in, this page's sensitivity highlighted, and the result still to come."""
    where = "the four regions" if region == ALL else f"the {region}"
    if res is None:
        sens_v, sens_cap = "n/a", f"Not enough {species_label.lower()} sites in {where}"
    else:
        sens_v = f"{res['days_per_F']:.1f} days per °F"
        sens_cap = (f"{species_label} in {where} ({res['n_sites']} sites; "
                    f"95% range {res['low']:.1f} to {res['high']:.1f})")
    return f"""
<div class="eq" role="group" aria-label="The equation this site builds">
  <div class="eq-box eq-done">
    <span class="eq-lab">1 · Climate clock: ΔT</span>
    <span class="eq-v">{signed(dt, 1)} °F</span>
    <span class="eq-cap">Spring {FLOWER_LABEL} vs {BASELINE_LABEL}, {where} · from page 1</span>
  </div>
  <span class="eq-op" aria-hidden="true">×</span>
  <div class="eq-box eq-on">
    <span class="eq-lab">2 · Plant clock: sensitivity</span>
    <span class="eq-v">{sens_v}</span>
    <span class="eq-cap">{sens_cap}</span>
  </div>
  <span class="eq-op" aria-hidden="true">=</span>
  <div class="eq-box eq-todo">
    <span class="eq-lab">3 · Bloom shift</span>
    <span class="eq-v">? days earlier</span>
    <span class="eq-cap">Blooms now vs a {BASELINE_LABEL} climate · page 3</span>
  </div>
</div>
"""


def next_page_html(dt: float, region: str, species_label: str, res: dict | None) -> str:
    where = "the four eastern regions" if region == ALL else f"the {region}"
    if res is None:
        q = (f"There aren't enough {species_label.lower()} sites in {where} to measure its response. "
             "Pick another species or region to see how far blooms have moved.")
    else:
        q = (f"{species_label} opens about {res['days_per_F']:.1f} days earlier for every 1 °F warmer. "
             f"Spring in {where} has warmed {dt:.1f} °F since {BASELINE_LABEL}, "
             "so how much earlier should it bloom now?")
    return f"""
<div class="next">
  <span class="next-lab">Next question</span>
  <span class="next-q">{q}</span>
</div>
"""


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def sensitivity_figure(results: list[tuple[str, dict | None]], selected: str) -> go.Figure:
    """One row per species: dot = estimate, bar = 95% range. The selected species is green.
    Every species keeps its row; one without enough sites gets a short gray note instead.

    Each row also has an invisible full-width band behind it. It carries the hover box and
    makes the whole row clickable: clicking a row selects that species (see the page code).
    """
    fig = go.Figure()
    shown = [(name, res) for name, res in results if res is not None]
    labels = [name for name, _ in results][::-1]    # all species, first one at the top
    x_min = min([r["low"] for _, r in shown] + [0]) - 0.3
    x_max = max([r["high"] for _, r in shown] + [4.0]) + 0.5

    # Invisible clickable bands, one per row, with the hover text for that species
    hover = []
    for name, res in results:
        if res is None:
            hover.append(f"<b>{name}</b><br>Not enough sites in this region<br><i>Click to select</i>")
        else:
            hover.append(
                f"<b>{name}</b><br>{res['days_per_F']:.2f} days earlier per °F<br>"
                f"95% range: {res['low']:.2f} to {res['high']:.2f}<br>"
                f"{res['n_sites']} sites · {res['n']} site-years<br><i>Click to select</i>"
            )
    fig.add_trace(go.Bar(
        y=[name for name, _ in results], x=[x_max - x_min] * len(results), base=[x_min] * len(results),
        orientation="h", width=0.9,
        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
        customdata=[name for name, _ in results], hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
        hoverlabel=dict(align="left"),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        showlegend=False,
    ))
    for name, res in results:
        if res is None:
            fig.add_trace(go.Scatter(
                x=[0.1], y=[name], mode="text",
                text=["Not enough sites in this region"], textposition="middle right",
                textfont=dict(color=GREEN if name == selected else "#8A948E", size=13),
                hoverinfo="skip", showlegend=False,
            ))
            continue
        on = name == selected
        fig.add_trace(go.Scatter(
            x=[res["low"], res["high"]], y=[name, name], mode="lines",
            line=dict(color=GREEN_LIGHT if on else GRAY_LIGHT, width=8),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[res["days_per_F"]], y=[name], mode="markers+text",
            marker=dict(size=13, color=GREEN if on else GRAY, line=dict(color="white", width=2)),
            text=[f"{res['days_per_F']:.1f}"], textposition="top center", cliponaxis=False,
            textfont=dict(color=INK if on else "#5B6660", size=13),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hoverinfo="skip", showlegend=False,
        ))
    fig.update_layout(
        height=90 + 52 * max(len(results), 1),
        margin=dict(l=10, r=20, t=30, b=50),
        plot_bgcolor="white", hoverlabel=HOVER_LABEL, barmode="overlay",
        dragmode=False, clickmode="event+select",
        xaxis=dict(
            title="Days earlier per °F warmer spring",
            range=[x_min, x_max],
            showgrid=True, gridcolor="#EEF0EE", zeroline=True, zerolinecolor="#9AA39E", fixedrange=True,
        ),
        yaxis=dict(categoryorder="array", categoryarray=labels, fixedrange=True, tickfont=dict(size=14, color=INK),
                   automargin=True, ticksuffix="  "),
    )
    return fig


def scatter_figure(d: pd.DataFrame, res: dict | None, species_label: str) -> go.Figure:
    """Each dot: one site in one year, compared with that site's own average."""
    x = d["temp_diff_F"].clip(-AXIS_LIMIT_F, AXIS_LIMIT_F)
    y = d["bloom_diff_days"].clip(-AXIS_LIMIT_DAYS, AXIS_LIMIT_DAYS)
    hover = np.stack([
        d["Site_ID"].astype(str), d["State"].fillna("—"), d["Year"].astype(str),
        d["bloom_doy"].map(doy_to_date), d["site_mean_bloom_doy"].map(doy_to_date),
        d["temp_F"].map("{:.1f}".format), d["site_mean_temp_F"].map("{:.1f}".format),
        d["temp_diff_F"].map("{:+.1f}".format), d["bloom_diff_days"].map("{:+.0f}".format),
        d["n_plants"].astype(str),
    ], axis=-1).tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=7, color=GREEN, opacity=0.35, line=dict(width=0)),
        customdata=hover,
        hovertemplate=(
            "<b>Site S%{customdata[0]} (%{customdata[1]}), %{customdata[2]}</b><br>"
            "First bloom %{customdata[3]} (usually %{customdata[4]}): %{customdata[8]} days<br>"
            "Spring %{customdata[5]} °F (usually %{customdata[6]}): %{customdata[7]} °F<br>"
            "%{customdata[9]} plant(s)<extra></extra>"
        ),
        showlegend=False,
    ))
    for text, x_, y_, xa, ya in [("warmer, earlier", 1, 0, "right", "bottom"), ("cooler, later", 0, 1, "left", "top")]:
        fig.add_annotation(text=text, xref="paper", yref="paper", x=x_, y=y_, xanchor=xa, yanchor=ya,
                           showarrow=False, font=dict(size=12, color="#5B6660"))
    if res is not None:
        xs = np.array([-AXIS_LIMIT_F, AXIS_LIMIT_F])
        fig.add_trace(go.Scatter(
            x=xs, y=res["slope"] * xs, mode="lines",
            line=dict(color=INK, width=2.5), hoverinfo="skip", showlegend=False,
        ))
    fig.update_layout(
        height=460,
        margin=dict(l=10, r=10, t=10, b=10),   # automargin below makes room for the axis titles
        plot_bgcolor="white", hoverlabel=HOVER_LABEL,
        xaxis=dict(
            title="Spring temperature vs the site's usual (°F)",
            range=[-AXIS_LIMIT_F - 0.3, AXIS_LIMIT_F + 0.3], zeroline=True, zerolinecolor="#C9D0CB",
            gridcolor="#EEF0EE", ticksuffix=" °F", fixedrange=True, automargin=True,
        ),
        yaxis=dict(
            title="First bloom vs the site's usual (days)",
            range=[-AXIS_LIMIT_DAYS - 2, AXIS_LIMIT_DAYS + 2], zeroline=True, zerolinecolor="#C9D0CB",
            gridcolor="#EEF0EE", fixedrange=True, automargin=True,
        ),
    )
    return fig


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Plant clock", layout="wide")
st.markdown(
    """
    <style>
    .st-key-species [data-testid="stWidgetLabel"] p,
    .st-key-plant_region [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.caption("STEP 2 · THE PLANT CLOCK")
st.title("How strongly does each species respond to a warm spring?")
st.write(
    "Each site is compared only with itself: in a spring warmer than that site's usual, "
    "how many days earlier did the flowers open? Comparing a place with itself keeps "
    "geography out of the answer. "
    f"Sites are in the same {len(REGIONS)} eastern regions as page 1: " + ", ".join(REGIONS) + "."
)

data = load_site_years()

# The equation strip sits at the top, but depends on the species and region picked below,
# so its slot is reserved now and filled once they're known.
st.markdown(EQUATION_CSS, unsafe_allow_html=True)
try:
    equation_slot = st.container(key="equation")    # the key lets the CSS above pin it to the top
except TypeError:                                    # older Streamlit: no key, so the strip just scrolls
    equation_slot = st.container()

# Species with a nationwide estimate, most sensitive first (the order stays the same in every region).
# Species with too few sites anywhere are left out of the page and named in a note at the bottom.
national = {s: sensitivity(data[data["species"] == s]) for s in SPECIES}
species_order = sorted((s for s, res in national.items() if res is not None),
                       key=lambda s: -national[s]["days_per_F"])
left_out = [SPECIES[s]["label"] for s, res in national.items() if res is None]
labels = {s: SPECIES[s]["label"] for s in species_order}


def _keep_a_choice(key: str, fallback: str) -> None:
    """If the selected tab is clicked again (unselecting it), go back to the fallback."""
    if st.session_state.get(key) is None:
        st.session_state[key] = fallback


# Controls: species, then region
if "_clicked_species" in st.session_state:   # a row clicked in the "Every species compared" chart
    st.session_state["species"] = st.session_state.pop("_clicked_species")
if st.session_state.get("species") not in species_order:     # first visit, or a species no longer shown
    st.session_state["species"] = species_order[0]
species = st.segmented_control(
    "**Species**", species_order, format_func=labels.get, key="species",
    on_change=_keep_a_choice, args=("species", species_order[0]),
) or species_order[0]

# Regions where any species has sites; the list stays the same whichever species is picked
regions_present = [r for r in REGIONS if r in set(data["Region"].dropna())]
if "plant_region" not in st.session_state:
    st.session_state["plant_region"] = ALL
region = st.segmented_control(
    "**Region**", [ALL] + regions_present, key="plant_region",
    on_change=_keep_a_choice, args=("plant_region", ALL),
) or ALL

in_region = data if region == ALL else data[data["Region"] == region]
chosen = in_region[in_region["species"] == species]
res = sensitivity(chosen)

delta_ts = load_region_delta_t()
dt, dt_sites = delta_ts.get(region, (float("nan"), 0))
with equation_slot:
    st.markdown(equation_html(dt, dt_sites, region, labels[species], res), unsafe_allow_html=True)

left, right = st.columns([5, 6], gap="large")

with left:
    st.subheader("Every species compared" + ("" if region == ALL else f" · {region}"))
    results = [(labels[s], sensitivity(in_region[in_region["species"] == s])) for s in species_order]
    fig = sensitivity_figure(results, labels[species])
    # Clicking a row selects that species. The species buttons above were already drawn in
    # this run, so the choice is stored and the page reruns to apply it. The chart's key
    # changes after each click, which clears the chart's own selection.
    chart_key = f"sens_chart_{st.session_state.get('_sens_clicks', 0)}"
    try:
        event = st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False},
                                on_select="rerun", selection_mode="points", key=chart_key)
    except TypeError:          # older Streamlit without chart selections: the chart just isn't clickable
        event = None
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    points = (event or {}).get("selection", {}).get("points", []) if event else []
    clicked = next((p.get("customdata") or p.get("y") for p in points if (p.get("customdata") or p.get("y"))), None)
    by_label = {v: k for k, v in labels.items()}
    if clicked in by_label and by_label[clicked] != species:
        st.session_state["_clicked_species"] = by_label[clicked]
        st.session_state["_sens_clicks"] = st.session_state.get("_sens_clicks", 0) + 1
        st.rerun()
    st.caption(
        f"Dot = best estimate · bar = 95% range, which allows for years at the same site being related. "
        f"Click a row to select that species. "
        f"A species needs at least {MIN_SITES_FOR_ESTIMATE} sites in the region for an estimate."
    )

with right:
    st.subheader(f"{labels[species]}: every site-year")
    where = "all four regions" if region == ALL else region
    st.caption(f"{chosen['Site_ID'].nunique()} sites · {len(chosen):,} site-years · {where}")
    if chosen.empty:
        st.info(f"No {labels[species].lower()} sites with at least {MIN_YEARS_PER_SITE} years in {region}. "
                "Pick another species or region.")
    else:
        st.plotly_chart(scatter_figure(chosen, res, labels[species]), use_container_width=True, config={"displayModeBar": False})
        note = (
            f"Each dot is one site in one year. r = {res['r']:.2f}. "
            if res is not None else
            f"Fewer than {MIN_SITES_FOR_ESTIMATE} sites, so no line is drawn. "
        )
        clipped = ((chosen["bloom_diff_days"].abs() > AXIS_LIMIT_DAYS) | (chosen["temp_diff_F"].abs() > AXIS_LIMIT_F)).sum()
        st.caption(note + (f"{clipped} dot(s) beyond the axes are shown at the edge." if clipped else ""))

with st.expander("How this is calculated"):
    st.markdown(
        f"""
- **First bloom:** for each plant, the first day of the year it was seen with open flowers
  (in the historical lilac records, "first bloom"). Plants at the same site
  are averaged into one date per year. Blooms after day {LATEST_BLOOM_DOY} (mid-July) are
  late-season reblooms and are left out.
- **Spring temperature:** the average of the monthly mean temperatures for
  {months_label(SPRING_MONTHS)} from PRISM at each site, the same spring as page 1
  (every species uses these months unless its own list in `SPECIES` says otherwise).
- **Compared with the site's usual:** both numbers are measured against that site's own
  average over all its years, so differences between places cancel out.
- **Sites included:** only sites with at least {MIN_YEARS_PER_SITE} years that have both a
  bloom date and temperatures.
- **Species shown:** {len(species_order)} of {len(SPECIES)}.{
  f" Too few sites with {MIN_YEARS_PER_SITE}+ years for an estimate: {', '.join(left_out)}." if left_out else ""}
- **Sensitivity:** the slope of the line through the dots, reported as days earlier per °F.
  The 95% range treats each site as one unit, because years at the same site aren't fully
  independent.
"""
    )

# ---- Handoff to page 3 -------------------------------------------------------
st.markdown(next_page_html(dt, region, labels[species], res), unsafe_allow_html=True)
try:
    st.page_link(NEXT_PAGE, label="Next: the bloom shift →")
except Exception:          # page run on its own, or NEXT_PAGE doesn't match the app's file name
    st.caption("Next: the bloom shift (page 3).")
