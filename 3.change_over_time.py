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

Run on its own with:   streamlit run pages/3_Keeping_pace.py
Needs:                 pip install streamlit pandas numpy plotly
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# --------------------------------------------------------------------------
# Settings — keep these the same as pages 1 and 2
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_final_combined 2.csv"     # Name, Longitude, Latitude, Year, Month, tmin_F, tmean_F, tmax_F
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"    # USA-NPN individual phenometrics download

SPRING_MONTHS = [3, 4, 5, 6]         # March–June, the same "spring" as pages 1 and 2
BASELINE_YEARS = (1950, 1979)        # the "before" springs
FLOWER_YEARS = (2009, 2025)          # the years with flower records
SHOW_YEARS = (1980, 2025)            # the springs drawn as stripes (as on page 1)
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
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}

# Look
GREEN = "#2E7D4F"
GREEN_LIGHT = "#A3CDB0"
GRAY = "#A9B2AD"
GRAY_LIGHT = "#DCE1DE"
INK = "#16201B"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))
TEMP_LIMIT_F = 3.0                   # stripes: temperature anomalies beyond ±3 °F get the darkest color
DAYS_LIMIT = 8.0                     # stripes: bloom shifts beyond ±8 days get the darkest color
# Both stripe rows use the same blue–red colors as page 1 (safe for red–green color blindness):
# red = a warmer spring / an earlier bloom, blue = a cooler spring / a later bloom.
TEMP_COLORS = [                      # blue (cooler) – gray – red (warmer), as on page 1
    [0.000, "#1E4E8C"], [0.125, "#3B73B9"], [0.250, "#79A3D6"], [0.375, "#BBD0EA"], [0.500, "#ECECEA"],
    [0.625, "#F3C1A8"], [0.750, "#E68A60"], [0.875, "#C8541F"], [1.000, "#93320F"],
]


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


def delta_t(spring: pd.DataFrame, region: str) -> tuple[float, int]:
    """ΔT: each site's average anomaly over FLOWER_YEARS, averaged over the region's sites."""
    recent = in_region(spring, region)
    recent = recent[recent["Year"].between(*FLOWER_YEARS)].groupby("Site_ID")["anomaly_F"].agg(["mean", "count"])
    recent = recent[recent["count"] >= MIN_FLOWER_YEARS]
    return (recent["mean"].mean() if len(recent) else float("nan")), len(recent)


def yearly_anomaly(spring: pd.DataFrame, region: str) -> pd.DataFrame:
    """Average anomaly per shown year across the region's sites (the page 1 stripes)."""
    d = in_region(spring, region)
    d = d[d["Year"].between(*SHOW_YEARS)]
    return d.groupby("Year")["anomaly_F"].mean().reset_index()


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
    if round(days, 1) == 0:
        return "no change"
    return f"{abs(days):.1f} days {'earlier' if days > 0 else 'later'}"


# --------------------------------------------------------------------------
# Equation strip and styles (same look as pages 1 and 2)
# --------------------------------------------------------------------------
PAGE_CSS = """
<style>
.eq { display: grid; grid-template-columns: 1fr 40px 1fr 40px 1fr; align-items: stretch;
      border: 1px solid #E1E5E1; border-radius: 14px; padding: 10px 12px; background: #FFFFFF; }
.eq-box { border-radius: 10px; padding: 10px 14px; display: flex; flex-direction: column; gap: 2px; }
.eq-on { border: 2px solid #16201B; }
.eq-done { border: 1px solid #E1E5E1; background: #F5F6F3; }
.eq-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5B6660; }
.eq-on .eq-lab { color: #2E7D4F; }
.eq-v { font-size: 1.6rem; font-weight: 700; line-height: 1.2; color: #16201B; }
.eq-on .eq-v { color: #1F5F3A; }
.eq-cap { font-size: 0.82rem; color: #4A554F; }
.eq-op { display: flex; align-items: center; justify-content: center; font-size: 1.6rem; color: #7A847E; }
/* Keep the equation strip pinned below Streamlit's top bar while the page scrolls */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
.st-key-equation { position: sticky; top: 3.75rem; z-index: 999; background: #FFFFFF; }
.st-key-equation { padding: 6px 0 8px; }
.answer { background: #FFF6EC; border: 1px solid #F2D3A6; border-radius: 14px; padding: 16px 20px;
          display: flex; flex-direction: column; gap: 8px; }
.answer-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #93320F; }
.answer-big { font-size: 1.2rem; font-weight: 600; line-height: 1.35; color: #16201B; }
.answer-why { font-size: 0.92rem; line-height: 1.5; color: #4A554F; }
.st-key-species3 [data-testid="stWidgetLabel"] p,
.st-key-region3 [data-testid="stWidgetLabel"] p,
.st-key-compare3 [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
</style>
"""


def equation_html(dt: float, dt_sites: int, res: dict | None, shift: dict | None,
                  region: str, species_label: str) -> str:
    where = "the four regions" if region == ALL else f"the {region}"
    sens_v = "n/a" if res is None else f"{res['days_per_F']:.1f} days per °F"
    sens_cap = (f"Not enough {species_label.lower()} sites in {where}" if res is None
                else f"{species_label} in {where} · from page 2")
    if shift is None:
        res_v, res_cap = "n/a", "Needs a sensitivity for this species and region"
    else:
        res_v = days_text(shift["days"])
        res_cap = (f"{species_label} in {where} now vs a {BASELINE_LABEL} climate "
                   f"(range {shift['low']:.1f} to {shift['high']:.1f} days)")
    return f"""
<div class="eq" role="group" aria-label="The equation this site builds">
  <div class="eq-box eq-done">
    <span class="eq-lab">1 · Climate clock: ΔT</span>
    <span class="eq-v">{signed(dt, 1)} °F</span>
    <span class="eq-cap">Spring {FLOWER_LABEL} vs {BASELINE_LABEL}, {where} · from page 1</span>
  </div>
  <span class="eq-op" aria-hidden="true">×</span>
  <div class="eq-box eq-done">
    <span class="eq-lab">2 · Plant clock: sensitivity</span>
    <span class="eq-v">{sens_v}</span>
    <span class="eq-cap">{sens_cap}</span>
  </div>
  <span class="eq-op" aria-hidden="true">=</span>
  <div class="eq-box eq-on">
    <span class="eq-lab">3 · Bloom shift</span>
    <span class="eq-v">{res_v}</span>
    <span class="eq-cap">{res_cap}</span>
  </div>
</div>
"""


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def stripes_pair_figure(series: pd.DataFrame, sens: float, sens_note: str) -> go.Figure:
    """Top: the page 1 temperature stripes. Bottom: the same springs turned into expected
    bloom shifts (anomaly × sensitivity). Both rows use page 1's colors: red is a warmer
    spring on top and the earlier bloom it brings below; blue is cooler and later.
    The bottom row's scale is fixed in days, so a more sensitive species shows darker colors."""
    years = series["Year"]
    temp = series["anomaly_F"]
    days = temp * sens
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.22,
        subplot_titles=[
            f"<b>Spring temperature</b>  vs {BASELINE_LABEL} (page 1)",
            f"<b>Expected bloom shift</b>  × {sens_note}",
        ],
    )
    bar = dict(orientation="v", x=1.02, xanchor="left", len=0.36, thickness=10, outlinewidth=0)
    fig.add_trace(go.Heatmap(
        x=years, y=["t"], z=[temp.round(2)], text=[temp.map(lambda v: signed(v, 1))],
        colorscale=TEMP_COLORS, zmin=-TEMP_LIMIT_F, zmax=TEMP_LIMIT_F, zmid=0,
        colorbar=dict(**bar, y=0.82, yanchor="middle", tickvals=[-3, 0, 3],
                      ticktext=["−3 °F cooler", "0", "+3 °F warmer"]),
        hovertemplate="<b>Spring %{x}</b><br>%{text} °F vs " + BASELINE_LABEL + "<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Heatmap(
        x=years, y=["d"], z=[days.round(2)], text=[days.map(days_text)],
        colorscale=TEMP_COLORS, zmin=-DAYS_LIMIT, zmax=DAYS_LIMIT, zmid=0,
        colorbar=dict(**bar, y=0.18, yanchor="middle", tickvals=[-8, 0, 8],
                      ticktext=["8 days later", "0", "8 days earlier"]),
        hovertemplate="<b>Spring %{x}</b><br>Expected bloom: %{text}<extra></extra>",
    ), row=2, col=1)
    for ann in fig.layout.annotations:
        ann.update(x=0, xanchor="left", font=dict(size=13, color=INK))
    fig.update_xaxes(showticklabels=False, ticks="", fixedrange=True)
    fig.update_xaxes(showticklabels=True, ticks="outside", row=2, col=1,
                     tickvals=sorted(set(range(1990, int(years.max()) + 1, 10)) | {int(years.min()), int(years.max())}))
    fig.update_yaxes(visible=False, fixedrange=True)
    fig.update_layout(height=290, margin=dict(l=16, r=120, t=30, b=30), plot_bgcolor="white", hoverlabel=HOVER_LABEL)
    return fig


def shift_bars_figure(rows: list[dict], highlight: str) -> go.Figure:
    """One bar per region (or species): expected days earlier, with its range. Sorted, biggest on top."""
    have = sorted([r for r in rows if r["shift"] is not None], key=lambda r: r["shift"]["days"])
    none = [r for r in rows if r["shift"] is None]
    order = [r["name"] for r in none] + [r["name"] for r in have]      # bottom to top
    fig = go.Figure()
    if have:
        fig.add_trace(go.Bar(
            y=[r["name"] for r in have], x=[r["shift"]["days"] for r in have], orientation="h",
            marker=dict(color=[GREEN if r["name"] == highlight else GREEN_LIGHT for r in have], cornerradius=4),
            error_x=dict(type="data", symmetric=False, color="#5B6660", thickness=1.5, width=5,
                         array=[r["shift"]["high"] - r["shift"]["days"] for r in have],
                         arrayminus=[r["shift"]["days"] - r["shift"]["low"] for r in have]),
            customdata=[[r["shift"]["low"], r["shift"]["high"], r["shift"]["n_sites"]] for r in have],
            hovertemplate=("<b>%{y}</b><br>%{x:.1f} days earlier<br>range %{customdata[0]:.1f} to "
                           "%{customdata[1]:.1f}<br>%{customdata[2]} flower sites<extra></extra>"),
            showlegend=False,
        ))
    # The numbers sit in a column to the right of the chart, clear of the bars and range lines
    for r in have:
        fig.add_annotation(
            x=1.01, xref="paper", y=r["name"], yref="y", xanchor="left", showarrow=False, align="left",
            text=(f"<b>{r['shift']['days']:.1f} days</b><br><span style='color:#5B6660'>"
                  f"{signed(r['shift']['dt'], 1)} °F × {r['shift']['sens']:.1f}</span>"),
            font=dict(size=12, color=INK),
        )
    if none:
        fig.add_trace(go.Scatter(
            y=[r["name"] for r in none], x=[0.1] * len(none), mode="text",
            text=["Not enough sites"] * len(none), textposition="middle right",
            textfont=dict(color="#8A948E", size=12), hoverinfo="skip", showlegend=False,
        ))
    top = max([r["shift"]["high"] for r in have] + [4.0])
    bottom = min([r["shift"]["low"] for r in have] + [0.0])
    fig.update_layout(
        height=70 + 46 * max(len(rows), 1),
        margin=dict(l=10, r=110, t=10, b=46), plot_bgcolor="white", hoverlabel=HOVER_LABEL,
        xaxis=dict(title="Days earlier than in a 1950–1979 climate", range=[min(bottom - 0.5, -0.5), top + 0.5],
                   zeroline=True, zerolinecolor="#9AA39E", gridcolor="#EEF0EE", fixedrange=True),
        yaxis=dict(categoryorder="array", categoryarray=order, fixedrange=True,
                   tickfont=dict(size=14, color=INK), automargin=True, ticksuffix="  "),
        bargap=0.35,
    )
    return fig


def answer_html(rows: list[dict], compare: str, fixed_name: str) -> str:
    """The takeaway: how big the gap is, and whether climate (ΔT) or plants (sensitivity) drive it."""
    have = [r for r in rows if r["shift"] is not None]
    if len(have) < 2:
        return ('<div class="answer"><span class="answer-lab">The answer</span>'
                '<span class="answer-big">Not enough data to compare here.</span>'
                '<span class="answer-why">Pick another species or region with estimates in at least two places.</span></div>')
    days = [r["shift"]["days"] for r in have]
    top = max(have, key=lambda r: r["shift"]["days"])
    low = min(have, key=lambda r: r["shift"]["days"])
    if compare == "regions":
        big = (f"The same plant, {fixed_name.lower()}, is expected to bloom "
               f"{min(days):.1f} to {max(days):.1f} days earlier, depending on the region.")
        dts = [r["shift"]["dt"] for r in have]
        sens = [r["shift"]["sens"] for r in have]
        warm_ratio = max(dts) / min(dts) if min(dts) > 0 else float("inf")
        sens_ratio = max(sens) / min(sens) if min(sens) > 0 else float("inf")
        driver = (
            f"Warming ranges {min(dts):.1f} to {max(dts):.1f} °F across regions and sensitivity "
            f"{min(sens):.1f} to {max(sens):.1f} days per °F. "
            + ("Warming differs more than the plant's response does, so region matters mainly through its climate."
               if warm_ratio > sens_ratio else
               "Here the plant's response differs as much as warming does, so both clocks matter. "
               "Check the ranges: some regional estimates rest on few sites.")
        )
    else:
        big = (f"In {'the four regions' if fixed_name == ALL else 'the ' + fixed_name}, the species are expected to bloom "
               f"{min(days):.1f} to {max(days):.1f} days earlier.")
        driver = ("They share one climate here, so the differences come only from how strongly each species "
                  "responds to warmth. Switch to comparing regions to see how much place matters.")
    why = f"Biggest shift: {top['name']} ({top['shift']['days']:.1f} days). Smallest: {low['name']} ({low['shift']['days']:.1f} days). {driver}"
    return (f'<div class="answer"><span class="answer-lab">Does region matter?</span>'
            f'<span class="answer-big">{big}</span><span class="answer-why">{why}</span></div>')


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Bloom shift", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)

st.caption("STEP 3 · PUTTING THE CLOCKS TOGETHER")
st.title("So how far have blooms moved, and does region matter?")
st.write(
    "Multiply the two clocks: how much warmer spring has been in the flower years than in "
    f"{BASELINE_LABEL} (page 1), times how many days earlier a species blooms per °F (page 2). "
    f"The result is how many days earlier it is expected to bloom now than in a {BASELINE_LABEL} climate."
)

spring = load_spring_anomalies()
data = load_site_years()

try:
    equation_slot = st.container(key="equation")
except TypeError:                     # older Streamlit: no key, so the strip just scrolls
    equation_slot = st.container()

# Species in the same order as page 2 (most sensitive first), only those with an estimate
national = {s: sensitivity(data[data["species"] == s]) for s in SPECIES}
species_order = sorted((s for s, r in national.items() if r is not None), key=lambda s: -national[s]["days_per_F"])
labels = {s: SPECIES[s]["label"] for s in species_order}


def _keep_a_choice(key: str, fallback: str) -> None:
    if st.session_state.get(key) is None:
        st.session_state[key] = fallback


if st.session_state.get("species3") not in species_order:
    st.session_state["species3"] = "common lilac" if "common lilac" in species_order else species_order[0]
species = st.segmented_control(
    "**Species**", species_order, format_func=labels.get, key="species3",
    on_change=_keep_a_choice, args=("species3", species_order[0]),
) or species_order[0]

regions_present = [r for r in REGIONS if r in set(spring["Region"])]
if "region3" not in st.session_state:
    st.session_state["region3"] = ALL
region = st.segmented_control(
    "**Region**", [ALL] + regions_present, key="region3",
    on_change=_keep_a_choice, args=("region3", ALL),
) or ALL

# The three numbers for the chosen species and region
dt, dt_sites = delta_t(spring, region)
res = sensitivity(in_region(data, region)[in_region(data, region)["species"] == species])
shift = bloom_shift(dt, res)
with equation_slot:
    st.markdown(equation_html(dt, dt_sites, res, shift, region, labels[species]), unsafe_allow_html=True)

# ---- 1. From warmer springs to earlier blooms ----------------------------------
where = "the four regions" if region == ALL else f"the {region}"
st.subheader(f"{labels[species]} · {where}: from warmer springs to earlier blooms")
if res is None:
    st.info(f"Not enough {labels[species].lower()} sites in {where} for a sensitivity. "
            "Pick another species or region.")
else:
    st.plotly_chart(
        stripes_pair_figure(yearly_anomaly(spring, region), res["days_per_F"],
                            f"{res['days_per_F']:.1f} days per °F (page 2)"),
        use_container_width=True, config={"displayModeBar": False},
    )
    st.caption(
        "Each bar is one spring. Top: how much warmer (red) or cooler (blue) it was than "
        f"{BASELINE_LABEL}. Bottom: the same spring times the sensitivity, as days earlier (red) "
        "or later (blue) than a typical bloom in that climate. Same pattern, new units: "
        "the plant clock follows the climate clock."
    )

# ---- 2. Does region matter? ----------------------------------------------------
st.subheader("Does region make a difference?")
if "compare3" not in st.session_state:
    st.session_state["compare3"] = "regions"
compare = st.segmented_control(
    "**Compare**", ["regions", "species"], key="compare3",
    format_func={"regions": f"{labels[species]} in every region",
                 "species": f"Every species in {where}"}.get,
    on_change=_keep_a_choice, args=("compare3", "regions"),
) or "regions"

if compare == "regions":
    rows = []
    for r in regions_present:
        r_dt, _ = delta_t(spring, r)
        r_res = sensitivity(data[(data["Region"] == r) & (data["species"] == species)])
        rows.append(dict(name=r, shift=bloom_shift(r_dt, r_res)))
    highlight, fixed = region, labels[species]
else:
    sub = in_region(data, region)
    rows = [dict(name=labels[s], shift=bloom_shift(dt, sensitivity(sub[sub["species"] == s]))) for s in species_order]
    highlight, fixed = labels[species], region

left, right = st.columns([3, 2], gap="large")
with left:
    st.plotly_chart(shift_bars_figure(rows, highlight), use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Bar = expected days earlier than in a 1950–1979 climate (ΔT × sensitivity, shown on the right). "
        "Line = range from the sensitivity's 95% range. "
        f"A {'region' if compare == 'regions' else 'species'} needs at least {MIN_SITES_FOR_ESTIMATE} "
        "flower sites for an estimate."
    )
with right:
    st.markdown(answer_html(rows, compare, fixed), unsafe_allow_html=True)

with st.expander("How this is calculated"):
    st.markdown(
        f"""
- **ΔT (page 1):** for each site, the average spring (March–June) temperature in {FLOWER_LABEL}
  minus its own {BASELINE_LABEL} average, then averaged over the region's sites. Sites need at
  least {MIN_FLOWER_YEARS} springs in {FLOWER_LABEL}.
- **Sensitivity (page 2):** days earlier per 1 °F warmer spring, from comparing each site's warm
  and cool years with its own average.
- **Bloom shift:** ΔT × sensitivity, for the same region. Its range uses the sensitivity's 95%
  range; the uncertainty in ΔT is smaller and isn't included.
- **Bloom-shift stripes:** each spring's temperature difference from {BASELINE_LABEL} times the
  sensitivity: how much earlier that spring's warmth alone would move the bloom.
- **These are expected shifts, not observed ones.** None of the species has bloom records from
  {BASELINE_LABEL} in these regions, so the shift is worked out from the two clocks rather than
  measured. It assumes plants respond to long-term warming the way they respond to a warm year.
"""
    )