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

# --------------------------------------------------------------------------
# Settings — keep these the same as pages 1 and 2
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_final_combined 2.csv"     # Name, Longitude, Latitude, Year, Month, tmin_F, tmean_F, tmax_F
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
RUNNING_YEARS = 10                   # "shift over time" chart: running average of this many springs
# "Shift over time" chart: one fixed color per region (colorblind-safe categorical order)
REGION_COLORS = {"Upper Midwest": "#2a78d6", "Ohio Valley": "#eb6834", "Northeast": "#1baf7a", "Southeast": "#eda100"}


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


def running_shift(spring: pd.DataFrame, region: str, sens: float) -> pd.DataFrame:
    """Expected days earlier vs 1950–1979, year by year: the region's average spring anomaly,
    smoothed over the last RUNNING_YEARS springs, times the sensitivity. Starts once a full
    window is available (1959 for a 10-year window)."""
    d = in_region(spring, region).groupby("Year")["anomaly_F"].mean()
    smooth = d.rolling(RUNNING_YEARS, min_periods=RUNNING_YEARS).mean().dropna()
    return pd.DataFrame({"Year": smooth.index, "days": smooth.values * sens})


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
      border: 1px solid #E1E5E1; border-radius: 14px; padding: 6px 8px; background: #FFFFFF; }
.eq-box { border-radius: 10px; padding: 6px 12px; display: flex; flex-direction: column; gap: 2px; }
.eq-on { border: 2px solid #16201B; }
.eq-done { border: 1px solid #E1E5E1; background: #F5F6F3; }
.eq-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #5B6660; }
.eq-on .eq-lab { color: #2E7D4F; }
.eq-v { font-size: 1.35rem; font-weight: 700; line-height: 1.2; color: #16201B; }
.eq-on .eq-v { color: #1F5F3A; }
.eq-cap { font-size: 0.78rem; line-height: 1.3; color: #4A554F; }
.eq-op { display: flex; align-items: center; justify-content: center; font-size: 1.6rem; color: #7A847E; }
/* Keep the equation strip pinned below Streamlit's top bar while the page scrolls */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
.st-key-equation { position: sticky; top: 3.75rem; z-index: 999; background: #FFFFFF; }
.st-key-equation { padding: 6px 0 8px; gap: 0.5rem; }
.answer { background: #FFF6EC; border: 1px solid #F2D3A6; border-radius: 14px; padding: 16px 20px;
          display: flex; flex-direction: column; gap: 8px; }
.answer-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #93320F; }
.answer-big { font-size: 1.2rem; font-weight: 600; line-height: 1.35; color: #16201B; }
.answer-why { font-size: 0.92rem; line-height: 1.5; color: #4A554F; }
.st-key-equation [data-testid="stHorizontalBlock"] { align-items: center; margin-bottom: -6px; }
/* Species dropdown: show every option at once, no scrolling inside the list.
   Newer Streamlit caps the list with max-height; older versions give it a fixed 300px height. */
body [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] { max-height: none !important; }
body [data-testid="stSelectboxVirtualDropdown"] div[style*="overflow"] { height: auto !important; max-height: none !important; }
.st-key-compare3 [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }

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


def shift_over_time_figure(lines: list[dict]) -> go.Figure:
    """Expected days earlier over time, one line per region or species.

    Each line dict: name, data (Year, days), color, width, label (show an end label or not).
    Highlighted lines are drawn last so they sit on top."""
    fig = go.Figure()
    for ln in sorted(lines, key=lambda l: l["width"]):
        d = ln["data"]
        fig.add_trace(go.Scatter(
            x=d["Year"], y=d["days"], mode="lines", name=ln["name"],
            line=dict(color=ln["color"], width=ln["width"], dash=ln.get("dash", "solid")),
            hovertemplate=f"<b>{ln['name']}</b> · %{{x}}<br>%{{y:.1f}} days earlier<extra></extra>",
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
        fig.add_annotation(
            x=ln["data"]["Year"].iloc[-1], y=y_lab, xanchor="left", xshift=8, showarrow=False, align="left",
            text=f"<b>{ln['name']}</b> {y:.1f} d", font=dict(size=12, color=INK),
        )
    fig.update_layout(
        height=420, margin=dict(l=70, r=190, t=10, b=40), plot_bgcolor="white",
        hoverlabel=HOVER_LABEL, hovermode="closest",
        xaxis=dict(gridcolor="#EEF0EE", fixedrange=True, dtick=10,
                   range=[float(all_years.min()) - 0.5, float(all_years.max()) + 0.5]),
        yaxis=dict(title=dict(text="Expected days earlier vs 1950–1979", standoff=12), automargin=True,
                   gridcolor="#EEF0EE",
                   zeroline=True, zerolinecolor="#9AA39E", fixedrange=True),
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

st.caption("STEP 3 · PUTTING THE CLOCKS TOGETHER")
st.title("So How Far Have Blooms Moved, and Does Region Matter?")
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


# The selectors live in the pinned strip, in one compact row above the equation, so they stay
# in view while scrolling through the charts: species is a dropdown, region is a row of pills.
# Open on the species and region picked on any page (page 2 shares both, page 1 the region)
shared = st.session_state.get(SHARED_SPECIES)
st.session_state["species3"] = (shared if shared in species_options else
                                "common lilac" if "common lilac" in species_order else species_order[0])
regions_present = [r for r in REGIONS if r in set(spring["Region"])]
shared = st.session_state.get(SHARED_REGION, ALL)
st.session_state["region3"] = shared if shared in [ALL] + regions_present else ALL

with equation_slot:
    pick_species, pick_region = st.columns([2, 5], gap="small")
    with pick_species:
        species = st.selectbox(
            "Species", species_options, format_func=labels.get, key="species3", label_visibility="collapsed",
            on_change=_keep_a_choice, args=("species3", species_options[0], SHARED_SPECIES),
        )
    with pick_region:
        region = st.segmented_control(
            "Region", [ALL] + regions_present, key="region3", label_visibility="collapsed",
            on_change=_keep_a_choice, args=("region3", ALL, SHARED_REGION),
        ) or ALL
    equation_box = st.empty()
st.session_state[SHARED_SPECIES] = species
st.session_state[SHARED_REGION] = region

# The three numbers for the chosen species and region
dt, dt_sites = delta_t(spring, region)
res = sensitivity(species_rows(in_region(data, region), species))
shift = bloom_shift(dt, res)
equation_box.markdown(equation_html(dt, dt_sites, res, shift, region, labels[species]), unsafe_allow_html=True)

where = "the four regions" if region == ALL else f"the {region}"
# Sensitivity of the chosen species in each region (used by the charts below)
sens_rows = [dict(name=r, res=sensitivity(species_rows(data[data["Region"] == r], species))) for r in regions_present]
# ---- 1. Does region matter? The Compare choice drives both charts below ----------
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
        r_res = next(x["res"] for x in sens_rows if x["name"] == r)
        rows.append(dict(name=r, shift=bloom_shift(r_dt, r_res)))
    highlight, fixed = region, labels[species]
else:
    sub = in_region(data, region)
    rows = [dict(name=labels[s], shift=bloom_shift(dt, sensitivity(sub[sub["species"] == s]))) for s in species_order]
    highlight, fixed = labels[species], region

# ---- 2. Expected shift over time ---------------------------------------------------
st.subheader(
    f"Expected shift over time · {labels[species]} in every region" if compare == "regions"
    else f"Expected shift over time · every species in {where}"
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
            width=3 if (r == region) else (2.2 if on else 1.6), label=True,
        ))
    note = (f"Each line follows its own region's spring temperatures, times how strongly "
            f"{labels[species].lower()} responds there. Lines that pull apart show that place matters.")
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
    note = ("All lines follow the same warming curve, because the species share one place; they differ only "
            "in how strongly each species responds. The highlighted line is the species selected above. "
            "Hover over a gray line to see which species it is.")
if lines:
    st.plotly_chart(shift_over_time_figure(lines), use_container_width=True, config={"displayModeBar": False})
    st.caption(
        f"Expected days earlier than in a {BASELINE_LABEL} climate, using a {RUNNING_YEARS}-year running "
        f"average of spring (March–June) temperature, so each point covers the {RUNNING_YEARS} springs up to "
        f"that year. {note}"
    )
else:
    st.info("Not enough sites to draw this chart. Pick another species or region.")


# ---- 3. Expected shift in the flower years (bars) --------------------------------
st.subheader(f"Expected shift in {FLOWER_LABEL}" + (f" · {labels[species]} in every region" if compare == "regions" else f" · every species in {where}"))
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

with st.expander("About the Data and Analysis"):
    st.markdown(
        f"""
        #### 1. Spring temperature change
        - **Temperature difference (ΔT):** For each site, we calculate the average March–June temperature during {FLOWER_LABEL} and compare it with that site's average during {BASELINE_LABEL}. These differences are then averaged across sites within each region.
        - **Sites included:** A site must have at least {MIN_FLOWER_YEARS} years of spring temperature data during {FLOWER_LABEL} and available baseline temperature data.

        #### 2. Bloom sensitivity
        - **Sensitivity estimate:** For each species, we estimate how many days earlier it tends to bloom for every 1°F increase in spring temperature. This is based on comparing each site's yearly temperatures and bloom dates with its own averages.
        - **Regional estimates:** Sensitivity is calculated separately for each region when comparing regions. When "All species" is selected, observations from all species are pooled into one estimate.
        - **95% confidence interval:** The range around each estimate accounts for the possibility that observations from the same site may be related across years.

        #### 3. Estimating bloom shifts
        - **Expected bloom shift:** We multiply the regional temperature change (ΔT) by the species' bloom sensitivity to estimate how many days earlier it may bloom compared with a {BASELINE_LABEL} climate.
        - **Uncertainty range:** The range shown reflects the 95% confidence interval for bloom sensitivity. Uncertainty in the temperature change (ΔT) is not included.

        #### 4. Tracking shifts over time
        - **Running average:** For each year, we calculate the average spring temperature anomaly over the previous {RUNNING_YEARS} years. This smooths out individual year-to-year fluctuations.
        - **Estimated shift:** The running temperature average is multiplied by the species' sensitivity to estimate how bloom timing may have shifted over time.

        #### 5. Important limitation
        - **Expected, not observed, shifts:** These are estimates rather than directly measured historical changes. None of the selected species has bloom records from {BASELINE_LABEL} in these regions.
        - **Assumption:** The calculation assumes that plants respond to long-term warming in a similar way to how they respond to temperature differences between individual years.

        These estimates describe associations between spring temperature and bloom timing; they do not establish that temperature changes alone cause flowers to bloom earlier or later.
        """
    )

# ---- Back to the other pages -------------------------------------------------
page_links([(PREV_PAGE, "← Back: Plant clock")])