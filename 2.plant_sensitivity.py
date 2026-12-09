"""
Two Clocks — 2 · Plant clock: how strongly does each species respond to a warm spring?

For every species, site and year we take the first-bloom date and the average
temperature of the months leading up to bloom. Each is compared with that same
site's own average, so a dot means "this spring was X °F warmer than usual here,
and the flowers opened Y days earlier than usual here". The slope of the line
through all the dots is the species' sensitivity: days earlier per °F warmer.

Part of the Two Clocks site: start it with   streamlit run app.py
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
NEXT_PAGE = "3.change_over_time.py"   # the "next" link at the bottom (file name, in this folder)
PREV_PAGE = "1.region_temps.py"  # the "back" link at the bottom
# Choices shared by all three pages. Streamlit forgets a widget's value when you leave its page,
# so each page copies its choice into these plain keys, and reads them back when it opens.
SHARED_REGION = "shared_region"      # Region: pages 1, 2 and 3
SHARED_SPECIES = "shared_species"    # Species: pages 2 and 3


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
ALL_SPECIES = "All species"          # every species pooled into one estimate
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}

# Look
GREEN = "#2E7D4F"            # the selected species
GREEN_LIGHT = "#A9CDB7"      # its 95% range
GRAY = "#A9B2AD"             # the other species
GRAY_LIGHT = "#DCE1DE"
INK = "#16201B"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))
# One fixed color per region (the same as page 3's "shift over time" lines)
REGION_COLORS = {"Upper Midwest": "#2a78d6", "Ohio Valley": "#eb6834", "Northeast": "#1baf7a", "Southeast": "#eda100"}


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
# div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
# div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
# .st-key-equation { position: sticky; top: 3.75rem; z-index: 999; background: #FFFFFF; }

/* Keep the equation below the sticky page title */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-equation),
div[data-testid="stLayoutWrapper"]:has(> .st-key-equation),
.st-key-equation {
    position: sticky;
    top: 11.5rem;
    z-index: 1000;
    background: #FFFFFF;
}

.st-key-equation { padding: 6px 0 30px; }
.next { display: flex; flex-direction: column; gap: 4px; background: #16201B; color: #FFFFFF;
        border-radius: 14px; padding: 16px 22px; margin-top: 8px; }
.next-lab { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #A3CDB0; }
.next-q { font-size: 1.05rem; line-height: 1.5; }
.answer { background: #FFF6EC; border: 1px solid #F2D3A6; border-radius: 14px; padding: 16px 20px;
          display: flex; flex-direction: column; gap: 8px; }
.answer-lab {
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #93320F;
}

.answer-big {
    font-size: 1.15rem;
    font-weight: 600;
    line-height: 1.4;
    color: #16201B;
}

.answer-why {
    font-size: 1rem;
    line-height: 1.55;
    color: #4A554F;
}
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
    if res is not None and species_label == ALL_SPECIES:
        q = (f"Taken together, these species open about {res['days_per_F']:.1f} days earlier for every "
             f"1 °F warmer. Spring in {where} has warmed {dt:.1f} °F since {BASELINE_LABEL}, "
             "so how much earlier should they bloom now?")
    elif res is None:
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
            hover.append(f"<b>{name}</b><br>Not enough sites in this region<br>")
        else:
            hover.append(
                f"<b>{name}</b><br>{res['days_per_F']:.2f} days earlier per °F<br>"
                f"95% range: {res['low']:.2f} to {res['high']:.2f}<br>"
                f"{res['n_sites']} sites · {res['n']} site-years<br>"
            )

    fig.add_trace(go.Bar(
        y=[name for name, _ in results], x=[x_max - x_min] * len(results), base=[x_min] * len(results),
        orientation="h", width=0.9,
        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
        customdata=[name for name, _ in results], hoverinfo="skip",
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
    customdata=[[res["low"], res["high"], res["n_sites"], res["n"]]],
    hovertemplate=(
        f"<b>{name}</b><br>"
        "%{x:.2f} days earlier per °F<br>"
        "95% range: %{customdata[0]:.2f} to %{customdata[1]:.2f}<br>"
        "%{customdata[2]} sites · %{customdata[3]} site-years"
        "<extra></extra>"
    ),
    selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
    showlegend=False,
    ))
        
    fig.update_layout(
        height=90 + 52 * max(len(results), 1),
        margin=dict(l=10, r=20, t=30, b=50),
        plot_bgcolor="white", hoverlabel=HOVER_LABEL, barmode="overlay",
        dragmode=False, clickmode="event+select",
        xaxis=dict(
            title="Estimated Days Bloomed Earlier per 1°F Warmer",
            range=[x_min, x_max],
            showgrid=True, gridcolor="#EEF0EE", zeroline=True, zerolinecolor="#9AA39E", fixedrange=True,
        ),
        yaxis=dict(categoryorder="array", categoryarray=labels, fixedrange=True, tickfont=dict(size=14, color=INK),
                   automargin=True, ticksuffix="  "),
    )
    return fig


def _tint(hex_color: str, amount: float) -> str:
    """A solid pastel version of a color: mixed with white (amount = share of the color kept)."""
    h = hex_color.lstrip("#")
    rgb = [round(255 - (255 - int(h[k:k + 2], 16)) * amount) for k in (0, 2, 4)]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def region_sensitivity_figure(rows: list[dict]) -> go.Figure:
    """One compact row per region, all species pooled: a soft pill for the 95% range and a dot
    for the estimate, in the region's own color (the same colors as page 3). Most sensitive on top."""
    have = sorted([r for r in rows if r["res"] is not None], key=lambda r: r["res"]["days_per_F"])
    none = [r for r in rows if r["res"] is None]
    order = [r["name"] for r in none] + [r["name"] for r in have]      # bottom to top
    top = have[-1]["name"] if have else None
    pill = 12                                                          # pill thickness, px
    fig = go.Figure()
    for r in have:
        c = REGION_COLORS.get(r["name"], GRAY)
        lo, hi = r["res"]["low"], r["res"]["high"]
        # the 95% range as a pill: a thick line with round dots on both ends
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[r["name"]] * 2, mode="lines+markers",
            line=dict(color=_tint(c, 0.28), width=pill), marker=dict(size=pill, color=_tint(c, 0.28)),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[r["res"]["days_per_F"]], y=[r["name"]], mode="markers",
            marker=dict(size=18 if r["name"] == top else 15, color=c, line=dict(color="white", width=2.5)),
            customdata=[[lo, hi, r["res"]["n_sites"], r["res"]["n"]]],
            hovertemplate=("<b>%{y}</b><br>%{x:.1f} days earlier per °F<br>95% range %{customdata[0]:.1f} to "
                           "%{customdata[1]:.1f}<br>%{customdata[2]} sites · %{customdata[3]} site-years<extra></extra>"),
            showlegend=False,
        ))
        fig.add_annotation(
            x=hi, y=r["name"], xanchor="left", xshift=12, showarrow=False,
            text=(f"<b>{r['res']['days_per_F']:.1f}</b> d/°F" + ("  🌸" if r["name"] == top else "")),
            font=dict(size=13, color=INK),
        )
    for r in none:
        fig.add_annotation(x=0, y=r["name"], xanchor="left", xshift=6, showarrow=False,
                           text="not enough sites", font=dict(size=12, color="#8A948E"))
    lo = min([r["res"]["low"] for r in have] + [0.0])
    hi = max([r["res"]["high"] for r in have] + [4.0])
    fig.update_layout(
        height=56 + 40 * max(len(rows), 1),
        margin=dict(l=4, r=4, t=6, b=34), plot_bgcolor="white", hoverlabel=HOVER_LABEL,
        xaxis=dict(range=[lo - 0.2, hi + 1.3], showgrid=False, zeroline=True, zerolinecolor="#C9D0CB",
                   zerolinewidth=1, tickvals=list(range(0, int(hi) + 1)),
                   tickfont=dict(size=11, color="#8A948E"), fixedrange=True,
                   title=dict(text="Estimated Days Earlier per 1°F Warmer", font=dict(size=11, color="#8A948E"), standoff=4)),
        yaxis=dict(categoryorder="array", categoryarray=order, fixedrange=True, showgrid=False,
                   tickfont=dict(size=13, color=INK), automargin=True, ticksuffix="  "),
    )
    return fig


def region_sensitivity_html(rows: list[dict]) -> str:
    """Which region's plants respond most to a warm spring, and whether the difference is clear."""
    have = sorted([r for r in rows if r["res"] is not None], key=lambda r: -r["res"]["days_per_F"])
    if len(have) < 2:
        return ('<div class="answer"><span class="answer-lab">Most sensitive region</span>'
                '<span class="answer-big">Not enough regions with data to compare.</span></div>')
    top, low = have[0], have[-1]
    big = (
        f"The {top['name']}. Flowers in this region bloom "
        f"{top['res']['days_per_F']:.1f} days earlier per °F warmer, "
        f"compared with {low['res']['days_per_F']:.1f} days in the {low['name']}."
    )

    clear = (
        f"This suggests that bloom timing in the {top['name']} has a stronger "
        f"relationship with spring temperature than in the {low['name']}. "
        "Combined with how much each region has warmed, these estimates help "
        "show how temperature changes may correlate into shifts in bloom dates."
    )
    return (
    f'<div class="answer">'
    f'<span class="answer-lab">🌸 Most sensitive region</span>'
    f'<span class="answer-big">{big}</span>'
    f'<span class="answer-why">{clear}</span>'
    f'</div>'
    )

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
            "<b>Site S%{customdata[0]} (%{customdata[1]}), Year %{customdata[2]}</b><br>"
            "First bloom on %{customdata[3]} (usually %{customdata[4]}): %{customdata[8]} days<br>"
            "Temp of %{customdata[5]} °F (usually %{customdata[6]}): %{customdata[7]} °F<br>"
            "%{customdata[9]} plant(s)<extra></extra>"
        ),
        showlegend=False,
    ))
    for text, x_, y_, xa, ya in [("Warmer Spring, Earlier Bloom", 1, 0, "right", "bottom"), ("Cooler Spring, Later Bloom", 0, 1, "left", "top")]:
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
            title="Spring Temperature Difference from Site Average (°F)",
            range=[-AXIS_LIMIT_F - 0.3, AXIS_LIMIT_F + 0.3], zeroline=True, zerolinecolor="#C9D0CB",
            gridcolor="#EEF0EE", ticksuffix=" °F", fixedrange=True, automargin=True,
        ),
        yaxis=dict(
            title="Bloom-Date Difference from Site Average (Days)",
            range=[-AXIS_LIMIT_DAYS - 2, AXIS_LIMIT_DAYS + 2], zeroline=True, zerolinecolor="#C9D0CB",
            gridcolor="#EEF0EE", fixedrange=True, automargin=True,
        ),
    )
    return fig


# ---- Links between the pages ---------------------------------------------------
PAGE_LINK_CSS = """
<style>
div[data-testid="stPageLink"] a {
    border: 1px solid #C9D0CB;
    border-radius: 999px;
    padding: 6px 16px;
    background: #FFFFFF;
    width: fit-content;
}

div[data-testid="stPageLink"] a:hover {
    border-color: #2E7D4F;
    background: #F1F7F3;
}

div[data-testid="stPageLink"] a p {
    font-weight: 600;
}

/* Make the page-link container fill its column */
.st-key-page-links [data-testid="stPageLink"] {
    width: 100%;
}

/* Keep the Back button on the left */
.st-key-page-links [data-testid="column"]:first-child
[data-testid="stPageLink"] a {
    margin-right: auto;
}

/* Move the Next button to the right */
.st-key-page-links [data-testid="column"]:last-child
[data-testid="stPageLink"] a {
    margin-left: auto;
}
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
    """A row of links with the Back button on the left and Next button on the right."""
    st.markdown(PAGE_LINK_CSS, unsafe_allow_html=True)

    with st.container(key="page-links"):
        left, spacer, right = st.columns([1, 4, 1])

        with left:
            ok_left = link_to(links[0][0], links[0][1])

        with right:
            ok_right = link_to(links[1][0], links[1][1])

    if not (ok_left and ok_right):
        st.info(
            "The links between pages work when the whole site is started with "
            "`streamlit run app.py` (app.py sits in the same folder as the three page files)."
        )

# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Plant clock", layout="wide")
# st.markdown(
#     """
#     <style>
#     .st-key-species [data-testid="stWidgetLabel"] p,
#     .st-key-plant_region [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
#     </style>
#     """,
#     unsafe_allow_html=True,
# )

# st.caption("STEP 2 · THE PLANT CLOCK")
# st.title("How Do Different Flower Species React to a Warmer Spring?")
st.markdown(
    """
    <style>
    /* Selected dropdown option */
    div[data-baseweb="popover"] [role="option"],
    div[data-baseweb="menu"] [role="option"] {
        border-radius: 4px !important;
    }

    /* Selected or highlighted option */
    div[data-baseweb="popover"] [role="option"][aria-selected="true"],
    div[data-baseweb="popover"] [role="option"][data-highlighted="true"],
    div[data-baseweb="popover"] [role="option"][data-selected="true"],
    div[data-baseweb="menu"] [role="option"][aria-selected="true"],
    div[data-baseweb="menu"] [role="option"][data-highlighted="true"],
    div[data-baseweb="menu"] [role="option"][data-selected="true"] {
        background-color: #fbebed !important;
        color: #c53948 !important;
        border: 1px solid #c53948 !important;
        font-weight: 600 !important;
    }

    /* Nested text */
    div[data-baseweb="popover"] [role="option"]:is([aria-selected="true"], [data-highlighted="true"], [data-selected="true"]) *,
    div[data-baseweb="menu"] [role="option"]:is([aria-selected="true"], [data-highlighted="true"], [data-selected="true"]) * {
        color: #c53948 !important;
    }

    .st-key-species [data-testid="stWidgetLabel"] p,
    .st-key-plant_region [data-testid="stWidgetLabel"] p {
        font-size: 1.2rem;
    }

    /* Make the expander heading larger */
    div[data-testid="stExpander"] summary p {
        font-size: 1.2rem;
        font-weight: 600;
    }

    /* Add space around the expander */
    div[data-testid="stExpander"] {
        margin-top: 1.5rem !important;
        margin-bottom: 1.5rem !important;
    }

    /* Hide the link icon that appears beside headings */
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }

    /* Make the entire title container sticky */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > .st-key-page-title),
    div[data-testid="stLayoutWrapper"]:has(> .st-key-page-title),
    .st-key-page-title {
        position: sticky;
        top: 3.75rem;
        z-index: 1001;
        background: white;
    }

    /* Keep the title left-aligned */
    .st-key-page-title {
        padding: 0.5rem 0;
        text-align: left;
    }

    .st-key-page-title h1,
    .st-key-page-title [data-testid="stMarkdownContainer"] {
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(key="page-title"):
    st.caption("STEP 2 · THE PLANT CLOCK")
    st.title("How Do Different Flower Species React to a Warmer Spring?")

st.write(
    "This page explores how the timing of flower blooms relate to spring temperature. "
    "It shows how many days earlier each species tends to bloom when spring "
    "is 1°F warmer, with estimates broken down by region. "
    "These relationships help us understand how the spring temperature trends shown "
    "on the Climate Clock page may relate to flower bloom timing."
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
labels = {ALL_SPECIES: ALL_SPECIES} | {s: SPECIES[s]["label"] for s in species_order}
species_options = [ALL_SPECIES] + species_order     # "All species" pools every species into one estimate


def species_rows(df: pd.DataFrame, species_key: str) -> pd.DataFrame:
    """The site-years for one species, or for every species when "All species" is chosen."""
    return df if species_key == ALL_SPECIES else df[df["species"] == species_key]


def _keep_a_choice(key: str, fallback: str, shared_key: str) -> None:
    """If the selected tab is clicked again (unselecting it), go back to the fallback.
    Either way, remember the choice for the other pages."""
    if st.session_state.get(key) is None:
        st.session_state[key] = fallback
    st.session_state[shared_key] = st.session_state[key]


# Controls: species, then region

# Controls: filters on the left, charts on the right
filter_col, chart_left, chart_right = st.columns([1.5, 4, 4], gap="medium")

with filter_col:
    st.markdown("### Filters")

# Open on the species and region picked on any page
if "_clicked_species" in st.session_state:
    st.session_state[SHARED_SPECIES] = st.session_state.pop("_clicked_species")

shared = st.session_state.get(SHARED_SPECIES)
st.session_state["species"] = shared if shared in species_options else species_order[0]

with filter_col:
    species = st.selectbox(
        "Species",
        species_options,
        format_func=labels.get,
        key="species",
        on_change=_keep_a_choice,
        args=("species", species_order[0], SHARED_SPECIES),
    )

st.session_state[SHARED_SPECIES] = species

# Regions where any species has sites
regions_present = [r for r in REGIONS if r in set(data["Region"].dropna())]
shared = st.session_state.get(SHARED_REGION, ALL)
st.session_state["plant_region"] = shared if shared in [ALL] + regions_present else ALL

with filter_col:
    region = st.selectbox(
        "Region",
        [ALL] + regions_present,
        key="plant_region",
        on_change=_keep_a_choice,
        args=("plant_region", ALL, SHARED_REGION),
    )

st.session_state[SHARED_REGION] = region

# # Open on the species and region picked on any page (page 3 shares both, page 1 the region)
# if "_clicked_species" in st.session_state:   # a row clicked in the "Every species compared" chart
#     st.session_state[SHARED_SPECIES] = st.session_state.pop("_clicked_species")
# shared = st.session_state.get(SHARED_SPECIES)
# st.session_state["species"] = shared if shared in species_options else species_order[0]
# species = st.segmented_control(
#     "**Species**", species_options, format_func=labels.get, key="species",
#     on_change=_keep_a_choice, args=("species", species_order[0], SHARED_SPECIES),
# ) or species_order[0]
# st.session_state[SHARED_SPECIES] = species

# # Regions where any species has sites; the list stays the same whichever species is picked
# regions_present = [r for r in REGIONS if r in set(data["Region"].dropna())]
# shared = st.session_state.get(SHARED_REGION, ALL)
# st.session_state["plant_region"] = shared if shared in [ALL] + regions_present else ALL
# region = st.segmented_control(
#     "**Region**", [ALL] + regions_present, key="plant_region",
#     on_change=_keep_a_choice, args=("plant_region", ALL, SHARED_REGION),
# ) or ALL
# st.session_state[SHARED_REGION] = region

in_region = data if region == ALL else data[data["Region"] == region]
chosen = species_rows(in_region, species)
res = sensitivity(chosen)

delta_ts = load_region_delta_t()
dt, dt_sites = delta_ts.get(region, (float("nan"), 0))
with equation_slot:
    st.markdown(equation_html(dt, dt_sites, region, labels[species], res), unsafe_allow_html=True)

# left, right = st.columns([5, 6], gap="large")
region_label = "All regions" if region == ALL else region

# with left:
with chart_left:
    st.subheader("How Bloom Dates Have Shifted")
    # "All species" (every species pooled) is the top row, then each species
    results = [(labels[s], sensitivity(species_rows(in_region, s))) for s in species_options]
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
    f"The dot shows the estimated change in bloom date, while the bar shows the range "
    f"of uncertainty around that estimate."
    )

# with right:
with chart_right:
    st.subheader("How Spring Temperature Relates to Bloom Timing")

    if chosen.empty:
        st.info(f"No {labels[species].lower()} sites with at least {MIN_YEARS_PER_SITE} years in {region}. "
                "Pick another species or region.")
    else:
        st.plotly_chart(scatter_figure(chosen, res, labels[species]), use_container_width=True, config={"displayModeBar": False})        
         # Description
        region_label = "All regions" if region == ALL else region
        species_label = labels[species]
        note = (
            f"This scatterplot shows {species_label.lower()} across {region_label}, "
            f"covering {chosen['Site_ID'].nunique()} sites and "
            f"{len(chosen):,} site-years. "
            "Each dot represents one species at one site in one year, comparing "
            "that year's March to June average temperature and bloom date with "
            "the usual averages for that species at that site. "
        )

        if res is not None:
            note += (
                f"The trend line summarizes the relationship between temperature "
                f"and bloom-date differences (r = {res['r']:.2f}). "
            )
        else:
            note += (
                "No trend line is shown because this selection does not have "
                "enough sites, site-year observations, or variation in temperature "
                "to estimate the relationship. "
            )

        clipped = (
            (chosen["bloom_diff_days"].abs() > AXIS_LIMIT_DAYS)
            | (chosen["temp_diff_F"].abs() > AXIS_LIMIT_F)
        ).sum()

        if clipped:
            note += f"{clipped} dot(s) beyond the axes are shown at the edge."

        st.caption(note)

# ---- Which region is most sensitive? (fixed: all species, every region) --------
st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)
st.subheader("Which region is most sensitive to a warmer spring?")
region_rows = [dict(name=r, res=sensitivity(data[data["Region"] == r])) for r in regions_present]

st.markdown(
    """
    <style>
    .st-key-region-callout {
        position: relative;
        top: -30px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="small")

with left:
    st.plotly_chart(
        region_sensitivity_figure(region_rows),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.caption(
        "Each dot represents the estimated number of days earlier flowers bloom "
        "for every 1°F warmer, with all species pooled together within "
        "each region. The shaded bar shows the 95% confidence interval around "
        "the estimate. "
    )

with right:
    with st.container(key="region-callout"):
        st.markdown(region_sensitivity_html(region_rows), unsafe_allow_html=True)


with st.expander("About the Data and Analysis"):
    st.markdown(
        f"""
#### 1. Flower observations
- **First bloom:** For each plant and year, we use the first day it was observed with open flowers. For the historical lilac records, we use the corresponding "first bloom" phenophases.
- **Site-year average:** When multiple plants of the same species are observed at one site, their first-bloom dates are averaged into one date for that site and year.
- **Bloom dates included:** Observations after day {LATEST_BLOOM_DOY} (mid-July) are excluded to avoid including late-season reblooms.

#### 2. Spring temperatures
- **Temperature measure:** We use the average of the monthly mean temperatures from March through June at each site. The same months are used for every species.
- **Matching observations:** A site-year is included only when both a bloom date and all four months of temperature data are available.

#### 3. Comparing each site with itself
- **Site averages:** For each species at each site, we calculate the average bloom date and spring temperature across all included years.
- **Year-to-year differences:** Each year's bloom date and temperature are compared with those averages. This helps account for differences between locations: a dot shows whether a particular spring was warmer or cooler, and whether flowers bloomed earlier or later than usual at that site.
- **Sites included:** A site must have at least {MIN_YEARS_PER_SITE} years with both bloom and temperature data.

#### 4. Estimating bloom sensitivity
- **Sensitivity:** We estimate the relationship between temperature differences and bloom-date differences using a regression line through the origin. The result is reported as the estimated number of days earlier per 1°F warmer.
- **95% confidence interval:** The range around each estimate accounts for the fact that observations from the same site may be related across years. At least {MIN_SITES_FOR_ESTIMATE} sites and 10 site-year observations are required to show an estimate.

#### 5. Comparing species and regions
- **Individual species:** Each species gets its own estimate using its available site-year observations.
- **All species:** Site-year observations from all species are pooled into one estimate. Each observation is still compared with its own species' average at that site. Species with more observations contribute more to the pooled estimate.
- **Regional comparison:** The regional chart pools all species separately within each region. It uses the same method as the "All species" estimate, but calculates sensitivity for each region independently.

These estimates describe associations between spring temperature and bloom timing; they do not establish that temperature changes alone cause flowers to bloom earlier or later.
"""
)

# ---- Handoff to page 3 -------------------------------------------------------
st.markdown(next_page_html(dt, region, labels[species], res), unsafe_allow_html=True)
page_links([(PREV_PAGE, "← Back: Climate clock"), (NEXT_PAGE, "Next: Bloom shift →")])
