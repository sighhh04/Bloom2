"""
Two Clocks — 2 · Sensitivity: how strongly does each species respond to a warm spring?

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
TEMPERATURE_CSV = DATA_DIR / "temperature_spring.csv.gz"
FLOWERS_CSV = DATA_DIR / "combined_phenology_npn.csv"    # USA-NPN individual phenometrics download

SPRING_MONTHS = [3, 4, 5, 6]         # March–June, the same "spring" as page 1

# Spring warming (ΔT) for the region, worked out exactly as on page 1 (used in the next-question box)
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
LABEL_PLOT_WIDTH = 380       # species chart: typical plot width in pixels, used to leave room for the labels
REGION_X_RANGE = (-4, 1)     # region chart: x axis, in days per °F (negative = earlier)
# Species with no data in a region: grayed out in the filters (keys as in SPECIES, regions as in REGIONS)
NO_DATA = {
    "Upper Midwest": ["flowering dogwood", "American beech"],
    "Southeast": ["silver maple"],
}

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
MUTED = "#5B6660"
TOP_CHART_HEIGHT = 560     # the scatter and the species chart: same height, so they line up
TICK_FONT = dict(size=12, color=MUTED)
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))
# One fixed color per region (the same as page 3's "shift over time" lines)
# Colorblind-safe: no red–green pair (checked for protan, deutan and tritan vision)
REGION_COLORS = {"Upper Midwest": "#2a78d6", "Ohio Valley": "#e08a00", "Northeast": "#a64ca6", "Southeast": "#5bb8e8"}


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
# Sensitivity box and next-page box
# --------------------------------------------------------------------------
EQUATION_CSS = """
<style>
.tile { display: flex; flex-direction: column; background: #EEF7F1; border: 2px solid #2E7D4F;
        border-radius: 16px; padding: 14px 16px 16px; margin-top: 14px;
        box-shadow: 0 2px 10px rgba(22, 32, 27, 0.08); }
.tile-lab { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #2E7D4F; }
.tile-num { font-size: 2.6rem; font-weight: 800; line-height: 1.1; color: #16201B; margin-top: 4px; }
.tile-unit { font-size: 0.9rem; font-weight: 600; line-height: 1.3; color: #16201B; margin-bottom: 8px; }
.tile-txt { font-size: 0.85rem; line-height: 1.4; color: #4A554F; }
.next { display: flex; flex-direction: column; gap: 4px; background: #E4EBDF; color: #16201B;
        border: 1px solid #C9D6C4; border-radius: 14px; padding: 16px 22px; margin-top: 8px; }
.next-lab { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: #2E7D4F; }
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


def sensitivity_box_html(res: dict | None, region: str, species_label: str) -> str:
    """The page's key number, in a big box like page 1's spring warming box."""
    where = "the four regions" if region == ALL else f"the {region}"
    if res is None:
        num, unit, txt = "n/a", "", f"Not enough {species_label.lower()} sites in {where} for an estimate"
    else:
        num, unit = f"{res['days_per_F']:.1f}", "days earlier bloom per 1 °F warmer spring"
        txt = f"{species_label} in {where}"
    return f"""
<div class="tile" role="group" aria-label="Sensitivity">
  <span class="tile-lab">🌸 Sensitivity</span>
  <span class="tile-num">{num}</span>
  <span class="tile-unit">{unit}</span>
  <span class="tile-txt">{txt}</span>
</div>
"""


def next_page_html(dt: float, region: str, species_label: str, res: dict | None) -> str:
    where = "the four eastern regions" if region == ALL else f"the {region}"
    if res is not None and species_label == ALL_SPECIES:
        q = (f"Together, these species bloom about {res['days_per_F']:.1f} days earlier for every 1 °F of warming, "
             f"and spring in {where} is {dt:.1f} °F warmer than in {BASELINE_LABEL}. "
             "How many days earlier should they be blooming today?")
    elif res is None:
        q = (f"There aren't enough {species_label.lower()} sites in {where} to measure its response. "
             "Pick another species or region to see how far blooms have moved.")
    else:
        q = (f"{species_label} blooms about {res['days_per_F']:.1f} days earlier for every 1 °F of warming, "
             f"and spring in {where} is {dt:.1f} °F warmer than in {BASELINE_LABEL}. "
             "How many days earlier should it be blooming today?")
    return f"""
<div class="next">
  <span class="next-lab">Next question</span>
  <span class="next-q">{q}</span>
</div>
"""


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def sensitivity_range(results: list[tuple[str, dict | None]]) -> tuple[float, float]:
    """The species chart's x range: wide enough for every bar, with room for each name to its left.

    Plotted as "days later per °F": earlier = negative = left of the baseline. Label widths are
    in pixels, so this uses a typical plot width (LABEL_PLOT_WIDTH); a wider screen just gets a
    little more space. Pass every region's rows to get one range that fits them all.
    """
    shown = [(n, r) for n, r in results if r is not None]
    W = LABEL_PLOT_WIDTH
    left = [(-r["high"], 6.3 * len(n) + 10) for n, r in shown]      # each bar's left end, and its name's width
    x_max = max([1.5] + [-r["low"] + 0.6 for _, r in shown])       # just past the rightmost bar
    span = max([(x_max - lo) / max(1 - px / W, 0.3) for lo, px in left] + [6.0])
    return x_max - span, x_max


def _range_text(lo: float, hi: float) -> str:
    """The 95% range for the pop-up, as plotted (negative = earlier), in short lines."""
    if lo * hi > 0:                                      # all on one side of the baseline
        return f"Range {min(abs(lo), abs(hi)):.1f}–{max(abs(lo), abs(hi)):.1f} days"
    return f"Range {abs(lo):.1f} earlier<br>to {abs(hi):.1f} later"


def sensitivity_figure(results: list[tuple[str, dict | None]], selected: str,
                       x_range: tuple[float, float] | None = None) -> go.Figure:
    """One row per species, around a baseline in the middle: earlier bloom to the left, later
    to the right, so every number shown is positive (how many days, not a sign). Dot = estimate,
    bar = 95% range. Each species' name sits just left of its bar, and its number above the dot.
    The baseline sits right of center, since most species bloom earlier and need the room.
    The selected species is green; one without enough sites gets a short gray note instead.
    x_range fixes the axis (the page passes one that fits every region, so it doesn't jump).

    Each row also has an invisible full-width band behind it. It carries the hover box and
    makes the whole row clickable: clicking a row selects that species (see the page code).
    """
    fig = go.Figure()
    shown = [(name, res) for name, res in results if res is not None]
    labels = [name for name, _ in results][::-1]    # all species, first one at the top
    x_min, x_max = x_range or sensitivity_range(results)
    span = x_max - x_min

    fig.add_trace(go.Bar(
        y=[name for name, _ in results], x=[x_max - x_min] * len(results), base=[x_min] * len(results),
        orientation="h", width=0.9,
        marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
        # "none", not "skip": no hover box, but the band still takes clicks, so one click anywhere
        # on a row selects it ("skip" made only the small dot clickable)
        customdata=[name for name, _ in results], hoverinfo="none",
        hoverlabel=dict(align="left"),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        showlegend=False,
    ))
    for name, res in results:
        on = name == selected
        if res is None:
            fig.add_annotation(                     # left of the baseline, like the other names
                x=0, y=name, xanchor="right", xshift=-8, showarrow=False,
                text=f"{name} · <i>not enough sites</i>",
                font=dict(color=GREEN if on else "#8A948E", size=12),
            )
            continue
        est = -res["days_per_F"]                    # negative = earlier
        lo, hi = -res["high"], -res["low"]
        word = "earlier" if est <= 0 else "later"
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[name, name], mode="lines",
            line=dict(color=GREEN_LIGHT if on else GRAY_LIGHT, width=8),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[est], y=[name], mode="markers",
            marker=dict(size=13, color=GREEN if on else GRAY, line=dict(color="white", width=2)),
            # A narrow pop-up (short lines, small text) so it fits to the right of the dot: Plotly
            # puts it on the left only when there isn't room on the right.
            hovertemplate=f"<b>{name}</b><br>{abs(est):.1f} days {word}<br>per 1 °F warmer<br>"
                          f"{_range_text(lo, hi)}<br>{res['n_sites']} sites<extra></extra>",
            hoverlabel=dict(font=dict(size=12)),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            showlegend=False,
        ))
        # Name just left of the bar, number above the dot
        fig.add_annotation(                         # the selected species: green and bold
            x=lo, y=name, xanchor="right", xshift=-8, showarrow=False, text=f"<b>{name}</b>" if on else name,
            font=dict(color=GREEN if on else "#5B6660", size=13),
        )
        fig.add_annotation(
            x=est, y=name, yshift=15, xanchor="center", showarrow=False, text=f"<b>{abs(est):.1f}</b>",
            font=dict(color=GREEN if on else "#5B6660", size=12),
        )

    step = 2 if span <= 16 else 4
    ticks = list(range(-int(-x_min // step) * step, int(x_max // step) * step + 1, step))
    fig.update_layout(
        height=max(TOP_CHART_HEIGHT, 100 + 40 * len(results)),
        margin=dict(l=10, r=10, t=44, b=56),
        plot_bgcolor="white", hoverlabel=HOVER_LABEL, barmode="overlay",
        dragmode=False, clickmode="event+select",
        xaxis=dict(
            range=[x_min, x_max], tickvals=ticks, ticktext=[str(abs(t)) for t in ticks],
            showgrid=True, gridcolor="#EEF0EE", zeroline=True, zerolinecolor="#5B6660", zerolinewidth=1.5,
            fixedrange=True, tickfont=TICK_FONT,
        ),
        yaxis=dict(categoryorder="array", categoryarray=labels, fixedrange=True, showticklabels=False),
    )
    # Axis title, with which way is which on either side of it
    # Above the chart: which way is which, on either side of the baseline. Under it: the axis title.
    for text, anchor, shift in [("← Earlier", "right", -6), ("Later →", "left", 6)]:     # same wording as page 3
        fig.add_annotation(text=text, xref="x", yref="paper", x=0, y=1, xshift=shift, yshift=10,
                           xanchor=anchor, yanchor="bottom", showarrow=False, font=dict(size=12, color=INK))
    fig.add_annotation(text="Days per 1 °F warmer spring", xref="paper", yref="paper", x=0.5, y=0, yshift=-28,
                       xanchor="center", yanchor="top", showarrow=False, font=dict(size=12, color="#5B6660"))
    return fig


def _tint(hex_color: str, amount: float) -> str:
    """A solid pastel version of a color: mixed with white (amount = share of the color kept)."""
    h = hex_color.lstrip("#")
    rgb = [round(255 - (255 - int(h[k:k + 2], 16)) * amount) for k in (0, 2, 4)]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def region_sensitivity_figure(rows: list[dict], x_range: tuple[float, float] = REGION_X_RANGE) -> go.Figure:
    """One row per region, all species pooled, laid out like the species chart above: earlier
    bloom to the left of the baseline, later to the right, positive numbers either side.
    A soft pill for the 95% range and a dot for the estimate, in the region's own color (as on
    page 3); the region names run down the left and each number sits above its dot. Most
    sensitive on top. The x axis is fixed (REGION_X_RANGE)."""
    have = sorted([r for r in rows if r["res"] is not None], key=lambda r: r["res"]["days_per_F"])
    none = [r for r in rows if r["res"] is None]
    order = [r["name"] for r in none] + [r["name"] for r in have]      # bottom to top
    top = have[-1]["name"] if have else None
    pill = 7                                                           # pill thickness, px (petite)
    x_min, x_max = x_range
    fig = go.Figure()
    for r in have:
        c = REGION_COLORS.get(r["name"], GRAY)
        est = -r["res"]["days_per_F"]                                  # negative = earlier = left
        lo, hi = -r["res"]["high"], -r["res"]["low"]
        word = "earlier" if est <= 0 else "later"
        # the 95% range as a pill: a thick line with round dots on both ends
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[r["name"]] * 2, mode="lines+markers",
            line=dict(color=_tint(c, 0.28), width=pill), marker=dict(size=pill, color=_tint(c, 0.28)),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[est], y=[r["name"]], mode="markers",
            marker=dict(size=11 if r["name"] == top else 9, color=c, line=dict(color="white", width=1.5)),
            customdata=[[abs(est), word, r["res"]["low"], r["res"]["high"], r["res"]["n_sites"], r["res"]["n"]]],
            hovertemplate=("<b>%{y}</b><br>%{customdata[0]:.1f} days %{customdata[1]} per °F warmer<br>"
                           "95% range %{customdata[2]:.1f} to %{customdata[3]:.1f} days earlier<br>"
                           "%{customdata[4]} sites · %{customdata[5]} site-years<extra></extra>"),
            showlegend=False,
        ))
        fig.add_annotation(                                            # number, above the dot
            x=est, y=r["name"], yshift=11, xanchor="center", showarrow=False,
            text=f"<b>{abs(est):.1f}</b>", font=dict(size=10, color=INK),
        )
    for r in none:
        fig.add_annotation(x=x_min, y=r["name"], xanchor="left", xshift=6, showarrow=False,
                           text="<i>not enough sites</i>", font=dict(size=10, color="#8A948E"))

    # Whole-day ticks, positive either side of the baseline
    ticks = list(range(int(np.ceil(x_min)), int(np.floor(x_max)) + 1))
    fig.update_layout(
        height=78 + 30 * max(len(rows), 1),                           # petite: 30 px a row
        margin=dict(l=6, r=6, t=30, b=44), hoverlabel=HOVER_LABEL,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",   # see-through: sits on the box's color
        xaxis=dict(range=[x_min, x_max], tickvals=ticks, ticktext=[str(abs(t)) for t in ticks],
                   showgrid=True, gridcolor="#EEF0EE", zeroline=True, zerolinecolor="#5B6660", zerolinewidth=1.2,
                   fixedrange=True, tickfont=dict(size=10, color="#8A948E")),
        yaxis=dict(categoryorder="array", categoryarray=order, fixedrange=True, showgrid=False,
                   tickvals=order, ticktext=[n + ("  🌸" if n == top else "") for n in order],
                   tickfont=dict(size=11, color=INK), automargin=True, ticksuffix=" "),
    )
    for text, anchor, shift in [("← Earlier bloom", "right", -6), ("Later bloom →", "left", 6)]:
        fig.add_annotation(text=text, xref="x", yref="paper", x=0, y=1, xshift=shift, yshift=6,
                           xanchor=anchor, yanchor="bottom", showarrow=False, font=dict(size=10, color="#16201B"))
    fig.add_annotation(text="Days per 1 °F warmer spring", xref="paper", yref="paper", x=0.5, y=0, yshift=-22,
                       xanchor="center", yanchor="top", showarrow=False, font=dict(size=10, color="#5B6660"))
    return fig


def region_sensitivity_html(rows: list[dict]) -> str:
    """Which region's plants respond most to a warm spring: the answer in words, and every region
    ranked with its number, in one box in the top region's color (blue for the Upper Midwest)."""
    have = sorted([r for r in rows if r["res"] is not None], key=lambda r: -r["res"]["days_per_F"])
    none = [r for r in rows if r["res"] is None]
    if len(have) < 2:
        return ('<div class="answer"><span class="answer-lab">Region most sensitive to temperature change</span>'
                '<span class="answer-big">Not enough regions with data to compare.</span></div>')
    top, low = have[0], have[-1]
    c = REGION_COLORS.get(top["name"], GREEN)
    big = f"The {top['name']}"          # just the name: its number is in the list beside it
    hi_d, lo_d = top["res"]["days_per_F"], low["res"]["days_per_F"]
    if lo_d > 0.2:
        why = f"Its flowers shift about {hi_d / lo_d:.1f}× as many days as the {low['name']}'s."
    else:
        why = f"Its flowers shift {hi_d:.1f} days; the {low['name']}'s barely shift at all."
    # The ranked list: a dot in each region's chart color, its name, and its number
    items = ""
    for k, r in enumerate(have):
        first = k == 0
        items += (
            f'<li class="rank-row{" rank-top" if first else ""}">'
            f'<i class="rank-dot" style="background:{REGION_COLORS.get(r["name"], GRAY)}"></i>'
            f'<span class="rank-name">{r["name"]}</span>'
            f'<span class="rank-num">{r["res"]["days_per_F"]:.1f}</span></li>'
        )
    for r in none:
        items += (f'<li class="rank-row"><i class="rank-dot" style="background:{GRAY_LIGHT}"></i>'
                  f'<span class="rank-name">{r["name"]}</span><span class="rank-num rank-na">not enough sites</span></li>')
    return (
        f'<div class="answer region-answer" style="background:{_tint(c, 0.1)}; border:2px solid {c};">'
        f'<div class="region-words">'
        f'<span class="answer-lab" style="color:{c};">🌸 Region most sensitive to temperature change</span>'
        f'<span class="answer-big" style="font-size:2rem; line-height:1.15; margin:0.2rem 0 0.35rem;">{big}</span>'
        f'<span class="answer-why">{why}</span></div>'
        f'<div class="region-list"><span class="rank-head">Days earlier per 1 °F warmer spring · all species</span>'
        f'<ol class="rank">{items}</ol></div>'
        f'</div>'
    )


def scatter_figure(d: pd.DataFrame, res: dict | None, species_label: str) -> go.Figure:
    """Each dot: one site in one year, compared with that site's own average."""
    # Temperature across and bloom date up: the fitted line predicts bloom date from temperature,
    # so with these axes it is both the line of best fit and the sensitivity in the box.
    x = d["temp_diff_F"].clip(-AXIS_LIMIT_F, AXIS_LIMIT_F)               # across: spring temperature vs usual
    y = d["bloom_diff_days"].clip(-AXIS_LIMIT_DAYS, AXIS_LIMIT_DAYS)     # up: bloom date vs usual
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
        marker=dict(size=8, color=GREEN, opacity=0.5, line=dict(width=1, color="white")),
        customdata=hover,
        hovertemplate=(
            "<b>Site S%{customdata[0]} (%{customdata[1]}), Year %{customdata[2]}</b><br>"
            "First bloom on %{customdata[3]} (usually %{customdata[4]}): %{customdata[8]} days<br>"
            "Temp of %{customdata[5]} °F (usually %{customdata[6]}): %{customdata[7]} °F<br>"
            "%{customdata[9]} plant(s)<extra></extra>"
        ),
        showlegend=False,
    ))
    # warmer spring = right, earlier bloom = down
    for text, x_, y_, xa, ya, c in [("Warmer Spring, Earlier Bloom", 1, 0, "right", "bottom", "#C8541F"),
                                    ("Cooler Spring, Later Bloom", 0, 1, "left", "top", "#3B73B9")]:
        # A white label background, drawn on top of the dots and the line, keeps the words readable
        fig.add_annotation(text=text, xref="paper", yref="paper", x=x_, y=y_, xanchor=xa, yanchor=ya,
                           showarrow=False, font=dict(size=12, color=c),
                           bgcolor="rgba(255,255,255,0.92)", borderpad=4)
    if res is not None:
        # the fitted line: days = slope × °F
        temps = np.array([-AXIS_LIMIT_F, AXIS_LIMIT_F])
        fig.add_trace(go.Scatter(
            x=temps, y=res["slope"] * temps, mode="lines",
            line=dict(color=INK, width=2.5), hoverinfo="skip", showlegend=False,
        ))
    fig.update_layout(
        height=TOP_CHART_HEIGHT,
        margin=dict(l=80, r=10, t=44, b=56),   # room on the left for the earlier/later labels; top and bottom match the species chart
        plot_bgcolor="white", hoverlabel=HOVER_LABEL,
        xaxis=dict(
            range=[-AXIS_LIMIT_F - 0.3, AXIS_LIMIT_F + 0.3], zeroline=True, zerolinecolor="#C9D0CB",
            gridcolor="#EEF0EE", ticksuffix=" °F", fixedrange=True, automargin=False, tickfont=TICK_FONT,
        ),
        yaxis=dict(
            range=[-AXIS_LIMIT_DAYS - 2, AXIS_LIMIT_DAYS + 2], zeroline=True, zerolinecolor="#5B6660",
            zerolinewidth=1.5, gridcolor="#EEF0EE", fixedrange=True, automargin=False, tickfont=TICK_FONT,
            # positive numbers either way from 0, as on the species chart; the labels say which way is which
            # no title: the ticks carry the unit (as the x axis shows °F) and the labels beside the axis
            # say which way is earlier
            tickvals=list(range(-40, 41, 10)), ticktext=[f"{abs(t)} d" for t in range(-40, 41, 10)],
        ),
    )
    # At the top and bottom ends of the y axis, as on page 3: later bloom up, earlier bloom down
    for text, y_, anchor in (("↑ Later", 1, "bottom"), ("↓ Earlier", 0, "top")):
        fig.add_annotation(text=text, xref="paper", yref="paper", x=0, y=y_, xshift=-16,
                           xanchor="right", yanchor=anchor, showarrow=False, font=dict(size=12, color=INK))
    # Axis title in the same place and style as the species chart's
    fig.add_annotation(text="Spring temperature vs site average (°F)", xref="paper", yref="paper", x=0.5, y=0,
                       yshift=-28, xanchor="center", yanchor="top", showarrow=False, font=dict(size=12, color=MUTED))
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
st.set_page_config(page_title="Two Clocks · Sensitivity", layout="wide")
# st.markdown(
#     """
#     <style>
#     .st-key-species [data-testid="stWidgetLabel"] p,
#     .st-key-plant_region [data-testid="stWidgetLabel"] p { font-size: 1.5rem; }
#     </style>
#     """,
#     unsafe_allow_html=True,
# )

# st.caption("STEP 2 · SENSITIVITY")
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
        font-size: 0.95rem;
        font-weight: 600;
    }

    /* The filters box: a little tighter between its items */
    .st-key-filters { gap: 0.6rem !important; }
    /* One-line titles over the two charts, the same size so the charts line up */
    .chart-title { font-size: clamp(1.05rem, 1.3vw, 1.2rem); font-weight: 700; color: #16201B; line-height: 1.3;
                   white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin: 0.15rem 0 0 0; }

    .filters-head { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                    color: #5B6660; margin-bottom: 0.6rem; }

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
    st.caption("STEP 2 · SENSITIVITY")
    st.title("How Do Different Flower Species React to a Warmer Spring?")

st.write(
    "Sensitivity is how many days earlier a species blooms for every 1 °F warmer spring. "
    "This page measures it for each species and compares it across regions."
)

data = load_site_years()

st.markdown(EQUATION_CSS, unsafe_allow_html=True)       # styles for the sensitivity box and the boxes at the bottom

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
# chart_right (the scatter plot) comes second and chart_left (the species chart) third
filter_col, chart_right, chart_left = st.columns([2.4, 4, 4], gap="medium")   # wide enough for "Flowering dogwood"

# The filters sit in a bordered box, so they read as a menu
try:
    filters_box = filter_col.container(border=True, key="filters")
except TypeError:                                   # older Streamlit: no key on containers
    filters_box = filter_col.container(border=True)
with filters_box:
    st.markdown('<div class="filters-head">Filters</div>', unsafe_allow_html=True)

# Regions where any species has sites
regions_present = [r for r in REGIONS if r in set(data["Region"].dropna())]
region_options = [ALL] + regions_present

# Species/region pairs with no data (NO_DATA, in the settings at the top) are grayed out and
# can't be picked in the dropdowns: a species in the Region list, a region in the Species list.
has_data = {(s, r): s not in NO_DATA.get(r, []) for s in species_options for r in region_options}

# Open on the species and region picked on any page
if "_clicked_species" in st.session_state:
    st.session_state[SHARED_SPECIES] = st.session_state.pop("_clicked_species")
start_species = st.session_state.get(SHARED_SPECIES)
start_species = start_species if start_species in species_options else species_order[0]
start_region = st.session_state.get(SHARED_REGION, ALL)
start_region = start_region if start_region in region_options else ALL
if not has_data[(start_species, start_region)]:      # e.g. a pair picked on page 3: keep the species
    start_region = ALL
st.session_state["species"] = start_species
st.session_state["plant_region"] = start_region


def _pick(key: str, shared_key: str) -> None:
    """A new species or region was picked. If the pair has no data (a grayed-out choice, picked
    with the keyboard), go back to the previous choice and say why. Otherwise remember the
    choice for the other pages."""
    new_species = st.session_state["species"]
    new_region = st.session_state["plant_region"]
    if has_data[(new_species, new_region)]:
        st.session_state[shared_key] = st.session_state[key]
        return
    st.session_state[key] = st.session_state.get(shared_key)        # the previous choice
    where = "the four regions" if new_region == ALL else f"the {new_region}"
    st.session_state["_no_data_note"] = f"There's no {labels[new_species].lower()} data in {where}."


with filters_box:
    species = st.selectbox(
        "Species", species_options, format_func=labels.get, key="species",
        on_change=_pick, args=("species", SHARED_SPECIES),
    )
    region = st.selectbox(
        "Region", region_options, key="plant_region",
        on_change=_pick, args=("plant_region", SHARED_REGION),
    )
st.session_state[SHARED_SPECIES] = species
st.session_state[SHARED_REGION] = region
if "_no_data_note" in st.session_state:
    st.toast(st.session_state.pop("_no_data_note"))

# Gray out the choices with no data. A dropdown's list is drawn outside the filters box, so each
# rule applies while that dropdown is open (its input says aria-expanded="true") and picks the
# options by position. pointer-events: none makes them unclickable.
gray_rules = []
for widget_key, options, no_data in [
    ("species", species_options, [not has_data[(s, region)] for s in species_options]),
    ("plant_region", region_options, [not has_data[(species, r)] for r in region_options]),
]:
    for k, off in enumerate(no_data):
        if off:
            gray_rules.append(
                f'body:has(.st-key-{widget_key} input[aria-expanded="true"]) [role="option"]:nth-child({k + 1})'
                " { opacity: 0.35; pointer-events: none; cursor: default; }"
            )
if gray_rules:
    st.markdown("<style>" + "\n".join(gray_rules) + "</style>", unsafe_allow_html=True)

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
with filter_col:                                     # the key number, right below the filters
    st.markdown(sensitivity_box_html(res, region, labels[species]), unsafe_allow_html=True)

# left, right = st.columns([5, 6], gap="large")
region_label = "All regions" if region == ALL else region

# with left:
with chart_left:
    st.markdown('<div class="chart-title">Sensitivity by Species</div>', unsafe_allow_html=True)
    # "All species" (every species pooled) is the top row, then each species
    results = [(labels[s], sensitivity(species_rows(in_region, s))) for s in species_options]
    # One x range for every region, so the axis stays put when the region changes
    every_region = [data if r == ALL else data[data["Region"] == r] for r in [ALL] + regions_present]
    fixed_range = sensitivity_range([(labels[s], sensitivity(species_rows(df, s)))
                                     for df in every_region for s in species_options])
    fig = sensitivity_figure(results, labels[species], fixed_range)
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
    by_label = {v: k for k, v in labels.items()}

    def find_label(value):
        if isinstance(value, str):
            return value if value in by_label else None

        if isinstance(value, (list, tuple, np.ndarray)):
            for item in value:
                result = find_label(item)
                if result is not None:
                    return result

        return None


    clicked_label = None

    for point in points:
        # Check y first because it contains the species name on both trace types.
        clicked_label = find_label(point.get("y"))

        if clicked_label is None:
            clicked_label = find_label(point.get("customdata"))

        if clicked_label is not None:
            break

    # (a species with no data in this region can't be picked, as in the dropdown)
    if (clicked_label is not None and by_label[clicked_label] != species
            and has_data[(by_label[clicked_label], region)]):
        st.session_state["_clicked_species"] = by_label[clicked_label]
        st.session_state["_sens_clicks"] = st.session_state.get("_sens_clicks", 0) + 1
        st.rerun()

# with right:
with chart_right:
    st.markdown('<div class="chart-title">Temperature vs. Bloom Date</div>', unsafe_allow_html=True)

    if chosen.empty:
        st.info(f"No {labels[species].lower()} sites with at least {MIN_YEARS_PER_SITE} years in {region}. "
                "Pick another species or region.")
    else:
        st.plotly_chart(scatter_figure(chosen, res, labels[species]), use_container_width=True, config={"displayModeBar": False})        
         # Description
        region_label = "All regions" if region == ALL else region
        species_label = labels[species]
        def green(text: str) -> str:              # the chosen species and region, in the page's green
            return f'<span style="color:{GREEN}; font-weight:600">{text}</span>'
        # Same "dot = … · line = …" style as the caption under the species chart
        note = (f"{green(species_label)}, {green(region_label.lower() if region == ALL else region_label)}"
                " · dot = one site in one year")
        note += " · line = trend" if res is not None else " · too few sites for a trend line"

        clipped = (
            (chosen["bloom_diff_days"].abs() > AXIS_LIMIT_DAYS)
            | (chosen["temp_diff_F"].abs() > AXIS_LIMIT_F)
        ).sum()

        if clipped:
            note += f" · {clipped} dot(s) beyond the axes sit at the edge"

        st.caption(note, unsafe_allow_html=True)

# ---- Which region is most sensitive? (fixed: all species, every region) --------
st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)
region_rows = [dict(name=r, res=sensitivity(data[data["Region"] == r])) for r in regions_present]

st.markdown(
    """
    <style>
    .region-answer { display: grid; grid-template-columns: 1.3fr 1fr; gap: 24px; align-items: center;
                     max-width: 840px; margin-left: auto; margin-right: auto;
                     flex-direction: unset; }
    .region-words { display: flex; flex-direction: column; gap: 8px; }
    .rank-head { display: block; font-size: 0.78rem; color: #5B6660; margin-bottom: 6px; }
    .rank { list-style: none; margin: 0; padding: 0; }
    .rank-row { display: flex; align-items: center; gap: 10px; padding: 7px 0; margin: 0;
                border-top: 1px solid rgba(22, 32, 27, 0.08); font-size: 1rem; color: #16201B; }
    .rank-row:first-child { border-top: none; }
    .rank-dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; flex: none; }
    .rank-name { flex: 1; }
    .rank-num { font-weight: 700; font-variant-numeric: tabular-nums; }
    .rank-top .rank-name, .rank-top .rank-num { font-weight: 800; }
    .rank-na { font-weight: 400; font-style: italic; color: #8A948E; }
    </style>
    """,
    unsafe_allow_html=True,
)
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
page_links([(PREV_PAGE, "← Back: Spring warming"), (NEXT_PAGE, "Next: Bloom shift →")])