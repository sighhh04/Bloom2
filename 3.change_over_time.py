"""
Two Clocks — 3 · Keeping pace: who has moved earlier since the 1950s, and who hasn't?

Two numbers for each species and decade, both compared with 1950–1979:
  • Observed shift   — how much earlier (or later) first bloom really came, at sites with
                        bloom records both in 1950–1979 and in that decade.
  • Predicted shift  — how much earlier warming alone would make it:
                        (spring warming at the site) × (the species' sensitivity from page 2).
Where nobody watched the plants in 1950–1979 (all red maple sites), only the prediction exists.

Run on its own with:   streamlit run pages/3_Keeping_pace.py
Needs:                 pip install streamlit pandas numpy plotly
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------
# Settings — kept the same as pages 1 and 2
# --------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "Data"
TEMPERATURE_CSV = DATA_DIR / "temperature_final_combined 2.csv"
FLOWERS_CSV = DATA_DIR / "combined_pheonology_npn.csv"

SPRING_MONTHS = [3, 4, 5, 6]          # March–June, as on pages 1 and 2
BASELINE_YEARS = (1950, 1979)         # "then", as on page 1
BASELINE_LABEL = f"{BASELINE_YEARS[0]}–{BASELINE_YEARS[1]}"
DECADES = [1980, 1990, 2000, 2010, 2020]   # "now"; the 2020s run 2020–2025
LATEST_BLOOM_DOY = 200                # as on page 2
MIN_YEARS_PER_SITE = 5                # as on page 2 (used for the sensitivity)
MIN_BASELINE_YEARS = 3                # an observed shift needs ≥3 bloom years in 1950–1979 at the site
MIN_SITES_OBSERVED = 5                # show an observed decade only if at least this many sites have it
SHIFT_LIMIT_DAYS = 10                 # map: 10+ days earlier gets the darkest green
CALENDAR_DAYS = (60, 152)             # calendar runs March 1 – June 1 (day of year)

SPECIES = {
    "common lilac": dict(
        label="Common lilac",
        phenophases=["Open flowers (lilac)", "First bloom (historic eastern lilac)", "First bloom (historic western lilac)"],
    ),
    "Arnold Red honeysuckle": dict(
        label="Arnold Red honeysuckle",
        phenophases=["Open flowers (honeysuckle)", "First bloom (historic honeysuckle)"],
    ),
    "red maple": dict(label="Red maple", phenophases=["Open flowers"]),
}

REGIONS = {
    "Northwest": ["WA", "OR", "ID"],
    "West": ["CA", "NV"],
    "Southwest": ["AZ", "NM", "UT", "CO"],
    "Northern Rockies & Plains": ["MT", "WY", "ND", "SD", "NE"],
    "Upper Midwest": ["MN", "WI", "MI", "IA"],
    "Ohio Valley": ["IL", "IN", "OH", "KY", "TN", "WV", "MO"],
    "South": ["KS", "OK", "TX", "AR", "LA", "MS"],
    "Southeast": ["AL", "GA", "FL", "SC", "NC", "VA"],
    "Northeast": ["ME", "NH", "VT", "NY", "MA", "RI", "CT", "NJ", "PA", "DE", "MD", "DC"],
}
ALL = "All regions"
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}
LOWER_48 = [s for states in REGIONS.values() for s in states if s != "DC"]

# Look (matches the mockup)
GREEN = "#2E7D4F"          # this decade / earlier / observed
GREEN_PALE = "#DCE3DE"     # the 1950s window
ORANGE = "#C8541F"         # later
INK = "#16201B"            # predicted line
MUTED = "#5B6660"
LAND_COLOR = "#F5F6F3"
STATE_LINE_COLOR = "#C9D0CB"
HOVER_LABEL = dict(bgcolor="white", bordercolor="#9AA39E", font=dict(color=INK, size=13))


def decade_of(year: pd.Series) -> pd.Series:
    """1987 -> 1980; 2020–2025 all count as the 2020s."""
    return np.where(year >= 2020, 2020, (year // 10) * 10)


def decade_label(decade: int) -> str:
    return "2020s (2020–2025)" if decade == 2020 else f"{decade}s"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_data
def load_spring_temps() -> pd.DataFrame:
    """March–June average temperature for every site and year (years with all 4 months)."""
    temps = pd.read_csv(TEMPERATURE_CSV, usecols=["Name", "Longitude", "Latitude", "Year", "Month", "tmean_F"])
    temps["Site_ID"] = temps["Name"].str[1:].astype(int)
    spring = (
        temps[temps["Month"].isin(SPRING_MONTHS)]
        .groupby(["Site_ID", "Year"])
        .agg(temp_F=("tmean_F", "mean"), months=("tmean_F", "size"),
             Longitude=("Longitude", "first"), Latitude=("Latitude", "first"))
        .reset_index()
    )
    return spring[spring["months"] == len(SPRING_MONTHS)].drop(columns="months")


@st.cache_data
def load_blooms() -> pd.DataFrame:
    """First bloom per species, site and year (plants at a site averaged), with that spring's temperature."""
    flowers = pd.read_csv(
        FLOWERS_CSV,
        usecols=["Site_ID", "State", "Common_Name", "Individual_ID", "Phenophase_Description",
                 "First_Yes_Year", "First_Yes_DOY"],
    )
    keep = pd.Series(False, index=flowers.index)
    for species, info in SPECIES.items():
        keep |= (flowers["Common_Name"] == species) & flowers["Phenophase_Description"].isin(info["phenophases"])
    flowers = flowers[keep & flowers["First_Yes_DOY"].between(1, LATEST_BLOOM_DOY)]

    per_plant = (
        flowers.groupby(["Common_Name", "Site_ID", "Individual_ID", "First_Yes_Year"], as_index=False)
        .agg(doy=("First_Yes_DOY", "min"), State=("State", "first"))
    )
    blooms = (
        per_plant.groupby(["Common_Name", "Site_ID", "First_Yes_Year"], as_index=False)
        .agg(bloom_doy=("doy", "mean"), State=("State", "first"))
        .rename(columns={"Common_Name": "species", "First_Yes_Year": "Year"})
    )
    blooms = blooms.merge(load_spring_temps()[["Site_ID", "Year", "temp_F"]], on=["Site_ID", "Year"], how="inner")
    years_per_site = blooms.groupby(["species", "Site_ID"])["Year"].transform("size")
    blooms = blooms[years_per_site >= MIN_YEARS_PER_SITE].copy()
    blooms["Region"] = blooms["State"].map(STATE_TO_REGION)
    return blooms.reset_index(drop=True)


@st.cache_data
def species_sensitivity() -> dict:
    """Days of bloom shift per °F for each species (negative = earlier), measured as on page 2:
    every site compared with its own average, all regions together."""
    blooms = load_blooms()
    slopes = {}
    for species, g in blooms.groupby("species"):
        by_site = g.groupby("Site_ID")
        x = g["temp_F"] - by_site["temp_F"].transform("mean")
        y = g["bloom_doy"] - by_site["bloom_doy"].transform("mean")
        slopes[species] = float((x * y).sum() / (x * x).sum())
    return slopes


@st.cache_data
def observed_shifts() -> pd.DataFrame:
    """One row per species, site and decade where the site has bloom records both in
    1950–1979 and in that decade. The prediction uses the temperatures of those same years."""
    blooms = load_blooms()
    slopes = species_sensitivity()
    rows = []
    for (species, site), g in blooms.groupby(["species", "Site_ID"]):
        base = g[g["Year"].between(*BASELINE_YEARS)]
        if len(base) < MIN_BASELINE_YEARS:
            continue
        later = g[g["Year"] > BASELINE_YEARS[1]].assign(decade=lambda t: decade_of(t["Year"]))
        for decade, h in later.groupby("decade"):
            warming = h["temp_F"].mean() - base["temp_F"].mean()
            rows.append(dict(
                species=species, Site_ID=site, decade=int(decade),
                State=g["State"].iloc[0], Region=g["Region"].iloc[0],
                observed_days=h["bloom_doy"].mean() - base["bloom_doy"].mean(),
                predicted_days=slopes[species] * warming,
                warming_F=warming, years_then=len(base), years_now=len(h),
            ))
    return pd.DataFrame(rows)


@st.cache_data
def predicted_shifts() -> pd.DataFrame:
    """One row per species, site and decade for every site: the shift warming alone predicts,
    using the site's full temperature record (every year, not only years with bloom records)."""
    spring = load_spring_temps()
    slopes = species_sensitivity()
    base = spring[spring["Year"].between(*BASELINE_YEARS)].groupby("Site_ID")["temp_F"].mean()
    later = spring[spring["Year"] > BASELINE_YEARS[1]].assign(decade=lambda t: decade_of(t["Year"]))
    by_decade = later.groupby(["Site_ID", "decade"])["temp_F"].mean().reset_index()
    by_decade["warming_F"] = by_decade["temp_F"] - by_decade["Site_ID"].map(base)

    sites = load_blooms()[["species", "Site_ID", "State", "Region"]].drop_duplicates(["species", "Site_ID"])
    out = sites.merge(by_decade[["Site_ID", "decade", "warming_F"]], on="Site_ID")
    out["predicted_days"] = out["species"].map(slopes) * out["warming_F"]
    coords = spring.drop_duplicates("Site_ID").set_index("Site_ID")[["Longitude", "Latitude"]]
    return out.join(coords, on="Site_ID")


def summarize(obs: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Per decade: average observed shift (with 95% range across sites), the prediction for
    those same sites, and the prediction for every site."""
    rows = []
    for decade in DECADES:
        o = obs[obs["decade"] == decade]
        p = pred[pred["decade"] == decade]
        n = len(o)
        enough = n >= MIN_SITES_OBSERVED
        half = 1.96 * o["observed_days"].std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
        rows.append(dict(
            decade=decade, n_observed=n,
            observed=o["observed_days"].mean() if enough else np.nan,
            observed_half_range=half if enough else np.nan,
            predicted_same_sites=o["predicted_days"].mean() if enough else np.nan,
            predicted_all_sites=p["predicted_days"].mean() if len(p) else np.nan,
            warming_all_sites=p["warming_F"].mean() if len(p) else np.nan,
            n_all_sites=len(p),
        ))
    return pd.DataFrame(rows)


def days_text(days: float) -> str:
    """-4.6 -> '4.6 days earlier', +1.2 -> '1.2 days later'."""
    if pd.isna(days):
        return "—"
    if round(days, 1) == 0:
        return "no change"
    return f"{abs(days):.1f} days {'earlier' if days < 0 else 'later'}"


# --------------------------------------------------------------------------
# Numbers for the calendar and the reality check
# --------------------------------------------------------------------------
@st.cache_data
def bloom_windows() -> pd.DataFrame:
    """Each species' usual bloom window under 1950–1979 springs: every site-year's first bloom,
    adjusted to the site's 1950–1979 spring temperature, then the middle half (25th–75th
    percentile) of those dates."""
    blooms = load_blooms()
    slopes = species_sensitivity()
    spring = load_spring_temps()
    base_temp = spring[spring["Year"].between(*BASELINE_YEARS)].groupby("Site_ID")["temp_F"].mean()
    adjusted = blooms["bloom_doy"] - blooms["species"].map(slopes) * (blooms["temp_F"] - blooms["Site_ID"].map(base_temp))
    return (
        blooms.assign(adjusted=adjusted)
        .groupby("species")["adjusted"]
        .quantile([0.25, 0.75]).unstack()
        .rename(columns={0.25: "start", 0.75: "end"})
    )


def doy_label(doy: float) -> str:
    from datetime import date, timedelta
    d = date(2025, 1, 1) + timedelta(days=int(round(doy)) - 1)
    return f"{d:%b} {d.day}"


def shift_label(days: float, warming: float) -> str:
    if round(days) == 0:
        text = "no change"
    else:
        text = f"{abs(days):.0f} days {'earlier' if days < 0 else 'later'}"
    return f"{text} ({warming:+.1f} °F)"


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def calendar_figure(rows: pd.DataFrame, decade: int) -> go.Figure:
    """One row per species: wide gray bar = 1950s window, thin green bar = the window moved by
    the decade's expected shift. The label on the right gives the shift and the warming."""
    names = rows["label"].tolist()[::-1]                 # first species at the top
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=rows["label"], x=rows["end"] - rows["start"], base=rows["start"], orientation="h",
        width=0.55, marker=dict(color=GREEN_PALE, cornerradius=12), name=BASELINE_LABEL,
        customdata=np.stack([rows["start"].map(doy_label), rows["end"].map(doy_label)], axis=-1),
        hovertemplate="<b>%{y}</b><br>" + BASELINE_LABEL + ": %{customdata[0]} – %{customdata[1]}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=rows["label"], x=rows["end"] - rows["start"], base=rows["start"] + rows["shift"], orientation="h",
        width=0.25, marker=dict(color=GREEN, cornerradius=6), name=decade_label(decade),
        customdata=np.stack([(rows["start"] + rows["shift"]).map(doy_label),
                             (rows["end"] + rows["shift"]).map(doy_label), rows["text"]], axis=-1),
        hovertemplate="<b>%{y}</b><br>" + decade_label(decade) + ": %{customdata[0]} – %{customdata[1]}"
                      "<br>%{customdata[2]}<extra></extra>",
    ))
    for _, r in rows.iterrows():
        fig.add_annotation(text=f"<b>{r['text']}</b>", x=1.0, xref="paper", xanchor="left", y=r["label"],
                           showarrow=False, font=dict(size=13, color=INK), xshift=10)
    month_starts = [60, 91, 121, 152]
    fig.update_layout(
        barmode="overlay", height=90 + 62 * len(rows), margin=dict(l=10, r=175, t=34, b=10),
        plot_bgcolor="white", hoverlabel=HOVER_LABEL, showlegend=False,
        xaxis=dict(range=list(CALENDAR_DAYS), tickvals=month_starts, ticktext=["Mar", "Apr", "May", "Jun"],
                   side="top", gridcolor="#F1F3F1", showgrid=True, fixedrange=True, tickfont=dict(color=MUTED)),
        yaxis=dict(categoryorder="array", categoryarray=names, fixedrange=True, automargin=True,
                   tickfont=dict(size=14, color=INK), ticksuffix="  "),
    )
    return fig


def reality_check_figure(summary: pd.DataFrame) -> go.Figure:
    """Lilac: observed shift (dots) against the shift warming predicts for the same sites (line)."""
    s = summary.dropna(subset=["observed"])
    labels = [decade_label(d).split(" ")[0] for d in s["decade"]]
    fig = go.Figure()
    fig.add_hline(y=0, line_color="#E1D3C2", line_width=1)
    fig.add_trace(go.Scatter(
        x=labels, y=s["predicted_same_sites"], mode="lines", line=dict(color=INK, width=2), name="Predicted",
        hovertemplate="%{x}: predicted %{y:+.1f} days<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=labels, y=s["observed"], mode="markers", marker=dict(size=10, color=GREEN), name="Observed",
        customdata=s["n_observed"],
        hovertemplate="%{x}: observed %{y:+.1f} days<br>%{customdata} sites<extra></extra>",
    ))
    fig.update_layout(
        height=150, margin=dict(l=0, r=0, t=6, b=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False, hoverlabel=HOVER_LABEL,
        xaxis=dict(fixedrange=True, tickfont=dict(size=11, color=MUTED)),
        yaxis=dict(fixedrange=True, ticksuffix=" d", tickfont=dict(size=10, color=MUTED), gridcolor="#F1E6D6",
                   zeroline=False),
    )
    return fig


def shift_map_figure(points: pd.DataFrame) -> go.Figure:
    """Every species-site: green dots, darker = more days earlier; orange = later."""
    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        locations=LOWER_48, locationmode="USA-states", z=[0] * len(LOWER_48),
        colorscale=[[0, LAND_COLOR], [1, LAND_COLOR]], showscale=False,
        marker_line_color=STATE_LINE_COLOR, marker_line_width=0.5, hoverinfo="skip",
    ))
    earlier = points[points["predicted_days"] <= 0]
    later = points[points["predicted_days"] > 0]
    for d, color in [(earlier, None), (later, ORANGE)]:
        if d.empty:
            continue
        marker = dict(size=10, line=dict(width=0.75, color="white"))
        if color is None:   # earlier: pale → dark green with the number of days
            marker.update(color=(-d["predicted_days"]).clip(0, SHIFT_LIMIT_DAYS).tolist(),
                          colorscale=[[0, "#E3EFE7"], [1, GREEN]], cmin=0, cmax=SHIFT_LIMIT_DAYS, showscale=False)
        else:
            marker.update(color=color, opacity=0.85)
        fig.add_trace(go.Scattergeo(
            lon=d["Longitude"].tolist(), lat=d["Latitude"].tolist(), mode="markers", marker=marker,
            customdata=np.stack([d["Site_ID"].astype(str), d["State"].fillna("—"), d["label"],
                                 d["predicted_days"].map(days_text), d["warming_F"].map("{:+.1f}".format)],
                                axis=-1).tolist(),
            hovertemplate="<b>Site S%{customdata[0]}</b> (%{customdata[1]}) · %{customdata[2]}<br>"
                          "Expected %{customdata[3]}<br>Spring %{customdata[4]} °F vs " + BASELINE_LABEL
                          + "<extra></extra>",
            showlegend=False,
        ))
    fig.update_geos(
        scope="usa", projection_type="albers usa",
        showland=False, showsubunits=False, showcountries=False, showcoastlines=False,
        showlakes=False, bgcolor="rgba(0,0,0,0)", fitbounds="locations",
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=0, b=0), dragmode=False, hoverlabel=HOVER_LABEL)
    return fig


MAP_LEGEND = f"""
<div style="display:flex;align-items:center;gap:8px;font-size:12px;color:#4A554F;flex-wrap:wrap">
  <span style="width:12px;height:12px;border-radius:6px;background:{ORANGE};display:inline-block"></span><span>later</span>
  <span style="margin-left:8px">no change</span>
  {"".join(f'<span style="width:24px;height:10px;border-radius:2px;background:{GREEN};opacity:{o};display:inline-block"></span>'
           for o in [0.12, 0.3, 0.48, 0.65, 0.82, 1])}
  <span>{SHIFT_LIMIT_DAYS}+ days earlier</span>
</div>
"""


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Two Clocks · Keeping pace", layout="wide")
st.markdown(
    """
    <style>
    .st-key-pace_decade [data-testid="stWidgetLabel"] p { font-size: 1rem; font-weight: 600; }
    .kp-step { font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #2E7D4F; }
    .kp-card-title { font-size: 17px; font-weight: 600; margin: 0; }
    .kp-card-note { font-size: 12px; color: #5B6660; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<span class="kp-step">Step 3 · Keeping pace</span>', unsafe_allow_html=True)
st.title("Who has moved earlier since the 1950s, and who hasn't?")
st.write(
    f"Expected shift = how much spring (March–June) warmed at each site since {BASELINE_LABEL} × how "
    "sensitive the species is. Step through the decades to watch the calendar move."
)

blooms = load_blooms()
slopes = species_sensitivity()
pred_all = predicted_shifts()
obs_all = observed_shifts()
windows = bloom_windows()
species_order = [s for s in SPECIES if s in set(blooms["species"])]


def _keep_decade() -> None:
    """Clicking the selected decade again keeps it selected."""
    if st.session_state.get("pace_decade") is None:
        st.session_state["pace_decade"] = DECADES[-1]


if "pace_decade" not in st.session_state:
    st.session_state["pace_decade"] = DECADES[-1]
decade = st.segmented_control(
    f"Compare {BASELINE_LABEL} with", DECADES, format_func=lambda d: decade_label(d).split(" ")[0],
    key="pace_decade", on_change=_keep_decade,
) or DECADES[-1]
dec_name = decade_label(decade).split(" ")[0]

# One row per species for the calendar: 1950s window, the decade's expected shift and warming
rows = []
for s in species_order:
    p = pred_all[(pred_all["species"] == s) & (pred_all["decade"] == decade)]
    shift, warming = p["predicted_days"].mean(), p["warming_F"].mean()
    rows.append(dict(species=s, label=SPECIES[s]["label"], start=windows.loc[s, "start"], end=windows.loc[s, "end"],
                     shift=shift, warming=warming, text=shift_label(shift, warming)))
rows = pd.DataFrame(rows).sort_values("start")          # earliest bloomer first

left, right = st.columns([6, 5], gap="large")

with left:
    with st.container(border=True):
        t1, t2 = st.columns([3, 2])
        t1.markdown(f'<p class="kp-card-title">Expected bloom, 1950s vs {dec_name}</p>', unsafe_allow_html=True)
        t2.markdown(f'<p class="kp-card-note" style="text-align:right">Gray = 1950s · green = {dec_name}</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(calendar_figure(rows, decade), use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            '<span class="kp-card-note">Bars span the middle half of first-bloom dates across each species\' sites, '
            f"under {BASELINE_LABEL} springs. Red maple's eastern sites barely warmed until the 2010s.</span>",
            unsafe_allow_html=True,
        )

        # Reality check: lilac, observed vs predicted at the same sites
        lilac = summarize(obs_all[obs_all["species"] == "common lilac"], pred_all[pred_all["species"] == "common lilac"])
        observed = lilac.dropna(subset=["observed"])
        if not observed.empty:
            # describe the chosen decade if it has observations, otherwise the last observed decade
            pick = observed[observed["decade"] == decade]
            r = (pick if not pick.empty else observed).iloc[-1]
            note = "" if not pick.empty else f" No sites were watched both then and in the {dec_name}, so this shows the last decade that has them."
            st.markdown(
                """<style>.st-key-reality { background:#FFF6EC; border:1px solid #F2D3A6; border-radius:10px;
                   padding:12px 14px; }</style>""",
                unsafe_allow_html=True,
            )
            with st.container(key="reality"):
                c1, c2, c3 = st.columns([6, 5, 2], vertical_alignment="center")
                c1.markdown(
                    f"**Reality check: lilac, 1950s → {decade_label(int(r['decade'])).split(' ')[0]}**  \n"
                    f'<span class="kp-card-note">Observed blooms moved about {abs(r["observed"]):.0f} days '
                    f'{"earlier" if r["observed"] < 0 else "later"}; warming alone predicts about '
                    f'{abs(r["predicted_same_sites"]):.0f} at the same {int(r["n_observed"])} sites.{note}</span>',
                    unsafe_allow_html=True,
                )
                c2.plotly_chart(reality_check_figure(lilac), use_container_width=True, config={"displayModeBar": False})
                c3.markdown('<span class="kp-card-note">Line = predicted<br>Dots = observed<br>Lower = earlier</span>',
                            unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown(f'<p class="kp-card-title">Expected shift by site, 1950s → {dec_name}</p>'
                    '<span class="kp-card-note">Lilac and honeysuckle sites mostly in the West, red maple in the '
                    "East · darker = earlier</span>", unsafe_allow_html=True)
        points = pred_all[pred_all["decade"] == decade].assign(label=lambda d: d["species"].map(lambda s: SPECIES[s]["label"]))
        st.plotly_chart(shift_map_figure(points), use_container_width=True, config={"displayModeBar": False})
        st.markdown(MAP_LEGEND, unsafe_allow_html=True)

with st.expander("How this is calculated"):
    st.markdown(
        f"""
- **Sensitivity** (from the Plant clock): days of bloom shift per °F of March–June warmth,
  measured within each site, all regions together — lilac {abs(slopes.get('common lilac', np.nan)):.1f},
  honeysuckle {abs(slopes.get('Arnold Red honeysuckle', np.nan)):.1f}, red maple
  {abs(slopes.get('red maple', np.nan)):.1f} days earlier per °F.
- **Expected shift** at a site = sensitivity × (its average March–June temperature in the decade −
  in {BASELINE_LABEL}). The calendar and the label use the average over all of the species' sites.
- **1950s window (gray):** every recorded first bloom, adjusted to what it would have been in that
  site's {BASELINE_LABEL} spring, then the middle half of those dates. The green bar is the same
  window moved by the decade's expected shift.
- **Reality check:** at lilac sites watched both in {BASELINE_LABEL} and later (at least
  {MIN_BASELINE_YEARS} early years, and at least {MIN_SITES_OBSERVED} sites per decade), the real
  change in first bloom against the shift warming predicts for those same years.
- **Why they can differ:** plants respond to more than spring temperature; the historical records
  count "first bloom" and the modern ones "open flowers"; and the sites still reporting later may
  not be typical.
"""
    )