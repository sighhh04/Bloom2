"""Two Clocks: start the whole website from here.

    streamlit run app.py

This file only sets up the menu. It sits in the same folder as the three pages:

    app.py
    0.introduction.py          the introduction (opens first)
    1.region_temps.py          the climate clock (ΔT)
    2.plant_sensitivity.py     the plant clock (sensitivity)
    3.change_over_time.py      the bloom shift (ΔT × sensitivity)
    region_map/index.html      page 1's map
    Data/                      the data files (kept out of git)

The website opens on the introduction. The "Next" and "Back" links at the bottom of each page find
their pages through the list below, by file name, so if a file is renamed, rename it here
and in the page that links to it (NEXT_PAGE / PREV_PAGE near the top of each page).
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent     # the pages sit next to this file; works from any folder

pages = {
    "0.introduction.py": st.Page(HERE / "0.introduction.py", title="Introduction",
                                 icon=":material/home:", default=True),
    "1.region_temps.py": st.Page(HERE / "1.region_temps.py", title="1 · Spring warming",
                                 icon=":material/thermostat:", url_path="region-temps"),
    "2.plant_sensitivity.py": st.Page(HERE / "2.plant_sensitivity.py", title="2 · Sensitivity",
                                      icon=":material/local_florist:", url_path="plant-sensitivity"),
    "3.change_over_time.py": st.Page(HERE / "3.change_over_time.py", title="3 · Bloom shift",
                                     icon=":material/event:", url_path="change-over-time"),
}
# The Next/Back links at the bottom of each page use these, so they always point at the right page
st.session_state["two_clocks_pages"] = pages

st.set_page_config(page_title="Bloom", page_icon="🌸", layout="wide")

HEADER_CSS = """
<style>
[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewBlockContainer"] { padding-top: 0 !important; }

/* Green bar that runs past the content on every side; the tabs sit on its bottom edge */
.st-key-site-header {
    background: #DCEBDD;
    box-shadow: 0 0 0 100vmax #DCEBDD;
    clip-path: inset(-100vmax -100vmax 0 -100vmax);
    padding: 10px 0 0; margin-bottom: 2rem; position: relative;
}
/* A thin line across the bar's bottom edge; the current tab sits on top of it and hides it */
.st-key-site-header::after {
    content: ""; position: absolute; left: -100vmax; right: -100vmax; bottom: 0;
    height: 1px; background: #A9C4AE; pointer-events: none;
}

/* The bar's line extends past the window edges; don't let that make the page scroll sideways */
[data-testid="stMain"], [data-testid="stAppViewContainer"], .stApp { overflow-x: hidden !important; }

.st-key-site-header [data-testid="stHorizontalBlock"] { align-items: flex-end !important; }
.st-key-site-header [data-testid="stVerticalBlock"] { gap: 0; }
.st-key-site-header [data-testid="stElementContainer"] { margin: 0; }
.st-key-site-header [data-testid="stMarkdownContainer"],
.st-key-site-header [data-testid="stMarkdownContainer"] p { margin: 0; }
.st-key-site-header .brand { display: flex; align-items: center; gap: 12px; padding-bottom: 8px; }
.st-key-site-header .brand span { font-size: 1.6rem; font-weight: 700; color: #1F5A38; line-height: 1; }

/* Tabs: joined together in one row on the right */
.st-key-site-tabs [data-testid="stHorizontalBlock"] {
    width: fit-content; margin-left: auto; gap: 0 !important; column-gap: 0 !important;
    align-items: stretch !important; margin-bottom: 0;
}
/* Pull the tabs down over the leftover space so they sit on the bar's bottom edge */
.st-key-site-tabs { margin-bottom: -7px; }

.st-key-site-tabs [data-testid="stColumn"],
.st-key-site-tabs [data-testid="column"] {
    width: auto !important; flex: 0 0 auto !important; min-width: 0 !important;
}
/* Make every layer between the column and the link fill the column's height */
.st-key-site-tabs [data-testid="stColumn"] > div,
.st-key-site-tabs [data-testid="stColumn"] [data-testid="stVerticalBlock"],
.st-key-site-tabs [data-testid="stColumn"] [data-testid="stElementContainer"],
.st-key-site-tabs [data-testid="stColumn"] [data-testid="stPageLink"] { height: 100%; }

/* Each tab: darker green with a thin border, like a folder tab */
.st-key-site-header [data-testid="stPageLink"] a {
    background: #C5DCC9 !important; border: 1px solid #A9C4AE !important;
    border-radius: 10px 10px 0 0; margin-left: -1px; padding: 11px 22px; min-height: 0;
    display: flex; align-items: center; justify-content: center; gap: 8px;
    height: 100%; box-sizing: border-box;
}
.st-key-site-header [data-testid="stPageLink"] a,
.st-key-site-header [data-testid="stPageLink"] a * { color: #3F5A47 !important; }
.st-key-site-header [data-testid="stPageLink"] a p {
    font-size: 1.05rem; font-weight: 600; margin: 0; line-height: 1.2;
}
[class*="st-key-tab_off_"] [data-testid="stPageLink"] a:hover { background: #D6E8D9 !important; }

/* Current page: white, joined to the page below */
[class*="st-key-tab_on_"] [data-testid="stPageLink"] a {
    background: #FFFFFF !important; border-bottom: 1px solid #FFFFFF !important;
    margin-bottom: -1px; position: relative; z-index: 2;
}
[class*="st-key-tab_on_"] [data-testid="stPageLink"] a,
[class*="st-key-tab_on_"] [data-testid="stPageLink"] a * { color: #16201B !important; }
"""

BRAND_HTML = """
<div class="brand">
  <svg width="36" height="36" viewBox="0 0 40 40" aria-hidden="true">
    <g fill="#E68A60">
      <circle cx="20" cy="9" r="7"/><circle cx="31" cy="17" r="7"/><circle cx="27" cy="30" r="7"/>
      <circle cx="13" cy="30" r="7"/><circle cx="9" cy="17" r="7"/>
    </g>
    <circle cx="20" cy="21" r="5" fill="#F3D28A"/>
  </svg>
  <span>Bloom</span>
</div>
"""

nav = st.navigation(list(pages.values()), position="hidden")

with st.container(key="site-header"):
    st.markdown(HEADER_CSS, unsafe_allow_html=True)
    brand_col, tabs_col = st.columns([2, 5], vertical_alignment="center")
    with brand_col:
        st.markdown(BRAND_HTML, unsafe_allow_html=True)
    with tabs_col:
        with st.container(key="site-tabs"):
            for i, (col, page) in enumerate(zip(st.columns(len(pages)), pages.values())):
                with col:
                    here = "on" if page.title == nav.title else "off"
                    with st.container(key=f"tab_{here}_{i}"):
                        st.page_link(page, label=page.title)

nav.run()