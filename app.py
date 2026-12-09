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
    "2.plant_sensitivity.py": st.Page(HERE / "2.plant_sensitivity.py", title="2 · Plant clock",
                                      icon=":material/local_florist:", url_path="plant-sensitivity"),
    "3.change_over_time.py": st.Page(HERE / "3.change_over_time.py", title="3 · Bloom shift",
                                     icon=":material/event:", url_path="change-over-time"),
}
# The Next/Back links at the bottom of each page use these, so they always point at the right page
st.session_state["two_clocks_pages"] = pages
st.navigation(list(pages.values())).run()
