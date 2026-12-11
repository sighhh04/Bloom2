"""
Make a small copy of the temperature file, small enough to put on GitHub and deploy.

The app only ever uses the average temperature (tmean_F) for March–June, plus each site's
location. This keeps just those rows and columns and saves them compressed:

    Data/temperature_final_combined 2.csv   (over 100 MB)  ->  Data/temperature_spring.csv.gz

Run it once, from the Bloom2 folder:   python make_small_data.py
The pages then read temperature_spring.csv.gz instead (pandas opens .gz files directly).
The results are exactly the same: none of the rows or columns it drops are used.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "Data"
SOURCE = DATA_DIR / "temperature_final_combined 2.csv"
OUTPUT = DATA_DIR / "temperature_spring.csv.gz"
SPRING_MONTHS = [3, 4, 5, 6]          # March–June, the "spring" every page uses

temps = pd.read_csv(SOURCE, usecols=["Name", "Longitude", "Latitude", "Year", "Month", "tmean_F"])
spring = temps[temps["Month"].isin(SPRING_MONTHS)]
spring.to_csv(OUTPUT, index=False, compression="gzip")

mb = lambda p: p.stat().st_size / 1e6
print(f"{SOURCE.name}: {mb(SOURCE):.1f} MB, {len(temps):,} rows")
print(f"{OUTPUT.name}: {mb(OUTPUT):.1f} MB, {len(spring):,} rows")
