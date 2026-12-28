"""Generate the simulated 'Aurora Coffee' weekly sales dataset used in Chapter 4.

The data are SIMULATED for teaching purposes: Aurora Coffee is a fictional brand.
Weekly unit sales depend linearly on search and social advertising spend, on the
shelf price, on in-store promotions and on a mild seasonal pattern, plus noise.
Run:  python data/scripts/make_coffee_sales.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 156                                   # three years of weekly data
week = np.arange(1, n + 1)
season = np.cos(2 * np.pi * (week - 4) / 52)          # peaks in winter
search = rng.gamma(4.0, 2.5, n).round(1)              # k EUR per week
social = rng.gamma(3.0, 2.0, n).round(1)              # k EUR per week
price = (6.5 + rng.normal(0, 0.35, n)).round(2)       # EUR per pack
promo = rng.binomial(1, 0.2, n)                       # in-store promotion
noise = rng.normal(0, 2.2, n)
sales = 40 + 1.1 * search + 0.6 * social - 3.8 * price + 4.5 * promo + 3.0 * season + noise
df = pd.DataFrame({"Week": week, "Sales": sales.round(2), "Search": search,
                   "Social": social, "Price": price, "Promo": promo,
                   "Season": season.round(3)})
out = Path(__file__).resolve().parents[1] / "aurora_coffee_sales.csv"
df.to_csv(out, index=False)
print(f"wrote {out} ({len(df)} rows)")
