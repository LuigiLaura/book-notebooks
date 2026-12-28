"""Generate the simulated 'Bottega Online' customer table used in Chapter 7.
SIMULATED data: 2,000 customers of a fictional online shop, drawn from four latent segments.
Run: python data/scripts/make_shop_customers.py"""
from pathlib import Path
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
segs = {  # share, recency mean (days), frequency mean, avg order value (EUR), discount share, mobile share
    "loyal":      (0.20,  20, 14, 60, 0.10, 0.6),
    "big ticket": (0.15,  60,  3, 220, 0.05, 0.3),
    "bargain":    (0.30,  45,  6, 25, 0.70, 0.8),
    "dormant":    (0.35, 240,  1.5, 40, 0.30, 0.5)}
rows = []
for name, (share, r, f, aov, disc, mob) in segs.items():
    n = int(2000 * share)
    rec = rng.gamma(2.0, r / 2.0, n).clip(1, 365).round()
    freq = (rng.poisson(f, n) + 1)
    val = rng.lognormal(np.log(aov), 0.35, n)
    rows.append(pd.DataFrame({"Recency": rec, "Frequency": freq,
        "Monetary": (freq * val).round(2), "AvgOrderValue": val.round(2),
        "DiscountShare": rng.beta(disc * 10 + 0.5, (1 - disc) * 10 + 0.5, n).round(3),
        "MobileShare": rng.beta(mob * 8 + 0.5, (1 - mob) * 8 + 0.5, n).round(3),
        "TrueSegment": name}))
df = pd.concat(rows).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "CustomerID", np.arange(10001, 10001 + len(df)))
out = Path(__file__).resolve().parents[1] / "bottega_customers.csv"
df.to_csv(out, index=False); print("wrote", out, len(df))
