"""Generate a synthetic retail sales dataset (5,000 records).

The data is SIMULATED for demonstration. Replace data/sales_data.csv with
real data that has the same columns to train on real sales.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RNG = np.random.default_rng(42)
N = 5000

CATEGORIES = {  # base daily units, base price
    "Electronics": (40, 450.0),
    "Grocery": (120, 35.0),
    "Clothing": (70, 80.0),
    "Home": (55, 120.0),
    "Beauty": (65, 45.0),
}


def build(n: int = N) -> pd.DataFrame:
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(RNG.integers(0, 730, n), unit="D")
    cats = RNG.choice(list(CATEGORIES), n)
    base_units = np.array([CATEGORIES[c][0] for c in cats])
    base_price = np.array([CATEGORIES[c][1] for c in cats])

    price = base_price * RNG.uniform(0.85, 1.15, n)
    discount = RNG.choice([0, 5, 10, 15, 20, 30], n, p=[.35, .15, .2, .15, .1, .05])
    promo = RNG.binomial(1, 0.25, n)
    marketing = RNG.uniform(100, 5000, n)
    holiday = RNG.binomial(1, 0.08, n)
    temp = 26 + 6 * np.sin((dates.month.values - 3) / 12 * 2 * np.pi) + RNG.normal(0, 2, n)
    store = RNG.integers(1, 11, n)
    weekend = (dates.dayofweek.values >= 5).astype(int)

    units = (base_units
             * (1 + 0.03 * discount)
             * (1 + 0.25 * promo)
             * (1 + 0.00008 * marketing)
             * (1 + 0.35 * holiday)
             * (1 + 0.15 * weekend)
             * (1 + 0.02 * (store - 5.5) / 5.5)
             * RNG.normal(1, 0.08, n))
    sales = np.clip(units, 1, None) * price * (1 - discount / 100)

    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "store_id": store,
        "product_category": cats,
        "price": price.round(2),
        "discount_pct": discount,
        "promotion": promo,
        "marketing_spend": marketing.round(2),
        "holiday": holiday,
        "temperature_c": temp.round(1),
        "sales": sales.round(2),
    })


if __name__ == "__main__":
    df = build()
    # inject a few missing values so the preprocessing step is meaningful
    idx = RNG.choice(df.index, 60, replace=False)
    df.loc[idx[:30], "temperature_c"] = np.nan
    df.loc[idx[30:], "marketing_spend"] = np.nan
    out = ROOT / "data" / "sales_data.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")
