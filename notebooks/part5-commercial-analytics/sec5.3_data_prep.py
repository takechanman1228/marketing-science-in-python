"""Build the Chapter 5.3 real-data seed: weekly sales of 30 grocery categories.

Chapter 5.3 compares a fitted statistical model with a pretrained one on real
retail series. This script aggregates the Dunnhumby "The Complete Journey"
transactions (the same retailer as Chapters 5.1 and 5.2) into one weekly sales
series per product category and writes the committed seed

    data/generated/part5/sec5.3-sales-forecast/grocery_category_weekly.csv

so the chapter notebook runs without the 2.6M-row raw file.

Two choices are made here, before any model sees the data:

- **Weeks 17 to 102 only.** Households join the panel over the first 16 weeks
  (88 active households in week 1, about 1,300 from week 16 on), so early
  sales grow because the panel grows. Keeping those weeks would hand every
  model a trend that is not demand.
- **The 30 largest categories by sales**, after dropping fuel and coupon rows
  (`COUPON/MISC ITEMS`, the `KIOSK-GAS` department) and products with no
  category. Each kept category has sales in every one of the 86 weeks.

Sales are what the panel households bought, not the chain's total sales.

To rebuild the CSV from the raw files, run from the repository root:

    PYTHONPATH=src python notebooks/part5-commercial-analytics/sec5.3_data_prep.py
"""
from __future__ import annotations

import pandas as pd

from msbook.paths import DATA_DIR, chapter_generated

RAW_DIR = DATA_DIR / "raw" / "Dunnhumby_kaggle"
OUTPUT = (
    chapter_generated(part="5", chapter="sec5.3-sales-forecast")
    / "grocery_category_weekly.csv"
)
FIRST_WEEK, LAST_WEEK = 17, 102
N_CATEGORIES = 30
# Calendar anchor shared with the Chapter 3.4 seed: WEEK_NO 1 is the week of
# Monday 2012-01-02. The dataset has no real dates, so this only gives the
# series a regular weekly index.
REFERENCE_DATE = pd.Timestamp("2012-01-02")


def build_category_weekly() -> pd.DataFrame:
    """Long frame: one row per category and week, `sales` in dollars."""
    products = pd.read_csv(
        RAW_DIR / "product.csv",
        usecols=["PRODUCT_ID", "DEPARTMENT", "COMMODITY_DESC"],
    )
    excluded = (
        products["COMMODITY_DESC"].isin(["COUPON/MISC ITEMS", "NO COMMODITY DESCRIPTION"])
        | products["COMMODITY_DESC"].str.strip().eq("")
        | products["DEPARTMENT"].str.contains("GAS", na=False)
    )
    products = products.loc[~excluded, ["PRODUCT_ID", "COMMODITY_DESC"]]

    parts = []
    for chunk in pd.read_csv(
        RAW_DIR / "transaction_data.csv",
        usecols=["PRODUCT_ID", "WEEK_NO", "SALES_VALUE"], chunksize=500_000,
    ):
        chunk = chunk[
            chunk["WEEK_NO"].between(FIRST_WEEK, LAST_WEEK) & (chunk["SALES_VALUE"] > 0)
        ].merge(products, on="PRODUCT_ID")
        parts.append(chunk.groupby(["COMMODITY_DESC", "WEEK_NO"])["SALES_VALUE"].sum())
    sales = pd.concat(parts).groupby(level=[0, 1]).sum()

    top = sales.groupby(level=0).sum().nlargest(N_CATEGORIES).index
    wide = (
        sales.loc[top].unstack("WEEK_NO")
        .reindex(columns=range(FIRST_WEEK, LAST_WEEK + 1))
    )
    assert wide.notna().all().all(), "a kept category has a week with no sales"

    long = (
        wide.stack().rename("sales").reset_index()
        .rename(columns={"COMMODITY_DESC": "category", "WEEK_NO": "week_no"})
    )
    long["week"] = REFERENCE_DATE + pd.to_timedelta((long["week_no"] - 1) * 7, unit="D")
    long["category"] = long["category"].str.title()
    long["sales"] = long["sales"].round(2)
    return (
        long[["category", "week", "week_no", "sales"]]
        .sort_values(["category", "week_no"], ignore_index=True)
    )


def main() -> None:
    frame = build_category_weekly()
    frame.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"wrote {OUTPUT}")
    print(f"{frame['category'].nunique()} categories x "
          f"{frame['week_no'].nunique()} weeks = {len(frame):,} rows")
    print(frame.groupby("category")["sales"].mean().round(0)
          .sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
