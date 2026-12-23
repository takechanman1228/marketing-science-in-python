"""Build the Chapter 5.3 long-history seed: weekly spirits sales in Iowa by category.

Chapter 5.3 needs real sales with several years of weekly history, so that
the same series can be forecast from a short history and from a long one.
The State of Iowa is the wholesaler of spirits for the whole state and
publishes every invoice line it ships to a store (Iowa Liquor Sales, public
domain, CC0). This script aggregates the Kaggle snapshot of that file
(`residentmario/iowa-liquor-sales`, 12.6M invoice lines) to one row per week
and product category and writes the committed seed

    data/generated/part5/sec5.3-sales-forecast/iowa_weekly_sales.csv

so the chapter notebook runs without the 3.5 GB raw file.

Three choices are made here, before any model sees the data:

- **January 2012 to June 2016 only (234 weeks).** In this snapshot the
  invoice lines thin out from July 2016: the state total falls by about a
  third while the number of stores keeps growing, and the published annual
  totals of the state show no such fall. Keeping those weeks would hand
  every model a level shift that is not demand.
- **Weeks start on Monday.** The state ships on weekdays, so a Monday week
  keeps each delivery week whole.
- **The 30 largest product categories with sales in every one of the 234
  weeks keep their name; all other categories and the rows with no category
  are summed into `Other categories`.** The state total is the sum of all 31
  rows of a week.

`sales` is what stores paid the state. `cost` is what the state paid its
suppliers for the same bottles, so `1 - cost / sales` is the gross margin.

Place the raw file at `data/raw/Iowa_Liquor_Sales/Iowa_Liquor_Sales.csv`
(or pass its path as the first argument) and run from the repository root:

    PYTHONPATH=src python notebooks/part5-commercial-analytics/sec5.3_iowa_data_prep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from msbook.paths import DATA_DIR, chapter_generated

RAW_FILE = DATA_DIR / "raw" / "Iowa_Liquor_Sales" / "Iowa_Liquor_Sales.csv"
OUTPUT = (
    chapter_generated(part="5", chapter="sec5.3-sales-forecast")
    / "iowa_weekly_sales.csv"
)
FIRST_WEEK, LAST_WEEK = pd.Timestamp("2012-01-02"), pd.Timestamp("2016-06-20")
N_CATEGORIES = 30
OTHER = "Other categories"


def _dollars(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column.str.replace("$", "", regex=False), errors="coerce")


def build_category_weekly(raw_file: Path) -> pd.DataFrame:
    """Long frame: one row per week and category, `sales` and `cost` in dollars."""
    parts = []
    for chunk in pd.read_csv(
        raw_file, dtype=str, chunksize=1_000_000,
        usecols=["Date", "Category Name", "Sale (Dollars)", "Bottles Sold", "State Bottle Cost"],
    ):
        day = pd.to_datetime(chunk["Date"], format="%m/%d/%Y")
        chunk["week"] = day.dt.to_period("W-SUN").dt.start_time
        chunk["category"] = chunk["Category Name"].str.strip().str.title().fillna(OTHER)
        chunk["sales"] = _dollars(chunk["Sale (Dollars)"])
        chunk["cost"] = (
            pd.to_numeric(chunk["Bottles Sold"], errors="coerce")
            * _dollars(chunk["State Bottle Cost"])
        )
        chunk = chunk[chunk["week"].between(FIRST_WEEK, LAST_WEEK)]
        parts.append(chunk.groupby(["week", "category"])[["sales", "cost"]].sum())
    weekly = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()

    n_weeks = weekly["week"].nunique()
    named = weekly[(weekly["category"] != OTHER) & (weekly["sales"] > 0)]
    weeks_with_sales = named.groupby("category")["week"].nunique()
    complete = weeks_with_sales[weeks_with_sales == n_weeks].index
    top = (
        named[named["category"].isin(complete)].groupby("category")["sales"].sum()
        .nlargest(N_CATEGORIES).index
    )
    weekly.loc[~weekly["category"].isin(top), "category"] = OTHER
    weekly = weekly.groupby(["week", "category"], as_index=False)[["sales", "cost"]].sum()

    weekly[["sales", "cost"]] = weekly[["sales", "cost"]].round(2)
    return weekly.sort_values(["category", "week"], ignore_index=True)


def main() -> None:
    raw_file = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW_FILE
    frame = build_category_weekly(raw_file)
    frame.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"wrote {OUTPUT}")
    print(f"{frame['category'].nunique()} rows per week x {frame['week'].nunique()} weeks "
          f"= {len(frame):,} rows")
    total = frame.groupby("week")[["sales", "cost"]].sum()
    print(f"state total: ${total['sales'].sum() / 1e6:,.1f}M, "
          f"gross margin {1 - total['cost'].sum() / total['sales'].sum():.1%}")
    print(frame.groupby("category")["sales"].sum().div(1e6).round(1)
          .sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
