"""Synthetic weekly panel for Chapter 3.4 (Causal Impact with Time Series).

Generates the committed seeds under ``data/generated/part3/sec3.4-causal-impact/``:

- ``weekly_sales.csv`` — what the analyst sees: 221 Mondays of chain-wide sales
  of the category the display features, a market demand index for that
  category, chain-wide sales of a category the display does not feature, and a
  flag marking the weeks with the display installed.
- ``ground_truth.csv`` — sales without the display and the true weekly effect,
  in dollars. Used only to grade estimates; never to fit.

The story continues Chapter 3.3: a retailer with 100 stores and a new in-store
display for one product category. In Chapter 3.3 the sales team installs it in
50 pilot stores. Here the retailer skips the pilot and installs it in all 100
stores on the same day, so no store is left to compare against. The controls
are series the display could not have reached: a market demand index for the
category (other retailers included) and the chain's own sales of a category
that is not on the display.

Why synthetic: the chapter needs a dated chain-wide change whose true effect is
known to the dollar, four years of pre-period so annual seasonality can be
learned and validated, and control series the change provably could not have
touched. No public marketing dataset carries a known causal answer.

Design notes (fixed on realism and consistency grounds BEFORE any model was
run; do not tune these to make chapter results look better):

- The effect is the one Chapter 3.3 plants: +$3k of category sales per store
  per month. Across 100 stores that is $300k a month, or $69,231 a week
  (x 12 / 52), from the first week with the display and for as long as it
  stays. The post-period is 13 weeks, one quarter, so the true total is $900k.
- The pre-display level matches Chapter 3.3 as well: about $43k per store per
  month, close to $1.0M a week across the chain.
- All three series share one AR(1) demand factor, one annual seasonal shape,
  and their own gentle growth. That shared structure is exactly why the
  controls are predictive, and it is what lets them absorb a market-wide shock.
- Each series carries its own AR(1) idiosyncratic noise, so the controls are
  informative but never sufficient.
- The display goes in on the first Monday of September, ahead of the
  category's autumn peak, so a before-and-after reading mixes the season into
  the effect.
- ``category_sales`` equals ``sales_without_display`` plus ``true_effect``
  exactly, so recovery can be graded without reconstructing the generator.

Regenerate by running this file directly. ``generate_dataset(seed=42)``
reproduces the bundled CSVs exactly.

Author-generated data: no third-party rights attach, released under CC BY 4.0
with the rest of this repository's data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from msbook.paths import DATA_DIR

SEED = 42

START_DATE = "2021-09-06"  # a Monday; the display then goes in on 2025-09-01
PRE_WEEKS = 208  # four years of pre-period
POST_WEEKS = 13  # one quarter with the display in every store
N_WEEKS = PRE_WEEKS + POST_WEEKS

# The effect Chapter 3.3 plants, carried to the whole chain
N_STORES = 100
EFFECT_PER_STORE_MONTH = 3_000.0
WEEKLY_EFFECT = N_STORES * EFFECT_PER_STORE_MONTH * 12.0 / 52.0

# Levels and growth (per year, applied linearly)
CATEGORY_BASE = 850_000.0
CATEGORY_GROWTH = 0.04
MARKET_BASE = 100.0
MARKET_GROWTH = 0.02
OTHER_BASE = 620_000.0
OTHER_GROWTH = 0.02

# One annual shape, scaled per series
SEASON_AMPLITUDE = 0.11
SEASON_HARMONIC_2 = 0.35  # second harmonic as a share of the first
SEASON_PHASE = 0.019  # puts the annual peak in late November
SEASON_SCALE = {"category": 1.00, "market": 0.95, "other": 0.85}

# Shared demand factor (macro, weather, store traffic)
COMMON_RHO = 0.80
COMMON_SD = 0.050
COMMON_LOADING = {"category": 1.00, "market": 1.00, "other": 0.90}

# Series-specific noise
IDIO_RHO = 0.30
IDIO_SD = {"category": 0.015, "market": 0.012, "other": 0.030}

def _ar1(rng: np.random.Generator, n: int, sd: float, rho: float) -> np.ndarray:
    """Return a stationary AR(1) path whose marginal standard deviation is ``sd``."""
    out = np.empty(n, dtype=float)
    out[0] = rng.normal(0.0, sd)
    innovation_sd = sd * np.sqrt(1.0 - rho**2)
    for i in range(1, n):
        out[i] = rho * out[i - 1] + rng.normal(0.0, innovation_sd)
    return out


def _seasonal_shape(n: int) -> np.ndarray:
    """One annual profile, two harmonics, mean zero over a full year."""
    t = np.arange(n, dtype=float)
    angle = 2.0 * np.pi * (t / 52.0 + SEASON_PHASE)
    return SEASON_AMPLITUDE * (np.sin(angle) + SEASON_HARMONIC_2 * np.sin(2.0 * angle))


def generate_dataset(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Build the observed panel and its ground truth. Pure: no file I/O."""
    rng = np.random.default_rng(seed)

    weeks = pd.date_range(START_DATE, periods=N_WEEKS, freq="W-MON")
    years = np.arange(N_WEEKS, dtype=float) / 52.0
    season = _seasonal_shape(N_WEEKS)
    common = _ar1(rng, N_WEEKS, COMMON_SD, COMMON_RHO)

    def series(name: str, base: float, growth: float) -> np.ndarray:
        trend = 1.0 + growth * years
        seasonal = 1.0 + SEASON_SCALE[name] * season
        idio = _ar1(rng, N_WEEKS, IDIO_SD[name], IDIO_RHO)
        return (
            base
            * trend
            * seasonal
            * (1.0 + idio)
            * (1.0 + COMMON_LOADING[name] * common)
        )

    without_display = series("category", CATEGORY_BASE, CATEGORY_GROWTH)
    market = series("market", MARKET_BASE, MARKET_GROWTH)
    other = series("other", OTHER_BASE, OTHER_GROWTH)

    display = np.zeros(N_WEEKS, dtype=int)
    display[PRE_WEEKS:] = 1
    true_effect = WEEKLY_EFFECT * display
    observed = without_display + true_effect

    panel = pd.DataFrame(
        {
            "week": weeks,
            "category_sales": np.round(observed, 2),
            "market_index": np.round(market, 4),
            "other_category_sales": np.round(other, 2),
            "display": display,
        }
    )
    truth = pd.DataFrame(
        {
            "week": weeks,
            "sales_without_display": np.round(without_display, 2),
            "true_effect": np.round(true_effect, 2),
        }
    )
    return {"panel": panel, "truth": truth}

def write_dataset(output_dir: str | Path | None = None, seed: int = SEED) -> None:
    """Write the synthetic sales and ground-truth CSVs."""
    target = (
        Path(output_dir)
        if output_dir is not None
        else DATA_DIR / "generated" / "part3" / "sec3.4-causal-impact"
    )
    target.mkdir(parents=True, exist_ok=True)
    tables = generate_dataset(seed=seed)
    tables["panel"].to_csv(target / "weekly_sales.csv", index=False)
    tables["truth"].to_csv(target / "ground_truth.csv", index=False)

    post = tables["truth"].iloc[PRE_WEEKS:]
    print(f"Wrote {len(tables['panel']):,} weeks to {target / 'weekly_sales.csv'}")
    print(f"Wrote ground truth to {target / 'ground_truth.csv'}")
    print(
        f"True effect: ${WEEKLY_EFFECT:,.0f} a week, "
        f"${post['true_effect'].sum():,.0f} over {POST_WEEKS} weeks"
    )


if __name__ == "__main__":
    write_dataset()
