"""Robustness checks on the ML portfolio. The rules below were committed before any of them was run.

delay            every trade happens 1 or 5 trading days after the signal date
model settings   3 x 3 grid of tree count and tree depth, every model refitted
portfolio        3 x 3 grid of covariance window and weight cap
leave one out    each asset removed in turn: features, model and portfolio rebuilt without it
regimes          months split by a volatility rule that uses past data only

Regime rule: a month is turbulent when the 63 day volatility of the US market,
measured the day before the rebalance, is above its own median over all data up
to that day. The rule has no fitted threshold and never sees the future.

All cells of every grid are reported. None is used to choose a new base case.
"""
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd

from src import backtest as bt
from src import ml_alpha, signals
from src.config import Config
from src.data import all_features, month_ends
from src.pipeline import build_weights

DELAYS = (1, 5)
TREES, DEPTHS = (75, 150, 300), (2, 3, 4)
COV_WINDOWS, CAPS = (252, 504, 1008), (0.20, 0.30, 0.40)


def delay_targets(targets: pd.DataFrame, index: pd.DatetimeIndex, days: int) -> pd.DataFrame:
    """Move every target date forward by a number of trading days; targets past the end are dropped."""
    loc = index.get_indexer(targets.index) + days
    keep = loc < len(index)
    out = targets[keep].copy()
    out.index = index[loc[keep]]
    return out


def turbulent(market: pd.Series, dates: pd.DatetimeIndex, window: int = 63) -> pd.Series:
    """True when lagged market volatility is above its expanding median. Causal."""
    vol = market.pct_change().rolling(window).std()
    flag = (vol > vol.expanding().median()).where(vol.notna()).shift(1)
    return flag.loc[dates].astype(bool)


def ml_scores(cfg: Config, panel: Dict, eval_start: pd.Timestamp) -> Dict:
    """The part of pipeline.build_scores the ML portfolio needs, for any set of assets."""
    prices = panel["prices"]
    idx = prices.index
    vol = signals.realised_vol(prices, cfg.vol_window)
    reb = month_ends(idx)
    reb = reb[idx.get_indexer(reb) >= 260]
    X, y, fwd = ml_alpha.build_panel(all_features(prices), prices, vol, reb)
    fc = ml_alpha.walk_forward(X, y, cfg)
    return {"reb": reb, "prev": idx[idx.get_indexer(reb) - 1], "vol": vol, "fwd": fwd,
            "forecasts": fc, "eval_start": eval_start}


def evaluate(cfg: Config, panel: Dict, sc: Dict, names: List[str]) -> Dict:
    """Net Sharpe per portfolio, ML turnover and ML rank IC."""
    px = panel["prices"].ffill()
    w = build_weights(cfg, panel, sc, names=names)
    runs = {n: bt.backtest(px, w[n]) for n in names}
    out = {n: bt.summarize(r["returns"], panel["rf"], r["turnover"])["sharpe"] for n, r in runs.items()}
    f = sc["forecasts"]["ensemble"]
    f = f[f.index.get_level_values("date") >= sc["eval_start"]]
    ic = bt.ic_stats(bt.rank_ic(f, sc["fwd"]))
    out.update({"ic": ic["mean"], "ic_t": ic["t_stat"],
                "turnover": float(runs["ML"]["turnover"].mean() * 12)})
    return out


def model_cell(cfg: Config, panel: Dict, eval_start: pd.Timestamp, trees: int, depth: int) -> Dict:
    c = replace(cfg, gbm_params={**cfg.gbm_params, "n_estimators": trees, "max_depth": depth})
    return {"trees": trees, "depth": depth, **evaluate(c, panel, ml_scores(c, panel, eval_start), ["1/N", "ML"])}


def drop_asset(cfg: Config, panel: Dict, eval_start: pd.Timestamp, ticker: str) -> Dict:
    p = {**panel, "prices": panel["prices"].drop(columns=ticker)}
    return {"dropped": ticker, **evaluate(cfg, p, ml_scores(cfg, p, eval_start), ["1/N", "ML"])}
