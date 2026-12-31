"""Run the robustness checks of src/stress.py and write results/stress.json."""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from scripts.reproduce import rounded  # noqa: E402
from src import backtest as bt  # noqa: E402
from src import stress as st  # noqa: E402
from src.config import Config  # noqa: E402
from src.data import load_panel  # noqa: E402
from src.pipeline import build_scores, build_weights  # noqa: E402

NAMES = ["1/N", "Momentum", "ML"]


def main() -> None:
    cfg = Config()
    panel = load_panel(cfg)
    px, rf = panel["prices"].ffill(), panel["rf"]
    sc = build_scores(cfg, panel)
    start = sc["eval_start"]
    weights = build_weights(cfg, panel, sc, names=NAMES)

    def compare(rets):
        ex = {n: r - rf.reindex(r.index).fillna(0) for n, r in rets.items()}
        d = bt.sharpe_diff_test(ex["ML"], ex["1/N"], cfg.n_bootstrap, cfg.block)
        return {**{n: bt.summarize(r, rf)["sharpe"] for n, r in rets.items()},
                "ml_minus_1n": d["diff"], "p_value": d["p_value"]}

    # one common first day, so the rows differ only in the delay
    common = st.delay_targets(weights["ML"], px.index, max(st.DELAYS)).index[0]
    delay = {}
    for k in (0,) + st.DELAYS:
        runs = {n: bt.backtest(px, st.delay_targets(weights[n], px.index, k))["returns"] for n in NAMES}
        delay[str(k)] = compare({n: r.loc[r.index > common] for n, r in runs.items()})

    base = {n: bt.backtest(px, weights[n])["returns"] for n in NAMES}
    live = sc["reb"][sc["reb"] >= start]
    flag = st.turbulent(px["SPY"], live)
    daily = flag.reindex(px.index).ffill().shift(1).reindex(base["ML"].index).astype(bool)
    f = sc["forecasts"]["ensemble"]
    ic = bt.rank_ic(f[f.index.get_level_values("date") >= start], sc["fwd"])
    regimes = {}
    for lab, on in (("calm", False), ("turbulent", True)):
        s = bt.ic_stats(ic[flag.reindex(ic.index) == on])
        regimes[lab] = {"months": s["n"], "ic": s["mean"], "ic_t": s["t_stat"],
                        **{n: bt.summarize(r[daily == on], rf)["sharpe"] for n, r in base.items()}}
    halves = {}
    for lab, a, b in (("1996-2009", "1996", "2009"), ("2010-2026", "2010", "2026")):
        x = ic.loc[a:b]
        g = flag.reindex(x.index)
        halves[lab] = {k: {"months": int((g == on).sum()), "ic": float(x[g == on].mean())}
                       for k, on in (("calm", False), ("turbulent", True))}

    portfolio = []
    for win in st.COV_WINDOWS:
        for cap in st.CAPS:
            c = replace(cfg, cov_window=win, max_weight=cap)
            portfolio.append({"cov_window": win, "cap": cap, **st.evaluate(c, panel, sc, ["1/N", "ML"])})

    with ProcessPoolExecutor() as ex:
        cells = [ex.submit(st.model_cell, cfg, panel, start, t, d) for t in st.TREES for d in st.DEPTHS]
        drops = [ex.submit(st.drop_asset, cfg, panel, start, t) for t in cfg.universe]
        model, leave = [c.result() for c in cells], [d.result() for d in drops]

    out = rounded({"delay": delay, "regimes": regimes, "regimes_by_half": halves,
                   "model": model, "portfolio": portfolio, "leave_one_out": leave})
    (ROOT / "results" / "stress.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
