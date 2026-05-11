"""
src/analysis/report.py
-----------------------
CLI entry point for the analysis pipeline.

Usage:
    python -m src.analysis.report --exp lgbm_v1 --trial 001

Output structure:
    outputs/{exp}/trial_{id}/analysis/
        signal/
            ic_series.parquet
            ic_series.csv
            rolling_ic.parquet
            yearly_ic.parquet
            yearly_ic.csv
            downsampled_ic.parquet
            ic_decay.parquet
            ic_decay.csv
            group_returns.parquet
            group_returns.csv
            [plots if output_plot=true]
        simulation/
            daily_ls.parquet
            cumret_groups.parquet
            summary.json
            [plots]
        performance/
            daily_ls.parquet
            phase_results.json
            summary.json
            [plots]
        importance/
            [gain/split/coef tables and plots]
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.utils._config_io import load_yaml_raw, load_and_expand
from src.analysis.loader import build_analysis_df, load_meta, load_window_dates
from src.analysis.signal import (
    compute_ic_series,
    compute_rolling_ic,
    compute_yearly_ic,
    compute_downsampled_ic,
    compute_ic_decay,
    compute_group_returns,
    compute_group_cumret,
)
from src.analysis.strategy import run_simulation, run_performance
from src.analysis.importance import compute_importance

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _save(df: pd.DataFrame, path: Path, save_csv: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path.with_suffix(".parquet"), index=False)
    if save_csv:
        df.to_csv(path.with_suffix(".csv"), index=False)


def _save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------------
# Plot helpers (only imported if output_plot=True)
# ---------------------------------------------------------------------------

def _plot_ic_series(ic: pd.DataFrame, rolling: pd.DataFrame, out_dir: Path, ylim=None) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    ax = axes[0]
    ax.bar(ic["date"], ic["ic"], color="steelblue", alpha=0.5, label="Daily IC")
    ax.plot(rolling["date"], rolling["rolling_ic"], color="navy", lw=1.5, label="Rolling IC")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("IC")
    if ylim: ax.set_ylim(ylim)
    ax.legend(fontsize=8)
    ax.set_title("IC (Pearson)")

    ax = axes[1]
    ax.bar(ic["date"], ic["rank_ic"], color="coral", alpha=0.5, label="Daily Rank IC")
    ax.plot(rolling["date"], rolling["rolling_rank_ic"], color="darkred", lw=1.5, label="Rolling Rank IC")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("Rank IC")
    if ylim: ax.set_ylim(ylim)
    ax.legend(fontsize=8)
    ax.set_title("Rank IC (Spearman)")

    ax = axes[2]
    ax.plot(rolling["date"], rolling["rolling_icir"], color="green", lw=1.5)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("ICIR")
    ax.set_title("Rolling ICIR")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    path = out_dir / "ic_series.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", path)


def _plot_yearly_ic(yearly: pd.DataFrame, out_dir: Path, ylim=None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    x = yearly["year"].astype(str)
    ax.bar(x, yearly["ic_mean"], color="steelblue", alpha=0.8, label="IC Mean")
    ax.plot(x, yearly["rank_ic_mean"], "o-", color="coral", lw=1.5, label="Rank IC Mean")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("Year-by-Year IC")
    ax.set_xlabel("Year")
    ax.set_ylabel("IC")
    if ylim: ax.set_ylim(ylim)
    ax.legend()
    plt.tight_layout()
    path = out_dir / "yearly_ic.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_ic_decay(decay: pd.DataFrame, out_dir: Path, ylim=None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(decay["horizon"], decay["ic_mean"], "o-", label="IC", color="steelblue")
    ax.plot(decay["horizon"], decay["rank_ic_mean"], "s--", label="Rank IC", color="coral")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("IC Decay")
    ax.set_xlabel("Horizon (days)")
    ax.set_ylabel("IC")
    if ylim: ax.set_ylim(ylim)
    ax.legend()
    plt.tight_layout()
    path = out_dir / "ic_decay.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_group_cumret(cumret: pd.DataFrame, date_col: str, out_dir: Path, title: str, ylim=None) -> None:
    import matplotlib.pyplot as plt

    group_cols = [c for c in cumret.columns if c.startswith("group_")]
    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.RdYlGn([(i / (len(group_cols) - 1)) for i in range(len(group_cols))])
    for col, color in zip(group_cols, colors):
        ax.plot(cumret[date_col], cumret[col], lw=1.5, label=col, color=color)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_title(title)
    ax.set_ylabel("Cumulative Return")
    if ylim: ax.set_ylim(ylim)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    fname = title.lower().replace(" ", "_") + ".png"
    path  = out_dir / fname
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cumret_ls(cum: pd.Series, out_dir: Path, title: str, ylim=None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(cum.index, cum.values, lw=1.5, color="steelblue")
    ax.axhline(1, color="black", lw=0.8, ls="--")
    ax.set_title(title)
    ax.set_ylabel("Cumulative Return")
    if ylim: ax.set_ylim(ylim)
    plt.tight_layout()
    fname = title.lower().replace(" ", "_") + ".png"
    path  = out_dir / fname
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_importance_group(
    df:         pd.DataFrame,
    date_col:   str,
    title:      str,
    out_dir:    Path,
    ylim=None
) -> None:
    import matplotlib.pyplot as plt

    group_cols = [c for c in df.columns if c != date_col]
    fig, ax = plt.subplots(figsize=(14, 6))
    for col in group_cols:
        ax.plot(df[date_col], df[col], marker="o", lw=1.5, label=col, markersize=4)
    ax.set_title(title)
    ax.set_xlabel("Val Start Date")
    ax.set_ylabel("Importance")
    if ylim: ax.set_ylim(ylim)
    ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    fname = title.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".png"
    path  = out_dir / fname
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run analysis pipeline.")
    parser.add_argument("--exp",   required=True, help="Experiment name, e.g. lgbm_v1")
    parser.add_argument("--trial", required=True, help="Trial ID, e.g. 001")
    parser.add_argument("--oos", action="store_true",
                    help="Analyse OOS results from trial_XXX/oos/")
    args = parser.parse_args()

    # Load configs
    base_raw = load_yaml_raw("base")
    ana_cfg  = load_and_expand("analysis", base_raw)
    exp_dir  = Path("outputs") / args.exp
    pred_subdir = "oos" if args.oos else ""
    trial_dir   = exp_dir / f"trial_{args.trial}" / pred_subdir if args.oos \
                else exp_dir / f"trial_{args.trial}"
    ana_dir  = trial_dir / "analysis"
    save_csv = ana_cfg.get("output", {}).get("save_tables", True)

    meta       = load_meta(exp_dir)
    date_col   = "date"
    stock_col  = "permno"
    labels_dir = Path(ana_cfg["data"]["labels_dir"])

    raw_ret_col    = ana_cfg["data"]["raw_ret_col"]
    demean_ret_col = ana_cfg["data"]["demean_ret_col"]

    logger.info("Loading analysis data for %s / trial_%s", args.exp, args.trial)

    df = build_analysis_df(
        trial_dir      = trial_dir,
        labels_dir     = labels_dir,
        raw_ret_col    = raw_ret_col,
        demean_ret_col = demean_ret_col,
        stock_id_col   = stock_col,
    )

    # -----------------------------------------------------------------------
    # Stage 1: Signal
    # -----------------------------------------------------------------------
    sig_cfg = ana_cfg.get("signal", {})
    if sig_cfg.get("active", True):
        sig_dir = ana_dir / "signal"
        logger.info("Running Stage 1: Signal Validation")

        ic      = compute_ic_series(df, date_col, "y_pred", "demean_ret", stock_col)
        rolling = compute_rolling_ic(ic, sig_cfg.get("rolling_ic_window", 63), date_col)
        yearly  = compute_yearly_ic(ic, date_col)
        ds_ic   = compute_downsampled_ic(df, sig_cfg.get("downsample_freq", 3),
                                          date_col, "y_pred", "demean_ret", stock_col)
        marginal_dir = PROJECT_ROOT / ana_cfg["data"].get("marginal_dir", "data/interim/returns/marginal")

        decay = compute_ic_decay(df, marginal_dir, sig_cfg.get("ic_decay_horizons", [1,2,3,5,10,20]),
                          date_col, "y_pred", stock_col)
        g_ret   = compute_group_returns(df, sig_cfg.get("n_groups", 5),
                                         date_col, "y_pred", "raw_ret")
        g_cum   = compute_group_cumret(df, sig_cfg.get("n_groups", 5),
                                        date_col, "y_pred", "raw_ret")

        _save(ic,      sig_dir / "ic_series",       save_csv)
        _save(rolling, sig_dir / "rolling_ic",       save_csv)
        _save(yearly,  sig_dir / "yearly_ic",        save_csv)
        _save(ds_ic,   sig_dir / "downsampled_ic",   save_csv)
        _save(decay,   sig_dir / "ic_decay",         save_csv)
        _save(g_ret,   sig_dir / "group_returns",    save_csv)
        _save(g_cum,   sig_dir / "group_cumret",     save_csv)

        ic_ylim = (
            min(ic["ic"].min(), ic["rank_ic"].min(),
                yearly["ic_mean"].min(), yearly["rank_ic_mean"].min()),
            max(ic["ic"].max(), ic["rank_ic"].max(),
                yearly["ic_mean"].max(), yearly["rank_ic_mean"].max()),
        )

        # IC decay 单独算（horizon 维度不同，不和 ic_series 共用）
        decay_ylim = (
            min(decay["ic_mean"].min(), decay["rank_ic_mean"].min()),
            max(decay["ic_mean"].max(), decay["rank_ic_mean"].max()),
        )

        if sig_cfg.get("output_plot", True):
            _plot_ic_series(ic, rolling, sig_dir,ylim=ic_ylim)
            _plot_yearly_ic(yearly, sig_dir,)
            _plot_ic_decay(decay, sig_dir)
            _plot_group_cumret(g_cum, date_col, sig_dir, "Group Cumulative Return (Signal)")

    # -----------------------------------------------------------------------
    # Stage 2: Simulation (Overlapping)
    # -----------------------------------------------------------------------
    sim_cfg = ana_cfg.get("simulation", {})
    if sim_cfg.get("active", True):
        sim_dir = ana_dir / "simulation"
        logger.info("Running Stage 2: Portfolio Simulation (Overlapping)")

        # Load fwd_ret_1d for daily simulation
        sim_ret_col = sim_cfg.get("ret_col", "fwd_ret_1d")
        dates = list(df[date_col].unique())
        parts = []
        for d in sorted(dates):
            fpath = labels_dir / f"label_{pd.Timestamp(d).strftime('%Y%m%d')}.parquet"
            if fpath.exists():
                try:
                    tmp = pd.read_parquet(fpath, columns=[stock_col, sim_ret_col])
                    tmp["date"] = d
                    parts.append(tmp)
                except Exception:
                    pass
        if parts:
            sim_labels = pd.concat(parts, ignore_index=True)
            sim_labels["date"] = pd.to_datetime(sim_labels["date"])
            df_sim = df.merge(sim_labels.rename(columns={sim_ret_col: "sim_ret"}),
                              on=[date_col, stock_col], how="left")
        else:
            df_sim = df.copy()
            df_sim["sim_ret"] = df_sim["raw_ret"]

        sim_result = run_simulation(
            df          = df_sim,
            ret_col     = "sim_ret",
            pred_col    = "y_pred",
            stock_col   = stock_col,
            date_col    = date_col,
            top_pct     = sim_cfg.get("top_pct", 0.2),
            bottom_pct  = sim_cfg.get("bottom_pct", 0.2),
            n_groups    = sim_cfg.get("n_groups", 5),
            cost_bps    = sim_cfg.get("cost_bps", 10),
        )

        _save(sim_result["daily_ls"],      sim_dir / "daily_ls",      save_csv)
        _save(sim_result["cumret_groups"], sim_dir / "cumret_groups",  save_csv)
        _save_json(sim_result["summary"],  sim_dir / "summary.json")

        if sim_cfg.get("output_plot", True):
            _plot_cumret_ls(sim_result["cumret_ls"], sim_dir,
                            "Long-Short Cumulative Return (Overlapping)")
            _plot_group_cumret(sim_result["cumret_groups"], date_col, sim_dir,
                               "Group Cumulative Return (Overlapping)")

    # -----------------------------------------------------------------------
    # Stage 3: Performance Attribution (Non-overlapping)
    # -----------------------------------------------------------------------
    perf_cfg = ana_cfg.get("performance", {})
    if perf_cfg.get("active", True):
        perf_dir = ana_dir / "performance"
        logger.info("Running Stage 3: Performance Attribution (Non-overlapping)")

        perf_result = run_performance(
            df             = df,
            ret_col        = "raw_ret",
            pred_col       = "y_pred",
            stock_col      = stock_col,
            date_col       = date_col,
            rebalance_freq = perf_cfg.get("rebalance_freq", 3),
            top_pct        = perf_cfg.get("top_pct", 0.2),
            bottom_pct     = perf_cfg.get("bottom_pct", 0.2),
            cost_bps       = perf_cfg.get("cost_bps", 10),
            phase_test     = perf_cfg.get("phase_test", True),
        )

        if not perf_result["daily_ls"].empty:
            _save(perf_result["daily_ls"], perf_dir / "daily_ls", save_csv)
        _save_json(perf_result["summary"],       perf_dir / "summary.json")
        _save_json({"phases": perf_result["phase_results"]},
                   perf_dir / "phase_results.json")

        if perf_cfg.get("output_plot", True) and not perf_result["cumret_ls"].empty:
            _plot_cumret_ls(perf_result["cumret_ls"], perf_dir,
                            "Long-Short Cumulative Return (Non-overlapping)")

    # -----------------------------------------------------------------------
    # Importance
    # -----------------------------------------------------------------------
    imp_cfg = ana_cfg.get("importance", {})
    if imp_cfg.get("active", True):
        imp_dir    = ana_dir / "importance"
        models_dir = trial_dir / "models"
        model_type = meta.get("model_type", "lgbm")
        logger.info("Running Feature Importance Analysis (%s)", model_type)

        window_dates = load_window_dates(trial_dir)
        imp_result   = compute_importance(
            models_dir       = models_dir,
            window_dates     = window_dates,
            model_type       = model_type,
            importance_types = imp_cfg.get("importance_types", ["gain", "split"]),
        )

        if "lgbm" in imp_result:
            for imp_type, agg_dict in imp_result["lgbm"].items():
                for agg_name, agg_df in agg_dict.items():
                    fname = f"{imp_type}_{agg_name}"
                    _save(agg_df, imp_dir / fname, save_csv)
                    if imp_cfg.get("output_plot", True):
                        _plot_importance_group(
                            agg_df, "val_start",
                            f"Group Importance ({imp_type} {agg_name})",
                            imp_dir,
                        )

        if "ridge" in imp_result:
            for agg_name, agg_df in imp_result["ridge"]["coef"].items():
                fname = f"coef_{agg_name}"
                _save(agg_df, imp_dir / fname, save_csv)
                if imp_cfg.get("output_plot", True):
                    _plot_importance_group(
                        agg_df, "val_start",
                        f"Group Importance (coef {agg_name})",
                        imp_dir,
                    )

    logger.info("Analysis complete -> %s", ana_dir)
    print(f"\nAnalysis complete. Results in: {ana_dir}")


if __name__ == "__main__":
    main()