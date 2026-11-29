"""Static figures for reports (matplotlib, headless).

Compound colours follow the usual soft/medium/hard convention, except HARD is drawn in blue
instead of white so it stays visible on a white page. Each compound also gets its own marker
shape, so identity never depends on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stintlab.pipeline import SessionAnalysis
from stintlab.telemetry import LapComparison

COMPOUND_STYLE = {
    "SOFT": {"color": "#ec4647", "marker": "o"},
    "MEDIUM": {"color": "#f2a600", "marker": "s"},
    "HARD": {"color": "#257de0", "marker": "^"},
}
DRIVER_COLORS = ("#257de0", "#f47230")
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _save(fig: plt.Figure, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_degradation(analysis: SessionAnalysis, drivers: list[str], path: Path | str) -> Path:
    """Fuel-corrected lap time vs tyre age, one panel per driver, one fitted line per stint.

    Colour + marker give the compound; line style separates repeated stints on the same
    compound; each panel's legend carries the fitted rate, so no labels sit on the data.
    """
    laps = analysis.laps[analysis.laps["is_clean"]]
    fig, axes = plt.subplots(1, len(drivers), figsize=(4.4 * len(drivers), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    dashes = ["-", "--", ":", "-."]
    for ax, drv in zip(axes, drivers, strict=True):
        d = laps[laps["driver"] == drv]
        fits = analysis.stints[analysis.stints["driver"] == drv]
        seen: dict[str, int] = {}
        for _, f in fits.iterrows():
            st = COMPOUND_STYLE.get(f["compound"], {"color": MUTED, "marker": "o"})
            ls = dashes[seen.get(f["compound"], 0) % len(dashes)]
            seen[f["compound"]] = seen.get(f["compound"], 0) + 1
            s = d[d["stint"] == f["stint"]]
            ax.scatter(
                s["tyre_life"],
                s["fuel_corrected_s"],
                s=16,
                alpha=0.7,
                color=st["color"],
                marker=st["marker"],
                linewidths=0,
            )
            x = np.array([f["age_start"], f["age_end"]])
            ax.plot(
                x,
                f["base_pace_s"] + f["deg_s_per_lap"] * x,
                color=st["color"],
                lw=2,
                ls=ls,
                label=f"Stint {f['stint']}, {f['compound'].title()}: "
                f"{f['deg_s_per_lap']:+.3f} s/lap",
            )
        ax.set_title(drv, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Tyre age (laps)")
        ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT, handlelength=2.4)
        _style(ax)
    axes[0].set_ylabel("Fuel-corrected lap time (s)")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + (hi - lo) * 0.35)  # headroom for the legends
    k = analysis.key
    fig.suptitle(
        f"Tyre degradation by stint, {k.year} {k.event} (clean laps only)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


def plot_compound_summary(analysis: SessionAnalysis, path: Path | str) -> Path:
    """Race-model degradation rate per compound with 95% cluster-robust CIs."""
    cd = analysis.race_model.compound_deg
    cd = cd[cd["reliable"]].copy()
    order = [c for c in COMPOUND_STYLE if c in set(cd["compound"])]
    cd = cd.set_index("compound").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(6, 2.6))
    y = np.arange(len(cd))
    for i, r in cd.iterrows():
        st = COMPOUND_STYLE[r["compound"]]
        ax.errorbar(
            r["deg_s_per_lap"],
            i,
            xerr=[[r["deg_s_per_lap"] - r["ci_low"]], [r["ci_high"] - r["deg_s_per_lap"]]],
            fmt=st["marker"],
            color=st["color"],
            ms=9,
            capsize=4,
            lw=2,
        )
        ax.annotate(
            f"{r['deg_s_per_lap']:.3f} s/lap  ({r['n_stints']} stints)",
            (r["ci_high"], i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_yticks(y, [c.title() for c in cd["compound"]])
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Degradation (seconds lost per lap of tyre age, 95% CI)")
    ax.set_ylim(-0.6, len(cd) - 0.4)
    ax.invert_yaxis()
    x_hi = cd["ci_high"].max()
    ax.set_xlim(min(0, cd["ci_low"].min()) - 0.01, x_hi + (x_hi - min(0, cd["ci_low"].min())) * 0.9)
    _style(ax)
    k = analysis.key
    ax.set_title(f"Pooled race model, {k.year} {k.event}", loc="left", color=TEXT, fontsize=11)
    return _save(fig, path)


def plot_lap_comparison(
    cmp: LapComparison, label_a: str, label_b: str, path: Path | str, title: str = ""
) -> Path:
    """Speed traces (top) and cumulative time delta (bottom) on the same distance axis."""
    tr = cmp.trace
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    ax1.plot(tr["distance_m"], tr["speed_a"], color=DRIVER_COLORS[0], lw=1.6, label=label_a)
    ax1.plot(tr["distance_m"], tr["speed_b"], color=DRIVER_COLORS[1], lw=1.6, label=label_b)
    ax1.set_ylabel("Speed (km/h)")
    ax1.legend(frameon=False, loc="lower right", fontsize=9, ncol=2)
    ax2.axhline(0, color=MUTED, lw=1)
    ax2.plot(tr["distance_m"], tr["delta_s"], color=TEXT, lw=1.6)
    ax2.fill_between(
        tr["distance_m"],
        0,
        tr["delta_s"],
        where=tr["delta_s"] >= 0,
        color=DRIVER_COLORS[0],
        alpha=0.18,
        linewidth=0,
    )
    ax2.fill_between(
        tr["distance_m"],
        0,
        tr["delta_s"],
        where=tr["delta_s"] < 0,
        color=DRIVER_COLORS[1],
        alpha=0.18,
        linewidth=0,
    )
    ax2.set_ylabel(f"Gap of {label_b}\nto {label_a} (s)")
    ax2.set_xlabel("Distance (m)")
    ax2.annotate(
        f"{label_a} ahead", (0.01, 0.9), xycoords="axes fraction", fontsize=8, color=MUTED, va="top"
    )
    ax2.annotate(
        f"{label_b} ahead", (0.01, 0.08), xycoords="axes fraction", fontsize=8, color=MUTED
    )
    for ax in (ax1, ax2):
        _style(ax)
    if title:
        ax1.set_title(title, loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def plot_holdout(evaluation: pd.DataFrame, path: Path | str, title: str = "") -> Path:
    ev = evaluation.sort_values("mae_s", ascending=False)
    fig, ax = plt.subplots(figsize=(6, 2.4))
    labels = {
        "degradation_model": "Degradation model",
        "flat_mean": "Flat stint mean",
        "last_3": "Mean of last 3 laps",
    }
    colors = ["#257de0" if m == "degradation_model" else "#b3b3b3" for m in ev["model"]]
    ax.barh([labels.get(m, m) for m in ev["model"]], ev["mae_s"], color=colors, height=0.55)
    for i, v in enumerate(ev["mae_s"]):
        ax.annotate(
            f"{v:.3f} s",
            (v, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_xlabel("Mean absolute error on held-out laps (s), lower is better")
    ax.set_xlim(0, ev["mae_s"].max() * 1.25)
    _style(ax)
    ax.grid(False, axis="y")
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    return _save(fig, path)


def plot_season(compound_deg: pd.DataFrame, path: Path | str, title: str = "") -> Path:
    """Degradation per compound across events (dot + 95% CI), reliable estimates only.

    ``compound_deg`` is the ``compound_deg`` table from ``AnalysisStore`` (one row per
    event x compound), so this chart is a straight SQL -> plot step.
    """
    cd = compound_deg[compound_deg["reliable"]].copy()
    events = list(dict.fromkeys(cd.sort_values("event_order")["event"]))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(events) + 1.4))
    offsets = {"SOFT": -0.22, "MEDIUM": 0.0, "HARD": 0.22}
    for comp, st in COMPOUND_STYLE.items():
        c = cd[cd["compound"] == comp]
        if c.empty:
            continue
        y = np.array([events.index(e) for e in c["event"]]) + offsets[comp]
        ax.errorbar(
            c["deg_s_per_lap"],
            y,
            xerr=[c["deg_s_per_lap"] - c["ci_low"], c["ci_high"] - c["deg_s_per_lap"]],
            fmt=st["marker"],
            color=st["color"],
            ms=7,
            capsize=3,
            lw=1.5,
            label=comp.title(),
        )
    ax.set_yticks(range(len(events)), [e.replace(" Grand Prix", "") for e in events])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Degradation (s per lap of tyre age, fuel-corrected, 95% CI)")
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0))
    _style(ax)
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    return _save(fig, path)
