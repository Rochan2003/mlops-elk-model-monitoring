"""Draws the README chart from evidence/evaluation.json: the weekly error, and the weeks each check fired.

Usage: python scripts/report.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
BLUE = "#2a78d6"
GREY = "#8a8983"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ROWS = [("error_alert", "Error over 2x"), ("data_drift", "Data drift"), ("prediction_drift", "Prediction drift")]


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def main():
    result = json.loads((EVIDENCE / "evaluation.json").read_text())
    weeks = pd.DataFrame(result["weeks"])
    weeks["week"] = pd.to_datetime(weeks["week"])
    x = weeks["week"] + pd.Timedelta(days=3.5)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, height_ratios=[3, 1.3],
                                      gridspec_kw={"hspace": 0.35})
    fig.patch.set_facecolor("white")
    fig.suptitle("The model got worse from October 2011, but its drift checks mostly fired in summer",
                 x=0.06, ha="left", fontsize=12.5, color=INK, fontweight="bold")

    style(top)
    top.set_title("Weekly mean absolute error, as a multiple of the test error (19.9 bikes an hour)",
                  loc="left", fontsize=10, color=INK_2)
    top.grid(axis="y", color=GRID, linewidth=1)
    top.set_axisbelow(True)
    top.axhline(2, color=GREY, linewidth=1.2, linestyle=(0, (4, 3)))
    top.text(pd.Timestamp("2012-04-01"), 1.82, "error alert above 2x", color=INK_2, fontsize=9, va="top")
    top.plot(x, weeks["error_ratio"], color=BLUE, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
    peak = weeks["error_ratio"].idxmax()
    top.plot(x[peak], weeks["error_ratio"][peak], "o", color=BLUE, markersize=8, markeredgecolor="white",
             markeredgewidth=2)
    top.annotate(f"{weeks['error_ratio'][peak]:.1f}x, week of {weeks['week'][peak]:%-d %b %Y}",
                 (x[peak], weeks["error_ratio"][peak]), xytext=(-10, 0), textcoords="offset points",
                 ha="right", va="center", fontsize=9, color=INK)
    top.set_ylim(0, 8.2)
    top.set_yticks(range(0, 9, 2), [f"{v}x" for v in range(0, 9, 2)])

    style(bottom)
    bottom.set_title("Weeks each check fired (78 weeks checked)", loc="left", fontsize=10, color=INK_2)
    for i, (field, label) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        bottom.axhline(y, color=GRID, linewidth=1, zorder=0)
        fired = weeks[field].astype(bool)
        if fired.any():
            bottom.plot(x[fired], [y] * fired.sum(), "o", color=BLUE, markersize=5.5, markeredgecolor="white",
                        markeredgewidth=1)
            note = f"{fired.sum()} weeks"
        else:
            note = "never fired"
        bottom.text(x.iloc[-1] + pd.Timedelta(days=12), y, note, va="center", fontsize=9, color=INK_2)
    bottom.set_yticks(range(len(ROWS)), [label for _, label in reversed(ROWS)])
    bottom.set_ylim(-0.6, len(ROWS) - 0.4)
    bottom.spines["bottom"].set_visible(False)
    bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bottom.set_xlim(pd.Timestamp("2011-06-27"), pd.Timestamp("2013-01-07"))

    out = EVIDENCE / "weekly-error-and-drift.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"[report] wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
