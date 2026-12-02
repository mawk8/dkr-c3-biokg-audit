"""Rebuild the GitHub overview from the audited held-out aggregates."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


RESULTS = Path(__file__).resolve().parents[1] / "results/locked_test"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    metrics = rows("metrics_by_draw.csv")
    bins = {r["value"]: r for r in rows("delta_by_stratum.csv") if r["stratum"] == "frequency_bin"}
    blue, teal, ink = "#38649c", "#00816d", "#19314a"
    fig, (scores, gap) = plt.subplots(1, 2, figsize=(11.2, 4.05))
    fig.subplots_adjust(left=.11, right=.97, top=.73, bottom=.21, wspace=.53)
    fig.text(.035, .91, "Ranking on the held-out BioKG split", fontsize=18, weight="bold", color=ink)
    for ax in (scores, gap):
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, labelcolor=ink, labelsize=9)
        ax.grid(axis="x", color="#dde5eb", linewidth=.8)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
    scores.set_title("Mean reciprocal rank", loc="left", fontsize=12, weight="bold", color=ink)
    models = ("complex", "transe", "count_prior", "head_blind")
    for i, model in enumerate(models):
        values = []
        for is_official in (True, False):
            values.append(mean(float(r["mrr"]) for r in metrics if r["cohort"] == "matched"
                               and r["model"].split("/")[0] == model
                               and (r["protocol"] == "official") == is_official))
        scores.plot(values, [i, i], color="#bfcbd4", lw=2)
        for x, color, label, marker in zip(values, (blue, teal), ("Official", "Frequency-matched"), ("o", "D")):
            scores.scatter(x, i, color=color, marker=marker, s=55, zorder=3, label=label if i == 0 else None)
    scores.set(yticks=range(4), yticklabels=["ComplEx", "TransE", "CountPrior", "HeadBlind"],
               xlim=(0,.8), ylim=(3.55,-.55))
    scores.xaxis.set_major_locator(MultipleLocator(.2))
    scores.legend(loc="upper left", bbox_to_anchor=(-.01, -.15), frameon=False, ncol=2, fontsize=9)
    gap.set_title("Matched MRR gain by answer frequency", loc="left", fontsize=12, weight="bold", color=ink)
    order = ("zero", "low", "mid", "high")
    bars = gap.barh(range(4), [float(bins[b]["matched_delta_mrr"]) for b in order], color=teal, height=.44)
    gap.bar_label(bars, fmt="+%.3f", padding=4, fontsize=9, color=ink)
    gap.set(yticks=range(4), yticklabels=[f"{b.title()}  ({int(bins[b]['queries']):,})" for b in order],
            xlim=(0,.55), ylim=(3.55,-.55), xlabel="ComplEx minus HeadBlind")
    gap.xaxis.set_major_locator(MultipleLocator(.1))
    fig.savefig(RESULTS / "heldout_overview.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
