"""Render README figures from the committed aggregate tables.

Run from any directory with matplotlib installed. The H3 plot requires
results/h3_pilot/per_seed.csv and uses identical queries for both protocols.
"""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = ["#196b68", "#b55f23"]


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(labels, series, title, subtitle, output, intervals=None):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    fig.subplots_adjust(left=.23, right=.96, top=.73, bottom=.21)
    fig.text(.035, .91, title, fontsize=14, weight="bold", color="#162e35")
    fig.text(.035, .84, subtitle, fontsize=9, color="#465b63")
    for i, (name, values) in enumerate(series):
        y = [j + (i-.5)*.34 for j in range(len(labels))]
        bars = ax.barh(y, values, height=.28, color=COLORS[i], label=name)
        if intervals is None:
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        else:
            for pos, value, (lo, hi) in zip(y, values, intervals[i]):
                ax.plot([lo, hi], [pos, pos], color="#182c32", lw=1.2, marker="|", markersize=6)
                ax.annotate(f"{value:.3f}", (hi, pos), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v for _, values in series for v in values)*1.23)
    ax.set_xlabel("Mean reciprocal rank (MRR)")
    ax.grid(axis="x", alpha=.17)
    ax.set_axisbelow(True)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="lower center", bbox_to_anchor=(.5, -.005), ncol=2, frameon=False)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    quick = rows(RESULTS / "quick/main_table.csv")
    scores = {(r["model"], r["protocol"]): float(r["rr_mean"]) for r in quick}
    models = ["count_prior","global_degree","random"]
    bounds = {(r["model"],r["protocol"]):(float(r["rr_ci_low"]),float(r["rr_ci_high"]))
              for r in quick}
    series = [(label,[scores[m,protocol] for m in models]) for label,protocol in
              [("Official candidates","official"),("Nearest-frequency candidates","matched_nearest")]]
    panel(["Relation/role frequency","Overall frequency","Random order"],series,
          "Changing the alternatives changes the frequency baseline",
          "Same 1,926 validation queries. Whiskers show 95% cluster-bootstrap intervals.",
          RESULTS / "quick/candidate_protocols.png",
          [[bounds[m,p] for m in models] for p in ("official", "matched_nearest")])

    curve = RESULTS / "h3_pilot_5000/learning_curve.csv"
    if curve.is_file():
        measurements = rows(curve)
        fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
        for model, label, color in zip(("head_blind", "complex"), ("HeadBlind", "ComplEx"), COLORS):
            points = [r for r in measurements if r["model"] == model]
            ax.plot([int(r["step"]) for r in points], [float(r["mrr"]) for r in points],
                    marker="o", color=color, label=label)
        ax.set(xlabel="Training updates", ylabel="Validation MRR", ylim=(0, .6),
               title="Learning curves on 15,536 official selection queries (seed 101)")
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False)
        fig.savefig(curve.with_suffix(".png"), dpi=160)
        plt.close(fig)

    path = RESULTS / "h3_pilot/per_seed.csv"
    if path.is_file():
        data = rows(path)
        official = [r for r in data if r["protocol"]=="official_common_cohort"]
        matched = [r for r in data if r["candidate_seed"].strip()]
        if not official or not matched:
            return
        n, = {int(r["n_queries"]) for r in official+matched}
        series = [(label, [mean(float(r["rr_"+m]) for r in subset) for m in ["head_blind","complex"]])
                  for label,subset in [("Official candidates",official),("Rank-pool candidates",matched)]]
        panel(["HeadBlind","ComplEx"],series,"Do both models respond the same way to matching?",
              f"Same {n} eligible validation queries. One training seed; three matched candidate draws.",
              path.with_name("model_comparison.png"))


if __name__ == "__main__":
    main()
