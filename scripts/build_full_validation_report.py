"""Render six validation-report pages and a defense figure from compact audited tables."""
import csv
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results/full_validation"
STRATA = ROOT / "results/validation_strata"
BLUE, TEAL, INK = "#375e92", "#187363", "#172f42"
NAMES = {"head_blind": "HeadBlind", "transe": "TransE", "complex": "ComplEx"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def chart(ax, models):
    for offset, label, color in [(-.17, "Official", BLUE), (.17, "Frequency-matched", TEAL)]:
        values = [float(next(r["mrr"] for r in models if r["model"] == name and
                             (r["protocol"] == "official") == (label == "Official"))) for name in NAMES]
        bars = ax.barh([i + offset for i in range(3)], values, .29, color=color, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
    ax.set(yticks=range(3), yticklabels=list(NAMES.values()), xlim=(0, .82), xlabel="Mean reciprocal rank")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, frameon=False)
    ax.spines[["right", "top", "left"]].set_visible(False)


def page(title, subtitle, number):
    fig = plt.figure(figsize=(8.3, 10.4))
    fig.text(.095, .944, "TEAM 7   /   DATA & KNOWLEDGE REPRESENTATION", fontsize=9, color=TEAL)
    fig.text(.095, .886, title, fontsize=23, weight="bold", color=INK)
    fig.text(.095, .848, subtitle, fontsize=11, color=BLUE)
    fig.text(.095, .045, "OGBL-BIOKG    /    FULL VALIDATION    /    1 DECEMBER 2026", fontsize=8, color=BLUE)
    fig.text(.89, .045, str(number), fontsize=9, color=INK)
    return fig


def paragraph(fig, y, text, width=87):
    fig.text(.095, y, textwrap.fill(text, width), va="top", fontsize=11, linespacing=1.5, color=INK)


def table(fig, y, headers, values, height=.23):
    ax = fig.add_axes([.095, y - height, .81, height])
    ax.axis("off")
    tab = ax.table(cellText=values, colLabels=headers, loc="center", cellLoc="center", bbox=(0, 0, 1, 1))
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    for (i, _), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#d5e6e3" if i == 0 else ("#f0f5f6" if i % 2 else "#fafbfc"))


def main():
    models = rows(FULL / "model_means.csv")
    audit = json.loads((FULL / "verified_summary.json").read_bytes())
    strata = json.loads((STRATA / "summary.json").read_bytes())
    h3 = audit["matched"]
    figure, axis = plt.subplots(figsize=(7, 3.6))
    chart(axis, models)
    figure.subplots_adjust(left=.17, right=.96, bottom=.28, top=.96)
    figure.savefig(FULL / "validation_mrr.png", dpi=180)
    plt.close(figure)
    with PdfPages(ROOT / "docs/Full_Validation_Report.pdf") as pdf:
        def save(fig):
            pdf.savefig(fig)
            plt.close(fig)

        fig = page("Does the known endpoint help?", "Popularity, leakage, or structure?  •  Team 7", 1)
        paragraph(fig, .79, "Kamil Gainutdinov, Artem Salakhutdinov and Marat Akhmetov investigate whether a graph model can rank biomedical links when its alternatives resemble the answer in training frequency. The comparison covers both prediction directions of every validation triple.")
        chart(fig.add_axes([.22, .42, .64, .20]), models)
        paragraph(fig, .28, f"On {h3['n_queries']:,} matched queries, the mean paired MRR advantage of ComplEx over HeadBlind was {h3['mean']:+.4f} (95% cluster-bootstrap interval {h3['ci_low']:.4f} to {h3['ci_high']:.4f}). The direction held across all three training seeds. This is a result for the specified models, benchmark and candidate rule.")
        paragraph(fig, .15, "The benchmark measures how recorded links rank among alternative entities. Experimental or clinical evidence would be needed to establish a biological relationship.")
        save(fig)

        fig = page("How the comparison works", "One training recipe, two candidate protocols", 2)
        paragraph(fig, .79, "Given a drug and a relation, predict the missing entity; for the other direction, hide the drug. HeadBlind scores the relation, prediction direction and candidate. ComplEx and TransE also receive the entity at the known endpoint. The training graph contains 4,762,678 triples.")
        table(fig, .65, ["Training quantity", "Fixed choice"], [
            ["Model and seed combinations", "3 models × seeds 101, 202, 303"],
            ["Updates and batch size", "50,000 updates × 512 positives"],
            ["Embedding and optimizer", "400 real dimensions, Adam, LR 0.001"],
            ["Training negatives", "64 same-type samples per positive"],
            ["Selection metric", "Official micro-MRR, 15,536 queries"]])
        paragraph(fig, .37, "Every run reached 50,000 updates. Five selection evaluations were scheduled at 10,000-step intervals. The earliest maximum supplied the weights. For each seed the first ten batch hashes matched across the three models. The selection subset belongs to validation, so full validation includes queries used for weight selection.")
        paragraph(fig, .21, "Official evaluation uses the 500 supplied alternatives per direction. Matched evaluation filters known positives, builds a pool of the 1,000 eligible entities nearest in relation/role training-frequency rank, then draws 500 without replacement for seeds 311, 312 and 313. All scorers share each draw. Every query qualified.")
        save(fig)

        fig = page("Learned-model results", "162,886 validation triples  •  325,772 queries", 3)
        table(fig, .79, ["Scorer", "Candidates", "MRR", "Hits@1", "Hits@3", "Hits@10"], [
            [NAMES[r["model"]], "Official" if r["protocol"] == "official" else "Matched",
             *[f"{float(r[k]):.4f}" for k in ("mrr","hits1","hits3","hits10")]] for r in models], .29)
        paragraph(fig, .46, "MRR averages reciprocal rank. An answer ranked second contributes 0.5; a score tied with a single rival at the top receives rank 1.5. Hits@10 counts ranks up to ten. Metrics average three trained weights per model and, for matching, three candidate draws.")
        table(fig, .33, ["Training seed", "ComplEx minus HeadBlind, matched MRR"],
              [[seed, f"{value:+.4f}"] for seed,value in audit["training_seed_delta_rr"].items()], .15)
        paragraph(fig, .145, "The bootstrap averages paired differences within query first, then resamples 162,886 relation/entity-pair clusters 1,000 times. The interval conditions on these weights and draws. Three seeds provide limited evidence about retraining variability.")
        save(fig)

        fig = page("Where popularity still matters", "Descriptive relation-role analysis (H1)", 4)
        h1 = strata["h1"]
        cells = [r for r in rows(STRATA / "h1_relation_role.csv") if r["eligible"] == "True"]
        ax = fig.add_axes([.18, .47, .65, .29])
        for target in sorted({r["target_type_name"] for r in cells}):
            part = [r for r in cells if r["target_type_name"] == target]
            ax.scatter([float(r["gini"]) for r in part], [float(r["official_count_prior_mrr"]) for r in part],
                       s=22, alpha=.75, label=target)
        ax.set(xlabel="Training-frequency concentration (Gini)", ylabel="Official CountPrior MRR")
        ax.legend(fontsize=7, frameon=False, ncol=2)
        lo, hi = h1["relation_block_ci95"]
        paragraph(fig, .38, f"Each point is one relation and prediction direction with at least 50 distinct entity-pair clusters. Across {h1['n_eligible_cells']} eligible cells, Spearman correlation was {h1['rho']:.3f} (relation-block 95% interval {lo:.3f} to {hi:.3f}). Target types differ in size and frequency distribution. The association is descriptive.")
        overall = strata["overall"]
        paragraph(fig, .22, f"A scorer using training count alone reached {overall['count_prior']:.4f} MRR on official candidates and {overall['matched_count_prior_mrr']:.4f} on rank-pool draws. Matching by proximity in rank allows count differences, particularly for popular targets. The stored balance diagnostics quantify these differences.")
        save(fig)

        fig = page("Reverse edges and frequency", "Applicability, support and variation across queries", 5)
        paragraph(fig, .79, "An exact reverse lookup swaps the two entities and keeps the relation. Among 201,006 applicable same-type query directions, zero had the answer's reverse edge in training. The remaining 124,766 cross-type queries fall outside this comparison. The proposed interaction between reverse availability and the ComplEx–TransE gap (H2) is therefore unestimable.")
        freq = rows(STRATA / "frequency_balance.csv")
        table(fig, .60, ["Frequency bin", "Queries", "Matched CountPrior", "Paired H3 gap"], [
            [r["frequency_bin"], f"{int(r['n_queries']):,}", f"{float(r['matched_count_prior_mrr']):.4f}",
             f"{float(r['matched_delta_rr']):+.4f}"] for r in freq], .22)
        paragraph(fig, .33, "Bins use target frequency within the training relation and role. Zero is a separate bin; positive counts use thresholds computed over the typed entity universe. Micro-MRR gives each query equal weight, so common queries dominate the overall effect. A smaller stratum offers less precision.")
        paragraph(fig, .19, "The reverse lookup tests one shortcut. Other relations, multi-hop paths and recording practices can carry information. Different model scoring functions also contribute to the observed gap. These data do not identify a causal decomposition of biomedical structure and popularity.")
        save(fig)

        fig = page("Reproducibility and scope", "Contribution, external dependencies and remaining evidence", 6)
        paragraph(fig, .79, "Our contribution is a controlled evaluation of how the known endpoint and the candidate set affect link ranking. The team ran the Kaggle series. The shared trainer, endpoint-blind control, typed sampler, export checks and paired analysis connect each table to query-level ranks.")
        paragraph(fig, .65, "The audit recomputes reciprocal ranks and Hits from greater-than and tie counts on 36 scorer passes. It checks query alignment, selected weights and candidate fingerprints. The compact tables are under results/full_validation and results/validation_strata. The original transfer stores the per-query records.")
        paragraph(fig, .50, "External sources: Hu et al., Open Graph Benchmark (NeurIPS 2020), BioKG dataset and OGB 1.3.6 evaluator; Bordes et al., Translating Embeddings for Modeling Multi-relational Data (NeurIPS 2013); Trouillon et al., Complex Embeddings for Simple Link Prediction (ICML 2016). The project uses PyTorch, NumPy, pandas and SciPy.")
        paragraph(fig, .34, "AI-use statement. Codex and the Astra/Sol workflow assisted with protocol design, implementation, audit and drafting. The team supplied and ran the Kaggle jobs and is responsible for checking the interpretation and explaining the code.")
        paragraph(fig, .20, "This edition reports full validation. Held-out scoring requires a separately frozen and approved protocol. The exploratory proposals on frequency-weighted training remain deferred. Published leaderboard scores use different training recipes and are not used as project measurements.")
        save(fig)


if __name__ == "__main__":
    main()
