"""Run the fixed held-out benchmark: python -m src.experiment."""

import argparse
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import FEATURES, generate_data
from .metrics import effect_metrics
from .models import (CLIP, FINAL_PARAMS, FOREST_PARAMS, N_FOLDS, DRLearner,
                     TLearner, fit_causal_forest)
from .neural import NEURAL_PARAMS, TwoHeadNet


SEEDS = (11, 22, 33)
N_TRAIN, N_TEST = 3_000, 1_500
METHODS = ("Naive difference", "T-learner RF", "Two-head PyTorch", "DR in-sample",
           "DR cross-fit", "CausalForestDML")
COLORS = ("#94a3b8", "#64748b", "#a855f7", "#f59e0b", "#2563eb", "#059669")
SCORES = ("pehe", "ate_error", "ate_hat")


def identify(train):
    """DoWhy checks identification under the supplied, known synthetic graph."""
    from dowhy import CausalModel
    import networkx as nx

    frame = pd.DataFrame(train.x, columns=FEATURES).assign(T=train.t, Y=train.y)
    edges = ["T -> Y"] + [f"x{i} -> T" for i in range(3)] + [f"x{i} -> Y" for i in range(5)]
    graph = "digraph { " + "; ".join(edges) + "; x5; }"
    # A NetworkX graph avoids optional Graphviz/Pygraphviz system dependencies.
    dag = nx.DiGraph([tuple(edge.split(" -> ")) for edge in edges])
    dag.add_node("x5")
    model = CausalModel(data=frame, treatment="T", outcome="Y", graph=dag)
    estimand = model.identify_effect(proceed_when_unidentifiable=False)
    if estimand.estimands.get("backdoor") is None:
        raise RuntimeError("the declared graph did not identify the backdoor effect")
    adjustment = sorted(estimand.get_backdoor_variables())
    text = "Adjustment set: " + ", ".join(adjustment) + "\n\n" + str(estimand)
    return graph, "\n".join(line.rstrip() for line in text.splitlines()).rstrip()


def summarize(metrics):
    rows = []
    for method in METHODS:
        group = metrics[metrics.method == method]
        row = {"method": method, "n_seeds": len(group)}
        for score in SCORES:
            row[f"{score}_mean"], row[f"{score}_std"] = group[score].mean(), group[score].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(summary):
    lines = ["| Method | Test PEHE ↓ | Test ATE Error ↓ | Estimated test ATE |",
             "|---|---:|---:|---:|"]
    for _, row in summary.iterrows():
        cells = [row.method] + [f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}" for m in SCORES]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_results(metrics, predictions, output):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained")
    for ax, score, title in zip(axes, ("pehe", "ate_error"), ("CATE prediction error", "ATE estimation error")):
        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            values = metrics.loc[metrics.method == method, score].to_numpy()
            ax.bar(i, values.mean(), color=color, alpha=0.7, width=0.65)
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="none",
                        ecolor="#0f172a", capsize=4, linewidth=1.2)
            ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, color="#0f172a", s=17, zorder=4)
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel("Root mean squared effect error" if score == "pehe" else "Absolute error of mean effect")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e2e8f0", alpha=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("Counterfactual effect estimation on independent test data\n"
                 "3,000 training + 1,500 test observations per seed · bars: mean ± sample SD · dots: all three seeds",
                 fontsize=12, weight="bold")
    fig.savefig(output / "benchmark.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
    low = min(predictions.tau.min(), predictions.tau_hat.min()) - 0.2
    high = max(predictions.tau.max(), predictions.tau_hat.max()) + 0.2
    for ax, method, color in zip(axes.flat, METHODS, COLORS):
        group = predictions[predictions.method == method]
        ax.scatter(group.tau, group.tau_hat, color=color, s=4, alpha=0.12, rasterized=True)
        ax.plot([low, high], [low, high], "--", color="#0f172a", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_title(method, loc="left", weight="bold")
        ax.grid(color="#e2e8f0", alpha=0.6)
    fig.supxlabel("True conditional treatment effect")
    fig.supylabel("Estimated conditional treatment effect")
    fig.suptitle("Held-out effect predictions · all 4,500 test rows across seeds\n"
                 "Dashed line: perfect prediction · common axis limits",
                 fontsize=12, weight="bold")
    fig.savefig(output / "cate_predictions.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    rows, predictions, folds, nuisances, diagnostics = [], [], [], [], []
    for seed in SEEDS:
        train = generate_data(N_TRAIN, seed)
        # Independent RNG seed and draws; test outcomes/treatments never enter fitting.
        test = generate_data(N_TEST, seed + 10_000)
        graph, identification = identify(train)
        if seed == SEEDS[0]:
            (args.output / "graph.dot").write_text(graph + "\n", encoding="utf-8")
            (args.output / "identification.txt").write_text(identification + "\n", encoding="utf-8")
        for method in METHODS:
            if method == "Naive difference":
                difference = train.y[train.t == 1].mean() - train.y[train.t == 0].mean()
                estimate = np.full(N_TEST, difference)
            else:
                if method == "T-learner RF":
                    model = TLearner(seed).fit(train.x, train.t, train.y)
                elif method == "Two-head PyTorch":
                    model = TwoHeadNet(seed).fit(train.x, train.t, train.y)
                elif method.startswith("DR "):
                    model = DRLearner(seed, crossfit=method == "DR cross-fit").fit(train.x, train.t, train.y)
                    folds.extend({"seed": seed, "method": method, **r} for r in model.audit)
                    for i in range(N_TRAIN):
                        nuisances.append({"seed": seed, "method": method, "row": i,
                                          "fold": model.fold_id[i], "m0": model.m0[i], "m1": model.m1[i],
                                          "e_hat": model.e[i], "dr_target": model.target[i]})
                    diagnostics.append({"seed": seed, "method": method,
                                        "propensity_rmse": float(np.sqrt(np.mean((model.e - train.propensity) ** 2))),
                                        "estimated_e_min": model.e.min(), "estimated_e_max": model.e.max(),
                                        "clipped_fraction": np.mean((model.e < CLIP) | (model.e > 1 - CLIP)),
                                        "treated_fraction": train.t.mean()})
                else:
                    model = fit_causal_forest(train.x, train.t, train.y, seed)
                estimate = np.asarray(model.effect(test.x)).reshape(-1)
            score = {"seed": seed, "method": method, **effect_metrics(test.tau, estimate)}
            rows.append(score)
            predictions.extend({"seed": seed, "method": method, "row": i,
                                "tau": test.tau[i], "tau_hat": estimate[i]} for i in range(N_TEST))
            print(f"seed={seed} {method:18} PEHE={score['pehe']:.4f} ATE Error={score['ate_error']:.4f}", flush=True)
    metrics = pd.DataFrame(rows)
    prediction_frame = pd.DataFrame(predictions)
    summary = summarize(metrics)
    for name, frame in (("metrics", metrics), ("summary", summary), ("predictions", prediction_frame),
                        ("folds", pd.DataFrame(folds)), ("nuisances", pd.DataFrame(nuisances)),
                        ("diagnostics", pd.DataFrame(diagnostics))):
        frame.to_csv(args.output / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    (args.output / "comparison.md").write_text(comparison_table(summary), encoding="utf-8")
    config = {"seeds": SEEDS, "n_train": N_TRAIN, "n_test": N_TEST,
              "test_seed_offset": 10_000, "n_features": 6, "noise_sd": 1,
              "true_propensity_bounds": [0.1, 0.9], "population_ate": 1,
              "folds": N_FOLDS, "propensity_clip": CLIP, "outcome_rf": FOREST_PARAMS,
              "final_rf": FINAL_PARAMS, "neural": NEURAL_PARAMS,
              "propensity_model": "StandardScaler + LogisticRegression(C=1, max_iter=1000)",
              "causal_forest": {"n_estimators": 200, "min_samples_leaf": 10,
                                "max_samples": 0.45, "honest": True, "inference": False, "n_jobs": 1},
              "python": platform.python_version(),
              "packages": {p: version(p) for p in ("dowhy", "econml", "torch", "numpy", "scikit-learn", "pandas", "matplotlib")}}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    plot_results(metrics, prediction_frame, args.output)
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
