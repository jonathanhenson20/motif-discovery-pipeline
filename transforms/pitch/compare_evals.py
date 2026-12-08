"""
compare_evals.py

Loads cosine eval results from multiple sliding-window result dirs and produces
a side-by-side comparison table + bar chart figures.

Usage:
    python compare_evals.py \
        --results_dirs ~/transformations/results/2bar_slide \
                       ~/transformations/results/4bar_slide \
                       ~/transformations/results/8bar_slide
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, _P.LEGACY_TRANSFORMATIONS)
from cosine_eval import load, compute_metrics

BAR_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def mean(values):
    return np.mean(values) if values else float("nan")


def std(values):
    return np.std(values) if values else float("nan")


def grouped_bar(ax, group_labels, series_labels, values, errors=None,
                title="", ylabel="Cosine Similarity", ylim=None, colors=None):
    n_groups = len(group_labels)
    n_series = len(series_labels)
    x = np.arange(n_groups)
    width = 0.8 / n_series
    colors = colors or BAR_COLORS

    for i, (lbl, vals) in enumerate(zip(series_labels, values)):
        errs = errors[i] if errors else None
        ax.bar(x + i * width - (n_series - 1) * width / 2,
               vals, width * 0.9, label=lbl,
               color=colors[i % len(colors)],
               yerr=errs, capsize=3, error_kw={"linewidth": 0.8})

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    if ylim:
        ax.set_ylim(ylim)


def make_plots(all_results, labels, out_dir):
    datasets = sorted({ds for r in all_results for ds in r})
    transforms = sorted({t for r in all_results for ds in r.values()
                         for t in ds["transforms"]})
    group_labels = datasets + ["OVERALL"]

    # -----------------------------------------------------------------------
    # Figure 1: Intra / Inter / Gap per dataset
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Intra-song vs Inter-song Cosine Similarity by Window Size",
                 fontsize=12, fontweight="bold")

    for ax, metric, title, ylim in zip(
        axes,
        ["intra", "inter", "gap"],
        ["Intra-song Similarity", "Inter-song Similarity", "Intra − Inter Gap"],
        [(0.6, 1.01), (0.5, 1.01), (0.0, 0.35)]
    ):
        vals_per_label = []
        errs_per_label = []
        for r in all_results:
            row_vals, row_errs = [], []
            for ds in datasets:
                if ds not in r:
                    row_vals.append(float("nan")); row_errs.append(0); continue
                if metric == "gap":
                    row_vals.append(mean(r[ds]["intra"]) - mean(r[ds]["inter"]))
                    row_errs.append(0)
                else:
                    row_vals.append(mean(r[ds][metric]))
                    row_errs.append(std(r[ds][metric]))
            # overall
            all_vals = [v for ds in r.values() for v in ds[metric if metric != "gap" else "intra"]]
            if metric == "gap":
                intra_all = [v for ds in r.values() for v in ds["intra"]]
                inter_all = [v for ds in r.values() for v in ds["inter"]]
                row_vals.append(mean(intra_all) - mean(inter_all))
                row_errs.append(0)
            else:
                row_vals.append(mean(all_vals))
                row_errs.append(std(all_vals))
            vals_per_label.append(row_vals)
            errs_per_label.append(row_errs)

        grouped_bar(ax, group_labels, labels, vals_per_label,
                    errors=errs_per_label if metric != "gap" else None,
                    title=title, ylim=ylim)

    plt.tight_layout()
    out1 = os.path.join(out_dir, "comparison_intra_inter.png")
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out1}")

    # -----------------------------------------------------------------------
    # Figure 2: Transformation preservation per transform
    # -----------------------------------------------------------------------
    n_t = len(transforms)
    fig, ax = plt.subplots(figsize=(max(10, n_t * 2), 5))
    fig.suptitle("Transformation Preservation by Window Size",
                 fontsize=12, fontweight="bold")

    vals_per_label, errs_per_label = [], []
    for r in all_results:
        row_vals, row_errs = [], []
        for t in transforms:
            all_t = [v for ds in r.values() for v in ds["transforms"].get(t, [])]
            row_vals.append(mean(all_t))
            row_errs.append(std(all_t))
        vals_per_label.append(row_vals)
        errs_per_label.append(row_errs)

    grouped_bar(ax, transforms, labels, vals_per_label, errors=errs_per_label,
                title="Overall Transformation Preservation", ylim=(0.7, 1.02))

    plt.tight_layout()
    out2 = os.path.join(out_dir, "comparison_transforms.png")
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out2}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs", nargs="+", required=True)
    args = parser.parse_args()

    dirs = [os.path.expanduser(d) for d in args.results_dirs]
    labels = [Path(d).name for d in dirs]
    out_dir = _os.path.join(_P.LEGACY_TRANSFORMATIONS, "results")

    all_results = []
    for d in dirs:
        print(f"Loading {d} ...")
        embeddings, metadata = load(d)
        all_results.append(compute_metrics(embeddings, metadata))

    make_plots(all_results, labels, out_dir)


if __name__ == "__main__":
    main()
