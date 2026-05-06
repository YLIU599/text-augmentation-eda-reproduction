"""Summarize experiment outputs and generate plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot EDA experiment results.")
    parser.add_argument("--results", type=str, default="outputs/results.csv")
    parser.add_argument("--output-dir", type=str, default="outputs/plots")
    return parser.parse_args()


def _format_eda(v: bool) -> str:
    return "EDA" if bool(v) else "No EDA"


def plot_metric(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for (model, eda), group in summary.groupby(["model", "eda"]):
        group = group.sort_values("fraction")
        label = f"{model} / {_format_eda(eda)}"
        plt.errorbar(
            group["fraction"],
            group[f"{metric}_mean"],
            yerr=group[f"{metric}_std"],
            marker="o",
            capsize=3,
            label=label,
        )
    plt.xlabel("Training fraction")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(f"{metric.replace('_', ' ').title()} vs Training Fraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"{metric}_curve.png", dpi=200)
    plt.close()


def plot_eda_gain(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    rows = []
    for model in summary["model"].unique():
        for fraction in sorted(summary["fraction"].unique()):
            sub = summary[(summary["model"] == model) & (summary["fraction"] == fraction)]
            no = sub[sub["eda"] == False]
            yes = sub[sub["eda"] == True]
            if len(no) == 1 and len(yes) == 1:
                rows.append(
                    {
                        "model": model,
                        "fraction": fraction,
                        "gain": float(yes[f"{metric}_mean"].iloc[0] - no[f"{metric}_mean"].iloc[0]),
                    }
                )
    gain_df = pd.DataFrame(rows)
    if gain_df.empty:
        return
    gain_df.to_csv(out_dir.parent / f"eda_gain_{metric}.csv", index=False)

    plt.figure(figsize=(7, 5))
    for model, group in gain_df.groupby("model"):
        group = group.sort_values("fraction")
        plt.plot(group["fraction"], group["gain"], marker="o", label=model)
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("Training fraction")
    plt.ylabel(f"EDA gain in {metric.replace('_', ' ')}")
    plt.title(f"EDA Gain: {metric.replace('_', ' ').title()}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"eda_gain_{metric}.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    results_path = Path(args.results)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    summary = (
        df.groupby(["model", "fraction", "eda"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_runs=("seed", "nunique"),
            n_original_train_mean=("n_original_train", "mean"),
            n_effective_train_mean=("n_effective_train", "mean"),
        )
        .sort_values(["model", "fraction", "eda"])
    )
    summary.to_csv(out_dir.parent / "summary_table.csv", index=False)

    for metric in ["accuracy", "macro_f1"]:
        plot_metric(summary, metric, out_dir)
        plot_eda_gain(summary, metric, out_dir)

    print(f"Wrote summary to {out_dir.parent / 'summary_table.csv'}")
    print(f"Wrote plots to {out_dir}")


if __name__ == "__main__":
    main()
