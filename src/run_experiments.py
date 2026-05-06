"""Run the EDA reproduction + DistilBERT extension experiments.

Recommended entry point:
    python -m src.run_experiments --models tfidf distilbert
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import pandas as pd
from tqdm import tqdm

from .data import load_sst2, stratified_fraction
from .eda import EDAConfig, augment_dataset
from .models import train_eval_distilbert_lr, train_eval_tfidf_lr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA text classification experiments.")
    parser.add_argument("--models", nargs="+", default=["tfidf"], choices=["tfidf", "distilbert"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.3, 0.5, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument("--num-aug", type=int, default=1, help="Number of augmented copies per original sample.")
    parser.add_argument("--alpha", type=float, default=0.10, help="EDA alpha for SR/RI/RS and RD probability.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Optional cap after fraction sampling. Use only for quick/CPU-constrained runs.")
    parser.add_argument("--distilbert-model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", type=str, default=None, choices=[None, "cpu", "cuda"],
                        help="Force embedding device. Default auto-detects CUDA.")
    parser.add_argument("--resume", action="store_true", help="Skip completed experiment rows already in results.csv.")
    return parser.parse_args()


def _completed_keys(results_path: Path) -> set[tuple]:
    if not results_path.exists():
        return set()
    df = pd.read_csv(results_path)
    keys = set()
    for _, row in df.iterrows():
        keys.add((str(row["model"]), float(row["fraction"]), int(row["seed"]), bool(row["eda"])))
    return keys


def _append_result(results_path: Path, row: dict) -> None:
    df = pd.DataFrame([row])
    header = not results_path.exists()
    df.to_csv(results_path, mode="a", index=False, header=header)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache").mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": "GLUE/SST-2, validation split used as held-out test",
        "models": args.models,
        "fractions": args.fractions,
        "seeds": args.seeds,
        "num_aug": args.num_aug,
        "alpha": args.alpha,
        "max_train_samples": args.max_train_samples,
        "distilbert_model": args.distilbert_model,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
    }
    (out_dir / "config_used.json").write_text(json.dumps(config, indent=2))

    print("Loading SST-2...")
    dataset = load_sst2()
    print(f"Train={len(dataset.train_texts):,}, held-out validation/test={len(dataset.test_texts):,}")

    eda_cfg = EDAConfig(
        alpha_sr=args.alpha,
        alpha_ri=args.alpha,
        alpha_rs=args.alpha,
        p_rd=args.alpha,
        num_aug=args.num_aug,
    )

    results_path = out_dir / "results.csv"
    completed = _completed_keys(results_path) if args.resume else set()

    total_runs = len(args.models) * len(args.fractions) * len(args.seeds) * 2
    pbar = tqdm(total=total_runs, desc="Experiment runs")

    for model_name in args.models:
        for fraction in args.fractions:
            for seed in args.seeds:
                base_texts, base_labels = stratified_fraction(
                    dataset.train_texts,
                    dataset.train_labels,
                    fraction=fraction,
                    seed=seed,
                    max_samples=args.max_train_samples,
                )

                for use_eda in [False, True]:
                    key = (model_name, float(fraction), int(seed), bool(use_eda))
                    if key in completed:
                        pbar.update(1)
                        continue

                    if use_eda:
                        train_texts, train_labels = augment_dataset(
                            base_texts,
                            base_labels,
                            seed=seed,
                            config=eda_cfg,
                        )
                    else:
                        train_texts, train_labels = base_texts, base_labels

                    start = time.time()
                    if model_name == "tfidf":
                        result = train_eval_tfidf_lr(
                            train_texts=train_texts,
                            train_labels=train_labels,
                            test_texts=dataset.test_texts,
                            test_labels=dataset.test_labels,
                            seed=seed,
                        )
                    else:
                        result = train_eval_distilbert_lr(
                            train_texts=train_texts,
                            train_labels=train_labels,
                            test_texts=dataset.test_texts,
                            test_labels=dataset.test_labels,
                            seed=seed,
                            model_name=args.distilbert_model,
                            batch_size=args.batch_size,
                            max_length=args.max_length,
                            cache_dir=str(out_dir / "cache"),
                            device=args.device,
                        )

                    elapsed = time.time() - start
                    row = {
                        "model": model_name,
                        "fraction": fraction,
                        "seed": seed,
                        "eda": use_eda,
                        "n_original_train": len(base_texts),
                        "n_effective_train": len(train_texts),
                        "accuracy": result.accuracy,
                        "macro_f1": result.macro_f1,
                        "elapsed_sec": elapsed,
                    }
                    _append_result(results_path, row)
                    pbar.update(1)
                    print(json.dumps(row, indent=2))

    pbar.close()
    print(f"Done. Results saved to {results_path}")
    print("Next: python -m src.plot_results --results outputs/results.csv --output-dir outputs/plots")


if __name__ == "__main__":
    main()
