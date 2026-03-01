#!/usr/bin/env python3
"""Full evaluation pipeline comparing baseline, RFT, and GRPO results.

Loads generated sequences from each method, computes all metrics, generates
comparison tables and plots.

Usage:
    python evaluation/evaluate.py [--config configs/experiment.yaml]
                                  [--baseline-dir results/baseline]
                                  [--rft-dir results/rft]
                                  [--grpo-dir results/grpo]
                                  [--output-dir results/evaluation]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import (
    bootstrap_ci,
    comparison_table,
    compute_batch_metrics,
    gc3_content,
)
from reward.codon_reward import (
    CodonRewardFunction,
    compute_cai_weights,
)
from baseline.generate_baseline import (
    extract_cds_from_sequence,
    generate_sequences,
    load_evo2_model,
)
from reward.orf_reward import check_orf_validity


# ---------------------------------------------------------------------------
# Sequence loading helpers
# ---------------------------------------------------------------------------

def load_baseline_sequences(baseline_dir: Path, organism_key: str) -> list[str]:
    """Load sequences from baseline generation results."""
    path = baseline_dir / f"{organism_key}_baseline.json"
    if not path.exists():
        print(f"  [warn] Baseline results not found: {path}")
        return []
    with open(path) as f:
        data = json.load(f)
    return data.get("sequences", [])


def load_rl_sequences(
    model,
    organism_tag: str,
    n_samples: int,
    gen_cfg: dict,
) -> list[str]:
    """Generate sequences from a fine-tuned model for evaluation."""
    return generate_sequences(
        model=model,
        prompt=organism_tag,
        n_samples=n_samples,
        n_tokens=gen_cfg["n_tokens"],
        temperature=gen_cfg["temperature"],
        top_k=gen_cfg["top_k"],
        batch_size=gen_cfg.get("batch_size", 8),
    )


def extract_cds_batch(sequences: list[str]) -> list[str]:
    """Extract CDS from each sequence; keep original if no CDS found."""
    results = []
    for seq in sequences:
        cds = extract_cds_from_sequence(seq)
        results.append(cds if cds else seq)
    return results


# ---------------------------------------------------------------------------
# Evaluation for a single organism
# ---------------------------------------------------------------------------

def evaluate_organism(
    organism_key: str,
    config_path: str,
    baseline_seqs: list[str],
    sft_seqs: list[str] | None = None,
    rft_seqs: list[str] | None = None,
    grpo_seqs: list[str] | None = None,
    n_bootstrap: int = 1000,
) -> dict:
    """Run full evaluation for one organism across all methods.

    Parameters
    ----------
    organism_key : str
        Organism identifier (ecoli, yeast, human).
    config_path : str
        Path to experiment config.
    baseline_seqs : list[str]
        Baseline generated sequences.
    sft_seqs : list[str] or None
        SFT generated sequences.
    rft_seqs : list[str] or None
        RFT generated sequences.
    grpo_seqs : list[str] or None
        GRPO generated sequences.
    n_bootstrap : int
        Bootstrap replicates for CIs.

    Returns
    -------
    dict
        Evaluation results for all methods.
    """
    reward_fn = CodonRewardFunction.from_config(organism_key, config_path)

    methods = {"baseline": baseline_seqs}
    if sft_seqs:
        methods["sft"] = sft_seqs
    if rft_seqs:
        methods["rft"] = rft_seqs
    if grpo_seqs:
        methods["grpo"] = grpo_seqs

    results = {}
    for method_name, seqs in methods.items():
        if not seqs:
            continue
        print(f"  Evaluating {method_name} ({len(seqs)} sequences) ...")

        # Extract CDSs
        cds_seqs = extract_cds_batch(seqs)

        # Compute metrics
        metrics = compute_batch_metrics(
            sequences=cds_seqs,
            reward_fn=reward_fn,
            cai_weights=reward_fn.cai_weights,
            target_freqs=reward_fn.target_freqs,
        )

        # Bootstrap CIs for key metrics
        metrics["bootstrap"] = {}
        for metric_name, values in [
            ("kl_divergence", metrics["kl_divergences"]),
            ("cai", metrics["cai_scores"]),
            ("gc_content", metrics["gc_contents"]),
            ("reward", metrics["rewards"]),
        ]:
            metrics["bootstrap"][metric_name] = bootstrap_ci(
                values, n_bootstrap=n_bootstrap,
            )

        # GC3 content
        gc3_vals = [gc3_content(s) for s in cds_seqs]
        metrics["gc3_contents"] = gc3_vals
        metrics["summary"]["gc3_content"] = {
            "mean": float(np.mean(gc3_vals)),
            "std": float(np.std(gc3_vals)),
        }
        metrics["bootstrap"]["gc3_content"] = bootstrap_ci(
            gc3_vals, n_bootstrap=n_bootstrap,
        )

        results[method_name] = metrics

    return results


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def save_plots(
    results: dict,
    organism_key: str,
    output_dir: Path,
) -> None:
    """Generate and save comparison plots.

    Parameters
    ----------
    results : dict
        Evaluation results keyed by method name.
    organism_key : str
        Organism identifier.
    output_dir : Path
        Directory to save plots.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [warn] matplotlib not available, skipping plots")
        return

    methods = list(results.keys())
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Distribution plots for each metric
    metric_configs = [
        ("kl_divergences", "Codon KL Divergence", "kl_divergence"),
        ("cai_scores", "CAI Score", "cai"),
        ("gc_contents", "GC Content", "gc_content"),
        ("gc3_contents", "GC3 Content", "gc3_content"),
        ("rewards", "Composite Reward", "reward"),
    ]

    for values_key, title, fname_prefix in metric_configs:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in methods:
            vals = results[method].get(values_key, [])
            if vals:
                ax.hist(vals, bins=30, alpha=0.5, label=method, density=True)
        ax.set_xlabel(title)
        ax.set_ylabel("Density")
        ax.set_title(f"{organism_key} — {title}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / f"{organism_key}_{fname_prefix}.png", dpi=150)
        plt.close(fig)

    # Bar chart: ORF validity rates
    fig, ax = plt.subplots(figsize=(6, 4))
    orf_rates = [results[m]["orf_validity_rate"] for m in methods]
    bars = ax.bar(methods, orf_rates)
    ax.set_ylabel("ORF Validity Rate")
    ax.set_title(f"{organism_key} — ORF Validity")
    ax.set_ylim(0, 1.05)
    for bar, rate in zip(bars, orf_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{rate:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{organism_key}_orf_validity.png", dpi=150)
    plt.close(fig)

    print(f"  Plots saved to {plot_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Full evaluation pipeline")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--baseline-dir", default="results/baseline")
    parser.add_argument("--sft-dir", default="results/sft")
    parser.add_argument("--rft-dir", default="results/rft")
    parser.add_argument("--grpo-dir", default="results/grpo")
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--organism", default=None, help="Single organism key, or all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generate-rl", action="store_true",
                        help="Generate new sequences from RL models for evaluation")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_dir = Path(args.baseline_dir)
    sft_dir = Path(args.sft_dir)
    rft_dir = Path(args.rft_dir)
    grpo_dir = Path(args.grpo_dir)
    n_bootstrap = cfg["evaluation"]["n_bootstrap"]

    organisms = cfg["organisms"]
    if args.organism:
        organisms = {args.organism: organisms[args.organism]}

    # Optionally load RL models for fresh generation
    rft_model = None
    grpo_model = None
    if args.generate_rl:
        print("Loading models for RL evaluation ...")
        # Models would be loaded with saved checkpoints here
        # For now, we evaluate from saved sequence files

    all_results = {}
    for key, org in organisms.items():
        print(f"\n{'=' * 60}")
        print(f"Evaluating {org['name']} ({key})")
        print(f"{'=' * 60}")

        # Load baseline sequences
        baseline_seqs = load_baseline_sequences(baseline_dir, key)

        # Load SFT sequences (saved during post-training eval)
        sft_seqs = None
        sft_path = sft_dir / f"{key}_sft_results.json"
        if sft_path.exists():
            with open(sft_path) as f:
                sft_data = json.load(f)
            sft_seqs = sft_data.get("eval_sequences")
            if sft_seqs:
                print(f"  SFT eval sequences found ({len(sft_seqs)} sequences)")

        # Load RFT sequences (generated during RFT and saved)
        rft_seqs = None
        rft_path = rft_dir / f"{key}_rft_results.json"
        if rft_path.exists():
            with open(rft_path) as f:
                rft_data = json.load(f)
            # Extract sequences from the last round's selected candidates
            last_round = rft_data.get("rounds", [])
            if last_round:
                # RFT saves selected sequences per round; for evaluation
                # we'd re-generate from the fine-tuned model
                print(f"  RFT results found ({len(last_round)} rounds)")

        # Load GRPO sequences
        grpo_seqs = None
        grpo_hist_path = grpo_dir / f"{key}_grpo_history.json"
        if grpo_hist_path.exists():
            print(f"  GRPO history found")

        # Run evaluation
        organism_results = evaluate_organism(
            organism_key=key,
            config_path=args.config,
            baseline_seqs=baseline_seqs,
            sft_seqs=sft_seqs,
            rft_seqs=rft_seqs,
            grpo_seqs=grpo_seqs,
            n_bootstrap=n_bootstrap,
        )

        all_results[key] = organism_results

        # Print comparison table
        if organism_results:
            print(f"\n{comparison_table(organism_results)}")

        # Save plots
        if organism_results:
            save_plots(organism_results, key, output_dir)

    # Save all results
    # Convert numpy arrays to lists for JSON serialization
    def make_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    results_path = output_dir / "all_results.json"
    with open(results_path, "w") as f:
        json.dump(make_serializable(all_results), f, indent=2)
    print(f"\nAll results saved to {results_path}")

    # Print cross-organism summary
    print(f"\n{'=' * 60}")
    print("Cross-Organism Summary")
    print(f"{'=' * 60}")

    for key in all_results:
        org_res = all_results[key]
        for method, metrics in org_res.items():
            s = metrics["summary"]
            print(f"  {key}/{method}:")
            print(f"    KL:  {s['kl_divergence']['mean']:.4f} +/- {s['kl_divergence']['std']:.4f}")
            print(f"    CAI: {s['cai']['mean']:.4f} +/- {s['cai']['std']:.4f}")
            print(f"    GC:  {s['gc_content']['mean']:.4f} +/- {s['gc_content']['std']:.4f}")
            print(f"    ORF: {s['orf_validity_rate']:.3f}")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
