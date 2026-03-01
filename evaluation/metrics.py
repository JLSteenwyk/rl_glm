#!/usr/bin/env python3
"""Evaluation metrics for comparing baseline vs RL-generated CDSs.

Provides:
- Codon usage KL divergence per organism
- GC content and GC3 content distributions
- CAI score distributions
- ORF validity rate
- Summary statistics and plotting helpers
"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

# Re-use genetic code from reward module
from reward.codon_reward import (
    AA_TO_CODONS,
    CODON_TABLE,
    STOP_CODONS,
    CodonRewardFunction,
    codon_kl_divergence,
    compute_cai,
    gc_content,
)
from reward.orf_reward import check_orf_validity


# ---------------------------------------------------------------------------
# GC3 content (GC at third codon position)
# ---------------------------------------------------------------------------

def gc3_content(seq: str) -> float:
    """Compute GC content at the third codon position.

    Parameters
    ----------
    seq : str
        CDS nucleotide sequence.

    Returns
    -------
    float
        Fraction of third-position bases that are G or C.
    """
    coding = seq[:-3] if len(seq) >= 6 else seq
    third_positions = [coding[i + 2] for i in range(0, len(coding) - 2, 3)]
    if not third_positions:
        return 0.0
    gc = sum(1 for b in third_positions if b in "GC")
    return gc / len(third_positions)


# ---------------------------------------------------------------------------
# Batch metrics
# ---------------------------------------------------------------------------

def compute_batch_metrics(
    sequences: list[str],
    reward_fn: CodonRewardFunction,
    cai_weights: dict[str, float],
    target_freqs: dict[str, dict[str, float]],
) -> dict[str, any]:
    """Compute all evaluation metrics for a batch of generated sequences.

    Parameters
    ----------
    sequences : list[str]
        Generated CDS sequences.
    reward_fn : CodonRewardFunction
        The reward function for the target organism.
    cai_weights : dict[str, float]
        CAI weights for the target organism.
    target_freqs : dict[str, dict[str, float]]
        Target codon frequencies.

    Returns
    -------
    dict
        Dictionary containing:
        - n_sequences: total count
        - orf_validity_rate: fraction of valid ORFs
        - kl_divergences: list of per-sequence KL values
        - cai_scores: list of per-sequence CAI values
        - gc_contents: list of per-sequence GC contents
        - gc3_contents: list of per-sequence GC3 contents
        - rewards: list of per-sequence composite rewards
        - summary: dict of mean/std for each metric
    """
    kl_divs = []
    cai_scores = []
    gc_vals = []
    gc3_vals = []
    rewards = []
    valid_count = 0

    for seq in sequences:
        seq = seq.upper()

        # ORF validity
        checks = check_orf_validity(seq)
        if checks["valid"]:
            valid_count += 1

        # KL divergence
        kl = codon_kl_divergence(seq, target_freqs)
        kl_divs.append(kl)

        # CAI
        cai = compute_cai(seq, cai_weights)
        cai_scores.append(cai)

        # GC content
        gc = gc_content(seq)
        gc_vals.append(gc)

        # GC3 content
        gc3 = gc3_content(seq)
        gc3_vals.append(gc3)

        # Composite reward
        r = reward_fn(seq)
        rewards.append(r["total"])

    n = len(sequences)
    kl_arr = np.array(kl_divs)
    cai_arr = np.array(cai_scores)
    gc_arr = np.array(gc_vals)
    gc3_arr = np.array(gc3_vals)
    reward_arr = np.array(rewards)

    summary = {
        "kl_divergence": {"mean": float(kl_arr.mean()), "std": float(kl_arr.std())},
        "cai": {"mean": float(cai_arr.mean()), "std": float(cai_arr.std())},
        "gc_content": {"mean": float(gc_arr.mean()), "std": float(gc_arr.std())},
        "gc3_content": {"mean": float(gc3_arr.mean()), "std": float(gc3_arr.std())},
        "reward": {"mean": float(reward_arr.mean()), "std": float(reward_arr.std())},
        "orf_validity_rate": valid_count / n if n > 0 else 0.0,
    }

    return {
        "n_sequences": n,
        "orf_validity_rate": valid_count / n if n > 0 else 0.0,
        "kl_divergences": kl_divs,
        "cai_scores": cai_scores,
        "gc_contents": gc_vals,
        "gc3_contents": gc3_vals,
        "rewards": rewards,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for the mean.

    Parameters
    ----------
    values : list[float]
        Sample values.
    n_bootstrap : int
        Number of bootstrap replicates.
    ci : float
        Confidence level (e.g., 0.95 for 95% CI).
    seed : int
        Random seed.

    Returns
    -------
    dict[str, float]
        Keys: mean, ci_lower, ci_upper.
    """
    rng = np.random.RandomState(seed)
    arr = np.array(values)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return {"mean": float(arr.mean()), "ci_lower": lower, "ci_upper": upper}


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def comparison_table(
    results: dict[str, dict],
    metric_keys: list[str] | None = None,
) -> str:
    """Format a comparison table across methods.

    Parameters
    ----------
    results : dict[str, dict]
        Mapping of method_name -> metrics dict (output of compute_batch_metrics).
    metric_keys : list[str] or None
        Which summary metrics to include. Defaults to all.

    Returns
    -------
    str
        Formatted text table.
    """
    if metric_keys is None:
        metric_keys = [
            "kl_divergence", "cai", "gc_content", "gc3_content",
            "reward", "orf_validity_rate",
        ]

    methods = list(results.keys())

    # Header
    header = f"{'Metric':<25}" + "".join(f"{m:>20}" for m in methods)
    sep = "-" * len(header)
    lines = [header, sep]

    for key in metric_keys:
        row = f"{key:<25}"
        for method in methods:
            summary = results[method]["summary"]
            if key == "orf_validity_rate":
                val = summary.get(key, 0.0)
                row += f"{val:>20.3f}"
            else:
                stats = summary.get(key, {})
                mean = stats.get("mean", 0.0)
                std = stats.get("std", 0.0)
                row += f"{mean:>12.4f} +/- {std:<5.4f}"
        lines.append(row)

    lines.append(sep)
    for method in methods:
        n = results[method]["n_sequences"]
        lines.append(f"  {method}: n={n}")

    return "\n".join(lines)
