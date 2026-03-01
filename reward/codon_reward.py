#!/usr/bin/env python3
"""Codon usage reward functions for RL training.

Provides:
- RSCU computation from reference sequences
- Per-amino-acid KL divergence between generated and target codon usage
- Codon Adaptation Index (CAI) scoring
- GC content proximity reward
- Composite reward combining all signals
"""

import json
import math
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Genetic code
# ---------------------------------------------------------------------------

STOP_CODONS = {"TAA", "TAG", "TGA"}

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_TO_CODONS: dict[str, list[str]] = {}
for _codon, _aa in CODON_TABLE.items():
    AA_TO_CODONS.setdefault(_aa, []).append(_codon)


# ---------------------------------------------------------------------------
# RSCU computation
# ---------------------------------------------------------------------------

def compute_rscu(sequences: list[str]) -> dict[str, float]:
    """Compute Relative Synonymous Codon Usage from a set of CDS sequences.

    Parameters
    ----------
    sequences : list[str]
        CDS sequences (should end with stop codon; stop codon is excluded
        from the computation).

    Returns
    -------
    dict[str, float]
        Mapping of codon -> RSCU value.
    """
    from collections import Counter
    counts: Counter = Counter()
    for seq in sequences:
        coding = seq[:-3] if len(seq) >= 6 else seq
        for i in range(0, len(coding) - 2, 3):
            codon = coding[i:i + 3]
            if codon in CODON_TABLE:
                counts[codon] += 1

    rscu: dict[str, float] = {}
    for aa, codons in AA_TO_CODONS.items():
        total = sum(counts[c] for c in codons)
        n_syn = len(codons)
        for c in codons:
            rscu[c] = (counts[c] / total) * n_syn if total > 0 else 1.0
    return rscu


# ---------------------------------------------------------------------------
# Codon frequency from a single sequence
# ---------------------------------------------------------------------------

def _seq_codon_freqs(seq: str) -> dict[str, dict[str, float]]:
    """Compute per-amino-acid codon frequencies for a single sequence.

    The terminal stop codon is excluded.
    """
    from collections import Counter
    counts: Counter = Counter()
    coding = seq[:-3] if len(seq) >= 6 else seq
    for i in range(0, len(coding) - 2, 3):
        codon = coding[i:i + 3]
        if codon in CODON_TABLE:
            counts[codon] += 1

    freqs: dict[str, dict[str, float]] = {}
    for aa, codons in AA_TO_CODONS.items():
        total = sum(counts[c] for c in codons)
        freqs[aa] = {}
        for c in codons:
            freqs[aa][c] = counts[c] / total if total > 0 else 1.0 / len(codons)
    return freqs


# ---------------------------------------------------------------------------
# KL divergence
# ---------------------------------------------------------------------------

def codon_kl_divergence(
    seq: str,
    target_freqs: dict[str, dict[str, float]],
    eps: float = 1e-8,
) -> float:
    """Compute per-amino-acid KL divergence between sequence and target codon usage.

    KL(seq || target) = sum over amino acids of sum over codons of
        p_seq(codon) * log(p_seq(codon) / p_target(codon))

    Lower values indicate the sequence's codon usage more closely matches the
    target organism.

    Parameters
    ----------
    seq : str
        A CDS nucleotide sequence.
    target_freqs : dict[str, dict[str, float]]
        Target codon frequency table: {amino_acid: {codon: freq}}.
    eps : float
        Smoothing constant to avoid log(0).

    Returns
    -------
    float
        Total KL divergence (non-negative). Lower is better.
    """
    seq_freqs = _seq_codon_freqs(seq)
    total_kl = 0.0
    n_aa = 0
    for aa in seq_freqs:
        if aa not in target_freqs:
            continue
        codons = AA_TO_CODONS.get(aa, [])
        if len(codons) <= 1:
            continue  # skip Met (ATG only) and Trp (TGG only)
        for c in codons:
            p = seq_freqs[aa].get(c, 0.0) + eps
            q = target_freqs[aa].get(c, 0.0) + eps
            # Normalize after smoothing
            p_norm = p / (sum(seq_freqs[aa].get(cc, 0.0) + eps for cc in codons))
            q_norm = q / (sum(target_freqs[aa].get(cc, 0.0) + eps for cc in codons))
            total_kl += p_norm * math.log(p_norm / q_norm)
        n_aa += 1

    return total_kl


# ---------------------------------------------------------------------------
# CAI (Codon Adaptation Index)
# ---------------------------------------------------------------------------

def compute_cai_weights(rscu: dict[str, float]) -> dict[str, float]:
    """Compute CAI weights from RSCU values.

    w_ij = RSCU_ij / max_j(RSCU_ij)  for each amino acid i.
    """
    weights: dict[str, float] = {}
    for aa, codons in AA_TO_CODONS.items():
        max_rscu = max(rscu.get(c, 1.0) for c in codons)
        for c in codons:
            weights[c] = rscu.get(c, 1.0) / max_rscu if max_rscu > 0 else 1.0
    return weights


def compute_cai(seq: str, weights: dict[str, float]) -> float:
    """Compute the Codon Adaptation Index for a sequence.

    CAI = geometric mean of w_i for each codon in the sequence.
    Codons for Met (ATG) and Trp (TGG) are excluded (single-codon amino acids).

    Parameters
    ----------
    seq : str
        CDS nucleotide sequence.
    weights : dict[str, float]
        CAI weights per codon (from compute_cai_weights).

    Returns
    -------
    float
        CAI value in (0, 1]. Higher is better.
    """
    coding = seq[:-3] if len(seq) >= 6 else seq
    log_sum = 0.0
    n = 0
    for i in range(0, len(coding) - 2, 3):
        codon = coding[i:i + 3]
        if codon not in CODON_TABLE:
            continue
        aa = CODON_TABLE[codon]
        if len(AA_TO_CODONS.get(aa, [])) <= 1:
            continue  # skip single-codon amino acids
        w = weights.get(codon, 1.0)
        if w > 0:
            log_sum += math.log(w)
            n += 1
    return math.exp(log_sum / n) if n > 0 else 0.0


# ---------------------------------------------------------------------------
# GC content reward
# ---------------------------------------------------------------------------

def gc_content(seq: str) -> float:
    """Compute GC content of a sequence."""
    if len(seq) == 0:
        return 0.0
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq)


def gc_reward(seq: str, target_gc: float, bandwidth: float = 0.05) -> float:
    """Gaussian reward based on proximity to target GC content.

    Returns exp(-0.5 * ((gc - target) / bandwidth)^2), so 1.0 when gc == target.
    """
    gc = gc_content(seq)
    z = (gc - target_gc) / bandwidth
    return math.exp(-0.5 * z * z)


# ---------------------------------------------------------------------------
# Composite reward
# ---------------------------------------------------------------------------

class CodonRewardFunction:
    """Composite reward combining codon KL, CAI, and GC content signals.

    Parameters
    ----------
    target_freqs : dict[str, dict[str, float]]
        Per-amino-acid codon frequency table for the target organism.
    cai_weights : dict[str, float]
        CAI weights derived from the target organism's RSCU.
    target_gc : float
        Expected GC content for the target organism.
    codon_kl_weight : float
        Weight for the codon KL divergence reward component.
    cai_weight : float
        Weight for the CAI score component.
    gc_weight : float
        Weight for the GC content proximity component.
    gc_bandwidth : float
        Standard deviation for the Gaussian GC reward.
    """

    def __init__(
        self,
        target_freqs: dict[str, dict[str, float]],
        cai_weights: dict[str, float],
        target_gc: float,
        codon_kl_weight: float = 0.5,
        cai_weight: float = 0.3,
        gc_weight: float = 0.2,
        gc_bandwidth: float = 0.05,
    ):
        self.target_freqs = target_freqs
        self.cai_weights = cai_weights
        self.target_gc = target_gc
        self.codon_kl_weight = codon_kl_weight
        self.cai_weight = cai_weight
        self.gc_weight = gc_weight
        self.gc_bandwidth = gc_bandwidth

    def __call__(self, seq: str) -> dict[str, float]:
        """Compute the composite reward for a generated CDS.

        Parameters
        ----------
        seq : str
            Generated nucleotide sequence (uppercase ACGT).

        Returns
        -------
        dict[str, float]
            Dictionary with individual components and the total reward:
            - codon_kl: raw KL divergence (lower is better)
            - codon_kl_reward: transformed KL reward (higher is better)
            - cai: CAI score
            - gc_reward: GC proximity reward
            - total: weighted composite
        """
        kl = codon_kl_divergence(seq, self.target_freqs)
        # Transform KL to a reward: exp(-kl) maps [0, inf) -> (0, 1]
        kl_reward = math.exp(-kl)

        cai = compute_cai(seq, self.cai_weights)
        gc_r = gc_reward(seq, self.target_gc, self.gc_bandwidth)

        total = (
            self.codon_kl_weight * kl_reward
            + self.cai_weight * cai
            + self.gc_weight * gc_r
        )

        return {
            "codon_kl": kl,
            "codon_kl_reward": kl_reward,
            "cai": cai,
            "gc_reward": gc_r,
            "total": total,
        }

    @classmethod
    def from_config(cls, organism_key: str, config_path: str = "configs/experiment.yaml") -> "CodonRewardFunction":
        """Construct a CodonRewardFunction from config and precomputed tables.

        Parameters
        ----------
        organism_key : str
            One of 'ecoli', 'yeast', 'human'.
        config_path : str
            Path to the experiment config YAML.

        Returns
        -------
        CodonRewardFunction
        """
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        proc_dir = Path(cfg["data"]["processed_dir"])

        # Load codon frequency table
        freq_path = proc_dir / f"{organism_key}_codon_freqs.json"
        with open(freq_path) as f:
            target_freqs = json.load(f)

        # Load RSCU and compute CAI weights
        rscu_path = proc_dir / f"{organism_key}_codon_table.json"
        with open(rscu_path) as f:
            rscu = json.load(f)
        cai_weights = compute_cai_weights(rscu)

        target_gc = cfg["organisms"][organism_key]["expected_gc_content"]
        reward_cfg = cfg["reward"]

        return cls(
            target_freqs=target_freqs,
            cai_weights=cai_weights,
            target_gc=target_gc,
            codon_kl_weight=reward_cfg["codon_kl_weight"],
            cai_weight=reward_cfg["cai_weight"],
            gc_weight=reward_cfg["gc_weight"],
            gc_bandwidth=reward_cfg["gc_bandwidth"],
        )
