#!/usr/bin/env python3
"""Pilot test: verify core infrastructure without GPU or Evo2.

Tests:
1. FASTA I/O (read/write)
2. CDS filtering (valid ORF checks)
3. Codon usage computation (RSCU, frequencies)
4. Reward functions (KL divergence, CAI, GC, composite)
5. ORF reward (structural validity)
6. Evaluation metrics (batch metrics, bootstrap CIs, comparison table)

Uses synthetic sequences so no downloads or GPU are needed.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    status = "PASS" if condition else "FAIL"
    if not condition:
        FAIL += 1
        print(f"  [{status}] {name}  {detail}")
    else:
        PASS += 1
        print(f"  [{status}] {name}")


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

# A real-ish E. coli CDS (adk, adenylate kinase, 681 nt)
ECOLI_CDS = (
    "ATGCGTATCATTCTGCTGGGTGGTAAAGGTACCCAAGCTGCCCGTGAAATCGCCCAGGATCTGGAAACT"
    "GCTGAATACGTAATCCCGGGCGATAAAGTGCTGATCACCGGCTTTTTTGAAGATGACCCGGCTGATTAC"
    "GGCATTAAGCCGATTATCGTCATCGATAACGATGAACTGTCTCACGGTAAGAGCTTCAACGAAGCGGAA"
    "AAAGGTCTGGGCGCAGTTCTGACCGCAGGCGGTTCTCAGGATCAGGAAGATACCGGACGTGGTGGCCAG"
    "TACTCTTCCGCCAGCGATCAGCAGGCCTTTATTGATACCTCGACTGTTGCCGATCCGAAAGTTCAGGGC"
    "AACAAGATCACTATCGGCTACCAGATGGAACAACTCGCGGCACAGACTCCGCGTAACCTGGGCTATGAC"
    "GTTGCCTTAATCGACCAGGCAATCGATCAACTGCGTACTGAAGAAGTTGGCGAAGTGAACTTCACCGTT"
    "AACGATCTCAACGAAGCGGAAGATGACATTCTGGCCAGCCTGCCGATCACCATCGGCAAAGGTCTGGCG"
    "CCGCGTGGCGTAATCAACAGCCCGTTTGTACTGATGATCGATGATTTCGACTACGCGATCAAACCGTGG"
    "GACGAACAGATGGGTAAAGCAATCAAAGGTCTGACCTCGAAAGATACCGTTGCTTAA"
)

# A yeast-like CDS (uses AT-rich codons)
YEAST_CDS = (
    "ATGTCTAAAGCTATTAATTTCAAAGATTTAGGTTTACCAGATGATATCTTAACTGAAAATCAAGGTATTA"
    "CTAGAGATATTTCTAAGAATGATGTTGTTGCTGCTGGTATTACTAATGGTAAATCTACTTTAAATGCTG"
    "ATTTAGTTTTAAGTGCTAAAGATTTAGCTACTGCTACTAAAGGTTTAACTGCTTTAAATACTACTAATGC"
    "TGGTATTACTGCTGTTAATAAATCTAAAGCTATTAATTTCAAAGATTTAGGTTTACCAGATGATATCTTA"
    "ACTGAAAATCAAGGTATTACTAGAGATATTTCTAAGAATGATGTTGTTGCTGCTGGTATTACTAATGGC"
    "TCTGATTTAAATACTACTGTTAATAAATAA"
)

# Invalid sequences for testing filters
INVALID_NO_ATG = "TTGAAAGCTGCTGAATAA"           # no ATG start
INVALID_NO_STOP = "ATGAAAGCTGCTGAAGCT"          # no stop codon
INVALID_INTERNAL_STOP = "ATGAAATAAGCTGCTGAATAA"  # internal TAA
INVALID_NOT_DIV3 = "ATGAAAGCTGCTGAATA"          # length not divisible by 3
INVALID_AMBIG = "ATGAAANCTGCTGAATAA"            # ambiguous N


print("=" * 60)
print("GLM-RL Pilot Test")
print("=" * 60)

# ---------------------------------------------------------------------------
# Test 1: FASTA I/O
# ---------------------------------------------------------------------------
print("\n--- Test 1: FASTA I/O ---")

from data.preprocess import read_fasta, write_fasta

with tempfile.TemporaryDirectory() as tmpdir:
    fasta_path = Path(tmpdir) / "test.fasta"
    records = [("gene1 ecoli adk", ECOLI_CDS), ("gene2 yeast", YEAST_CDS)]
    write_fasta(records, fasta_path)
    check("write_fasta creates file", fasta_path.exists())

    loaded = read_fasta(fasta_path)
    check("read_fasta returns correct count", len(loaded) == 2)
    check("read_fasta preserves headers", loaded[0][0] == "gene1 ecoli adk")
    check("read_fasta preserves sequences", loaded[0][1] == ECOLI_CDS)
    check("round-trip preserves yeast seq", loaded[1][1] == YEAST_CDS)

# ---------------------------------------------------------------------------
# Test 2: CDS filtering
# ---------------------------------------------------------------------------
print("\n--- Test 2: CDS Filtering ---")

from data.preprocess import is_valid_cds, is_pseudogene, filter_cds

check("valid E. coli CDS accepted", is_valid_cds(ECOLI_CDS))
check("valid yeast CDS accepted", is_valid_cds(YEAST_CDS))
check("no-ATG rejected", not is_valid_cds(INVALID_NO_ATG))
check("no-stop rejected", not is_valid_cds(INVALID_NO_STOP))
check("internal stop rejected", not is_valid_cds(INVALID_INTERNAL_STOP))
check("not-div-3 rejected", not is_valid_cds(INVALID_NOT_DIV3))
check("ambiguous bases rejected", not is_valid_cds(INVALID_AMBIG))

check("pseudogene detected", is_pseudogene("gene3 pseudo=true"))
check("pseudogene detected (keyword)", is_pseudogene("gene3 pseudogene"))
check("non-pseudo passes", not is_pseudogene("gene1 protein_coding"))

records_with_invalid = [
    ("gene1", ECOLI_CDS),
    ("gene2", YEAST_CDS),
    ("gene3 pseudo=true", ECOLI_CDS),  # pseudogene, should be filtered
    ("gene4", INVALID_NO_ATG),
    ("gene5", INVALID_INTERNAL_STOP),
]
filtered = filter_cds(records_with_invalid)
check("filter_cds keeps 2 valid non-pseudo", len(filtered) == 2)

# ---------------------------------------------------------------------------
# Test 3: Codon usage computation
# ---------------------------------------------------------------------------
print("\n--- Test 3: Codon Usage ---")

from data.preprocess import compute_rscu, compute_codon_frequencies, AA_TO_CODONS

ecoli_rscu = compute_rscu([ECOLI_CDS])
check("RSCU returns all 61 sense codons", len(ecoli_rscu) == 61,
      f"got {len(ecoli_rscu)}")

# RSCU values for synonymous codons of an amino acid should average to 1.0
for aa, codons in AA_TO_CODONS.items():
    if len(codons) > 1:
        mean_rscu = sum(ecoli_rscu[c] for c in codons) / len(codons)
        check(f"RSCU mean ~1.0 for {aa} ({len(codons)} codons)",
              abs(mean_rscu - 1.0) < 0.01,
              f"mean={mean_rscu:.4f}")
        break  # just test one AA to keep output short

ecoli_freqs = compute_codon_frequencies([ECOLI_CDS])
# Frequencies for each amino acid should sum to 1.0
for aa, codon_freqs in ecoli_freqs.items():
    total = sum(codon_freqs.values())
    check(f"Codon freqs sum to 1.0 for {aa}",
          abs(total - 1.0) < 1e-6,
          f"sum={total:.6f}")
    break  # just test one

# ---------------------------------------------------------------------------
# Test 4: Reward functions
# ---------------------------------------------------------------------------
print("\n--- Test 4: Reward Functions ---")

from reward.codon_reward import (
    codon_kl_divergence,
    compute_cai,
    compute_cai_weights,
    gc_content,
    gc_reward,
    CodonRewardFunction,
)

# KL divergence: ecoli CDS vs ecoli freqs should be low
ecoli_freqs_full = compute_codon_frequencies([ECOLI_CDS])
kl_self = codon_kl_divergence(ECOLI_CDS, ecoli_freqs_full)
check("KL(ecoli vs ecoli) is low", kl_self < 0.5, f"kl={kl_self:.4f}")

# KL divergence: yeast CDS vs ecoli freqs should be higher
kl_cross = codon_kl_divergence(YEAST_CDS, ecoli_freqs_full)
check("KL(yeast vs ecoli) > KL(ecoli vs ecoli)", kl_cross > kl_self,
      f"cross={kl_cross:.4f} vs self={kl_self:.4f}")

# CAI
cai_weights = compute_cai_weights(ecoli_rscu)
check("CAI weights has 61 entries", len(cai_weights) == 61)

cai_ecoli = compute_cai(ECOLI_CDS, cai_weights)
check("CAI is in (0, 1]", 0.0 < cai_ecoli <= 1.0, f"cai={cai_ecoli:.4f}")

# Self-CAI should be high (sequence matches its own codon bias)
check("Self-CAI is high (>0.5)", cai_ecoli > 0.5, f"cai={cai_ecoli:.4f}")

# Cross-organism CAI should be lower
cai_yeast_vs_ecoli = compute_cai(YEAST_CDS, cai_weights)
check("Cross-CAI (yeast vs ecoli weights) < self-CAI",
      cai_yeast_vs_ecoli < cai_ecoli,
      f"cross={cai_yeast_vs_ecoli:.4f} vs self={cai_ecoli:.4f}")

# GC content
gc_ecoli = gc_content(ECOLI_CDS)
check("GC content in valid range", 0.0 < gc_ecoli < 1.0, f"gc={gc_ecoli:.3f}")
check("E. coli GC near 0.5", abs(gc_ecoli - 0.5) < 0.1, f"gc={gc_ecoli:.3f}")

gc_yeast = gc_content(YEAST_CDS)
check("Yeast GC lower than E. coli", gc_yeast < gc_ecoli,
      f"yeast={gc_yeast:.3f} ecoli={gc_ecoli:.3f}")

# GC reward
gc_r = gc_reward(ECOLI_CDS, target_gc=0.508, bandwidth=0.05)
check("GC reward near 1.0 when close to target", gc_r > 0.8, f"gc_r={gc_r:.4f}")
gc_r_far = gc_reward(ECOLI_CDS, target_gc=0.38, bandwidth=0.05)
check("GC reward lower when far from target", gc_r_far < gc_r,
      f"near={gc_r:.4f} far={gc_r_far:.4f}")

# Composite reward
reward_fn = CodonRewardFunction(
    target_freqs=ecoli_freqs_full,
    cai_weights=cai_weights,
    target_gc=0.508,
)
scores = reward_fn(ECOLI_CDS)
check("Composite reward returns expected keys",
      all(k in scores for k in ["codon_kl", "cai", "gc_reward", "total"]))
check("Total reward is positive", scores["total"] > 0, f"total={scores['total']:.4f}")

# ---------------------------------------------------------------------------
# Test 5: ORF reward
# ---------------------------------------------------------------------------
print("\n--- Test 5: ORF Reward ---")

from reward.orf_reward import check_orf_validity, orf_reward, combined_reward

checks = check_orf_validity(ECOLI_CDS)
check("Valid CDS passes all ORF checks", checks["valid"])
check("starts_with_atg", checks["starts_with_atg"])
check("ends_with_stop", checks["ends_with_stop"])
check("divisible_by_3", checks["divisible_by_3"])
check("no_internal_stops", checks["no_internal_stops"])

invalid_checks = check_orf_validity(INVALID_INTERNAL_STOP)
check("Internal stop detected", not invalid_checks["no_internal_stops"])
check("Invalid ORF flagged", not invalid_checks["valid"])

check("orf_reward returns bonus for valid", orf_reward(ECOLI_CDS) == 1.0)
check("orf_reward returns 0 for invalid", orf_reward(INVALID_NO_ATG) == 0.0)

cr = combined_reward(ECOLI_CDS, reward_fn)
check("combined_reward returns final_reward", "final_reward" in cr)
check("valid ORF gets positive final reward", cr["final_reward"] > 0)

cr_invalid = combined_reward(INVALID_NO_ATG, reward_fn)
check("invalid ORF gets zero final reward", cr_invalid["final_reward"] == 0.0)

# ---------------------------------------------------------------------------
# Test 6: Evaluation metrics
# ---------------------------------------------------------------------------
print("\n--- Test 6: Evaluation Metrics ---")

from evaluation.metrics import (
    gc3_content,
    compute_batch_metrics,
    bootstrap_ci,
    comparison_table,
)

gc3 = gc3_content(ECOLI_CDS)
check("GC3 content in valid range", 0.0 < gc3 < 1.0, f"gc3={gc3:.3f}")

# Batch metrics on a small set
test_seqs = [ECOLI_CDS, YEAST_CDS, ECOLI_CDS]
batch = compute_batch_metrics(
    sequences=test_seqs,
    reward_fn=reward_fn,
    cai_weights=cai_weights,
    target_freqs=ecoli_freqs_full,
)
check("batch metrics has n_sequences", batch["n_sequences"] == 3)
check("batch metrics has kl_divergences", len(batch["kl_divergences"]) == 3)
check("batch metrics has cai_scores", len(batch["cai_scores"]) == 3)
check("batch metrics has summary", "kl_divergence" in batch["summary"])
check("ORF validity rate is 1.0 (all valid)",
      batch["orf_validity_rate"] == 1.0,
      f"rate={batch['orf_validity_rate']}")

# Bootstrap CI
ci = bootstrap_ci([0.5, 0.6, 0.7, 0.8, 0.9], n_bootstrap=500)
check("bootstrap CI has expected keys",
      all(k in ci for k in ["mean", "ci_lower", "ci_upper"]))
check("CI lower <= mean <= CI upper",
      ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"],
      f"{ci['ci_lower']:.3f} <= {ci['mean']:.3f} <= {ci['ci_upper']:.3f}")

# Comparison table
results_a = compute_batch_metrics(test_seqs, reward_fn, cai_weights, ecoli_freqs_full)
results_b = compute_batch_metrics([YEAST_CDS, YEAST_CDS], reward_fn, cai_weights, ecoli_freqs_full)
table = comparison_table({"baseline": results_a, "sft": results_b})
check("comparison table is non-empty string", len(table) > 50)

# ---------------------------------------------------------------------------
# Test 7: Config loading
# ---------------------------------------------------------------------------
print("\n--- Test 7: Config Loading ---")

import yaml
with open("configs/experiment.yaml") as f:
    cfg = yaml.safe_load(f)

check("config has 3 organisms", len(cfg["organisms"]) == 3)
check("config has sft section", "sft" in cfg)
check("config has rl section", "rl" in cfg)
check("config has reward section", "reward" in cfg)
for key in ["ecoli", "yeast", "human"]:
    check(f"organism '{key}' has taxonomy_tag", "taxonomy_tag" in cfg["organisms"][key])

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} checks")
print(f"{'=' * 60}")

if FAIL > 0:
    sys.exit(1)
