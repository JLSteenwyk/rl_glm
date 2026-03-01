#!/usr/bin/env python3
"""Filter CDSs and compute per-organism codon usage tables.

Reads raw CDS FASTA files, applies quality filters, computes RSCU tables,
and writes filtered sequences and codon tables to the processed directory.

Usage:
    python data/preprocess.py [--config configs/experiment.yaml]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Genetic code tables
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

# Map amino acid -> list of synonymous codons
AA_TO_CODONS: dict[str, list[str]] = {}
for codon, aa in CODON_TABLE.items():
    AA_TO_CODONS.setdefault(aa, []).append(codon)


# ---------------------------------------------------------------------------
# FASTA I/O
# ---------------------------------------------------------------------------

def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Read a FASTA file and return list of (header, sequence) tuples."""
    records: list[tuple[str, str]] = []
    header = ""
    seq_parts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line.upper())
    if header:
        records.append((header, "".join(seq_parts)))
    return records


def write_fasta(records: list[tuple[str, str]], path: Path, width: int = 80) -> None:
    """Write records to a FASTA file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), width):
                f.write(seq[i:i + width] + "\n")


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def is_valid_cds(seq: str) -> bool:
    """Check whether a sequence is a valid CDS.

    Criteria:
    - Starts with ATG
    - Ends with a stop codon (TAA/TAG/TGA)
    - Length divisible by 3
    - No ambiguous bases (only ACGT)
    - No internal stop codons
    """
    if len(seq) < 6:
        return False
    if len(seq) % 3 != 0:
        return False
    if seq[:3] != "ATG":
        return False
    if seq[-3:] not in STOP_CODONS:
        return False
    if not all(c in "ACGT" for c in seq):
        return False
    # Check for internal stop codons (exclude the terminal one)
    for i in range(3, len(seq) - 3, 3):
        codon = seq[i:i + 3]
        if codon in STOP_CODONS:
            return False
    return True


def is_pseudogene(header: str) -> bool:
    """Check if a FASTA header indicates a pseudogene."""
    header_lower = header.lower()
    return "pseudo=true" in header_lower or "pseudogene" in header_lower


def filter_cds(
    records: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Filter CDS records, removing pseudogenes and invalid sequences."""
    filtered = []
    for header, seq in records:
        if is_pseudogene(header):
            continue
        if is_valid_cds(seq):
            filtered.append((header, seq))
    return filtered


# ---------------------------------------------------------------------------
# Codon usage
# ---------------------------------------------------------------------------

def compute_codon_counts(sequences: list[str]) -> Counter:
    """Count all codons across a set of CDS sequences (excluding stop codons)."""
    counts: Counter = Counter()
    for seq in sequences:
        # Exclude the terminal stop codon
        coding = seq[:-3]
        for i in range(0, len(coding), 3):
            codon = coding[i:i + 3]
            if codon in CODON_TABLE:
                counts[codon] += 1
    return counts


def compute_rscu(sequences: list[str]) -> dict[str, float]:
    """Compute Relative Synonymous Codon Usage (RSCU) from CDS sequences.

    RSCU_ij = (X_ij / sum_j(X_ij)) * n_i
    where X_ij is the count of codon j for amino acid i,
    and n_i is the number of synonymous codons for amino acid i.

    Returns a dict mapping codon -> RSCU value.
    """
    counts = compute_codon_counts(sequences)
    rscu: dict[str, float] = {}

    for aa, codons in AA_TO_CODONS.items():
        total = sum(counts[c] for c in codons)
        n_syn = len(codons)
        for c in codons:
            if total > 0:
                rscu[c] = (counts[c] / total) * n_syn
            else:
                rscu[c] = 1.0  # uniform if no data
    return rscu


def compute_codon_frequencies(sequences: list[str]) -> dict[str, dict[str, float]]:
    """Compute per-amino-acid codon frequency distributions.

    Returns dict mapping amino_acid -> {codon: frequency}.
    """
    counts = compute_codon_counts(sequences)
    freqs: dict[str, dict[str, float]] = {}

    for aa, codons in AA_TO_CODONS.items():
        total = sum(counts[c] for c in codons)
        freqs[aa] = {}
        for c in codons:
            freqs[aa][c] = counts[c] / total if total > 0 else 1.0 / len(codons)
    return freqs


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_organism(
    raw_path: Path,
    out_dir: Path,
    organism_key: str,
    subsample: int | None = None,
    seed: int = 42,
) -> None:
    """Process a single organism's CDS data.

    Parameters
    ----------
    raw_path : Path
        Path to the raw CDS FASTA file.
    out_dir : Path
        Output directory for processed data.
    organism_key : str
        Short organism name for filenames.
    subsample : int or None
        If set, randomly subsample to this many sequences.
    seed : int
        Random seed for subsampling.
    """
    print(f"  Reading {raw_path} ...")
    records = read_fasta(raw_path)
    print(f"  Raw sequences: {len(records)}")

    filtered = filter_cds(records)
    print(f"  After filtering: {len(filtered)}")

    if subsample is not None and len(filtered) > subsample:
        random.seed(seed)
        filtered = random.sample(filtered, subsample)
        print(f"  After subsampling: {len(filtered)}")

    # Write filtered FASTA
    fasta_out = out_dir / f"{organism_key}_cds.fasta"
    write_fasta(filtered, fasta_out)
    print(f"  Wrote {fasta_out}")

    # Compute and save codon tables
    sequences = [seq for _, seq in filtered]

    rscu = compute_rscu(sequences)
    rscu_path = out_dir / f"{organism_key}_codon_table.json"
    with open(rscu_path, "w") as f:
        json.dump(rscu, f, indent=2, sort_keys=True)
    print(f"  Wrote RSCU table: {rscu_path}")

    freqs = compute_codon_frequencies(sequences)
    freq_path = out_dir / f"{organism_key}_codon_freqs.json"
    with open(freq_path, "w") as f:
        json.dump(freqs, f, indent=2, sort_keys=True)
    print(f"  Wrote codon frequencies: {freq_path}")

    # Summary stats
    gc_content = sum(seq.count("G") + seq.count("C") for seq in sequences) / sum(
        len(seq) for seq in sequences
    )
    print(f"  GC content: {gc_content:.3f}")
    print(f"  Mean CDS length: {sum(len(s) for s in sequences) / len(sequences):.0f} nt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CDS data")
    parser.add_argument(
        "--config", default="configs/experiment.yaml",
        help="Path to experiment config",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    human_subsample = cfg["data"].get("human_subsample")

    for key, org in cfg["organisms"].items():
        print(f"\n[{key}] {org['name']}")
        raw_path = raw_dir / f"{key}_cds.fasta"
        if not raw_path.exists():
            print(f"  [skip] {raw_path} not found — run download_cds.py first")
            continue
        subsample = human_subsample if key == "human" else None
        process_organism(raw_path, proc_dir, key, subsample=subsample)

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
