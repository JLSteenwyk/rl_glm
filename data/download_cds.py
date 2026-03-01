#!/usr/bin/env python3
"""Download reference CDS FASTA files from NCBI RefSeq.

Uses the NCBI Datasets CLI (datasets / dataformat) to fetch CDS nucleotide
sequences for each organism defined in configs/experiment.yaml.

Usage:
    python data/download_cds.py [--config configs/experiment.yaml]
"""

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml


def check_datasets_cli() -> None:
    """Verify that the NCBI datasets CLI is installed."""
    if shutil.which("datasets") is None:
        sys.exit(
            "Error: NCBI 'datasets' CLI not found.\n"
            "Install via conda:  conda install -c conda-forge ncbi-datasets-cli\n"
            "Or see: https://www.ncbi.nlm.nih.gov/datasets/docs/v2/download-and-install/"
        )


def download_cds(accession: str, out_dir: Path, organism_key: str) -> Path:
    """Download CDS FASTA for a RefSeq genome accession.

    Parameters
    ----------
    accession : str
        RefSeq assembly accession (e.g. GCF_000005845.2).
    out_dir : str
        Directory to save the output FASTA.
    organism_key : str
        Short name used for the output filename.

    Returns
    -------
    Path
        Path to the downloaded FASTA file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{organism_key}_dataset.zip"
    fasta_out = out_dir / f"{organism_key}_cds.fasta"

    if fasta_out.exists():
        print(f"  [skip] {fasta_out} already exists")
        return fasta_out

    # Download genome dataset with CDS sequences
    print(f"  Downloading CDS for {accession} ...")
    cmd = [
        "datasets", "download", "genome", "accession", accession,
        "--include", "cds",
        "--filename", str(zip_path),
    ]
    subprocess.run(cmd, check=True)

    # Extract CDS FASTA from the zip archive
    print(f"  Extracting CDS FASTA ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        cds_files = [n for n in zf.namelist() if n.endswith("cds_from_genomic.fna")]
        if not cds_files:
            sys.exit(f"Error: no CDS FASTA found in {zip_path}")
        # Use the first matching file
        with zf.open(cds_files[0]) as src, open(fasta_out, "wb") as dst:
            dst.write(src.read())

    # Clean up zip
    zip_path.unlink()
    print(f"  Saved to {fasta_out}")
    return fasta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CDS from NCBI RefSeq")
    parser.add_argument(
        "--config", default="configs/experiment.yaml",
        help="Path to experiment config",
    )
    args = parser.parse_args()

    check_datasets_cli()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["raw_dir"])

    for key, org in cfg["organisms"].items():
        print(f"\n[{key}] {org['name']}")
        download_cds(org["refseq_accession"], raw_dir, key)

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()
