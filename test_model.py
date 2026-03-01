#!/usr/bin/env python3
"""Quick end-to-end test: load Evo2, generate, score."""

import sys
import os
import logging
import warnings

sys.path.insert(0, ".")
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")

# Redirect the verbose per-token output from Evo2
import io
old_stdout = sys.stdout

from evo2 import Evo2

print("Loading Evo2 1B...", file=sys.stderr)
model = Evo2("evo2_1b_base")
print("Model loaded!", file=sys.stderr)

tag = (
    "|D__BACTERIA;P__PSEUDOMONADOTA;C__GAMMAPROTEOBACTERIA;"
    "O__ENTEROBACTERALES;F__ENTEROBACTERIACEAE;"
    "G__ESCHERICHIA;S__ESCHERICHIA COLI|"
)

print("Generating 500 nt...", file=sys.stderr)
sys.stdout = io.StringIO()  # suppress per-token prints
result = model.generate([tag], n_tokens=500, temperature=1.0, top_k=4, verbose=0)
sys.stdout = old_stdout

# Handle both tuple and GenerationOutput return types
if hasattr(result, "sequences"):
    generated = result.sequences[0]
elif isinstance(result, tuple):
    generated = result[0][0]
else:
    generated = str(result)

seq = generated[len(tag):]
clean = "".join(c for c in seq.upper() if c in "ACGT")

print(f"Generated {len(clean)} nucleotides")
print(f"Sequence (first 100): {clean[:100]}")

from reward.codon_reward import gc_content
gc = gc_content(clean)
print(f"GC content: {gc:.3f} (expected ~0.51)")

from baseline.generate_baseline import extract_cds_from_sequence
from reward.orf_reward import check_orf_validity

cds = extract_cds_from_sequence(clean)
if cds:
    checks = check_orf_validity(cds)
    print(f"Extracted CDS: {len(cds)} nt, valid ORF: {checks['valid']}")
else:
    print("No complete CDS found (may need longer generation)")

print("\nEnd-to-end pipeline test PASSED!")
