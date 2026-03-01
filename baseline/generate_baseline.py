#!/usr/bin/env python3
"""Generate baseline CDSs from unmodified Evo2 1B with taxonomy tags.

Loads the Evo2 1B base model and generates sequences for each organism using
the organism-specific taxonomy tag as a prompt. Scores all generated sequences
with the reward functions to establish pre-RL performance.

Usage:
    python baseline/generate_baseline.py [--config configs/experiment.yaml]
                                         [--organism ecoli]
                                         [--output-dir results/baseline]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reward.codon_reward import CodonRewardFunction
from reward.orf_reward import combined_reward


def load_evo2_model(model_name: str, device: str = "cuda"):
    """Load the Evo2 model.

    Parameters
    ----------
    model_name : str
        Evo2 model name (e.g. 'evo2_1b_base').
    device : str
        Device to load the model on.

    Returns
    -------
    Evo2
        Loaded Evo2 model wrapper.
    """
    from evo2 import Evo2

    model = Evo2(model_name)
    return model


def prepare_for_training(model) -> None:
    """Prepare an Evo2 model for training by fixing inference-mode tensors.

    Evo2's checkpoint loader wraps ``load_state_dict`` in
    ``torch.inference_mode()``, which makes all parameters inference tensors
    that cannot participate in autograd.  This function clones every parameter
    to produce normal tensors and clears cached buffers (e.g. the time vector
    ``self.t`` in Hyena filter layers).

    Parameters
    ----------
    model : Evo2
        The Evo2 model wrapper.  Modified in place.
    """
    import torch.nn as nn

    inner = model.model

    # Clone all parameters out of inference mode
    for name, param in list(inner.named_parameters()):
        parts = name.split(".")
        parent = inner
        for p in parts[:-1]:
            parent = getattr(parent, p)
        new_param = nn.Parameter(param.data.clone(), requires_grad=param.requires_grad)
        setattr(parent, parts[-1], new_param)

    # Clear cached inference-mode tensors (Hyena filter time vectors)
    for m in inner.modules():
        if hasattr(m, "t") and isinstance(getattr(m, "t"), torch.Tensor):
            m.t = None

    inner.config["inference_mode"] = False
    inner.train()


def generate_sequences(
    model,
    prompt: str,
    n_samples: int,
    n_tokens: int,
    temperature: float,
    top_k: int,
    batch_size: int = 8,
) -> list[str]:
    """Generate nucleotide sequences from Evo2 with a taxonomy tag prompt.

    Parameters
    ----------
    model : Evo2
        Loaded Evo2 model.
    prompt : str
        Taxonomy tag string to condition generation.
    n_samples : int
        Total number of sequences to generate.
    n_tokens : int
        Maximum nucleotides per generated sequence.
    temperature : float
        Sampling temperature.
    top_k : int
        Top-k sampling parameter.
    batch_size : int
        Number of sequences per generation call.

    Returns
    -------
    list[str]
        Generated nucleotide sequences (prompt stripped).
    """
    sequences = []
    n_batches = (n_samples + batch_size - 1) // batch_size

    for i in range(n_batches):
        current_batch = min(batch_size, n_samples - len(sequences))
        print(f"  Batch {i + 1}/{n_batches} ({current_batch} sequences) ...")

        # Evo2 expects prompt_seqs as List[str]; generate current_batch
        # sequences by passing the prompt repeated current_batch times
        prompts = [prompt] * current_batch
        result = model.generate(
            prompts,
            n_tokens=n_tokens,
            temperature=temperature,
            top_k=top_k,
            verbose=0,
        )

        # Handle both tuple and GenerationOutput return types
        if isinstance(result, tuple):
            generated = result[0]
        elif hasattr(result, "sequences"):
            generated = result.sequences
        else:
            generated = [str(result)]

        # Strip prompt from generated output and clean
        for seq in generated:
            if seq.startswith(prompt):
                seq = seq[len(prompt):]
            # Keep only valid nucleotide characters
            seq = "".join(c for c in seq.upper() if c in "ACGT")
            if len(seq) > 0:
                sequences.append(seq)

        if len(sequences) >= n_samples:
            break

    return sequences[:n_samples]


def extract_cds_from_sequence(seq: str) -> str | None:
    """Extract the first valid CDS from a raw generated sequence.

    Scans for an ATG start codon, then looks for the first in-frame stop codon
    to define a CDS.

    Parameters
    ----------
    seq : str
        Raw generated nucleotide sequence.

    Returns
    -------
    str or None
        Extracted CDS (ATG...stop), or None if no valid CDS found.
    """
    seq = seq.upper()
    stop_codons = {"TAA", "TAG", "TGA"}

    # Search for ATG start codons
    for start in range(len(seq) - 5):
        if seq[start:start + 3] != "ATG":
            continue
        # Scan in-frame for a stop codon
        for pos in range(start + 3, len(seq) - 2, 3):
            codon = seq[pos:pos + 3]
            if codon in stop_codons:
                cds = seq[start:pos + 3]
                if len(cds) >= 30:  # minimum ~10 amino acids
                    return cds
                break  # too short, try next ATG
    return None


def score_sequences(
    sequences: list[str],
    reward_fn: CodonRewardFunction,
    orf_bonus: float = 1.0,
) -> list[dict]:
    """Score generated sequences with the reward functions.

    Parameters
    ----------
    sequences : list[str]
        Generated nucleotide sequences.
    reward_fn : CodonRewardFunction
        Reward function for the target organism.
    orf_bonus : float
        ORF validity bonus multiplier.

    Returns
    -------
    list[dict]
        Per-sequence scores with all reward components.
    """
    results = []
    for seq in sequences:
        # Try to extract a CDS from the raw sequence
        cds = extract_cds_from_sequence(seq)
        scores = combined_reward(
            cds if cds else seq,
            reward_fn,
            orf_bonus=orf_bonus,
        )
        scores["raw_length"] = len(seq)
        scores["cds_extracted"] = cds is not None
        scores["cds_length"] = len(cds) if cds else 0
        results.append(scores)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate baseline CDSs from Evo2")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--organism", default=None, help="Single organism key, or all")
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-samples", type=int, default=None,
                        help="Override n_samples from config (for quick runs)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gen_cfg = cfg["generation"]
    reward_cfg = cfg["reward"]

    if args.n_samples is not None:
        gen_cfg = dict(gen_cfg)
        gen_cfg["n_samples"] = args.n_samples

    # Load model
    print("Loading Evo2 model ...")
    model = load_evo2_model(cfg["model"]["checkpoint"], device=args.device)

    organisms = cfg["organisms"]
    if args.organism:
        organisms = {args.organism: organisms[args.organism]}

    for key, org in organisms.items():
        print(f"\n{'=' * 60}")
        print(f"Generating for {org['name']} ({key})")
        print(f"{'=' * 60}")

        tag = org["taxonomy_tag"]

        # Generate sequences
        sequences = generate_sequences(
            model=model,
            prompt=tag,
            n_samples=gen_cfg["n_samples"],
            n_tokens=gen_cfg["n_tokens"],
            temperature=gen_cfg["temperature"],
            top_k=gen_cfg["top_k"],
            batch_size=gen_cfg["batch_size"],
        )

        # Score with reward functions
        print(f"\nScoring {len(sequences)} sequences ...")
        reward_fn = CodonRewardFunction.from_config(key, args.config)
        scores = score_sequences(sequences, reward_fn, orf_bonus=reward_cfg["orf_bonus"])

        # Save results
        results = {
            "organism": key,
            "organism_name": org["name"],
            "taxonomy_tag": tag,
            "n_generated": len(sequences),
            "generation_params": gen_cfg,
            "sequences": sequences,
            "scores": scores,
        }

        out_path = output_dir / f"{key}_baseline.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {out_path}")

        # Print summary statistics
        valid_count = sum(1 for s in scores if s.get("orf_valid", False))
        cds_count = sum(1 for s in scores if s.get("cds_extracted", False))
        rewards = [s["final_reward"] for s in scores]
        cai_scores = [s["cai"] for s in scores]
        kl_scores = [s["codon_kl"] for s in scores]

        print(f"\n  Summary:")
        print(f"    CDS extracted: {cds_count}/{len(sequences)} ({100*cds_count/len(sequences):.1f}%)")
        print(f"    Valid ORFs:    {valid_count}/{len(sequences)} ({100*valid_count/len(sequences):.1f}%)")
        print(f"    Mean reward:   {sum(rewards)/len(rewards):.4f}")
        print(f"    Mean CAI:      {sum(cai_scores)/len(cai_scores):.4f}")
        print(f"    Mean KL div:   {sum(kl_scores)/len(kl_scores):.4f}")

    print("\nBaseline generation complete.")


if __name__ == "__main__":
    main()
