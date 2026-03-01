#!/usr/bin/env python3
"""Rejection Sampling Fine-Tuning (RFT) for Evo2.

Iterative approach:
1. Generate N candidate sequences per organism/prompt
2. Score with composite reward
3. Select top-K best sequences
4. Fine-tune Evo2 on selected sequences (standard cross-entropy)
5. Repeat for multiple rounds

Usage:
    python training/rft.py [--config configs/experiment.yaml]
                           [--organism ecoli]
                           [--output-dir results/rft]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reward.codon_reward import CodonRewardFunction
from reward.orf_reward import combined_reward
from baseline.generate_baseline import (
    extract_cds_from_sequence,
    generate_sequences,
    load_evo2_model,
    prepare_for_training,
)


# ---------------------------------------------------------------------------
# Dataset for fine-tuning on selected sequences
# ---------------------------------------------------------------------------

class CDSDataset(Dataset):
    """Dataset of selected CDS sequences for fine-tuning.

    Each item is a tokenized sequence (taxonomy tag + CDS) for next-token
    prediction training.
    """

    def __init__(self, sequences: list[str], taxonomy_tag: str, max_len: int = 2048):
        self.items = []
        for seq in sequences:
            full = taxonomy_tag + seq
            if len(full) > max_len:
                full = full[:max_len]
            self.items.append(full)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> str:
        return self.items[idx]


def collate_fn(batch: list[str]) -> list[str]:
    """Simple collate — returns list of strings for Evo2's byte-level input."""
    return batch


# ---------------------------------------------------------------------------
# Rejection sampling
# ---------------------------------------------------------------------------

def rejection_sample(
    model,
    prompt: str,
    reward_fn: CodonRewardFunction,
    n_candidates: int,
    top_k_select: int,
    n_tokens: int,
    temperature: float,
    top_k: int,
    orf_bonus: float = 1.0,
) -> list[dict]:
    """Generate candidates and select top-K by reward.

    Parameters
    ----------
    model : Evo2
        The current model (may be fine-tuned from previous rounds).
    prompt : str
        Taxonomy tag prompt.
    reward_fn : CodonRewardFunction
        Reward function for the target organism.
    n_candidates : int
        Number of candidate sequences to generate.
    top_k_select : int
        Number of top sequences to keep.
    n_tokens : int
        Max nucleotides per sequence.
    temperature : float
        Sampling temperature.
    top_k : int
        Top-k sampling.
    orf_bonus : float
        ORF validity bonus.

    Returns
    -------
    list[dict]
        Top-K candidates with keys: 'sequence', 'cds', 'scores'.
    """
    print(f"  Generating {n_candidates} candidates ...")
    raw_sequences = generate_sequences(
        model=model,
        prompt=prompt,
        n_samples=n_candidates,
        n_tokens=n_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    # Score and rank
    candidates = []
    for seq in raw_sequences:
        cds = extract_cds_from_sequence(seq)
        target = cds if cds else seq
        scores = combined_reward(target, reward_fn, orf_bonus=orf_bonus)
        candidates.append({
            "sequence": seq,
            "cds": cds,
            "scores": scores,
        })

    # Sort by final reward (descending) and take top-K
    candidates.sort(key=lambda x: x["scores"]["final_reward"], reverse=True)
    selected = candidates[:top_k_select]

    top_reward = selected[0]["scores"]["final_reward"] if selected else 0.0
    mean_reward = sum(c["scores"]["final_reward"] for c in selected) / len(selected) if selected else 0.0
    print(f"  Top reward: {top_reward:.4f}, Mean selected reward: {mean_reward:.4f}")

    return selected


# ---------------------------------------------------------------------------
# Fine-tuning step
# ---------------------------------------------------------------------------

def finetune_on_selected(
    model,
    selected: list[dict],
    taxonomy_tag: str,
    learning_rate: float,
    num_epochs: int,
    max_grad_norm: float,
    device: str = "cuda",
) -> dict[str, list[float]]:
    """Fine-tune the model on selected high-reward sequences.

    Uses standard next-token prediction (cross-entropy) loss.

    Parameters
    ----------
    model : Evo2
        Model to fine-tune (modified in place).
    selected : list[dict]
        Selected candidates from rejection sampling.
    taxonomy_tag : str
        Taxonomy tag prepended to each sequence.
    learning_rate : float
        Learning rate for Adam optimizer.
    num_epochs : int
        Number of training epochs.
    max_grad_norm : float
        Gradient clipping norm.
    device : str
        Device string.

    Returns
    -------
    dict[str, list[float]]
        Training history with 'losses' per step.
    """
    # Use extracted CDS if available, otherwise raw sequence
    sequences = []
    for c in selected:
        seq = c["cds"] if c["cds"] else c["sequence"]
        sequences.append(seq)

    if not sequences:
        print("  No valid sequences for fine-tuning, skipping.")
        return {"losses": []}

    # Prepare training data: taxonomy_tag + sequence
    train_texts = [taxonomy_tag + seq for seq in sequences]

    # Access the underlying PyTorch model
    inner_model = model.model
    inner_model.train()

    optimizer = torch.optim.AdamW(
        inner_model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )

    losses = []
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        n_steps = 0
        for text in train_texts:
            # Tokenize: Evo2 uses byte-level encoding
            input_ids = torch.tensor(
                [list(text.encode("utf-8"))],
                dtype=torch.long,
                device=device,
            )

            # Forward pass: predict next token
            # Input: all tokens except last; Target: all tokens except first
            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]

            logits = inner_model(inputs)
            if isinstance(logits, tuple):
                logits = logits[0]

            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(inner_model.parameters(), max_grad_norm)
            optimizer.step()

            losses.append(loss.item())
            epoch_loss += loss.item()
            n_steps += 1

        mean_loss = epoch_loss / n_steps if n_steps > 0 else 0.0
        print(f"  Epoch {epoch + 1}/{num_epochs}: mean loss = {mean_loss:.4f}")

    inner_model.eval()
    return {"losses": losses}


# ---------------------------------------------------------------------------
# Main RFT loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Rejection Sampling Fine-Tuning")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--organism", default=None, help="Single organism key, or all")
    parser.add_argument("--output-dir", default="results/rft")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gen_cfg = cfg["generation"]
    rl_cfg = cfg["rl"]
    reward_cfg = cfg["reward"]

    organisms = cfg["organisms"]
    if args.organism:
        organisms = {args.organism: organisms[args.organism]}

    for key, org in organisms.items():
        print(f"\n{'=' * 60}")
        print(f"RFT for {org['name']} ({key})")
        print(f"{'=' * 60}")

        # Load fresh base model for each organism to avoid catastrophic forgetting
        print("  Loading Evo2 model ...")
        model = load_evo2_model(cfg["model"]["checkpoint"], device=args.device)
        print("  Preparing model for training ...")
        prepare_for_training(model)

        tag = org["taxonomy_tag"]
        reward_fn = CodonRewardFunction.from_config(key, args.config)

        round_results = []

        for rnd in range(1, rl_cfg["rft_rounds"] + 1):
            print(f"\n--- Round {rnd}/{rl_cfg['rft_rounds']} ---")

            # Step 1: Rejection sampling
            selected = rejection_sample(
                model=model,
                prompt=tag,
                reward_fn=reward_fn,
                n_candidates=rl_cfg["group_size"] * gen_cfg["n_samples"] // rl_cfg["rft_rounds"],
                top_k_select=rl_cfg["rft_top_k"] * gen_cfg["n_samples"] // (rl_cfg["group_size"] * rl_cfg["rft_rounds"]),
                n_tokens=gen_cfg["n_tokens"],
                temperature=gen_cfg["temperature"],
                top_k=gen_cfg["top_k"],
                orf_bonus=reward_cfg["orf_bonus"],
            )

            # Step 2: Fine-tune on selected sequences
            history = finetune_on_selected(
                model=model,
                selected=selected,
                taxonomy_tag=tag,
                learning_rate=rl_cfg["learning_rate"],
                num_epochs=rl_cfg["num_epochs"],
                max_grad_norm=rl_cfg["max_grad_norm"],
                device=args.device,
            )

            round_results.append({
                "round": rnd,
                "n_selected": len(selected),
                "top_reward": selected[0]["scores"]["final_reward"] if selected else 0.0,
                "mean_reward": sum(c["scores"]["final_reward"] for c in selected) / len(selected) if selected else 0.0,
                "train_losses": history["losses"],
            })

        # Save RFT results
        out_path = output_dir / f"{key}_rft_results.json"
        with open(out_path, "w") as f:
            json.dump({
                "organism": key,
                "organism_name": org["name"],
                "rounds": round_results,
                "config": {
                    "rft_rounds": rl_cfg["rft_rounds"],
                    "group_size": rl_cfg["group_size"],
                    "rft_top_k": rl_cfg["rft_top_k"],
                    "learning_rate": rl_cfg["learning_rate"],
                },
            }, f, indent=2)
        print(f"\nSaved RFT results to {out_path}")

        # Save fine-tuned model checkpoint
        ckpt_dir = output_dir / f"{key}_rft_model"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.model.state_dict(), ckpt_dir / "model.pt")
        print(f"Saved model checkpoint to {ckpt_dir}")

    print("\nRFT training complete.")


if __name__ == "__main__":
    main()
