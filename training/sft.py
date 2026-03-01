#!/usr/bin/env python3
"""Supervised Fine-Tuning (SFT) of Evo2 on reference CDSs.

Fine-tunes Evo2 directly on real CDS sequences from RefSeq using standard
next-token prediction (cross-entropy). This serves as a non-RL baseline:
the model learns to imitate real codon usage patterns rather than optimizing
a reward signal.

Usage:
    python training/sft.py [--config configs/experiment.yaml]
                           [--organism ecoli]
                           [--output-dir results/sft]
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline.generate_baseline import (
    generate_sequences,
    load_evo2_model,
    prepare_for_training,
    score_sequences,
)
from data.preprocess import read_fasta
from reward.codon_reward import CodonRewardFunction


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CDSDataset(Dataset):
    """Dataset of reference CDS sequences for supervised fine-tuning.

    Each item is a byte-encoded tensor of (taxonomy_tag + CDS).
    """

    def __init__(
        self,
        fasta_path: str | Path,
        taxonomy_tag: str,
        max_len: int = 2048,
        max_sequences: int | None = None,
        seed: int = 42,
    ):
        records = read_fasta(Path(fasta_path))
        sequences = [seq for _, seq in records]

        if max_sequences is not None and len(sequences) > max_sequences:
            random.seed(seed)
            sequences = random.sample(sequences, max_sequences)

        self.items: list[list[int]] = []
        for seq in sequences:
            full = taxonomy_tag + seq
            encoded = list(full.encode("utf-8"))
            if len(encoded) > max_len:
                encoded = encoded[:max_len]
            self.items.append(encoded)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.items[idx], dtype=torch.long)


def collate_fn(batch: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad sequences to equal length and create attention masks.

    Returns (input_ids, targets, mask) where:
    - input_ids: all tokens except the last  [B, L-1]
    - targets:   all tokens except the first  [B, L-1]
    - mask:      1 for real tokens, 0 for padding [B, L-1]
    """
    max_len = max(t.size(0) for t in batch)
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.float32)

    for i, t in enumerate(batch):
        input_ids[i, :t.size(0)] = t
        mask[i, :t.size(0)] = 1.0

    # Shift: inputs = [:-1], targets = [1:]
    inputs = input_ids[:, :-1]
    targets = input_ids[:, 1:]
    loss_mask = mask[:, 1:]  # mask aligned with targets

    return inputs, targets, loss_mask


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup_steps: int, base_lr: float, total_steps: int) -> float:
    """Linear warmup followed by cosine decay."""
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_sft(
    model,
    dataset: CDSDataset,
    learning_rate: float,
    num_epochs: int,
    batch_size: int,
    max_grad_norm: float,
    warmup_steps: int,
    weight_decay: float = 0.01,
    device: str = "cuda",
    log_every: int = 10,
) -> dict[str, list[float]]:
    """Run supervised fine-tuning on reference CDSs.

    Parameters
    ----------
    model : Evo2
        Evo2 model to fine-tune (modified in place).
    dataset : CDSDataset
        Training dataset of reference CDSs.
    learning_rate : float
        Peak learning rate.
    num_epochs : int
        Number of passes over the dataset.
    batch_size : int
        Training batch size.
    max_grad_norm : float
        Gradient clipping norm.
    warmup_steps : int
        Linear warmup steps.
    weight_decay : float
        AdamW weight decay.
    device : str
        Device string.
    log_every : int
        Log every N steps.

    Returns
    -------
    dict[str, list[float]]
        Training history: step_losses, epoch_losses.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
    )

    inner_model = model.model
    inner_model.train()

    optimizer = torch.optim.AdamW(
        inner_model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_steps = num_epochs * len(loader)
    step_losses: list[float] = []
    epoch_losses: list[float] = []
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        n_batches = 0

        for inputs, targets, loss_mask in loader:
            # Update learning rate
            lr = get_lr(global_step, warmup_steps, learning_rate, total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            inputs = inputs.to(device)
            targets = targets.to(device)
            loss_mask = loss_mask.to(device)

            # Forward
            logits = inner_model(inputs)
            if isinstance(logits, tuple):
                logits = logits[0]

            # Masked cross-entropy: ignore padding positions
            # Reshape to [B*L, vocab] and [B*L]
            B, L, V = logits.shape
            flat_logits = logits.reshape(B * L, V)
            flat_targets = targets.reshape(B * L)
            flat_mask = loss_mask.reshape(B * L)

            per_token_loss = F.cross_entropy(flat_logits, flat_targets, reduction="none")
            loss = (per_token_loss * flat_mask).sum() / flat_mask.sum().clamp(min=1)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(inner_model.parameters(), max_grad_norm)
            optimizer.step()

            loss_val = loss.item()
            step_losses.append(loss_val)
            epoch_loss += loss_val
            n_batches += 1
            global_step += 1

            if global_step % log_every == 0:
                print(f"    Step {global_step}/{total_steps} | loss={loss_val:.4f} | lr={lr:.2e}")

        mean_epoch_loss = epoch_loss / max(n_batches, 1)
        epoch_losses.append(mean_epoch_loss)
        print(f"  Epoch {epoch}/{num_epochs}: mean loss = {mean_epoch_loss:.4f}")

    inner_model.eval()
    return {"step_losses": step_losses, "epoch_losses": epoch_losses}


# ---------------------------------------------------------------------------
# Post-training evaluation
# ---------------------------------------------------------------------------

def evaluate_sft(
    model,
    organism_key: str,
    taxonomy_tag: str,
    config_path: str,
    gen_cfg: dict,
    n_eval: int = 200,
) -> dict:
    """Generate sequences from the fine-tuned model and score them.

    Parameters
    ----------
    model : Evo2
        Fine-tuned model.
    organism_key : str
        Organism identifier.
    taxonomy_tag : str
        Taxonomy tag for conditioned generation.
    config_path : str
        Path to experiment config.
    gen_cfg : dict
        Generation parameters.
    n_eval : int
        Number of sequences to generate for evaluation.

    Returns
    -------
    dict
        Evaluation results with sequences and scores.
    """
    print(f"  Generating {n_eval} evaluation sequences ...")
    sequences = generate_sequences(
        model=model,
        prompt=taxonomy_tag,
        n_samples=n_eval,
        n_tokens=gen_cfg["n_tokens"],
        temperature=gen_cfg["temperature"],
        top_k=gen_cfg["top_k"],
        batch_size=gen_cfg.get("batch_size", 8),
    )

    reward_fn = CodonRewardFunction.from_config(organism_key, config_path)
    scores = score_sequences(sequences, reward_fn)

    valid_count = sum(1 for s in scores if s.get("orf_valid", False))
    rewards = [s["final_reward"] for s in scores]
    cai_scores = [s["cai"] for s in scores]
    kl_scores = [s["codon_kl"] for s in scores]

    summary = {
        "n_eval": len(sequences),
        "orf_validity_rate": valid_count / len(sequences),
        "mean_reward": sum(rewards) / len(rewards),
        "mean_cai": sum(cai_scores) / len(cai_scores),
        "mean_kl": sum(kl_scores) / len(kl_scores),
    }

    return {
        "sequences": sequences,
        "scores": scores,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning on reference CDSs")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--organism", default=None, help="Single organism key, or all")
    parser.add_argument("--output-dir", default="results/sft")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-sequences", type=int, default=None,
                        help="Cap training sequences per organism (for quick runs)")
    parser.add_argument("--eval-samples", type=int, default=200,
                        help="Number of sequences to generate for post-training eval")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip post-training evaluation generation")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = Path(cfg["data"]["processed_dir"])
    gen_cfg = cfg["generation"]
    sft_cfg = cfg.get("sft", cfg["rl"])  # fall back to rl config if sft not present

    organisms = cfg["organisms"]
    if args.organism:
        organisms = {args.organism: organisms[args.organism]}

    for key, org in organisms.items():
        print(f"\n{'=' * 60}")
        print(f"SFT for {org['name']} ({key})")
        print(f"{'=' * 60}")

        tag = org["taxonomy_tag"]
        fasta_path = proc_dir / f"{key}_cds.fasta"

        if not fasta_path.exists():
            print(f"  [skip] {fasta_path} not found — run preprocess.py first")
            continue

        # Load fresh base model for each organism to avoid catastrophic forgetting
        print("  Loading Evo2 model ...")
        model = load_evo2_model(cfg["model"]["checkpoint"], device=args.device)
        print("  Preparing model for training ...")
        prepare_for_training(model)

        # Build dataset
        print(f"  Loading training data from {fasta_path} ...")
        dataset = CDSDataset(
            fasta_path=fasta_path,
            taxonomy_tag=tag,
            max_len=sft_cfg.get("max_len", 2048),
            max_sequences=args.max_sequences,
            seed=sft_cfg.get("seed", 42),
        )
        print(f"  Training sequences: {len(dataset)}")

        # Train
        history = train_sft(
            model=model,
            dataset=dataset,
            learning_rate=sft_cfg["learning_rate"],
            num_epochs=sft_cfg["num_epochs"],
            batch_size=gen_cfg.get("batch_size", 8),
            max_grad_norm=sft_cfg["max_grad_norm"],
            warmup_steps=sft_cfg.get("warmup_steps", 50),
            weight_decay=sft_cfg.get("weight_decay", 0.01),
            device=args.device,
        )

        # Save model checkpoint
        ckpt_dir = output_dir / f"{key}_sft_model"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.model.state_dict(), ckpt_dir / "model.pt")
        print(f"  Saved model checkpoint to {ckpt_dir}")

        # Post-training evaluation
        eval_results = None
        if not args.skip_eval:
            print(f"\n  Post-training evaluation:")
            eval_results = evaluate_sft(
                model=model,
                organism_key=key,
                taxonomy_tag=tag,
                config_path=args.config,
                gen_cfg=gen_cfg,
                n_eval=args.eval_samples,
            )
            s = eval_results["summary"]
            print(f"    ORF validity: {s['orf_validity_rate']:.3f}")
            print(f"    Mean reward:  {s['mean_reward']:.4f}")
            print(f"    Mean CAI:     {s['mean_cai']:.4f}")
            print(f"    Mean KL div:  {s['mean_kl']:.4f}")

        # Save results
        results = {
            "organism": key,
            "organism_name": org["name"],
            "n_train_sequences": len(dataset),
            "training_history": history,
            "config": {
                "learning_rate": sft_cfg["learning_rate"],
                "num_epochs": sft_cfg["num_epochs"],
                "max_grad_norm": sft_cfg["max_grad_norm"],
                "warmup_steps": sft_cfg.get("warmup_steps", 50),
            },
        }
        if eval_results:
            results["eval_summary"] = eval_results["summary"]
            results["eval_sequences"] = eval_results["sequences"]

        out_path = output_dir / f"{key}_sft_results.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved SFT results to {out_path}")

    print("\nSFT training complete.")


if __name__ == "__main__":
    main()
