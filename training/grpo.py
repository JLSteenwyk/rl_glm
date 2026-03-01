#!/usr/bin/env python3
"""Group Relative Policy Optimization (GRPO) for Evo2.

Custom PyTorch training loop (not TRL — StripedHyena is incompatible).

Key components:
- Frozen reference model for KL penalty
- Group sampling (G completions per prompt)
- Group-relative advantage estimation (z-score normalized rewards)
- Clipped surrogate objective + KL divergence penalty
- Gradient clipping and learning rate scheduling

Usage:
    python training/grpo.py [--config configs/experiment.yaml]
                            [--organism ecoli]
                            [--output-dir results/grpo]
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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
# Helper: compute log-probabilities for a sequence under a model
# ---------------------------------------------------------------------------

def compute_log_probs(
    model_inner: nn.Module,
    sequence: str,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute per-token log-probabilities for a sequence.

    Parameters
    ----------
    model_inner : nn.Module
        The inner PyTorch model (model.model for Evo2).
    sequence : str
        Full text (taxonomy_tag + generated sequence).
    device : str
        Device string.

    Returns
    -------
    torch.Tensor
        Log-probabilities for each token (shape: [seq_len - 1]).
    """
    input_ids = torch.tensor(
        [list(sequence.encode("utf-8"))],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad() if not model_inner.training else torch.enable_grad():
        logits = model_inner(input_ids[:, :-1])
        if isinstance(logits, tuple):
            logits = logits[0]

    # Log-softmax over vocabulary
    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log-probs for the actual tokens
    targets = input_ids[:, 1:]
    token_log_probs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)

    return token_log_probs.squeeze(0)  # shape: [seq_len - 1]


# ---------------------------------------------------------------------------
# GRPO update step
# ---------------------------------------------------------------------------

def grpo_step(
    policy_model,
    ref_model_inner: nn.Module,
    group_sequences: list[str],
    group_rewards: list[float],
    taxonomy_tag: str,
    clip_eps: float,
    kl_coef: float,
    device: str = "cuda",
) -> dict[str, float]:
    """Perform a single GRPO update step on one group of completions.

    Parameters
    ----------
    policy_model : Evo2
        The policy model being trained.
    ref_model_inner : nn.Module
        Frozen reference model (inner PyTorch module).
    group_sequences : list[str]
        Generated sequences (without taxonomy tag).
    group_rewards : list[float]
        Reward for each sequence in the group.
    taxonomy_tag : str
        Taxonomy tag prepended to each sequence.
    clip_eps : float
        Clipping epsilon for the surrogate objective.
    kl_coef : float
        KL penalty coefficient.
    device : str
        Device string.

    Returns
    -------
    dict[str, float]
        Step metrics: policy_loss, kl_penalty, total_loss, mean_advantage.
    """
    policy_inner = policy_model.model

    # Compute group-relative advantages (z-score normalization)
    rewards_tensor = torch.tensor(group_rewards, dtype=torch.float32)
    mean_r = rewards_tensor.mean()
    std_r = rewards_tensor.std()
    if std_r < 1e-8:
        advantages = torch.zeros_like(rewards_tensor)
    else:
        advantages = (rewards_tensor - mean_r) / std_r

    total_policy_loss = 0.0
    total_kl = 0.0
    n_tokens_total = 0

    for seq, advantage in zip(group_sequences, advantages):
        full_text = taxonomy_tag + seq
        prompt_len = len(taxonomy_tag.encode("utf-8"))

        # Compute log-probs under the current policy (with gradients)
        policy_inner.train()
        input_ids = torch.tensor(
            [list(full_text.encode("utf-8"))],
            dtype=torch.long,
            device=device,
        )

        logits = policy_inner(input_ids[:, :-1])
        if isinstance(logits, tuple):
            logits = logits[0]

        log_probs_policy = F.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:]
        token_log_probs_policy = log_probs_policy.gather(
            2, targets.unsqueeze(-1)
        ).squeeze(-1).squeeze(0)

        # Only optimize over the generated tokens (not the prompt)
        gen_log_probs_policy = token_log_probs_policy[prompt_len - 1:]

        # Compute log-probs under the reference model (no gradients)
        with torch.no_grad():
            ref_logits = ref_model_inner(input_ids[:, :-1])
            if isinstance(ref_logits, tuple):
                ref_logits = ref_logits[0]
            log_probs_ref = F.log_softmax(ref_logits, dim=-1)
            token_log_probs_ref = log_probs_ref.gather(
                2, targets.unsqueeze(-1)
            ).squeeze(-1).squeeze(0)
            gen_log_probs_ref = token_log_probs_ref[prompt_len - 1:]

        # Log ratio: log(pi / pi_old) — for the first iteration, pi_old == pi_ref
        # In GRPO we use the reference policy as the old policy
        log_ratio = gen_log_probs_policy - gen_log_probs_ref.detach()

        # Clipped surrogate objective
        ratio = torch.exp(log_ratio)
        adv = advantage.to(device)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        policy_loss = -torch.min(surr1, surr2).mean()

        # KL penalty: approximate KL(pi || pi_ref)
        kl_penalty = (torch.exp(log_ratio) - 1 - log_ratio).mean()

        total_policy_loss += policy_loss
        total_kl += kl_penalty
        n_tokens_total += len(gen_log_probs_policy)

    # Average over the group
    n = len(group_sequences)
    avg_policy_loss = total_policy_loss / n
    avg_kl = total_kl / n

    total_loss = avg_policy_loss + kl_coef * avg_kl

    return {
        "policy_loss": avg_policy_loss.item(),
        "kl_penalty": avg_kl.item(),
        "total_loss": total_loss,
        "mean_advantage": advantages.mean().item(),
    }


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
# Main GRPO training loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO Training for Evo2")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--organism", default=None, help="Single organism key, or all")
    parser.add_argument("--output-dir", default="results/grpo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-steps", type=int, default=100, help="Total GRPO steps")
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
        print(f"GRPO Training for {org['name']} ({key})")
        print(f"{'=' * 60}")

        # Load fresh base model for each organism to avoid catastrophic forgetting
        print("  Loading Evo2 policy model ...")
        policy_model = load_evo2_model(cfg["model"]["checkpoint"], device=args.device)
        print("  Preparing model for training ...")
        prepare_for_training(policy_model)

        # Create frozen reference model (deep copy of the inner model)
        print("  Creating frozen reference model ...")
        ref_model_inner = copy.deepcopy(policy_model.model)
        ref_model_inner.eval()
        for param in ref_model_inner.parameters():
            param.requires_grad = False

        tag = org["taxonomy_tag"]
        reward_fn = CodonRewardFunction.from_config(key, args.config)

        # Set up optimizer
        optimizer = torch.optim.AdamW(
            policy_model.model.parameters(),
            lr=rl_cfg["learning_rate"],
            weight_decay=rl_cfg.get("weight_decay", 0.01),
        )

        # Training loop
        history = {
            "steps": [],
            "policy_losses": [],
            "kl_penalties": [],
            "total_losses": [],
            "mean_rewards": [],
            "max_rewards": [],
            "orf_validity_rates": [],
        }

        for step in range(1, args.n_steps + 1):
            # Update learning rate
            lr = get_lr(
                step, rl_cfg["warmup_steps"],
                rl_cfg["learning_rate"], args.n_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Step 1: Generate a group of completions
            print(f"\n  Step {step}/{args.n_steps} (lr={lr:.2e})")
            raw_sequences = generate_sequences(
                model=policy_model,
                prompt=tag,
                n_samples=rl_cfg["group_size"],
                n_tokens=gen_cfg["n_tokens"],
                temperature=gen_cfg["temperature"],
                top_k=gen_cfg["top_k"],
                batch_size=rl_cfg["group_size"],
            )

            # Step 2: Score sequences
            group_rewards = []
            valid_count = 0
            for seq in raw_sequences:
                cds = extract_cds_from_sequence(seq)
                target = cds if cds else seq
                scores = combined_reward(target, reward_fn, orf_bonus=reward_cfg["orf_bonus"])
                group_rewards.append(scores["final_reward"])
                if scores.get("orf_valid", False):
                    valid_count += 1

            mean_reward = sum(group_rewards) / len(group_rewards)
            max_reward = max(group_rewards)
            orf_rate = valid_count / len(raw_sequences)

            print(f"    Rewards: mean={mean_reward:.4f}, max={max_reward:.4f}, ORF rate={orf_rate:.2f}")

            # Step 3: GRPO policy update
            optimizer.zero_grad()

            step_metrics = grpo_step(
                policy_model=policy_model,
                ref_model_inner=ref_model_inner,
                group_sequences=raw_sequences,
                group_rewards=group_rewards,
                taxonomy_tag=tag,
                clip_eps=rl_cfg["clip_eps"],
                kl_coef=rl_cfg["kl_coef"],
                device=args.device,
            )

            # Backward + optimize
            step_metrics["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                policy_model.model.parameters(),
                rl_cfg["max_grad_norm"],
            )
            optimizer.step()

            total_loss_val = step_metrics["total_loss"].item()
            print(f"    Loss: policy={step_metrics['policy_loss']:.4f}, "
                  f"kl={step_metrics['kl_penalty']:.4f}, "
                  f"total={total_loss_val:.4f}")

            # Record history
            history["steps"].append(step)
            history["policy_losses"].append(step_metrics["policy_loss"])
            history["kl_penalties"].append(step_metrics["kl_penalty"])
            history["total_losses"].append(total_loss_val)
            history["mean_rewards"].append(mean_reward)
            history["max_rewards"].append(max_reward)
            history["orf_validity_rates"].append(orf_rate)

            # Periodic checkpoint
            if step % 25 == 0 or step == args.n_steps:
                ckpt_path = output_dir / f"{key}_grpo_step{step}.pt"
                torch.save(policy_model.model.state_dict(), ckpt_path)
                print(f"    Checkpoint saved: {ckpt_path}")

        # Save training history
        hist_path = output_dir / f"{key}_grpo_history.json"
        with open(hist_path, "w") as f:
            json.dump({
                "organism": key,
                "organism_name": org["name"],
                "n_steps": args.n_steps,
                "config": {
                    "group_size": rl_cfg["group_size"],
                    "clip_eps": rl_cfg["clip_eps"],
                    "kl_coef": rl_cfg["kl_coef"],
                    "learning_rate": rl_cfg["learning_rate"],
                },
                "history": history,
            }, f, indent=2)
        print(f"\nSaved GRPO history to {hist_path}")

        # Save final model
        final_path = output_dir / f"{key}_grpo_final.pt"
        torch.save(policy_model.model.state_dict(), final_path)
        print(f"Saved final model to {final_path}")

    print("\nGRPO training complete.")


if __name__ == "__main__":
    main()
