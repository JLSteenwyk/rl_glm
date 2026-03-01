# RL-Enhanced Genomic Language Model for Organism-Specific CDS Generation

## Overview

Test whether reinforcement learning can improve Evo2 1B's ability to generate
realistic coding sequences (CDSs) for specific organisms. Evo2 supports
taxonomy-conditioned generation via phylogenetic tags; RL fine-tuning with
organism-specific codon usage rewards should produce more biologically realistic
CDSs. We compare RL approaches (RFT, GRPO) against supervised fine-tuning (SFT)
on real RefSeq CDSs to isolate the effect of the reward signal.

**Model organisms:** *E. coli* K-12, *S. cerevisiae* S288C, *H. sapiens* GRCh38

## Progress Tracker

### Code implementation

| Step | Component                  | Status      | Notes |
|------|----------------------------|-------------|-------|
| 1    | docs/PLAN.md               | Done        |       |
| 2    | configs/experiment.yaml    | Done        |       |
| 3    | data/download_cds.py       | Done        |       |
| 4    | data/preprocess.py         | Done        |       |
| 5    | reward/codon_reward.py     | Done        |       |
| 6    | reward/orf_reward.py       | Done        |       |
| 7    | evaluation/metrics.py      | Done        |       |
| 8    | baseline/generate_baseline | Done        | Added `--n-samples` CLI override |
| 9    | training/sft.py            | Done        | SFT on real RefSeq CDSs |
| 10   | training/rft.py            | Done        |       |
| 11   | training/grpo.py           | Done        |       |
| 12   | evaluation/evaluate.py     | Done        | Compares all 4 methods |

### Execution pipeline

| Step | Task                          | Status      | Notes |
|------|-------------------------------|-------------|-------|
| A    | Environment setup (venv)      | Done        | PyTorch + evo2 + flash-attn on GB10 (aarch64, CUDA 13.0) |
| B    | Pilot test (60 checks)        | Done        | All unit tests pass |
| C    | Inference-mode fix            | Done        | `prepare_for_training()` clones params out of inference mode |
| D    | Download reference CDSs       | Done        | E. coli 4,318 / yeast 6,027 / human 146,337 raw seqs |
| E    | Preprocess & codon tables     | Done        | E. coli 3,873 / yeast 6,004 / human 6,000 filtered seqs |
| F    | Baseline generation (n=50)    | Done        | 100% ORF validity; see results below |
| G    | SFT training                  | Running     | SLURM job 140 (~24 hr est.) |
| H    | RFT training                  | Queued      | SLURM job 141 (after SFT) |
| I    | GRPO training                 | Queued      | SLURM job 142 (after RFT) |
| J    | Evaluation & comparison       | Not started | After all training completes |

### Baseline results (n=50 per organism)

| Organism       | ORF Valid | Mean Reward | Mean CAI | Mean KL Div |
|----------------|-----------|-------------|----------|-------------|
| E. coli        | 100%      | 0.232       | 0.500    | 11.73       |
| S. cerevisiae  | 100%      | 0.278       | 0.638    | 9.99        |
| H. sapiens     | 100%      | 0.332       | 0.713    | 10.06       |

## Key Technical Decisions

- **Custom training loop over TRL**: Evo2's StripedHyena architecture is
  incompatible with HuggingFace TRL.
- **Byte-level tokenizer**: Evo2 tokenizes at single-nucleotide resolution.
  Rewards are computed on full generated sequences (sequence-level).
- **GRPO over PPO**: No critic/value head needed — saves memory.
- **SFT as non-RL control**: Fine-tuning directly on real CDSs establishes what
  the model can learn by imitating reference data. Comparing SFT vs RFT/GRPO
  isolates whether the reward signal adds value beyond supervised imitation.
- **RFT as simpler RL baseline**: Rejection sampling before full GRPO.
- **Inference-mode workaround**: Evo2 loads checkpoints under
  `torch.inference_mode()`, making all parameters inference tensors that block
  autograd. `prepare_for_training()` in `baseline/generate_baseline.py` clones
  all 265 parameters out of inference mode and clears cached Hyena filter
  tensors before any training.
- **Generation speed**: Evo2 1B generates ~28 sec/sequence (1500 tokens) on
  GB10. Baseline used n=50; full n=500 run would take ~12 hr per organism.

## Experimental Comparison

| Method   | Training signal                     | Data source                      |
|----------|-------------------------------------|----------------------------------|
| Baseline | None (pretrained Evo2)              | —                                |
| SFT      | Cross-entropy on real CDSs          | RefSeq reference sequences       |
| RFT      | Cross-entropy on reward-filtered    | Model's own high-scoring outputs |
| GRPO     | Policy gradient with codon/ORF reward | Model's own outputs + reward   |

## Verification Checklist

- [x] Filtered CDSs have valid ORFs; codon tables sum correctly (pilot_test.py, 60/60 pass)
- [x] High-CAI E. coli genes score high against E. coli table, low against yeast
- [x] Evo2 loads and generates with taxonomy tags (test_model.py)
- [x] Gradient flow works after `prepare_for_training()` (265/265 params)
- [x] Baseline: 100% ORF validity, meaningful CAI/KL spread across organisms
- [ ] SFT loss decreases on reference CDSs (running — job 140)
- [ ] Reward curves trend upward during RFT/GRPO (queued — jobs 141, 142)
- [ ] KL divergence decreases for target organism post-SFT and post-RL

## Infrastructure

- **Platform**: NVIDIA GB10 (DGX Spark), aarch64, CUDA 13.0, 120GB unified memory
- **SLURM**: Single-node partition `local` on `spark-7ff0` (20 CPUs, 122GB RAM)
- **Job chain**: SFT (140) → RFT (141) → GRPO (142), `afterany` dependencies
- **Logs**: `results/sft_train_140.out`, `results/rft_train_141.out`, `results/grpo_train_142.out`
