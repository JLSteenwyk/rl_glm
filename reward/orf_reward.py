#!/usr/bin/env python3
"""ORF structural validity reward for generated CDS sequences.

Returns a binary bonus that is multiplied into the composite codon reward.
A valid ORF must satisfy all structural criteria; otherwise the reward is zero.
"""

STOP_CODONS = {"TAA", "TAG", "TGA"}


def check_orf_validity(seq: str) -> dict[str, bool]:
    """Check all structural criteria for a valid ORF.

    Parameters
    ----------
    seq : str
        Nucleotide sequence (uppercase ACGT expected).

    Returns
    -------
    dict[str, bool]
        Individual check results:
        - starts_with_atg
        - ends_with_stop
        - divisible_by_3
        - no_internal_stops
        - sufficient_length (>= 6 nt, i.e., at least start + stop)
        - valid (all checks pass)
    """
    seq = seq.upper()

    starts_with_atg = seq[:3] == "ATG" if len(seq) >= 3 else False
    ends_with_stop = seq[-3:] in STOP_CODONS if len(seq) >= 3 else False
    divisible_by_3 = len(seq) % 3 == 0
    sufficient_length = len(seq) >= 6

    # Check internal stop codons (skip first codon = start, last codon = stop)
    no_internal_stops = True
    if divisible_by_3 and len(seq) >= 9:
        for i in range(3, len(seq) - 3, 3):
            if seq[i:i + 3] in STOP_CODONS:
                no_internal_stops = False
                break

    valid = all([
        starts_with_atg,
        ends_with_stop,
        divisible_by_3,
        no_internal_stops,
        sufficient_length,
    ])

    return {
        "starts_with_atg": starts_with_atg,
        "ends_with_stop": ends_with_stop,
        "divisible_by_3": divisible_by_3,
        "no_internal_stops": no_internal_stops,
        "sufficient_length": sufficient_length,
        "valid": valid,
    }


def orf_reward(seq: str, bonus: float = 1.0) -> float:
    """Compute the ORF validity reward.

    Returns ``bonus`` if the sequence is a valid ORF, 0.0 otherwise.
    This value is intended to be multiplied with the composite codon reward,
    so invalid ORFs zero out the entire reward signal.

    Parameters
    ----------
    seq : str
        Nucleotide sequence.
    bonus : float
        Reward value for a valid ORF (default 1.0).

    Returns
    -------
    float
        ``bonus`` if valid, 0.0 otherwise.
    """
    checks = check_orf_validity(seq)
    return bonus if checks["valid"] else 0.0


def combined_reward(
    seq: str,
    codon_reward_fn,
    orf_bonus: float = 1.0,
) -> dict[str, float]:
    """Compute full reward: ORF validity * codon composite reward.

    Parameters
    ----------
    seq : str
        Generated nucleotide sequence.
    codon_reward_fn : CodonRewardFunction
        Callable that returns a dict with a 'total' key.
    orf_bonus : float
        Bonus multiplier for valid ORFs.

    Returns
    -------
    dict[str, float]
        All reward components plus:
        - orf_valid: whether the ORF is structurally valid
        - orf_bonus: the ORF multiplier applied
        - final_reward: orf_bonus * codon total (or 0 if invalid ORF)
    """
    orf_checks = check_orf_validity(seq)
    codon_scores = codon_reward_fn(seq)

    orf_mult = orf_bonus if orf_checks["valid"] else 0.0
    final = orf_mult * codon_scores["total"]

    return {
        **codon_scores,
        "orf_valid": orf_checks["valid"],
        "orf_checks": orf_checks,
        "orf_bonus": orf_mult,
        "final_reward": final,
    }
