"""Which share of the training tokens comes from which group of text, with a cap on repetition."""


def normalise(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("mix has no positive weight")
    return {g: w / total for g, w in weights.items()}


def capped_mix(
    weights: dict[str, float], group_tokens: dict[str, int], total_tokens: float, max_epochs: float
) -> dict[str, float]:
    """Normalise `weights` over the groups that exist, never let a group be used more than max_epochs times over the run,
    and hand the weight a capped group cannot use to the others in proportion. If every group is capped the result is
    renormalised, which means some group is repeated more than max_epochs (check epochs_per_group)."""
    free = {g: w for g, w in weights.items() if w > 0 and g in group_tokens}
    if not free:
        raise ValueError(f"no group in the mix has data; groups with data: {sorted(group_tokens)}")
    cap = {g: max_epochs * group_tokens[g] / total_tokens for g in free}
    fixed: dict[str, float] = {}
    left = 1.0
    while free:
        s = sum(free.values())
        over = [g for g in free if free[g] / s * left > cap[g]]
        if not over:
            fixed.update({g: free[g] / s * left for g in free})
            break
        for g in over:
            fixed[g] = cap[g]
            left -= cap[g]
            del free[g]
    return normalise(fixed)


def epochs_per_group(
    mix: dict[str, float], group_tokens: dict[str, int], total_tokens: float
) -> dict[str, float]:
    return {g: mix[g] * total_tokens / group_tokens[g] for g in mix}
