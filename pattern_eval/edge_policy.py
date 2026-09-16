"""Runtime overrides for learned edge selection policies."""


def set_unconditioned_topk_edges(model, k_top):
    """Use one top-k budget across all candidate edge kinds.

    RAModel's learned edge predictor first checks percent-based and per-kind
    top-k fields. Clearing those fields makes it use the unconditioned
    ``topk_per_dst`` path with ``k_top``.
    """
    changed = 0
    for module in model.modules():
        if not all(hasattr(module, name) for name in ("k_top", "edge_mode")):
            continue
        module.k_top = int(k_top)
        if hasattr(module, "k_top_horizontal"):
            module.k_top_horizontal = None
        if hasattr(module, "k_top_vertical"):
            module.k_top_vertical = None
        if hasattr(module, "k_top_percent"):
            module.k_top_percent = None
        changed += 1
    if changed == 0:
        raise RuntimeError("No learned edge predictor module with k_top was found.")
    return changed
