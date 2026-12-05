"""Sampling metadata shared by the release and the block-verification API."""

_LEGACY_FLAGS = {
    "all_greedy": "is_all_greedy",
    "any_greedy": "is_any_greedy",
    "need_top_k": "need_top_k_sampling",
    "need_top_p": "need_top_p_sampling",
    "need_min_p": "need_min_p_sampling",
    "max_top_k": "max_top_k",
}


def sampling_fact(info, name, default=False):
    facts = getattr(info, "facts", None)
    if facts is not None:
        return getattr(facts, name, default)
    return getattr(info, _LEGACY_FLAGS[name], default)


def seed_field(info):
    return "sampling_seeds" if hasattr(info, "sampling_seeds") else "sampling_seed"


def sampling_seeds(info):
    return getattr(info, seed_field(info), None)


def effective_sampling_backend(info, configured):
    # SGLang's block-verification API uses the PyTorch filter for seeded rows.
    if hasattr(info, "facts") and sampling_seeds(info) is not None:
        return "pytorch"
    return configured
