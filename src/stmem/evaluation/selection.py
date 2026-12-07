"""Keep random compact checkpoint selection distinct from learned routing."""


# Shared by router fitting and the router-free random-packet control.
PACKET_CANDIDATE_LIMIT = 8
PACKET_MAX_COST = 8


def random_packet_settings(cfg, reader, budget, execute):
    protocol = {"reader": reader, "budget": budget, "flow_steps": cfg["model"]["flow_steps"],
                "execute_targets": execute, "candidate_limit": PACKET_CANDIDATE_LIMIT,
                "packet_max_cost": PACKET_MAX_COST}
    return {"protocol": protocol, "controller": "packet", "selection": "random",
            "scope": "development_only", "comparison": "matched_random"}


def validate_selection_protocol(method, selection_family, router_checkpoint, *, checkpoint_stage, split,
                                random_packets=False):
    if random_packets:
        if selection_family or router_checkpoint:
            raise ValueError("Router-free random packets cannot use a second selection policy")
        if method not in ("TREE", "FLAT") or checkpoint_stage != "compact" or split != "val":
            raise ValueError("Router-free random packets require a compact TREE/FLAT validation run")
        return
    if selection_family is not None:
        if selection_family not in ("tree", "flat") or method != selection_family.upper():
            raise ValueError("--selection-family must match --method TREE or FLAT")
        if router_checkpoint is not None:
            raise ValueError("Random --selection-family cannot use --router-checkpoint")
        if checkpoint_stage != "compact":
            raise ValueError("Random --selection-family requires a compact-stage checkpoint")
        if split != "val":
            raise ValueError("Random --selection-family is validation-only")
    elif method in ("TREE", "FLAT") and router_checkpoint is None:
        raise ValueError("TREE/FLAT requires --router-checkpoint or --selection-family")
