"""Search datatype-specific mappings, skipping candidates rejected by the code generator."""

from __future__ import annotations

import math
from typing import Sequence

from code_gen.spec import (
    LayerInput, LayerSpec, SpecError, build_mlp_spec, build_model_spec,
    build_stage_specs, resolve_datatype_profile, validate_layer,
)
from .perf_model import (
    AIE_CYCLES_PER_NS, estimate_layer, get_global_aggregation_ns, get_stage_params,
)


def pad_dim(value: int, base: int) -> int:
    """Round up to a power of two that is at least one tile."""
    rounded = math.ceil(value / base) * base
    return 1 << (rounded - 1).bit_length()


def generate_B_candidates(K: int, BK: int) -> list[int]:
    """Keep the original search's power-of-two local K sizes."""
    return [K // width for width in range(BK, K + 1, BK)
            if K % width == 0 and width & (width - 1) == 0]


def _pad_shapes(shapes: Sequence[Sequence[int]], stage: str, datatype="int8") -> list[list[int]]:
    profile = resolve_datatype_profile(datatype)
    padded = []
    for index, shape in enumerate(shapes):
        if len(shape) != 3 or any(type(value) is not int or value <= 0 for value in shape):
            raise ValueError(f"{stage} layers must contain three positive integers [M, K, N]")
        M, K, N = shape
        if stage == "rho" and M not in (1, 4):
            raise ValueError("rho logical M must be 1 (or physical M=4)")
        padded.append([
            pad_dim(M, 2 * profile.BM) if stage != "rho" else 4,
            pad_dim(K, profile.BK * (profile.cascade_k_multiple if stage == "mlp" and index else 1)),
            pad_dim(N, 2 * profile.BN),
        ])
    # Padding must not hide a disconnected logical network.
    if any(previous[0] != current[0] or previous[2] != current[1]
           for previous, current in zip(shapes, shapes[1:])):
        return []
    return padded


def _boundary_cycles(layer: Sequence[int], stage: str, index: int, count: int, datatype="int8") -> float:
    element_bytes = resolve_datatype_profile(datatype).activation_bytes
    M, K, N, A, B, C, _bias, _relu = layer
    cycles = 0
    if stage in ("phi", "mlp") and index == 0:
        cycles += 30 + (M // A) * (K // B) * element_bytes / 4 + 4 * (A * C + 2)
    if stage == "rho" and index == count - 1:
        cycles += 30 + (M // A) * (N // C) * element_bytes / 4
    if stage == "mlp" and index == count - 1:
        cycles += 30 + (M // A) * (N // C) * element_bytes / 4 + 4 * (A * C + 2)
    return cycles


def _stage_options(shapes, stage, A_limit, B_limit, datatype="int8", *, mlp_A=None):
    """Keep the cheapest legal chain for each total B budget.

    Costs are additive, so this dynamic program covers the same combinations
    as full enumeration without keeping every combination in memory.
    """
    profile = resolve_datatype_profile(datatype)
    padded = _pad_shapes(shapes, stage, datatype)
    if len(padded) < (1 if stage == "mlp" else 2):
        return {}
    # Aggregation consumes exactly eight phi rows per partition.
    A = padded[-1][0] // (2 * profile.BM) if stage == "phi" else 1
    if stage == "mlp":
        A = mlp_A
    if A < 1 or A > A_limit:
        return {}
    base = [[M, K, N, A, 1, 1, 1, 1] for M, K, N in padded]
    try:
        build_stage_specs(base, stage, datatype)
    except SpecError:
        return {}

    params = get_stage_params(datatype, "phi" if stage == "mlp" else stage)
    states = {0: (0.0, [])}
    for index, (M, K, N) in enumerate(padded):
        candidates = []
        for B in generate_B_candidates(K, profile.BK):
            if B > B_limit:
                continue
            values = [M, K, N, A, B, 1, 1, 1]
            layer = LayerSpec(
                LayerInput.from_sequence(values),
                profile.BM, profile.BK, profile.BN,
            )
            try:
                validate_layer(layer, stage, index, datatype)
            except SpecError:
                continue
            cost = estimate_layer(values, params, datatype) + _boundary_cycles(values, stage, index, len(padded), datatype)
            candidates.append((B, cost, values))
        next_states = {}
        for used, (cost, config) in states.items():
            for B, layer_cost, values in candidates:
                total = used + B
                if total > B_limit:
                    continue
                candidate_cost = cost + layer_cost
                if total not in next_states or candidate_cost < next_states[total][0]:
                    next_states[total] = (candidate_cost, config + [values])
        states = next_states
    return states


# ---------------------------------------------------------------------------
# Helper functions for search mode "full".
# In this mode, A and B are chosen from the raw layer shapes (rather than the
# padded ones), and the shapes are then padded minimally to fit the tiles.
#
# Note: in this approach, neither the padded dimensions, nor the A and/or B
# parameters, are constrained to powers of two. In principle, all hardware
# constraints are satisfied, but the implementation would require more work
# in reading the data from cascade correctly. This is not yet supported in
# practice, so the "full" mode is currently only for exploratory purposes.
#
# This "full" mode gives mapping solutions that are by construction equal or
# better than the "power" mode (where padding to powers of two is performed first),
# but the search time can be longer because more options are tried.
# ---------------------------------------------------------------------------


SEARCH_MODES = ("power", "full")


def _check_mode(mode: str) -> None:
    if mode not in SEARCH_MODES:
        raise ValueError(f"mode must be one of {SEARCH_MODES}, got {mode!r}")


def _round_up(value: int, base: int) -> int:
    """Simple rounding of value to the next higher multiple of base"""
    return math.ceil(value / base) * base


def _tile_K(profile, stage: str, index: int) -> int:
    """
    Granularity of the per-AIE K width K/B.
    This is usually just BK, but can be 2*BK in some cases (namely for all layers
    that get their input over cascade, i.e. all layers except the input layer,
    and depending on the data type), because of the minimum read volume from
    the cascade connection.
    """
    cascade = profile.cascade_k_multiple == 2 and (stage == "rho" or index > 0)
    return profile.BK * (2 if cascade else 1)


def _raw_B_candidates(K: int, tile_K: int, B_limit: int) -> list[int]:
    """
    Get a list of B candidates (i.e. columns of AIEs) to try out.
    All B values between 1 and max are returned as candidates,
    where max is either the provided one or the value that gives
    maximum partitioning (K/BK, i.e. one elementary BK block per AIE column).
    """
    return list(range(1, min(B_limit, math.ceil(K / tile_K)) + 1))


def _chain_search(shapes, stages, M_of, A_of, B_limit, datatype):
    """
    Cheapest legal chain with minimal padding, as (cost, layers), or None.
    Input arguments:
    - shapes: logical [M, K, N] per layer (connected).
    - stages: stage per layer ("mlp", "phi" or "rho").
    - M_of / A_of: padded M and A per layer (already chosen by the caller, see below).
    """

    # initializations
    profile = resolve_datatype_profile(datatype)
    n = len(shapes)
    index_in_stage = [stages[:i].count(stage) for i, stage in enumerate(stages)]
    count_in_stage = [stages.count(stage) for stage in stages]
    params = [get_stage_params(datatype, "phi" if stage == "mlp" else stage) for stage in stages]
    tiles = [_tile_K(profile, stages[i], index_in_stage[i]) for i in range(n)]
    dims = [shapes[0][1]] + [shape[2] for shape in shapes]

    def padded_K(i: int, B: int) -> int:
        """
        Padded K of layer i (= padded N of layer i - 1) for B of layer i.
        The padding is determined based on the B value of this layer,
        but it must also be a multiple of the elementary output dimension
        (except for the first layer) (*2 because of loop unrolling).
        """
        base = B * tiles[i]
        if i > 0:
            base = math.lcm(base, 2 * profile.BN)
        return _round_up(dims[i], base)

    def layer_cost(i: int, K: int, N: int, B: int):
        """
        Calculate the cost of layer at index i for a given configuration.
        """
        # build and validate the layer
        values = [M_of[i], K, N, A_of[i], B, 1, 1, 1]
        layer = LayerSpec(LayerInput.from_sequence(values), profile.BM, profile.BK, profile.BN)
        try:
            validate_layer(layer, stages[i], index_in_stage[i], datatype)
        except SpecError:
            return None, values
        # calculate the cost
        cost = estimate_layer(values, params[i], datatype)
        cost += _boundary_cycles(values, stages[i], index_in_stage[i], count_in_stage[i], datatype)
        return cost, values

    # initialize states
    # note: each state consists of a key -> value mapping, where the key is:
    #       (total B up to and including layer i, B of layer i).
    #       the total B is part of the key so that the cheapest state per total B
    #       can be stored, rather than just the cheapest one; this is needed to respect
    #       the B_limit constraint.
    #       the B of this layer is part of the key so that the cost of this layer
    #       can still be evaluated in the next step (because it depends on B of layer i+1).
    #       the value in the map is of the form:
    #       (cost of layers up to i-1, layer configs up to i-1).
    #       the cost and layers are only determined up to i-1, because the full cost
    #       of layer i can only be determined once the padding is known, and this
    #       depends on the B of layer i+1.
    states = {(B, B): (0.0, []) for B in _raw_B_candidates(dims[0], tiles[0], B_limit)}
    final_N = _round_up(dims[n], 2 * profile.BN)

    # loop over all layers
    for i in range(1, n + 1):
        last = i == n
        candidates = [0] if last else _raw_B_candidates(dims[i], tiles[i], B_limit)
        next_states = {}
        # loop over all states so far (up to and including previous layer)
        for (used, B_prev), (cost, layers) in states.items():
            K_prev = padded_K(i - 1, B_prev)
            # loop over all B candidates for this layer
            for B in candidates:
                total = used + B
                if total > B_limit: continue
                # evaluate cost of previous layer (now that B of this layer is known)
                N_prev = final_N if last else padded_K(i, B)
                prev_cost, values = layer_cost(i - 1, K_prev, N_prev, B_prev)
                if prev_cost is None: continue
                candidate_cost = cost + prev_cost
                key = (total, B)
                # add this state to the new states
                if key not in next_states or candidate_cost < next_states[key][0]:
                    next_states[key] = (candidate_cost, layers + [values])
        states = next_states
    if not states:
        return None
    return min(states.values(), key=lambda state: state[0])


def _deepsets_full_search(phi_shapes, rho_shapes, datatype, A_limit, B_limit):
    """
    Search best deepsets mapping.
    This is the mode="full" counterpart of the phi/rho search.
    Returns (cost, phi, rho) or None.
    """
    profile = resolve_datatype_profile(datatype)
    # shape checks
    # note: we apply _pad_shapes here only to reuse the logical shape checks
    # (types, rho M, connectivity) of the "power" mode; the actual shapes remain unpadded.
    if len(_pad_shapes(phi_shapes, "phi", datatype)) < 2: return None
    if len(_pad_shapes(rho_shapes, "rho", datatype)) < 2: return None
    if phi_shapes[-1][2] != rho_shapes[0][1]: return None
    M = phi_shapes[0][0] # M is the same for each phi layer so choice of first one is arbitrary.
    # determine A
    # note: the aggregation consumes exactly 2*BM rows per partition, and needs A >= 2.
    #       this, together with the batch size M, fully determines A.
    A = max(2, math.ceil(M / (2 * profile.BM)))
    if A > A_limit: return None
    # make lists of shapes, stages, and padded M and A for each layer.
    shapes = list(phi_shapes) + list(rho_shapes)
    stages = ["phi"] * len(phi_shapes) + ["rho"] * len(rho_shapes)
    M_of = [A * 2 * profile.BM if stage == "phi" else 4 for stage in stages]
    A_of = [A if stage == "phi" else 1 for stage in stages]
    # perform search over B
    best = _chain_search(shapes, stages, M_of, A_of, B_limit, datatype)
    if best is None: return None
    cost, layers = best
    phi, rho = layers[:len(phi_shapes)], layers[len(phi_shapes):]
    try:
        build_model_spec(phi, rho, datatype=datatype)
    except SpecError:
        return None
    return cost, phi, rho


def _mlp_full_search(layers, datatype, A_limit, B_limit):
    """
    Search best MLP mapping.
    This is the mode="full" counterpart of the MLP search.
    Returns (cost, config) or None.
    """
    profile = resolve_datatype_profile(datatype)
    # shape checks
    # note: we apply _pad_shapes here only to reuse the logical shape checks
    # (types, connectivity) of the "power" mode; the actual shapes remain unpadded.
    if not _pad_shapes(layers, "mlp", datatype): return None
    M = layers[0][0]
    best = None
    # determine suitable range of A candidates.
    # note: the maximum A is reached when there are only 2*BM rows per partition
    #       (or the provided limit).
    A_min = 1
    A_max = min(A_limit, math.ceil(M / (2 * profile.BM)))
    # loop over A candidates
    for A in range(A_min, A_max + 1):
        M_pad = _round_up(M, A * 2 * profile.BM)
        stages = ["mlp"] * len(layers)
        # perform search over B
        M_of = [M_pad] * len(layers)
        A_of = [A] * len(layers)
        result = _chain_search(layers, stages, M_of, A_of, B_limit, datatype)
        if result is None:
            continue
        cost, config = result
        try:
            build_mlp_spec(config, datatype=datatype)
        except SpecError:
            continue
        if best is None or cost < best[0]:
            best = cost, config
    return best


def deepsets_estimation_new(
    phi_shapes, rho_shapes, datatype="int8", A_limit=8, B_limit=37, mode="power"
):
    """Return the cheapest legal design, or None fields when no design fits.

    A_limit limits phi partitions. B_limit limits the sum of B over all phi
    and rho layers. Bias and ReLU are enabled, as in the published DSE.
    mode="power" pads every dimension to a power of two and keeps power-of-two
    local K sizes; mode="full" chooses A and B from the logical shapes and
    pads minimally afterwards.
    """
    resolve_datatype_profile(datatype)
    _check_mode(mode)
    if any(type(value) is not int or value <= 0 for value in (A_limit, B_limit)):
        raise ValueError("A_limit and B_limit must be positive integers")
    empty = dict(estimated_latency_ns=None, aie_only_latency_ns=None,
                 parameter_count=None, phi_config=None, rho_config=None)

    # case of mode "full"
    if mode == "full":
        # use dedicated search function and return result
        best = _deepsets_full_search(phi_shapes, rho_shapes, datatype, A_limit, B_limit)
        if best is None: return empty
        return _deepsets_result(best, datatype)

    # case of mode "power"
    phi_options = _stage_options(phi_shapes, "phi", A_limit, B_limit, datatype)
    rho_options = _stage_options(rho_shapes, "rho", 1, B_limit, datatype)
    if not phi_options or not rho_options:
        return empty
    if phi_shapes[-1][2] != rho_shapes[0][1]:
        return empty
    best = None
    for phi_B, (phi_cost, phi) in phi_options.items():
        for rho_B, (rho_cost, rho) in rho_options.items():
            if phi_B + rho_B > B_limit:
                continue
            try:
                build_model_spec(phi, rho, datatype=datatype)
            except SpecError:
                continue
            cost = phi_cost + rho_cost
            if best is None or cost < best[0]:
                best = (cost, phi, rho)
    if best is None:
        return empty
    return _deepsets_result(best, datatype)


def _deepsets_result(best, datatype):
    """Helper function for result formatting."""
    cost, phi, rho = best
    compute = sum(estimate_layer(layer, get_stage_params(datatype, stage), datatype)
                  for stage, layers in (("phi", phi), ("rho", rho)) for layer in layers)
    inter = sum(len(layers) * get_stage_params(datatype, stage)["O_cas"]
                for stage, layers in (("phi", phi), ("rho", rho)))
    aggregation = get_global_aggregation_ns(datatype)
    return {
        "estimated_latency_ns": (cost + inter) / AIE_CYCLES_PER_NS + aggregation,
        "aie_only_latency_ns": compute / AIE_CYCLES_PER_NS + aggregation,
        "parameter_count": sum(layer[1] * layer[2] + layer[2] * layer[6] for layer in phi + rho),
        "phi_config": phi,
        "rho_config": rho,
    }


def mlp_estimation_new(layers, datatype="int8", A_limit=8, B_limit=37, mode="power"):
    """Search the historical standalone MLP chain over a common A and total B.

    mode="power" pads every dimension to a power of two and keeps power-of-two
    local K sizes; mode="full" chooses A and B from the logical shapes and
    pads minimally afterwards.
    """
    profile = resolve_datatype_profile(datatype)
    _check_mode(mode)
    if any(type(value) is not int or value <= 0 for value in (A_limit, B_limit)):
        raise ValueError("A_limit and B_limit must be positive integers")
    padded = _pad_shapes(layers, "mlp", datatype)
    empty = dict(estimated_latency_ns=None, aie_only_latency_ns=None,
                 parameter_count=None, layers_config=None)
    if not padded:
        return empty
    best = None

    if mode == "full":
        # in mode "full": use dedicated search function
        best = _mlp_full_search(layers, datatype, A_limit, B_limit)
    else:
        # in mode "power"
        for A in range(1, min(A_limit, padded[0][0] // (2 * profile.BM)) + 1):
            if padded[0][0] % (A * 2 * profile.BM):
                continue
            for cost, config in _stage_options(layers, "mlp", A_limit, B_limit, datatype, mlp_A=A).values():
                try:
                    build_mlp_spec(config, datatype=datatype)
                except SpecError:
                    continue
                if best is None or cost < best[0]:
                    best = cost, config

    if best is None:
        return empty
    cost, config = best
    params = get_stage_params(datatype, "phi")
    compute = sum(estimate_layer(layer, params, datatype) for layer in config)
    return {
        "estimated_latency_ns": (cost + (len(config) - 1) * params["O_cas"]) / AIE_CYCLES_PER_NS,
        "aie_only_latency_ns": compute / AIE_CYCLES_PER_NS,
        "parameter_count": sum(layer[1] * layer[2] + layer[2] * layer[6] for layer in config),
        "layers_config": config,
    }


def build_design_spec(model, *, A_limit=8, B_limit=37, mode="power"):
    """Convert a logical model JSON object into a code-generation spec.

    mode="power" (default) or "full"; see deepsets_estimation_new.
    """
    if not isinstance(model, dict):
        raise SpecError("model JSON must be an object")
    datatype = model.get("datatype", "int8")
    model_type = model.get("model_type", "mlp" if "layers" in model else "deepsets")
    if model_type == "mlp":
        if "phi" in model or "rho" in model:
            raise SpecError("MLP input uses layers, without phi or rho")
        result = mlp_estimation_new(model["layers"], datatype, A_limit, B_limit, mode=mode)
        if result["layers_config"] is None:
            raise SpecError("No generator-compatible MLP design fits these shapes and search limits")
        spec = {
            "graph_name": model.get("graph_name", "UOrcaGraph"),
            "model_type": "mlp",
            "datatype": datatype,
            "layers": result["layers_config"],
            "metadata": {
                "logical_layers": model["layers"],
                "A_limit": A_limit, "B_limit": B_limit,
                **{key: value for key, value in result.items() if key != "layers_config"},
            },
        }
        build_mlp_spec(spec["layers"], datatype=datatype, graph_name=spec["graph_name"])
        return spec
    if model_type != "deepsets" or "layers" in model:
        raise SpecError("model_type must be mlp (layers) or deepsets (phi and rho)")
    result = deepsets_estimation_new(model["phi"], model["rho"], datatype, A_limit, B_limit, mode=mode)
    if result["phi_config"] is None:
        raise SpecError("No generator-compatible design fits these shapes and search limits")
    spec = {
        "graph_name": model.get("graph_name", "UOrcaGraph"),
        "model_type": "deepsets",
        "datatype": datatype,
        "phi": result["phi_config"],
        "rho": result["rho_config"],
        "metadata": {
            "logical_phi": model["phi"], "logical_rho": model["rho"],
            "A_limit": A_limit, "B_limit": B_limit,
            **{key: value for key, value in result.items() if key not in ("phi_config", "rho_config")},
        },
    }
    build_model_spec(spec["phi"], spec["rho"], datatype=datatype, graph_name=spec["graph_name"])
    return spec
