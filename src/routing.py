"""Shared fixed shortest paths and independent feasibility checks."""
from collections import Counter
from dataclasses import dataclass
import heapq
import math
from .types import PlacementState
from .visibility import compute_access_delay_ms, precompute_user_visibility

def shortest_paths(topo):
    """Return {(source, destination): (delay_ms, tuple of directed edges)}.
    Sorted neighbors and heap ordering make equal-cost ties deterministic.
    Self paths are empty; disconnected pairs are absent.
    """
    result = {}
    for src in range(topo.num_satellites):
        dist, paths = {src: 0.0}, {src: ()}
        heap = [(0.0, src)]
        while heap:
            d, s = heapq.heappop(heap)
            if d != dist[s]:
                continue
            for t in sorted(set(topo.neighbors_of(s)) - {s}):
                weight = topo.delay(s, t)
                if not math.isfinite(weight) or weight < 0:
                    continue
                nd = d + weight
                if nd < dist.get(t, math.inf):
                    dist[t], paths[t] = nd, paths[s] + ((s, t),)
                    heapq.heappush(heap, (nd, t))
        result.update({(src, dst): (d, paths[dst]) for dst, d in dist.items()})
    return result

def isolation_pairs(config):
    """Optional prohibited slice pairs; independent of zero risk weights."""
    return {tuple(sorted(pair)) for pair in config.get("prohibited_slice_pairs", [])}

@dataclass
class RoutingContext:
    paths: dict
    visible: dict
    access: dict
    capacity: float
    prohibited: set

    @classmethod
    def build(cls, sfcs, topo, config):
        vis = precompute_user_visibility(topo, sfcs, config.get("min_elevation_deg", 10))
        visible, access = {}, {}
        for idx, sfc in enumerate(sfcs):
            for u in sfc.user_ids:
                key = (sfc.slice_id, u)
                visible[key] = set(vis[(idx, u)])
                for s in visible[key]:
                    pos = topo.sat_positions.get(s)
                    access[key + (s,)] = (compute_access_delay_ms(*sfc.user_location(u), *pos)
                                           if pos is not None else 0.0)
        return cls(shortest_paths(topo), visible, access,
                   float(config.get("isl_max_flows", math.inf)), isolation_pairs(config))

def expected_keys(sfcs):
    return {(c.slice_id, u, l, f) for c in sfcs for u in c.user_ids
            for l, f in enumerate(c.functions)}

def rebuild(assignment, topo, instances):
    state = PlacementState(assignment=dict(assignment), epoch=topo.epoch)
    for (n, u, l, f), (i, s) in assignment.items():
        v = instances[(f, i, s)]
        k = (f, i, s)
        state.cpu_load[s] = state.cpu_load.get(s, 0.0) + v.per_user_cpu
        if not state.instance_active.get(k):
            state.instance_active[k] = True
            state.cpu_load[s] += v.activation_cpu
    return state

def chain_details(assignment, sfc, u, context, instances):
    """Return delay and physical-link flow counts; missing/disconnected -> infinity."""
    vals = [assignment.get((sfc.slice_id, u, l, f)) for l, f in enumerate(sfc.functions)]
    if not vals or any(v is None for v in vals):
        return math.inf, Counter()
    first = vals[0][1]
    delay = context.access.get((sfc.slice_id, u, first), math.inf)
    loads = Counter()
    for f, (i, s) in zip(sfc.functions, vals):
        instance = instances.get((f, i, s))
        if instance is None:
            return math.inf, loads
        delay += instance.proc_delay_ms
    for a, b in zip(vals, vals[1:]):
        path = context.paths.get((a[1], b[1]))
        if path is None:
            return math.inf, loads
        delay += path[0]
        loads.update(path[1])
    return delay, loads

def validate(assignment, sfcs, topo, instances, context):
    """Check completeness, activation/CPU, visibility, reachability, delay,
    directed-link unit-flow capacity, and any explicit isolation policy.
    """
    if set(assignment) != expected_keys(sfcs):
        return False, "incomplete assignment"
    try:
        state = rebuild(assignment, topo, instances)
    except KeyError:
        return False, "unknown instance"
    if any(v > topo.cpu_capacity.get(s, 0) + 1e-7 for s, v in state.cpu_load.items()):
        return False, "CPU capacity"
    occupancy = {}
    for (n, u, l, f), (i, s) in assignment.items():
        occupancy.setdefault((f, i, s), set()).add(n)
    if any(a in ns and b in ns for ns in occupancy.values() for a, b in context.prohibited):
        return False, "hard isolation"
    links = Counter()
    for c in sfcs:
        for u in c.user_ids:
            delay, counts = chain_details(assignment, c, u, context, instances)
            if not math.isfinite(delay) or delay > c.e2e_budget_ms.get(u, math.inf) + 1e-7:
                return False, "visibility, reachability or delay"
            links.update(counts)
    if any(v > context.capacity + 1e-7 for v in links.values()):
        return False, "ISL capacity"
    return True, ""

def objective(state, sfcs, risk, instances, preprocess, previous, config, exact=False):
    from .metrics import compute_risk_exact, compute_risk_bounds, compute_migrations
    exposure = (compute_risk_exact(state, sfcs, risk, instances) if exact
                else compute_risk_bounds(state, sfcs, risk)[0])
    mig = compute_migrations(state, previous, preprocess, risk)[2]
    return (config.get("omega_cap", .3) * sum(state.cpu_load.values()) / preprocess.cap_use_bar
            + config.get("omega_risk", .5) * exposure / preprocess.risk_bar
            + config.get("omega_mig", .2) * mig / preprocess.mig_bar)
