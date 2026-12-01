"""
src/metrics.py
==============
Evaluation metrics for any placement solution.

All metrics are computed from the exact formulas in the paper, regardless
of which optimization model (exact or coarse) produced the placement.
This ensures a model-independent, fair comparison across all methods.

Key design principle: Risk^ex is ALWAYS evaluated via eq:risk_exact —
never via the coarse proxy — so that all reported risk values are
comparable on the same scale.

"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .types import (
    FuncID, InstID, PlacementKey, PlacementState, PlacementVal,
    PreprocessResult, RiskParameters, SatID, SFC, SliceID,
    TopologySnapshot, UserID, VNFInstance,
)
from .visibility import compute_access_delay_ms


# ---------------------------------------------------------------------------
# Risk computation
# ---------------------------------------------------------------------------

def compute_risk_exact(
    placement: PlacementState,
    sfcs: List[SFC],
    risk_params: RiskParameters,
    vnf_instances: Dict[Tuple[FuncID, InstID, SatID], VNFInstance],
) -> float:
    """
    Compute Risk^ex (eq:risk_exact) from the paper.

    Risk^ex = sum_{n<n'} sum_{f in F_n ∩ F_{n'}} sum_{i,s}
              w^risk_{n,n',f} * sum_{u in U_n} sum_{u' in U_{n'}}
              p_{n,u,n',u',f,i,s}

    where p_{n,u,n',u',f,i,s} = 1 iff both user u of slice n AND
    user u' of slice n' are assigned to the same instance (f,i,s).

    This is the ground-truth metric used to evaluate ALL methods.

    Complexity: O(n_s^2 * U^2 * F * I * S) — feasible only for small scales;
    for large scales, use compute_risk_bounds() and report the certificate.
    """
    total_risk = 0.0

    # Index placements by (f, i, s) for fast co-location lookup
    # co_location[(f,i,s)] = set of distinct (n, u) pairs assigned to this instance
    co_location: Dict[Tuple[FuncID, InstID, SatID], Set[Tuple[SliceID, UserID]]] = {}
    for (n, u, _, f), (i, s) in placement.assignment.items():
        key = (f, i, s)
        if key not in co_location:
            co_location[key] = set()
        co_location[key].add((n, u))  # set deduplicates repeated-type positions

    # For each instance, find all cross-slice user pairs
    for (f, i, s), users_on_inst in co_location.items():
        if len(users_on_inst) < 2:
            continue  # No co-location possible

        # Group users by slice (already deduplicated per user)
        by_slice: Dict[SliceID, List[UserID]] = {}
        for (n, u) in users_on_inst:
            by_slice.setdefault(n, []).append(u)

        # Sum over all cross-slice pairs (n < n')
        slice_ids = sorted(by_slice.keys())
        for idx_a, n in enumerate(slice_ids):
            for n_prime in slice_ids[idx_a + 1:]:
                w = risk_params.risk_weight(n, n_prime, f)
                if w == 0.0:
                    continue
                # Count user pairs
                u_n  = len(by_slice[n])
                u_np = len(by_slice[n_prime])
                total_risk += w * u_n * u_np

    return total_risk


def compute_risk_bounds(
    placement: PlacementState,
    sfcs: List[SFC],
    risk_params: RiskParameters,
) -> Tuple[float, float]:
    """
    Compute Risk^LB and Risk^UB (eqs:risk_lb and risk_ub).

    Risk^LB = sum_{n<n',f,i,s} w^risk_{n,n',f} * y_{n,n';f,i,s}
    Risk^UB = sum_{n<n',f,i,s} |U_n|*|U_{n'}| * w^risk_{n,n',f} * y_{n,n';f,i,s}

    where y_{n,n';f,i,s} = 1 iff both slices n and n' have at least one
    user on instance (f,i,s).  This is computed directly from the placement.

    Returns (Risk^LB, Risk^UB).
    """
    # Build z_{n,f,i,s}: is any user of slice n on instance (f,i,s)?
    z: Dict[Tuple[SliceID, FuncID, InstID, SatID], bool] = {}
    for (n, u, _, f), (i, s) in placement.assignment.items():
        z[(n, f, i, s)] = True

    # Build slice user counts
    slice_sizes = {sfc.slice_id: len(sfc.user_ids) for sfc in sfcs}

    lb = 0.0
    ub = 0.0

    # Enumerate all (n < n', f, i, s) tuples where y=1
    # Collect all (f, i, s) instances that have co-location
    instances_by_fs: Dict[Tuple[FuncID, InstID, SatID], Set[SliceID]] = {}
    for (n, f, i, s), active in z.items():
        if active:
            key = (f, i, s)
            instances_by_fs.setdefault(key, set()).add(n)

    for (f, i, s), slices in instances_by_fs.items():
        slice_list = sorted(slices)
        for idx_a, n in enumerate(slice_list):
            for n_prime in slice_list[idx_a + 1:]:
                w  = risk_params.risk_weight(n, n_prime, f)
                Un  = slice_sizes.get(n, 1)
                Unp = slice_sizes.get(n_prime, 1)
                lb += w            # y=1, assume 1 user per slice
                ub += w * Un * Unp  # y=1, assume all users

    return lb, ub


def verify_risk_bounds(
    risk_ex: float,
    risk_lb: float,
    risk_ub: float,
    tol: float = 1e-6,
) -> bool:
    """
    Verify Proposition 1: Risk^LB <= Risk^ex <= Risk^UB.
    Returns True if the bounds hold within tolerance.
    """
    return (risk_lb - tol <= risk_ex) and (risk_ex <= risk_ub + tol)


# ---------------------------------------------------------------------------
# Resource utilization
# ---------------------------------------------------------------------------

def compute_cap_use(
    placement: PlacementState,
    topo: TopologySnapshot,
    vnf_instances: Dict[Tuple[FuncID, InstID, SatID], VNFInstance],
) -> Tuple[float, float, float]:
    """
    Compute CapUse (eq:capuse) and utilization percentages.

    CapUse = sum_{s,f,i} b^cpu_{f,i,s} * gamma_{f,i,s}
           + sum_{n,u,f,i,s} a^cpu_{f,i,s}(n,u) * beta_{n,u,f,i,s}

    Returns (raw_cap_use, avg_util_pct, active_sat_util_pct).

    avg_util_pct       : cap_use / total constellation capacity (may be very
                         small when few satellites carry VNFs).
    active_sat_util_pct: cap_use / capacity of satellites that have at least
                         one active VNF instance — a more meaningful load
                         indicator than diluting by idle satellites.
    """
    # Activation overhead (b^cpu * gamma)
    act_overhead = 0.0
    active_sats: set = set()
    for (f, i, s), active in placement.instance_active.items():
        if active:
            vi = vnf_instances.get((f, i, s))
            if vi:
                act_overhead += vi.activation_cpu
            active_sats.add(s)

    # Per-user load (a^cpu * beta) — one entry per (n, u, f_pos)
    user_load = 0.0
    for (n, u, _, f), (i, s) in placement.assignment.items():
        vi = vnf_instances.get((f, i, s))
        if vi:
            user_load += vi.per_user_cpu

    cap_use = act_overhead + user_load

    # Average utilization across all satellites (denominator = full constellation)
    total_cap = sum(topo.cpu_capacity.values())
    avg_util_pct = (cap_use / total_cap * 100.0) if total_cap > 0 else 0.0

    # Active-satellite utilization (denominator = only satellites with VNFs)
    active_cap = sum(topo.cpu_capacity.get(s, 0.0) for s in active_sats)
    active_sat_util_pct = (cap_use / active_cap * 100.0) if active_cap > 0 else 0.0

    return cap_use, avg_util_pct, active_sat_util_pct


# ---------------------------------------------------------------------------
# Migration metrics
# ---------------------------------------------------------------------------

def compute_migrations(
    placement: PlacementState,
    prev_placement: Optional[PlacementState],
    preprocess: PreprocessResult,
    risk_params: RiskParameters,
) -> Tuple[int, int, float]:
    """
    Compute migration counts and disruption cost.

    Based on Propositions 2 and eq:mig:
    - mu_{n,u,f} = max(0, pi_{n,u,f} - k_{n,u,f})
    - k_{n,u,f}  = 1 iff current and previous (i,s) match (unique by C1)

    Returns
    -------
    (n_total_migrations, n_avoidable_migrations, mig_cost)

    n_total_migrations : int
        All (n,u,f) triples where the (i,s) changed from prev epoch.
    n_avoidable_migrations : int
        Those where pi_{n,u,f}=True (previous assignment was still feasible).
    mig_cost : float
        sum_{n,u,f} Dis^mig_f * mu_{n,u,f}
    """
    if prev_placement is None:
        return 0, 0, 0.0

    total = 0
    avoidable = 0
    mig_cost = 0.0

    for key, (i_new, s_new) in placement.assignment.items():
        n, u, _, f = key
        prev_val = prev_placement.assignment.get(key)
        if prev_val is None:
            continue  # New user, not a migration

        i_old, s_old = prev_val
        moved = (i_new != i_old) or (s_new != s_old)

        if moved:
            total += 1
            # Avoidable iff previous assignment was still feasible (pi=1)
            if preprocess.pi.get(key, False):
                avoidable += 1
                # Disruption cost = Dis^mig_f * mu = Dis^mig_f * 1
                d = risk_params.migration_cost_D.get(f, 1.0)
                mig_cost += d

    return total, avoidable, mig_cost


def verify_migration_epigraph(
    placement: PlacementState,
    prev_placement: Optional[PlacementState],
    preprocess: PreprocessResult,
    tol: float = 1e-6,
) -> bool:
    """
    Verify Proposition 2: mu_{n,u,f} = max(0, pi_{n,u,f} - k_{n,u,f}).
    Returns True if the epigraph property holds for all (n,u,f).
    """
    if prev_placement is None:
        return True

    for key, (i_new, s_new) in placement.assignment.items():
        prev_val = prev_placement.assignment.get(key)
        if prev_val is None:
            continue

        i_old, s_old = prev_val
        k = 1 if (i_new == i_old and s_new == s_old) else 0
        pi = 1 if preprocess.pi.get(key, False) else 0
        mu_expected = max(0, pi - k)

        # mu is implicitly 1 if avoidable migration occurred, 0 otherwise
        moved = (i_new != i_old) or (s_new != s_old)
        mu_actual = 1 if (moved and pi == 1) else 0

        if abs(mu_actual - mu_expected) > tol:
            return False

    return True


# ---------------------------------------------------------------------------
# Delay verification
# ---------------------------------------------------------------------------

def check_delay_compliance(placement, sfcs, topo, vnf_instances, config=None):
    """Check delay with actual VNF delays and fixed shortest paths."""
    pct, violation = compute_delay_compliance(placement,sfcs,topo,vnf_instances,config)
    return pct == 100.0, violation


def compute_delay_compliance(placement, sfcs, topo, vnf_instances, config=None):
    """Compute full fixed-path delay compliance; incomplete or invisible chains fail."""
    from .routing import RoutingContext, chain_details
    from math import isfinite
    ctx = RoutingContext.build(sfcs, topo, config or {})
    delays = [(chain_details(placement.assignment,c,u,ctx,vnf_instances)[0],
               c.e2e_budget_ms.get(u,float("inf"))) for c in sfcs for u in c.user_ids]
    ok = sum(isfinite(d) and d <= b + 1e-7 for d,b in delays)
    violation = max((max(0.,d-b) if isfinite(d) else float("inf") for d,b in delays),default=0.)
    return (100.*ok/len(delays) if delays else 100.), violation


def compute_peak_sat_util(
    placement: PlacementState,
    topo: TopologySnapshot,
    vnf_instances: Dict[Tuple[FuncID, InstID, SatID], VNFInstance],
) -> float:
    """
    Peak satellite CPU utilization (%) — the highest per-satellite load/capacity
    ratio across all satellites with positive capacity.

    Complements the average utilization returned by compute_cap_use().
    High peak values indicate hot spots even when the average is moderate.
    """
    load: Dict[SatID, float] = {}

    for (f, i, s), active in placement.instance_active.items():
        if active:
            vi = vnf_instances.get((f, i, s))
            if vi:
                load[s] = load.get(s, 0.0) + vi.activation_cpu

    for (_, _u, _, f), (i, s) in placement.assignment.items():
        vi = vnf_instances.get((f, i, s))
        if vi:
            load[s] = load.get(s, 0.0) + vi.per_user_cpu

    if not load:
        return 0.0

    peak = max(
        load.get(s, 0.0) / topo.cpu_capacity[s] * 100.0
        for s in load
        if topo.cpu_capacity.get(s, 0.0) > 0
    )
    return peak


def check_capacity_constraints(
    placement: PlacementState,
    topo: TopologySnapshot,
    vnf_instances: Dict[Tuple[FuncID, InstID, SatID], VNFInstance],
    tol: float = 1e-6,
) -> Tuple[bool, Dict[SatID, float]]:
    """
    Verify constraint C3: total CPU load per satellite <= capacity.

    Returns (all_feasible, violations_dict) where violations_dict maps
    satellite id to the amount by which its capacity was exceeded (if any).
    """
    load: Dict[SatID, float] = {s: 0.0 for s in range(topo.num_satellites)}

    # Activation overhead
    for (f, i, s), active in placement.instance_active.items():
        if active:
            vi = vnf_instances.get((f, i, s))
            if vi:
                load[s] += vi.activation_cpu

    # Per-user load (one entry per (n, u, f_pos) — each position consumes resources)
    for (n, u, _, f), (i, s) in placement.assignment.items():
        vi = vnf_instances.get((f, i, s))
        if vi:
            load[s] += vi.per_user_cpu

    violations = {}
    for s, l in load.items():
        cap = topo.cpu_capacity.get(s, 0.0)
        if l > cap + tol:
            violations[s] = l - cap

    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# ISL link load
# ---------------------------------------------------------------------------

def compute_isl_load(placement, sfcs, topo):
    """Count unit flows on the same deterministic shortest physical paths."""
    from .routing import shortest_paths
    from collections import Counter
    paths = shortest_paths(topo)
    loads = Counter()
    for c in sfcs:
        for u in c.user_ids:
            vals = [placement.assignment.get((c.slice_id,u,l,f))
                    for l,f in enumerate(c.functions)]
            for a,b in zip(vals,vals[1:]):
                if a is None or b is None or (a[1],b[1]) not in paths:
                    raise ValueError("Incomplete or unreachable chain")
                loads.update(paths[(a[1],b[1])][1])
    return max(loads.values(),default=0), sum(loads.values())/len(loads) if loads else 0., len(loads)
