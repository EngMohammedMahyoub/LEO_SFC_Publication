"""Method-specific retention eligibility and analytical normalization bounds."""
from collections import Counter
from .types import PreprocessResult
from .routing import RoutingContext, rebuild

def compute_pi(prev_placement, topo, vnf_instances, sfcs, config=None, context=None):
    config = config or {}
    context = context or RoutingContext.build(sfcs, topo, config)
    old = prev_placement.assignment if prev_placement else {}
    current = {k: v for k, v in old.items() if (k[3], *v) in vnf_instances}
    loads = rebuild(current, topo, vnf_instances).cpu_load
    pi = {}
    for c in sfcs:
        for u in c.user_ids:
            for l, f in enumerate(c.functions):
                k = (c.slice_id, u, l, f)
                v = current.get(k)
                pi[k] = bool(v is not None
                             and (l != 0 or v[1] in context.visible[(c.slice_id,u)])
                             and loads.get(v[1], 0) <= topo.cpu_capacity.get(v[1], 0) + 1e-7)
    return pi

def compute_normalisation_bounds(topo, sfcs, risk_params, vnf_instances, config):
    cap = max(1.0, sum(topo.cpu_capacity.values()))
    risk = 0.0
    for idx, a in enumerate(sfcs):
        ca = Counter(a.functions)
        for b in sfcs[idx+1:]:
            cb = Counter(b.functions)
            for f in ca.keys() & cb.keys():
                risk += (risk_params.risk_weight(a.slice_id,b.slice_id,f)
                         * len(a.user_ids)*len(b.user_ids)*min(ca[f],cb[f]))
    mig = sum(len(c.user_ids) * sum(risk_params.migration_cost_D.get(f,1.0)
                                   for f in c.functions) for c in sfcs)
    return cap, max(1.0,risk), max(1.0,mig)

def run_preprocessing(prev_placement, topo, sfcs, risk_params, vnf_instances, config, context=None):
    return PreprocessResult(compute_pi(prev_placement, topo, vnf_instances, sfcs, config, context),
                            *compute_normalisation_bounds(topo,sfcs,risk_params,vnf_instances,config))
