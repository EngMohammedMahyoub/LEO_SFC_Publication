"""Feasibility-preserving greedy initialization and simulated annealing."""
import math
import random
import time
from collections import Counter
from .routing import RoutingContext, chain_details, rebuild, validate, objective

def greedy_candidate(sfcs, topo, instances, context, rng):
    """Greedily allocate complete user chains, without a visibility fallback."""
    assignment, loads, active, links, occupancy = {}, Counter(), set(), Counter(), {}
    users = [(c,u) for c in sfcs for u in c.user_ids]
    rng.shuffle(users)
    for c,u in users:
        chain = []
        delay = 0.0
        for l,f in enumerate(c.functions):
            candidates = []
            for (ft,i,s), v in instances.items():
                if ft != f:
                    continue
                if l == 0:
                    path = (context.access.get((c.slice_id,u,s),math.inf), ())
                else:
                    path = context.paths.get((chain[-1][1],s), (math.inf,()))
                if not math.isfinite(path[0]):
                    continue
                cost = v.per_user_cpu + (0 if (f,i,s) in active else v.activation_cpu)
                if loads[s]+cost > topo.cpu_capacity.get(s,0)+1e-7:
                    continue
                ns = occupancy.get((f,i,s),set()) | {c.slice_id}
                if any(a in ns and b in ns for a,b in context.prohibited):
                    continue
                if any(links[e]+1 > context.capacity for e in path[1]):
                    continue
                if delay+path[0]+v.proc_delay_ms > c.e2e_budget_ms.get(u,math.inf)+1e-7:
                    continue
                candidates.append((path[0],cost,s,i,path[1],v.proc_delay_ms))
            if not candidates:
                return None
            prop,cost,s,i,edges,proc = min(candidates)
            assignment[(c.slice_id,u,l,f)] = (i,s)
            loads[s]+=cost
            active.add((f,i,s))
            occupancy.setdefault((f,i,s),set()).add(c.slice_id)
            links.update(edges)
            chain.append((i,s))
            delay+=prop+proc
    ok,_ = validate(assignment,sfcs,topo,instances,context)
    return rebuild(assignment,topo,instances) if ok else None

def run_sa(sfcs, topo, vnf_instances, risk_params, preprocess, config, seed,
           prev_placement=None, context=None, exact=False):
    start=time.perf_counter()
    rng=random.Random(seed)
    context=context or RoutingContext.build(sfcs,topo,config)
    state=greedy_candidate(sfcs,topo,vnf_instances,context,rng)
    candidates=[state] if state is not None else []
    if prev_placement is not None and validate(prev_placement.assignment,sfcs,topo,vnf_instances,context)[0]:
        candidates.append(rebuild(prev_placement.assignment,topo,vnf_instances))
    if not candidates:
        return None,time.perf_counter()-start
    def score(s):
        return objective(s,sfcs,risk_params,vnf_instances,preprocess,prev_placement,config,exact)
    state=min(candidates,key=score)
    state.obj_value=score(state)
    best=state.copy()
    keys=list(state.assignment)
    by_type={}
    for f,i,s in vnf_instances:
        by_type.setdefault(f,[]).append((i,s))
    count=int(config.get("sa_iterations",50000))
    t0=float(config.get("sa_T0",1))
    tend=float(config.get("sa_Tend",.01))
    if t0<=0 or tend<=0:
        raise ValueError("SA temperatures must be positive")
    # Recompute the objective and feasibility for each candidate.
    # A separate optional time budget keeps SA from consuming the MILP budget.
    limit=float(config.get("sa_time_limit_s", math.inf))
    for k in range(count):
        if not keys or time.perf_counter()-start >= limit:
            break
        key=rng.choice(keys)
        new=rng.choice(by_type[key[3]])
        if new==state.assignment[key]:
            continue
        if key[2]==0 and new[1] not in context.visible[key[:2]]:
            continue
        proposed=dict(state.assignment)
        proposed[key]=new
        if not validate(proposed,sfcs,topo,vnf_instances,context)[0]:
            continue
        candidate=rebuild(proposed,topo,vnf_instances)
        candidate.obj_value=score(candidate)
        delta=candidate.obj_value-state.obj_value
        temp=t0*(tend/t0)**(k/max(count,1))
        if delta<=0 or rng.random()<math.exp(-delta/temp):
            state=candidate
            if state.obj_value<best.obj_value:
                best=state.copy()
    return best,time.perf_counter()-start
