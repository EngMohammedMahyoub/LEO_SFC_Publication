"""Full fixed-path MILP with distinct-user risk and validated incumbents."""
import math
import time
from collections import defaultdict
import pulp
from .types import PlacementState, SolverResult
from .routing import RoutingContext, rebuild, validate, objective, chain_details
from .metrics import (compute_risk_exact, compute_risk_bounds, compute_cap_use,
                      compute_migrations, compute_peak_sat_util)
from collections import Counter

def summarize(state, sfcs, topo, instances, risk, prep, prev, cfg, context, method,
              start, status, exact=False, gap=None):
    if state is None:
        return SolverResult(placement=PlacementState(epoch=topo.epoch),
                            status=status, method=method, epoch=topo.epoch,
                            solve_time_s=time.perf_counter()-start,
                            obj_value=float("nan"), mip_gap_pct=None, delay_compliance_pct=0.0)
    state=rebuild(state.assignment,topo,instances)
    ex=compute_risk_exact(state,sfcs,risk,instances)
    lb,ub=compute_risk_bounds(state,sfcs,risk)
    cpu,pct,active=compute_cap_use(state,topo,instances)
    total,avoid,mig=compute_migrations(state,prev,prep,risk)
    links=Counter()
    for c in sfcs:
        for u in c.user_ids:
            links.update(chain_details(state.assignment,c,u,context,instances)[1])
    obj=objective(state,sfcs,risk,instances,prep,prev,cfg,exact)
    return SolverResult(placement=state,risk_ex=ex,risk_lb=lb,risk_ub=ub,
                        cap_use=cpu,cap_use_pct=pct,active_sat_util_pct=active,
                        peak_sat_util_pct=compute_peak_sat_util(state,topo,instances),
                        max_isl_load=max(links.values(),default=0),
                        avg_isl_load=sum(links.values())/len(links) if links else 0,
                        n_active_isl_links=len(links),mig_cost=mig,n_migrations=total,
                        n_avoidable_migrations=avoid,delay_compliance_pct=100.0,
                        risk_bound_tightness=ex/ub if ub else 1.0,
                        obj_value=obj,solve_time_s=time.perf_counter()-start,
                        mip_gap_pct=gap,status=status,method=method,epoch=topo.epoch)

def solve_epoch(sfcs, topo, vnf_instances, risk_params, preprocess, prev_placement,
                config, warmstart=None, method="proposed_coarse", context=None):
    start=time.perf_counter()
    cfg=dict(config)
    exact=method=="proposed_exact"
    if method=="B1":
        cfg.update(omega_cap=1.,omega_risk=0.,omega_mig=0.)
    elif method=="B2":
        cfg.update(omega_cap=.5,omega_risk=0.,omega_mig=.5)
    ctx=context or RoutingContext.build(sfcs,topo,cfg)
    def done(state,status,gap=None):
        return summarize(state,sfcs,topo,vnf_instances,risk_params,preprocess,
                         prev_placement,cfg,ctx,method,start,status,exact,gap)
    candidates=[rebuild(v.assignment,topo,vnf_instances)
                for v in (warmstart,prev_placement) if v is not None
                and validate(v.assignment,sfcs,topo,vnf_instances,ctx)[0]]
    incumbent=min(candidates,key=lambda v:objective(v,sfcs,risk_params,vnf_instances,
                    preprocess,prev_placement,cfg,exact)) if candidates else None
    if any(not sats for sats in ctx.visible.values()):
        return done(None,"infeasible")
    p=pulp.LpProblem("LEO_SFC_full",pulp.LpMinimize)
    binary=lambda name:pulp.LpVariable(name,cat="Binary")
    unit=lambda name:pulp.LpVariable(name,lowBound=0,upBound=1)
    beta={}; gamma={}; by_key=defaultdict(dict); by_sat=defaultdict(list)
    by_inst=defaultdict(list); presence=defaultdict(list); slice_presence=defaultdict(list)
    cpu=defaultdict(list); x={}; starts={}
    for c in sfcs:
        n=c.slice_id
        for u in c.user_ids:
            # Every satellite used downstream must be reachable from some
            # visible ingress. The minimum access + path delay is a valid
            # lower bound on cumulative delay for every downstream VNF.
            visible=ctx.visible[(n,u)]
            budget=c.e2e_budget_ms.get(u,math.inf)
            reachable={t for (a,t),(delay,_) in ctx.paths.items()
                       if a in visible and ctx.access[(n,u,a)]+delay<=budget+1e-7}
            for l,f in enumerate(c.functions):
                key=(n,u,l,f)
                allowed=visible if l==0 else reachable
                for (ft,i,s),vi in vnf_instances.items():
                    if ft!=f or s not in allowed:
                        continue
                    # Individually impossible candidates cannot be part of any solution.
                    if vi.activation_cpu+vi.per_user_cpu>topo.cpu_capacity.get(s,0)+1e-7:
                        continue
                    b=binary(f"b_{n}_{u}_{l}_{i}_{s}")
                    beta[key+(i,s)]=b; by_key[key][(i,s)]=b
                    by_sat[key+(s,)].append(b)
                    by_inst[(f,i,s)].append(b)
                    presence[(n,u,f,i,s)].append(b)
                    slice_presence[(n,f,i,s)].append(b)
                    cpu[s].append(vi.per_user_cpu*b)
                    starts[b]=int(incumbent is not None and incumbent.assignment.get(key)==(i,s))
                if not by_key[key]:
                    return done(None,"infeasible")
                p += pulp.lpSum(by_key[key].values()) == 1
    for key, terms in by_inst.items():
        f,i,s=key
        g=binary(f"g_{f}_{i}_{s}")
        gamma[key]=g
        for b in terms:
            p += b <= g
        p += g <= pulp.lpSum(terms)
        cpu[s].append(vnf_instances[key].activation_cpu*g)
        starts[g]=int(incumbent is not None and key in incumbent.instance_active)
    for s,terms in cpu.items():
        p += pulp.lpSum(terms)<=topo.cpu_capacity[s]
    for key,terms in by_sat.items():
        x[key]=pulp.lpSum(terms)
    link_terms=defaultdict(list); mig_terms=[]
    for c in sfcs:
        n=c.slice_id
        for u in c.user_ids:
            keys=[(n,u,l,f) for l,f in enumerate(c.functions)]
            delay=[ctx.access[(n,u,s)]*b for (i,s),b in by_key[keys[0]].items()]
            for key in keys:
                f=key[3]
                delay.extend(vnf_instances[(f,i,s)].proc_delay_ms*b for (i,s),b in by_key[key].items())
                if prev_placement is not None and preprocess.pi.get(key,False):
                    old=prev_placement.assignment.get(key)
                    mig_terms.append(risk_params.migration_cost_D.get(f,1.)*(1-by_key[key].get(old,0)))
            for a,b in zip(keys,keys[1:]):
                sa={s for i,s in by_key[a]}; sb={s for i,s in by_key[b]}
                rows=defaultdict(list); cols=defaultdict(list)
                for s in sorted(sa):
                    for t in sorted(sb):
                        path=ctx.paths.get((s,t))
                        if path is None:
                            continue
                        # Drop pairs whose ISL delay alone exceeds this chain's budget.
                        if path[0]>c.e2e_budget_ms.get(u,math.inf):
                            continue
                        z=unit(f"r_{n}_{u}_{a[2]}_{s}_{t}")
                        rows[s].append(z); cols[t].append(z)
                        if path[0]:
                            delay.append(path[0]*z)
                        for e in path[1]:
                            link_terms[e].append(z)
                        starts[z]=int(incumbent is not None and
                                      incumbent.assignment[a][1]==s and incumbent.assignment[b][1]==t)
                for s in sa:
                    p += pulp.lpSum(rows[s])==x[a+(s,)]
                for t in sb:
                    p += pulp.lpSum(cols[t])==x[b+(t,)]
            budget=c.e2e_budget_ms.get(u,math.inf)
            if math.isfinite(budget):
                p += pulp.lpSum(delay)<=budget
    if math.isfinite(ctx.capacity):
        for terms in link_terms.values():
            p += pulp.lpSum(terms)<=ctx.capacity
    risk_terms=[]
    def logical_or(name, terms):
        z=unit(name)
        for b in terms:
            p.addConstraint(z>=b)
        p.addConstraint(z<=pulp.lpSum(terms))
        starts[z]=int(any(starts[b] for b in terms))
        return z
    def logical_and(name,a,b):
        z=unit(name)
        p.addConstraint(z<=a); p.addConstraint(z<=b); p.addConstraint(z>=a+b-1)
        starts[z]=int(starts[a] and starts[b])
        return z
    # Slice-level presence also enforces explicit hard isolation, including zero-weight pairs.
    if not exact and cfg.get("omega_risk",.5)>0 or ctx.prohibited:
        zs={k:logical_or("z_"+"_".join(map(str,k)),terms) for k,terms in slice_presence.items()}
        groups=defaultdict(dict)
        for (n,f,i,s),z in zs.items():
            groups[(f,i,s)][n]=z
        for (f,i,s),ns in groups.items():
            ids=sorted(ns)
            for j,n in enumerate(ids):
                for m in ids[j+1:]:
                    if (n,m) in ctx.prohibited:
                        p += ns[n]+ns[m]<=1
                    w=risk_params.risk_weight(n,m,f)
                    if not exact and w>0 and cfg.get("omega_risk",.5)>0:
                        risk_terms.append(w*logical_and(f"y_{n}_{m}_{f}_{i}_{s}",ns[n],ns[m]))
    if exact and cfg.get("omega_risk",.5)>0:
        alpha={k:logical_or("a_"+"_".join(map(str,k)),terms) for k,terms in presence.items()}
        groups=defaultdict(lambda:defaultdict(dict))
        for (n,u,f,i,s),a in alpha.items():
            groups[(f,i,s)][n][u]=a
        for (f,i,s),ns in groups.items():
            ids=sorted(ns)
            for j,n in enumerate(ids):
                for m in ids[j+1:]:
                    w=risk_params.risk_weight(n,m,f)
                    if w<=0:
                        continue
                    for u,a in ns[n].items():
                        for v,b in ns[m].items():
                            risk_terms.append(w*logical_and(f"p_{n}_{u}_{m}_{v}_{f}_{i}_{s}",a,b))
    cap_expr=pulp.lpSum(term for terms in cpu.values() for term in terms)
    p += (cfg.get("omega_cap",.3)*cap_expr/preprocess.cap_use_bar
          +cfg.get("omega_risk",.5)*pulp.lpSum(risk_terms)/preprocess.risk_bar
          +cfg.get("omega_mig",.2)*pulp.lpSum(mig_terms)/preprocess.mig_bar)
    if incumbent is not None:
        for var,val in starts.items():
            var.setInitialValue(val)
    limit=float(cfg.get("time_limit_exact_s",cfg.get("time_limit_s",300)) if exact else cfg.get("time_limit_s",300))
    remaining=limit-(time.perf_counter()-start)
    if remaining<=0:
        return done(incumbent,"feasible" if incumbent else "timelimit_nofeas")
    # CBC's PuLP wrapper may label a time-limited integer solution as "Optimal".
    # Use sol_status and report the achieved gap as unknown unless independently available.
    solver=pulp.PULP_CBC_CMD(msg=bool(cfg.get("solver_verbose",False)),timeLimit=remaining,
                           gapRel=float(cfg.get("mip_gap",.005)),warmStart=incumbent is not None,
                           keepFiles=False)
    try:
        p.solve(solver)
    except pulp.PulpSolverError:
        if incumbent is not None:
            return done(incumbent,"feasible")
        raise
    result=None
    if getattr(p,"sol_status",None) in (pulp.LpSolutionOptimal,pulp.LpSolutionIntegerFeasible):
        assignment={}
        integer=True
        for key,choices in by_key.items():
            selected=[]
            for v,var in choices.items():
                value=var.varValue
                if value is None or min(abs(value),abs(value-1))>1e-5:
                    integer=False
                    break
                if value>.5:
                    selected.append(v)
            if not integer or len(selected)!=1:
                integer=False
                break
            assignment[key]=selected[0]
        if integer and validate(assignment,sfcs,topo,vnf_instances,ctx)[0]:
            result=rebuild(assignment,topo,vnf_instances)
    if result is not None:
        if incumbent is not None and objective(incumbent,sfcs,risk_params,vnf_instances,preprocess,prev_placement,cfg,exact)+1e-8 < objective(result,sfcs,risk_params,vnf_instances,preprocess,prev_placement,cfg,exact):
            return done(incumbent,"feasible")
        # "optimal" only with zero requested relative gap and optimal status.
        optimal=(p.sol_status==pulp.LpSolutionOptimal and p.status==pulp.LpStatusOptimal
                 and float(cfg.get("mip_gap",.005))==0.0)
        return done(result,"optimal" if optimal else "feasible",0.0 if optimal else None)
    if incumbent is not None:
        return done(incumbent,"feasible")
    return done(None,"infeasible" if p.status==pulp.LpStatusInfeasible else "timelimit_nofeas")
