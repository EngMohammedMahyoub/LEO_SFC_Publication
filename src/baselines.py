"""Resource-only, stability-aware and feasible greedy baselines."""
import random
import time
from .milp import solve_epoch, summarize
from .routing import RoutingContext
from .sa import greedy_candidate

def solve_b1(sfcs,topo,vnf_instances,risk_params,preprocess,prev_placement,config,context=None):
    return solve_epoch(sfcs,topo,vnf_instances,risk_params,preprocess,prev_placement,
                       config,method="B1",context=context)

def solve_b2(sfcs,topo,vnf_instances,risk_params,preprocess,prev_placement,config,context=None):
    return solve_epoch(sfcs,topo,vnf_instances,risk_params,preprocess,prev_placement,
                       config,method="B2",context=context)

def solve_b3(sfcs,topo,vnf_instances,risk_params,preprocess,prev_placement,config,seed=0,context=None):
    start=time.perf_counter()
    ctx=context or RoutingContext.build(sfcs,topo,config)
    state=greedy_candidate(sfcs,topo,vnf_instances,ctx,random.Random(seed))
    return summarize(state,sfcs,topo,vnf_instances,risk_params,preprocess,
                     prev_placement,config,ctx,"B3",start,
                     "heuristic" if state is not None else "timelimit_nofeas")
