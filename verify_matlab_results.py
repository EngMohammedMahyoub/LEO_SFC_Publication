"""Independently validate recorded placements and recompute evaluation metrics."""
import argparse, json, math, hashlib, statistics as stats, csv
from collections import Counter
from pathlib import Path
from src.instance_generator_matlab import InstanceGeneratorMatlab, load_config
from src.routing import RoutingContext, validate, rebuild, chain_details, objective
from src.preprocessing import run_preprocessing
from src.metrics import compute_risk_exact,compute_risk_bounds,compute_migrations,compute_cap_use
from src.visibility import compute_elevation_deg
from src.paper_cache import attach_cache
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-dir",type=Path,default=Path("data/paper50"))
parser.add_argument("--cache",type=Path,default=None)
parser.add_argument("--report-dir",type=Path,default=Path("data/reruns/verification"))
args=parser.parse_args()
OUT=args.results_dir
CACHE=args.cache or OUT/"topology_cache.json"
REPORT=args.report_dir
REPORT.mkdir(parents=True,exist_ok=True)
METHODS=["proposed_coarse","proposed_exact","B1","B2","B3"]
summary=[]
for name in ["full_matlab"]:
    path=OUT/f"{name}_results.json"
    data=json.loads(path.read_text(encoding="utf-8"))
    cfg=data["config"]
    assert data["complete"] and len(data["records"])==75
    assert cfg["num_slices"]==5 and cfg["users_per_slice"]==10 and cfg["num_epochs"]==15
    assert all(r["validated_feasible"] for r in data["records"])
    assert data["topology_sha256"]==hashlib.sha256(CACHE.read_bytes()).hexdigest()
    gen=InstanceGeneratorMatlab(cfg,cfg["random_seed_base"],config_path=f"config/{name}.json")
    sfcs=gen.service_function_chains(); risk=gen.risk_parameters(sfcs)
    attach_cache(gen,f"config/{name}.json",CACHE,cfg)
    pl=json.loads((OUT/f"{name}_results_placements.json").read_text(encoding="utf-8"))
    assert pl["complete"] and len(pl["records"])==75
    records={(r["epoch"],r["method"]):r for r in data["records"]}
    placements={(p["epoch"],p["method"]):p for p in pl["records"]}
    expected={(e,m) for e in range(15) for m in METHODS}
    assert set(records)==set(placements)==expected
    prev={m:None for m in METHODS}
    total=0; margins=[]; delays=[]; coverage=[]
    for epoch in range(15):
        topo=gen.topology_snapshot(epoch); instances=gen.vnf_instances(topo); ctx=RoutingContext.build(sfcs,topo,cfg)
        coverage.append({"epoch":epoch,"visible_by_slice":[len(ctx.visible[(c.slice_id,c.user_ids[0])]) for c in sfcs],
                         "directed_isl_count":sum(len(set(topo.neighbors_of(i))-{i}) for i in range(topo.num_satellites)),
                         "reachable_pairs":len(ctx.paths),"min_altitude_km":min(p[2] for p in topo.sat_positions.values()),"max_altitude_km":max(p[2] for p in topo.sat_positions.values())})
        for m in METHODS:
            r=records[(epoch,m)]; p=placements[(epoch,m)]
            a={(row["slice_id"],row["user_id"],row["f_pos"],row["f_type"]):(row["inst_id"],row["satellite"]) for row in p["assignments"]}
            assert len(a)==len(p["assignments"])
            assert validate(a,sfcs,topo,instances,ctx)[0],(name,epoch,m)
            s=rebuild(a,topo,instances)
            prep=run_preprocessing(prev[m],topo,sfcs,risk,instances,cfg,ctx)
            ex=compute_risk_exact(s,sfcs,risk,instances); lb,ub=compute_risk_bounds(s,sfcs,risk)
            cpu,pct,active=compute_cap_use(s,topo,instances)
            mig,avoid,mc=compute_migrations(s,prev[m],prep,risk)
            for k,v in [("risk_ex",ex),("risk_lb",lb),("risk_ub",ub),("cap_use",cpu),("cap_use_pct",pct),("n_migrations",mig),("n_avoidable_mig",avoid),("mig_cost",mc)]:
                assert math.isclose(v,r[k],abs_tol=1e-6,rel_tol=1e-8),(name,epoch,m,k,v,r[k])
            flows=Counter()
            for c in sfcs:
                for u in c.user_ids:
                    d,loads=chain_details(a,c,u,ctx,instances)
                    assert math.isfinite(d) and d<=c.e2e_budget_ms[u]+1e-7
                    flows.update(loads); margins.append(c.e2e_budget_ms[u]-d);delays.append(d)
            assert r["delay_compliance_pct"]==100
            assert lb<=ex+1e-7 and ex<=ub+1e-7
            assert max(flows.values(),default=0)==r["max_isl_load"]
            assert max(flows.values(),default=0)<=cfg["isl_max_flows"]
            prev[m]=s; total+=1
    print(name,"revalidated placements",total,"max delay",max(delays),"minimum delay margin",min(margins))
    gen.close()
    with (REPORT/f"{name}_coverage.json").open("w",encoding="utf-8") as f: json.dump(coverage,f,indent=2)
    for m in METHODS:
        rr=[r for r in data["records"] if r["method"]==m]
        mm=lambda k:stats.mean(r[k] for r in rr)
        row={"scenario":name,"users":cfg["users_per_slice"]*cfg["num_slices"],"method":m,
             "records":len(rr),"validated":sum(r["validated_feasible"] for r in rr),
             "deadline_met":sum(r["within_epoch_budget"] for r in rr)}
        for k in ("risk_ex","risk_lb","risk_ub","cap_use_pct","active_sat_util_pct","peak_sat_util_pct","n_avoidable_mig","n_migrations","mig_cost","solve_time_s","sa_time_s","total_time_s","delay_compliance_pct","max_isl_load"):
            row["mean_"+k]=mm(k)
        row["max_total_time_s"]=max(r["total_time_s"] for r in rr)
        row["max_isl_load"]=max(r["max_isl_load"] for r in rr)
        summary.append(row)
with (REPORT/"evaluation_summary.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print("Verified",sum(r["validated"] for r in summary),"placements; summary CSV saved.")
