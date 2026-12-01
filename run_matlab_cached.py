"""Run independent method histories using a verified MATLAB snapshot cache.
Run from repository root. Resume by increasing --end. Existing checkpoints
are kept, and complete results only are merged after all lanes finish.
"""
import argparse, concurrent.futures, hashlib, json, os, time, traceback
from pathlib import Path
from src.instance_generator_matlab import InstanceGeneratorMatlab, load_config
from src.routing import RoutingContext, validate
from src.preprocessing import run_preprocessing
from src.sa import run_sa
from src.milp import solve_epoch
from src.baselines import solve_b3
from src.experiment import _result_to_record
from src.placement_logger import serialize_placement
from src.types import PlacementState
from src.paper_cache import attach_cache

METHODS = ["proposed_coarse", "proposed_exact", "B1", "B2", "B3"]
PAPER_CACHE = Path("data/paper50/topology_cache.json")
DEFAULT_OUT = Path("data/reruns/paper50")

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def lane(job):
    cfg_path, method, end, cache, output = job
    cache, output = Path(cache), Path(output)
    checkpoint = output / "checkpoints"
    cfg = load_config(cfg_path)
    scenario = cfg["scenario_id"]
    seed = cfg["random_seed_base"]
    out = checkpoint / f"{scenario}_{method}.json"
    cache_sha = sha(cache)
    config_sha = sha(Path(cfg_path))
    # Checkpoint fingerprint includes implementation, preventing mixed runs.
    code_sha = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path("src").glob("*.py"))) + Path(__file__).read_bytes() + Path("matlab_topology_bridge.py").read_bytes()).hexdigest()
    state = {"scenario_id":scenario,"method":method,"config_sha256":config_sha,"topology_sha256":cache_sha,"code_sha256":code_sha,"records":[],"placements":[],"previous_assignment":None}
    if out.exists():
        prior = json.loads(out.read_text(encoding="utf-8"))
        if any(prior[k] != state[k] for k in ("config_sha256","topology_sha256","code_sha256")):
            raise RuntimeError(f"Checkpoint fingerprint mismatch: {out}")
        state = prior
    gen = InstanceGeneratorMatlab(cfg, seed, config_path=cfg_path)
    sfcs = gen.service_function_chains()
    risk = gen.risk_parameters(sfcs)
    attach_cache(gen, cfg_path, cache, cfg)
    prev = None
    if state["previous_assignment"] is not None:
        prev = PlacementState(assignment={tuple(k):tuple(v) for k,v in state["previous_assignment"]})
    for epoch in range(min(end,cfg["num_epochs"])):
        start = time.perf_counter()
        topo = gen.topology_snapshot(epoch)
        instances = gen.vnf_instances(topo)
        if epoch < len(state["records"]):
            continue  # reproduce deterministic VNF RNG sequence before resuming
        ctx = RoutingContext.build(sfcs,topo,cfg)
        shared = time.perf_counter()-start
        prep = run_preprocessing(prev,topo,sfcs,risk,instances,cfg,ctx)
        prep_time = time.perf_counter()-start
        sa_time=0.
        try:
            if method.startswith("proposed"):
                candidate,sa_time = run_sa(sfcs,topo,instances,risk,prep,cfg,seed+epoch,prev_placement=prev,context=ctx,exact=method=="proposed_exact")
                result = solve_epoch(sfcs,topo,instances,risk,prep,prev,cfg,warmstart=candidate,method=method,context=ctx)
            elif method=="B3":
                result = solve_b3(sfcs,topo,instances,risk,prep,prev,cfg,seed+epoch,context=ctx)
            else:
                result = solve_epoch(sfcs,topo,instances,risk,prep,prev,cfg,method=method,context=ctx)
            result.sa_time_s=sa_time
            result.epoch=epoch
            valid=result.status in {"optimal","feasible","heuristic"}
            if valid:
                ok,reason=validate(result.placement.assignment,sfcs,topo,instances,ctx)
                if not ok:
                    raise RuntimeError("Independent validation failed: "+str(reason))
            rec=_result_to_record(result,scenario,0)
            rec["preprocessing_time_s"]=prep_time
            rec["total_time_s"]=time.perf_counter()-start
            rec["validated_feasible"]=valid
            rec["within_epoch_budget"]=valid and rec["total_time_s"]<=cfg.get("epoch_duration_s",60)
            if valid:
                state["placements"].append(serialize_placement(result.placement,sfcs,topo,instances,method,0,epoch,scenario))
            prev=result.placement if valid else None
        except Exception as exc:
            rec={"scenario_id":scenario,"method":method,"instance_id":0,"epoch":epoch,"status":"error","validated_feasible":False,"within_epoch_budget":False,"total_time_s":time.perf_counter()-start,"error":repr(exc),"traceback":traceback.format_exc()}
            prev=None
        state["records"].append(rec)
        state["previous_assignment"]=[[list(k),list(v)] for k,v in prev.assignment.items()] if prev else None
        save(out,state)
        print(f"{scenario} {method} epoch {epoch:02d}: {rec['status']}, {rec.get('total_time_s',0):.2f}s",flush=True)
    gen.close()
    return scenario,method,len(state["records"])

def merge(configs, cache, output):
    checkpoint = output / "checkpoints"
    for cfg_path in configs:
        cfg=load_config(cfg_path)
        scenario=cfg["scenario_id"]
        records=[]; placements=[]; lengths={}
        methods=METHODS if cfg.get("run_exact_model") else [m for m in METHODS if m!="proposed_exact"]
        for m in methods:
            p=checkpoint/f"{scenario}_{m}.json"
            if not p.exists():
                lengths[m]=0
                continue
            data=json.loads(p.read_text(encoding="utf-8"))
            lengths[m]=len(data["records"]);records+=data["records"];placements+=data["placements"]
        complete=all(v==cfg["num_epochs"] for v in lengths.values())
        tag="results" if complete else "partial_results"
        payload={"model_version":"full_fixed_path_v1","scenario_id":scenario,"config":cfg,"n_instances":1,"topology_sha256":sha(cache),"execution":"independent method lanes; concurrent runtime is not isolated benchmark timing","complete":complete,"method_epoch_counts":lengths,"records":sorted(records,key=lambda r:(r["epoch"],methods.index(r["method"])))}
        save(output/f"{scenario}_{tag}.json",payload)
        save(output/f"{scenario}_{tag}_placements.json",{"scenario_id":scenario,"complete":complete,"records":placements})
        print(scenario, lengths, "COMPLETE" if complete else "PARTIAL", flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--configs",nargs="+",default=["config/full_matlab.json"])
    parser.add_argument("--cache",type=Path,default=PAPER_CACHE)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--end",type=int,default=15)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if args.output_dir.resolve().is_relative_to(Path("data/paper50").resolve()):
        parser.error("Use a separate rerun directory; the recorded evaluation is preserved")
    jobs=[]
    for p in args.configs:
        c=load_config(p)
        for m in METHODS:
            if m!="proposed_exact" or c.get("run_exact_model"):
                jobs.append((p,m,args.end,str(args.cache),str(args.output_dir)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(lane,j) for j in jobs]
        for f in concurrent.futures.as_completed(futures):
            print("lane",f.result(),flush=True)
    merge(args.configs,args.cache,args.output_dir)

if __name__=="__main__":
    main()
