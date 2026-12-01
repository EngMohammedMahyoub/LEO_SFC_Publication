"""Generate a fresh 50-user MATLAB topology cache in a separate directory."""
import argparse
from pathlib import Path
from matlab_topology_bridge import MatlabTopologyBridge
from src.instance_generator_matlab import load_config

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="config/full_matlab.json")
    p.add_argument("--output",type=Path,default=Path("data/reruns/paper50/topology_cache.json"))
    args=p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new path to preserve the previous snapshots.")
    cfg=load_config(args.config)
    with MatlabTopologyBridge(args.config,cache_file="") as bridge:
        bridge.precompute_all_epochs(cfg["num_epochs"])
        for epoch in range(cfg["num_epochs"]):
            topo=bridge.get_topology(epoch)
            if len(topo.sat_positions)!=cfg["num_satellites"] or any(not (cfg["orbit_altitude_km"]-10 <= v[2] <= cfg["orbit_altitude_km"]+30) for v in topo.sat_positions.values()):
                raise RuntimeError("Invalid MATLAB orbit geometry")
        bridge.save_cache(str(args.output))
