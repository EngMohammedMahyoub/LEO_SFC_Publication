"""Strict cached-orbit loader for reproducible MATLAB-based evaluations."""
import math
from pathlib import Path
from matlab_topology_bridge import MatlabTopologyBridge

def attach_cache(gen, config_path, cache_path, config):
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    bridge = MatlabTopologyBridge(str(config_path), mode="cache", cache_file="")
    bridge.load_cache(str(path))
    expected = set(range(config["num_epochs"]))
    if not expected.issubset(bridge._cache):
        raise RuntimeError("Required MATLAB epochs missing from cache")
    for epoch in expected:
        topo = bridge.get_topology(epoch)
        if topo.num_satellites != config["num_satellites"] or len(topo.sat_positions) != topo.num_satellites:
            raise RuntimeError(f"Invalid satellite count/positions at epoch {epoch}")
        for lat, lon, alt in topo.sat_positions.values():
            if not all(math.isfinite(v) for v in (lat, lon, alt)) or abs(lat)>90 or abs(lon)>180 or not (config["orbit_altitude_km"]-10 <= alt <= config["orbit_altitude_km"]+30):
                raise RuntimeError(f"Invalid satellite coordinates at epoch {epoch}")
    gen._bridge = bridge
    return bridge
