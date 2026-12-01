import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from src.paper_cache import attach_cache
from matlab_topology_bridge import MatlabTopologyBridge

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"config/full_matlab.json"
CACHE=ROOT/"data/paper50/topology_cache.json"

class PaperCacheTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(CONFIG.read_text(encoding="utf-8"))
    def test_complete_cache_no_matlab(self):
        gen=SimpleNamespace()
        bridge=attach_cache(gen, CONFIG, CACHE, self.cfg)
        self.assertIs(gen._bridge, bridge)
        self.assertIsNone(bridge._engine)
        self.assertEqual(len(bridge._cache),15)
        with self.assertRaises(RuntimeError):
            bridge.get_topology(15)
    def test_missing_epoch_fails(self):
        cache=json.loads(CACHE.read_text(encoding="utf-8"))
        del cache["14"]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"missing.json"
            p.write_text(json.dumps(cache))
            with self.assertRaises(RuntimeError):
                attach_cache(SimpleNamespace(),CONFIG,p,self.cfg)
    def test_invalid_altitude_fails(self):
        cache=json.loads(CACHE.read_text(encoding="utf-8"))
        cache["0"]["sat_positions"]["0"][2]=-100
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.json"
            p.write_text(json.dumps(cache))
            with self.assertRaises(RuntimeError):
                attach_cache(SimpleNamespace(),CONFIG,p,self.cfg)
    def test_missing_cache_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                attach_cache(SimpleNamespace(),CONFIG,Path(tmp)/"missing.json",self.cfg)

if __name__=="__main__":
    unittest.main()
