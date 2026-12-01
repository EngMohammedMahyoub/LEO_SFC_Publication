import unittest
from src.types import TopologySnapshot,SFC,RiskParameters,VNFInstance,PlacementState
from src.routing import RoutingContext, shortest_paths, validate, rebuild
from src.preprocessing import run_preprocessing
from src.milp import solve_epoch
from src.metrics import compute_risk_exact,compute_risk_bounds,compute_delay_compliance,compute_isl_load
from src.sa import run_sa
from src.baselines import solve_b3

class FullModelTests(unittest.TestCase):
    def setUp(self):
        self.topo=TopologySnapshot(0,3,{0:[1],1:[0,2],2:[1]},
            {(0,1):2.,(1,0):2.,(1,2):3.,(2,1):3.},{0:100.,1:100.,2:100.})
        self.sfcs=[SFC(0,["A","B"],[0],{0:10.},1.)]
        self.instances={("A",0,0):VNFInstance("A",0,0,1.,1.,1.),
                        ("B",0,2):VNFInstance("B",0,2,1.,1.,1.)}
        self.risk=RiskParameters({"A":1.,"B":1.},{0:1.,1:1.},{(0,1):1.},{"A":1.,"B":1.})
        self.cfg={"isl_max_flows":1,"time_limit_s":10,"time_limit_exact_s":10,"mip_gap":0,
                  "sa_iterations":10,"omega_cap":.3,"omega_risk":.5,"omega_mig":.2}
    def solve(self, sfcs=None, instances=None, config=None, previous=None, method="proposed_coarse"):
        sfcs=sfcs or self.sfcs; instances=instances or self.instances; config=config or self.cfg
        ctx=RoutingContext.build(sfcs,self.topo,config)
        prep=run_preprocessing(previous,self.topo,sfcs,self.risk,instances,config,ctx)
        return solve_epoch(sfcs,self.topo,instances,self.risk,prep,previous,config,method=method,context=ctx)
    def test_multihop_feasible(self):
        r=self.solve()
        self.assertEqual(r.status,"optimal")
        self.assertEqual(r.max_isl_load,1)
        self.assertEqual(r.n_active_isl_links,2)
        self.assertEqual(compute_isl_load(r.placement,self.sfcs,self.topo),(1,1.,2))
        self.assertEqual(compute_delay_compliance(r.placement,self.sfcs,self.topo,self.instances),(100.,0.))
    def test_delay_infeasible(self):
        self.sfcs[0].e2e_budget_ms[0]=6.
        self.assertEqual(self.solve().status,"infeasible")
    def test_physical_capacity(self):
        self.sfcs[0].user_ids=[0,1]
        self.sfcs[0].e2e_budget_ms={0:10.,1:10.}
        self.assertEqual(self.solve().status,"infeasible")
    def test_disconnected(self):
        self.topo.isl_neighbors={0:[1],1:[0],2:[]}
        self.assertNotIn((0,2),shortest_paths(self.topo))
        self.assertEqual(self.solve().status,"infeasible")
    def test_no_visibility(self):
        self.topo.sat_positions={s:(0.,180.,550.) for s in range(3)}
        self.assertEqual(self.solve().status,"infeasible")
    def test_repeated_function_dedup(self):
        sfcs=[SFC(0,["A","A"],[0],{0:10.},1.),SFC(1,["A"],[0],{0:10.},1.)]
        instances={("A",0,0):self.instances[("A",0,0)]}
        for method in ("proposed_coarse","proposed_exact"):
            r=self.solve(sfcs,instances,method=method)
            self.assertEqual(r.status,"optimal")
            self.assertEqual((r.risk_lb,r.risk_ex,r.risk_ub),(1.,1.,1.))
            self.assertAlmostEqual(r.obj_value,.3*4./300+.5)
    def test_hard_isolation_zero_weight(self):
        sfcs=[SFC(0,["A"],[0],{0:10.},1.),SFC(1,["A"],[0],{0:10.},1.)]
        self.risk.policy_phi[(0,1)]=0.
        instances={("A",0,0):self.instances[("A",0,0)]}
        cfg=dict(self.cfg,prohibited_slice_pairs=[[0,1]])
        self.assertEqual(self.solve(sfcs,instances,cfg).status,"infeasible")
    def test_sa_and_greedy_validated(self):
        ctx=RoutingContext.build(self.sfcs,self.topo,self.cfg)
        prep=run_preprocessing(None,self.topo,self.sfcs,self.risk,self.instances,self.cfg,ctx)
        state,_=run_sa(self.sfcs,self.topo,self.instances,self.risk,prep,self.cfg,42,context=ctx)
        self.assertTrue(validate(state.assignment,self.sfcs,self.topo,self.instances,ctx)[0])
        r=solve_b3(self.sfcs,self.topo,self.instances,self.risk,prep,None,self.cfg,context=ctx)
        self.assertEqual(r.status,"heuristic")
        self.assertEqual(r.delay_compliance_pct,100.)
    def test_retention_uses_current_load(self):
        old=self.solve().placement
        self.topo.cpu_capacity[0]=1.5
        prep=run_preprocessing(old,self.topo,self.sfcs,self.risk,self.instances,self.cfg)
        self.assertFalse(prep.pi[(0,0,0,"A")])
        self.assertTrue(prep.pi[(0,0,1,"B")])
    def test_incomplete_assignment_rejected(self):
        ctx=RoutingContext.build(self.sfcs,self.topo,self.cfg)
        self.assertFalse(validate({},self.sfcs,self.topo,self.instances,ctx)[0])

if __name__=="__main__":
    unittest.main()
