"""Expansion counts of the submitted AStarSolver and DijkstraSolver on the ten
ECS32A closures under the four certificates of tight_certificate_ecs32a.py.
Optimal values are checked against Dijkstra and reopen counts against zero.

Camera-ready reanalysis (December 2026). Uses only frozen artifacts: the oracle
checkpoint, the prerequisite DAG, the ten manifest targets, and the submitted
solvers. Nothing is retrained and no new instances are generated.

Run from the repository root:
    python experiments/camera_ready_reanalysis/astar_expansions_ecs32a.py
Outputs are written to results/camera_ready_reanalysis/.
"""
import sys, json
from pathlib import Path
import networkx as nx
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from experiments.common.frozen_oracle import FrozenMonotonicOracle
from experiments.common.manifest import load_dag
from src.planner_engine.solver_comparison import AStarSolver, DijkstraSolver

oracle = FrozenMonotonicOracle.from_artifacts(ROOT/"data/processed/oracle_ckpt.pt", ROOT/"data/ecs32a_dag_required_full_v1.json")
nodes, edges = load_dag(ROOT/"data/ecs32a_dag_required_full_v1.json")
G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges); V61 = frozenset(nodes)
man = json.load(open(ROOT/"experiments/common/manifest.json")); T = man["base_cost"]
print("target  N   Dijk  A*loose A*int61 A*intQ A*tight  Rprune(tight)")
tot = {}
for t in man["targets"]:
    Q = frozenset(nx.ancestors(G, t)) | {t}; GQ = G.subgraph(Q).copy()
    desc = {v: frozenset(nx.descendants(GQ, v)) for v in Q}
    certs = {"loose": {v: 1.0 for v in Q},
             "int61": {v: oracle.success_prob(v, V61 - {v}) for v in Q},
             "intQ":  {v: oracle.success_prob(v, Q - {v}) for v in Q},
             "tight": {v: oracle.success_prob(v, Q - ({v} | desc[v])) for v in Q}}
    base = {v: T for v in Q}
    dj = DijkstraSolver(oracle, GQ, Q, frozenset(), certs["loose"], base).solve(set(), set(Q))
    res = {}
    for k, pb in certs.items():
        r = AStarSolver(oracle, GQ, Q, frozenset(), pb, base).solve(set(), set(Q))
        assert abs(r.optimal_cost - dj.optimal_cost) <= 1e-9 * dj.optimal_cost
        assert r.metrics.reopens == 0
        res[k] = r.metrics.expanded_states
    tot[t] = (dj.metrics.expanded_states, res)
    print(f"{t:>4} {dj.metrics.expanded_states:>5} {dj.metrics.expanded_states:>6} {res['loose']:>7} {res['int61']:>7} {res['intQ']:>6} {res['tight']:>7}   {dj.metrics.expanded_states/res['tight']:.2f}")
OUT = ROOT / "results" / "camera_ready_reanalysis"; OUT.mkdir(parents=True, exist_ok=True)
json.dump(tot, open(OUT / "astar_expansions_by_certificate.json", "w"), indent=1)
