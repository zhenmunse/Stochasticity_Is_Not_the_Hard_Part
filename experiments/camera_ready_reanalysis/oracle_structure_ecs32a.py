"""Structure of the frozen planning oracle on the ten ECS32A closures.

Camera-ready reanalysis (December 2026). Uses only frozen artifacts: the oracle
checkpoint, the prerequisite DAG, and the ten manifest targets. Nothing is
retrained and no new instances are generated.

The script checks four statements made in the camera-ready paper:
  1. At planning time (zero history features) the oracle has the explicit form
         p(v, s) = sigmoid(A_v + kappa * sum_{u in s} c_u),   c_u > 0,
     so it is monotone on every subset of concepts and is a nonnegative
     pairwise-transfer oracle whose weights depend only on the source concept.
  2. The learned kappa and the total logit shift from mastering every other concept.
  3. Which closures have an acyclic residual joint graph D_R^+.
  4. How many concept occurrences across the closures have a single feasible state
     (Delta_v = 0 for any oracle).

Run from the repository root:
    python experiments/camera_ready_reanalysis/oracle_structure_ecs32a.py
Outputs are written to results/camera_ready_reanalysis/.
"""
import sys, json, random
from pathlib import Path

import networkx as nx
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common.frozen_oracle import FrozenMonotonicOracle
from experiments.common.manifest import load_dag

OUT = ROOT / "results" / "camera_ready_reanalysis"
OUT.mkdir(parents=True, exist_ok=True)

oracle = FrozenMonotonicOracle.from_artifacts(
    ROOT / "data/processed/oracle_ckpt.pt", ROOT / "data/ecs32a_dag_required_full_v1.json"
)
nodes, edges = load_dag(ROOT / "data/ecs32a_dag_required_full_v1.json")
G = nx.DiGraph()
G.add_nodes_from(nodes)
G.add_edges_from(edges)
manifest = json.load(open(ROOT / "experiments/common/manifest.json"))
idx = oracle.node_id_to_idx

# ---- 1-2. explicit form: recover kappa and c_u from the checkpoint
model = oracle.model
with torch.no_grad():
    x = oracle.x_zero.unsqueeze(0)
    h = model.node_emb.weight.unsqueeze(0) + model.score_proj(x)
    z = torch.matmul(model._get_adj_norm(oracle.edge_index), model.gnn.lin(h))
    if model.gnn.bias is not None:
        z = z + model.gnn.bias
    c = F.softplus(torch.relu(z)).mean(-1).squeeze(0)
    kappa = model.prereq_weight.abs().item()

logit0 = {v: torch.logit(torch.tensor(oracle.success_prob(v, frozenset()), dtype=torch.float64)).item() for v in nodes}
rng = random.Random(0)
max_err = 0.0
for _ in range(500):
    v = rng.choice(nodes)
    s = frozenset(rng.sample([u for u in nodes if u != v], rng.randint(0, 40)))
    pred = torch.sigmoid(torch.tensor(logit0[v] + kappa * sum(c[idx[u]].item() for u in s), dtype=torch.float64)).item()
    max_err = max(max_err, abs(pred - oracle.success_prob(v, s)))

shift = (kappa * c)
summary = {
    "kappa": kappa,
    "c_u_min": c.min().item(),
    "c_u_max": c.max().item(),
    "logit_shift_per_concept_min": shift.min().item(),
    "logit_shift_per_concept_max": shift.max().item(),
    "logit_shift_all_other_concepts_max": max((shift.sum() - shift[idx[v]]).item() for v in nodes),
    "pairwise_form_max_abs_error_500_random_queries": max_err,
}

# ---- 3-4. residual joint graph and feasible-state counts per closure
rows = []
single_state, concepts = set(), set()
for t in manifest["targets"]:
    Q = frozenset(nx.ancestors(G, t)) | {t}
    GQ = G.subgraph(Q)
    TC = nx.transitive_closure_dag(GQ)
    # every c_u > 0, so E_H^R is all ordered pairs; drop hard-contradictory ones (v precedes u)
    soft = [(u, v) for u in Q for v in Q if u != v and not TC.has_edge(v, u)]
    D = nx.DiGraph()
    D.add_nodes_from(Q)
    D.add_edges_from(GQ.edges())
    D.add_edges_from(soft)
    B = nx.Graph()
    left = [("L", v) for v in Q]
    B.add_nodes_from(left)
    B.add_nodes_from(("R", v) for v in Q)
    B.add_edges_from((("L", u), ("R", v)) for u, v in TC.edges())
    width = len(Q) - len(nx.bipartite.maximum_matching(B, top_nodes=left)) // 2
    n_single = 0
    for v in Q:
        anc = frozenset(nx.ancestors(GQ, v))
        smax = Q - ({v} | frozenset(nx.descendants(GQ, v)))
        concepts.add(v)
        if anc == smax:
            n_single += 1
            single_state.add(v)
    rows.append(dict(target=t, m=len(Q), width=width, soft_edges=len(soft),
                     residual_acyclic=nx.is_directed_acyclic_graph(D), single_feasible_state=n_single))
    print(rows[-1])

summary["closures_residual_cyclic"] = sum(not r["residual_acyclic"] for r in rows)
summary["closure_concepts"] = len(concepts)
# a concept counts as single-state only if it has one feasible state in every closure containing it
multi = set()
for t in manifest["targets"]:
    Q = frozenset(nx.ancestors(G, t)) | {t}
    GQ = G.subgraph(Q)
    for v in Q:
        if frozenset(nx.ancestors(GQ, v)) != Q - ({v} | frozenset(nx.descendants(GQ, v))):
            multi.add(v)
summary["closure_concepts_with_single_feasible_state_in_every_closure"] = len(concepts - multi)
summary["concept_occurrences"] = sum(r["m"] for r in rows)
summary["concept_occurrences_with_single_feasible_state"] = sum(r["single_feasible_state"] for r in rows)
summary["closures"] = rows
json.dump(summary, open(OUT / "oracle_structure.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "closures"}, indent=1))
