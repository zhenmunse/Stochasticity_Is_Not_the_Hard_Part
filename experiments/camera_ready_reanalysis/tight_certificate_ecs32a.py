"""Tightest-certificate slack and sequencing-value bound on the ten ECS32A closures.

For each manifest target the script enumerates every reachable mastery state of
the closure, solves the collapsed problem by dynamic programming, and evaluates
the sum heuristic under four certificates for p_bar_v:
    loose : 1
    int61 : p(v, V61 \\ {{v}})   queried over all 61 course concepts (the certificate
                               used in the submitted runs)
    intQ  : p(v, Q \\ {{v}})     queried inside the closure Q
    tight : p(v, Q \\ ({{v}} U desc(v)))   the exact maximum over feasible states
It reports J*, h_sum(s0), the per-state slack (J*(s) - h(s)) / J*(s), the bound
sum_v Delta_v, and the number of states with f < J* and f = J*.

Camera-ready reanalysis (December 2026). Uses only frozen artifacts: the oracle
checkpoint, the prerequisite DAG, the ten manifest targets, and the submitted
solvers. Nothing is retrained and no new instances are generated.

Run from the repository root:
    python experiments/camera_ready_reanalysis/tight_certificate_ecs32a.py
Outputs are written to results/camera_ready_reanalysis/.
"""
import sys, json, pickle, itertools, math
from pathlib import Path
from collections import defaultdict
import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common.frozen_oracle import FrozenMonotonicOracle
from experiments.common.manifest import load_dag

OUT = ROOT / "results" / "camera_ready_reanalysis"; OUT.mkdir(parents=True, exist_ok=True)

oracle = FrozenMonotonicOracle.from_artifacts(ROOT / "data/processed/oracle_ckpt.pt",
                                              ROOT / "data/ecs32a_dag_required_full_v1.json")
nodes, edges = load_dag(ROOT / "data/ecs32a_dag_required_full_v1.json")
G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges)
assert nx.is_directed_acyclic_graph(G)
V61 = frozenset(nodes)
manifest = json.load(open(ROOT / "experiments/common/manifest.json"))
targets = manifest["targets"]; T = manifest["base_cost"]

def p(v, s): return oracle.success_prob(v, frozenset(s))
def c(v, s): return T / p(v, s)

def ideals(GQ, Q):
    """All order ideals of the poset G[Q] (reachable from ∅)."""
    anc = {v: frozenset(nx.ancestors(GQ, v)) for v in Q}
    seen = {frozenset()}; frontier = [frozenset()]
    while frontier:
        s = frontier.pop()
        for v in Q - s:
            if anc[v] <= s:
                t = s | {v}
                if t not in seen: seen.add(t); frontier.append(t)
    return seen, anc

rows = []; perstate_rows = []; delta_rows = []
for t in targets:
    Q = frozenset(nx.ancestors(G, t)) | {t}
    GQ = G.subgraph(Q).copy()
    S, anc = ideals(GQ, Q)
    desc = {v: frozenset(nx.descendants(GQ, v)) for v in Q}
    # DP for J*(s) (reverse cardinality)
    J = {Q: 0.0}
    for s in sorted(S, key=len, reverse=True):
        if s == Q: continue
        J[s] = min(c(v, s) + J[s | {v}] for v in Q - s if anc[v] <= s)
    Jstar = J[frozenset()]
    # certificates
    pbar = {
        "loose": {v: 1.0 for v in Q},
        "int61": {v: p(v, V61 - {v}) for v in Q},
        "intQ":  {v: p(v, Q - {v}) for v in Q},
        "tight": {v: p(v, Q - ({v} | desc[v])) for v in Q},
    }
    def h(mode, s): return sum(T / pbar[mode][v] for v in Q - s)
    # Δ_v via Lemma 2
    smin = {v: anc[v] for v in Q}                 # s0 = ∅
    smax = {v: Q - ({v} | desc[v]) for v in Q}
    pmin = {v: p(v, smin[v]) for v in Q}; pmax = {v: p(v, smax[v]) for v in Q}
    # sanity: pmax must equal tight certificate; and monotone check over all ideals in F_v
    for v in Q:
        assert abs(pmax[v] - pbar["tight"][v]) < 1e-12
        Fv = [s for s in S if v not in s and anc[v] <= s]
        ps = [p(v, s) for s in Fv]
        assert min(ps) >= pmin[v] - 1e-12 and max(ps) <= pmax[v] + 1e-12, (t, v)
    Delta = {v: T / pmin[v] - T / pmax[v] for v in Q}
    BD = sum(Delta.values())
    L = h("tight", frozenset())
    # per-state slack and f-value classification (g*(s) = optimal cost to reach s from ∅)
    gstar = {frozenset(): 0.0}
    for s in sorted(S, key=len):
        if s == frozenset(): continue
        gstar[s] = min(gstar[s - {v}] + c(v, s - {v}) for v in s if anc[v] <= s - {v} and (s - {v}) in gstar)
    for mode in pbar:
        below = sum(1 for s in S if s != Q and gstar[s] + h(mode, s) < Jstar - 1e-9)
        tie   = sum(1 for s in S if s != Q and abs(gstar[s] + h(mode, s) - Jstar) <= 1e-9)
        rho = [(J[s] - h(mode, s)) / J[s] for s in S if s != Q]
        rows.append(dict(target=t, m=len(Q), ideals=len(S), Jstar=Jstar, mode=mode,
                         h_s0=h(mode, frozenset()), rho_s0=(Jstar - h(mode, frozenset())) / Jstar,
                         rho_min=min(rho), rho_mean=sum(rho) / len(rho), rho_max=max(rho),
                         f_below_Jstar=below, f_tie_Jstar=tie, nonterminal=len(S) - 1,
                         BD=BD, BD_over_Jstar=BD / Jstar, BD_over_h=BD / h(mode, frozenset()),
                         approx_ratio_cert=1 + BD / h(mode, frozenset())))
    for v in sorted(Q):
        delta_rows.append(dict(target=t, v=v, pmin=pmin[v], pmax=pmax[v], Delta=Delta[v],
                               p_int61=pbar["int61"][v], p_intQ=pbar["intQ"][v], n_desc=len(desc[v])))
    print(f"target {t:>2} m={len(Q):>2} ideals={len(S):>2} J*={Jstar:10.4f} "
          f"ρ_int61={rows[-3]['rho_s0']*100:5.2f}% ρ_intQ={rows[-2]['rho_s0']*100:5.2f}% "
          f"ρ_tight={rows[-1]['rho_s0']*100:5.2f}% (min {rows[-1]['rho_min']*100:5.2f}%) "
          f"BΔ/J*={BD/Jstar*100:.4f}% BΔ/L={BD/L*100:.4f}% "
          f"f<J*: {rows[-1]['f_below_Jstar']} tie: {rows[-1]['f_tie_Jstar']} of {len(S)-1}")

import csv
with open(OUT / "tight_certificate_targets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(OUT / "tight_certificate_per_concept.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(delta_rows[0])); w.writeheader(); w.writerows(delta_rows)
print("oracle calls cached:", len(oracle._cache))
