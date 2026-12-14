# Camera-ready reanalysis

These scripts reproduce the numbers in Section 6 of the published paper that were
computed after submission. They read only frozen artifacts (the oracle checkpoint,
the prerequisite DAG, the ten manifest targets) and call the submitted solvers.
Nothing is retrained and no new instances are generated.

| Script | Output | What it supports in the paper |
|---|---|---|
| `tight_certificate_ecs32a.py` | `tight_certificate_targets.csv`, `tight_certificate_per_concept.csv` | Heuristic slack under each certificate (2.5%-3.2% at the initial state for the 61-concept certificate used in the submitted runs; at most 0.043% at every reachable state for the tightest certificate) and the bound `sum_v Delta_v / L <= 0.14%` |
| `astar_expansions_ecs32a.py` | `astar_expansions_by_certificate.json` | A* expands fewer states than Dijkstra on eight of ten closures under the tightest certificate (1.1x-2.0x), with zero reopenings and identical optimal values |
| `oracle_structure_ecs32a.py` | `oracle_structure.json` | Planning-time oracle form `p(v,s) = sigmoid(A_v + kappa * sum_{u in s} c_u)`, `kappa = 0.0010`, total logit shift at most 0.053; eight of ten closures residual-cyclic; 65 of 117 concept occurrences with a single feasible state |

Run each script from the repository root. Outputs go to
`results/camera_ready_reanalysis/`. Runtime is a few seconds on CPU.

The four certificates compared are `loose` (`p_bar = 1`), `int61`
(`p(v, V61 \ {v})`, queried over all 61 course concepts), `intQ`
(`p(v, Q \ {v})`, queried inside the closure), and `tight`
(`p(v, Q \ ({v} U desc(v)))`, the exact maximum over feasible states).
