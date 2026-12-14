# Stochasticity Is Not the Hard Part

Code and data for the AAAI-27 paper

> **Stochasticity Is Not the Hard Part: Reduction and Complexity in Instructional Sequencing over Prerequisite DAGs**
> Zonglin Han, Yichen Chen\*, Jiawen Jiang\*, Tongan Shi\*, and Kristian A. Stevens (\*equal contribution)
> *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)*, 2027.
> Extended version with proofs and full experimental details: [arXiv:2608.05455](https://arxiv.org/abs/2608.05455)

## Overview

This package contains the complete implementation and frozen artifacts used in
the paper. The experimental stack has four layers:

1. preprocessing and prerequisite-DAG construction;
2. frozen learner oracles and curriculum-sequencing planners;
3. deterministic, KT-derived, random, syllabus, and LLM baselines;
4. unified evaluation, statistical analysis, and provenance freezing.

The public evaluator uses a uniform per-attempt cost of 60 seconds. Canonical
scoring runs on CPU. CUDA is optional for model training and is not required to
verify the frozen results.

## Environment

- Python 3.10--3.12 (Python 3.12 is recommended);
- a fresh virtual environment;
- dependencies from `requirements.txt`;
- CPU execution for deterministic oracle evaluation.

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All stochastic pipelines use the frozen seeds and split identities recorded in
their configuration and manifest artifacts. Text line endings are fixed by
`.gitattributes` because provenance uses byte-level SHA-256 hashes.

## Artifact map

| Paper artifact | Location | Purpose |
|---|---|---|
| Core models and planners | `src/` | Oracle, preprocessing, exact DP, A*, LAO*, and comparison interfaces |
| Experiment runners | `experiments/` | Data preparation, training, condition runners, aggregation, and finalization |
| Shared protocol | `experiments/common/manifest.json` | Targets, closures, initial state, costs, and source-artifact identities |
| KT adapter | `experiments/kt/`, `data/kt_set/` | Canonical sessions, student split, and mastery-state construction |
| LLM protocol | `experiments/llm/` | Frozen prompts, mappings, parsing, validation, and provider-agnostic harness |
| Frozen models | `artifacts/bkt_set/`, `artifacts/dkt_set/`, `data/processed/oracle_ckpt.pt` | BKT-, DKT-, and monotonic-oracle checkpoints |
| Official condition outputs | `results/*_greedy/`, `results/*_lao/`, `results/random_frontier/`, `results/linear_syllabus_order/` | Standardized sequences and condition diagnostics |
| Solver analyses | `results/solver_comparison/`, `results/delta_analysis/`, `results/topology_diagnostics/`, `results/synthetic_scaling/`, `results/frustration_analysis/` | Exact-solver, topology, scaling, and trap-family experiments |
| LLM formal run | `results/llm/` | 800 terminal statuses, 799 provider responses, 792 valid sequences, and audit artifacts |
| Main paper Table 1 | `results/final/main_table.csv` | Fourteen-condition cost, regret, validity, and pipeline-yield summary |
| Supplementary per-target results | `results/final/per_target.csv` | Target-level mean costs and normalized regrets underlying the aggregate table |
| Supplementary paired analysis | `results/final/statistical_tests.csv` | Prespecified Full-versus-Zero paired tests, intervals, and effect sizes |
| Supplementary oracle validation | `results/final/oracle_metrics.csv` | Frozen-oracle validation and provenance metrics |
| Supplementary validity table | `results/final/validity_table.csv` | Planned runs, provider responses, valid runs, and failure-aware rates |
| Provenance root | `results/final/final_freeze_manifest.json` | Recursive hashes for code, data, checkpoints, LLM artifacts, sequences, and tables |
| Regression suite | `tests/` | Protocol, determinism, solver, aggregation, LLM, and hash-chain checks |
| Junyi diagnostic | `junyi_diag/` | Rebuild scripts and compact derived topology artifacts |
| Camera-ready reanalysis | `experiments/camera_ready_reanalysis/`, `results/camera_ready_reanalysis/` | Tightest-certificate slack, A* expansions by certificate, and frozen-oracle structure on the ten ECS32A closures |

## Verify the frozen results

The following command checks the public protocol, exact-solver consistency,
deterministic oracle behavior, all fourteen result conditions, the LLM terminal
contract, statistical calculations, and every file/collection hash declared by
the final freeze manifest:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

The freeze manifest records the original generation-source commit as an
upstream provenance identifier. This public redistribution intentionally
does not include the upstream Git history. The regression suite therefore
verifies the frozen numerical-core files directly; if the upstream commit
object happens to be available, it additionally checks the original ancestry
and committed bytes.

## Reproduce the experiment layers

The committed artifacts allow verification without retraining. A complete
rebuild can be performed in the following order:

```bash
python experiments/00_clean_raw_data.py
python experiments/01_preprocess.py
python experiments/02_train_oracle.py
python experiments/09_prepare_oracle_data.py

python experiments/kt/prepare_kt_data.py
python experiments/train_bkt_teacher.py
python experiments/build_bkt_distillation_data.py
python experiments/train_bkt_set_oracle.py
python experiments/train_dkt_teacher.py
python experiments/build_dkt_distillation_data.py
python experiments/train_dkt_set_oracle.py

python experiments/17_run_ariadne_greedy.py
python experiments/18_run_ariadne_lao.py
python experiments/11_run_frequency_greedy.py
python experiments/12_run_frequency_lao.py
python experiments/13_run_bkt_greedy.py
python experiments/14_run_bkt_set_lao.py
python experiments/15_run_dkt_set_greedy.py
python experiments/16_run_dkt_set_lao.py
python experiments/19_run_random_frontier.py
python experiments/19_summarize_random_frontier.py
python experiments/20_run_linear_syllabus_order.py

python experiments/item3_run_comparison.py
python experiments/item3_extended_experiments.py
python experiments/aggregate_results.py
python experiments/finalize_all_results.py
```

Despite its historical filename, `experiments/13_run_bkt_greedy.py` is the
formal **BKT-derived Set Oracle + Greedy** runner. It loads
`BKTSetOracle` from the approved frozen surrogate checkpoint and emits records
with method `bkt_set_greedy`; it is not the excluded history-dependent BKT
condition.

The formal LLM runner is provider-agnostic and supports selecting a model,
condition, target, repetition, and worker count:

```bash
python experiments/llm/run_llm.py --help
```

Formal LLM execution requires provider credentials supplied through environment
variables. No credentials are stored in this package. Re-running the formal
matrix may incur provider cost and need not reproduce byte-identical prose from
a hosted model; the complete frozen request, response, parsed, status, and
scored artifacts used in the paper are included.

## Data

The included ECS32A files are anonymized. They contain no names, email
addresses, or provider credentials. The canonical train/validation/test
identities are frozen in `data/kt_set/student_split.json` and the materialized
shared manifest.

The large Junyi Academy Math Practicing Log is not redistributed. Download the
PSLC 2015 release, file `junyi.rar`, from the
[USTC public mirror](https://base.ustc.edu.cn/data/JunyiAcademy_Math_Practicing_Log/).
The expected archive is 1,295,551,222 bytes (1.207 GiB), with SHA-256
`7335386710db473a475ac47f6049ab8f1031bb703e6937f2d5529b46293ff35e`.
Extract it under `data/raw/junyi/`, then run:

```bash
python junyi_diag/01_build_graph.py
python junyi_diag/02_topology.py
python junyi_diag/03_mdelta.py
```

The compact derived Junyi tables and report are included for verification.

## Excluded content

This repository intentionally excludes:

- the 3.7+ GiB third-party Junyi raw archive and extracted CSV;
- notebooks, caches, virtual environments, and local scratch files;
- internal planning notes, paper drafts, author-kit files, and legacy runners
  (the two machine-consumed KT protocol/reproduction documents are retained);
- smoke tests, pilot LLM calls, and pre-freeze exploratory LLM artifacts;
- obsolete result directories superseded by the official conditions.

## Camera-ready reanalysis

Section 6 of the published paper reports three results that were computed after
submission from the same frozen oracle, closures, and solvers: the slack of the
sum heuristic under the tightest certificate, the A* expansion counts under each
certificate, and the explicit form of the planning-time oracle. They are
reproduced by:

```bash
python experiments/camera_ready_reanalysis/tight_certificate_ecs32a.py
python experiments/camera_ready_reanalysis/astar_expansions_ecs32a.py
python experiments/camera_ready_reanalysis/oracle_structure_ecs32a.py
```

Outputs are committed under `results/camera_ready_reanalysis/`. These files are
outside the final freeze manifest, which covers the submitted artifacts only.
See `experiments/camera_ready_reanalysis/README.md`.

## Citation

```bibtex
@inproceedings{han2027stochasticity,
  author    = {Han, Zonglin and Chen, Yichen and Jiang, Jiawen and Shi, Tongan and Stevens, Kristian A.},
  title     = {Stochasticity Is Not the Hard Part: Reduction and Complexity in Instructional Sequencing over Prerequisite {DAGs}},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the MIT License. See `LICENSE`.
