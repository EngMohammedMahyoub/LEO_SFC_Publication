# Cross-Slice Co-Location Risk-Aware SFC Provisioning in Multi-Slice LEO Satellite Networks

Source code and validated evaluation artifacts for the IEEE GLOBECOM 2026 paper by Mohammed Mahyoub, Wael Jaafar, Sami Muhaidat, and Halim Yanikomeroglu.

## Research overview

The paper evaluation uses 60 satellites, four orbital planes, five slices, ten users per slice (50 users), and 15 epochs of 60 seconds each. MATLAB R2024a Satellite Communications Toolbox generates the orbit snapshots; PuLP 3.3.0/CBC solves the MILPs.

The optimizer jointly minimizes normalized CPU consumption, relative cross-slice instance-sharing exposure, and proxy-avoidable reassignment costs. It uses fixed minimum-propagation-delay paths, strict ingress visibility, physical directed-link capacities, distinct-user exact risk, coarse slice-level bounds, and method-specific placement histories. Hard isolation (when configured) is separate from the exposure coefficient. Candidate placements are validated before use.

### Optimization framework

The mixed-integer linear program minimizes a weighted sum of normalized CPU consumption, co-location exposure, and reassignment cost. The exact formulation counts distinct cross-slice user pairs sharing a VNF instance; the coarse formulation uses slice-pair indicators and provides pointwise bounds on exact exposure.

The hybrid algorithm operates in three stages: epoch preprocessing and candidate pruning, simulated annealing to obtain a feasible incumbent, and MILP refinement using CBC branch-and-bound.

### Main results (mean over 15 epochs)

| Method | Exact exposure | Constellation CPU (%) | Proxy-avoidable reassignments | Total computation (s) | 60-s deadline met |
|---|---:|---:|---:|---:|---:|
| Proposed coarse | 0.00 | 1.004 | 8.00 | 17.54 | 15/15 |
| Proposed exact | 2.86 | 2.777 | 17.73 | 41.03 | 12/15 |
| B1 (resource minimization) | 337.44 | 0.685 | 113.33 | 34.87 | 12/15 |
| B2 (stability-aware, risk-unaware) | 324.14 | 0.948 | 9.73 | 11.44 | 14/15 |
| B3 (greedy) | 292.60 | 0.839 | 110.67 | 0.46 | 15/15 |

All 75 method–epoch placements and 3,750 user chains meet the modeled feasibility and delay constraints. Relative to B3, the proposed coarse method reduces mean modeled exposure by 100% and proxy-avoidable reassignments by 92.8%, with 0.165 percentage points of additional constellation CPU utilization.

These are single-seed, finite-time observations. Zero exposure is not a guarantee of attack prevention. The risk bounds are pointwise, not a certificate of global optimality. Local retention eligibility is a proxy for avoidability, and the metric counts user-position reassignments rather than physical VNF transfers. The reported wall-clock timings include preprocessing, SA, and MILP construction/solution when applicable, but exclude offline MATLAB snapshot generation and deployment/signaling. Method histories were run concurrently (up to ten workers during the recorded evaluation); timings are not isolated benchmarks or a causal warm-start speedup. Achieved MIP gaps are not certified. Epoch variation/error bars are descriptive, not independent-sample statistical evidence.

## Reproduce the paper figures and verify saved placements

From the repository root with Python 3.12:

```bash
python -m venv .venv
# Activate the virtual environment using your platform's normal command.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_matlab_results.py
python reproduce_figures_50.py
```

Verification loads the frozen MATLAB snapshots without starting MATLAB, checks their SHA-256 against the results, and reconstructs the 75 saved placements to recompute the main metrics. It writes independently recomputed summary and coverage reports to `data/reruns/verification/` without changing the recorded dataset. Figure regeneration uses the paper style and Times New Roman; install that font through your own licensed OS/environment for identical typography. Otherwise the script uses DejaVu Serif. Optional PDF inspection: install PyMuPDF, then run `python reproduce_figures_50.py --verify-pdf`. Generated figures go under `data/reruns/paper50_figures/` by default, leaving the frozen paper PDFs untouched.

| Artifact | Path |
|---|---|
| Evaluated parameters | `config/full_matlab.json` (the recorded results also embed the configuration used for the experiment) |
| Recorded numerical results | `data/paper50/full_matlab_results.json` |
| Full recorded placements | `data/paper50/full_matlab_results_placements.json` |
| MATLAB snapshots | `data/paper50/topology_cache.json` |
| Coverage and geometry | `data/paper50/full_matlab_coverage.json` |
| Summary metrics | `data/paper50/evaluation_summary.csv` |
| Paper comparison figures | `data/paper50/figures/` |
| Five-method figures | `data/paper50/figures_all_methods/` |

In the four-method figures, **Proposed** denotes the coarse formulation. Both figure sets contain the ten evaluation plots and an additional total-runtime figure with the 60-second deadline. The solver-runtime summary excludes initialization for the proposed methods; it is not the total-computation metric reported in the paper.

## Run a new experiment

The default cached workflow solves the 50-user scenario from the recorded MATLAB snapshots without a MATLAB installation:

```bash
python run_matlab_cached.py --end 15 --workers 5
python verify_matlab_results.py --results-dir data/reruns/paper50 --cache data/paper50/topology_cache.json
```

The runner uses method-specific checkpoints and separate output paths. Failed runs are explicitly recorded; the saved-paper verifier expects all 75 placements to be feasible and will fail otherwise. Finite-time solver outcomes and runtimes can vary with computational resources and scheduling. For a genuinely fresh topology trace, install MATLAB R2024a (or a compatible release) with Satellite Communications Toolbox and ensure `matlab` is on PATH:

```bash
python prepare_matlab_cache.py --output data/reruns/fresh50/topology_cache.json
python run_matlab_cached.py --cache data/reruns/fresh50/topology_cache.json --output-dir data/reruns/fresh50 --end 15 --workers 5
python verify_matlab_results.py --results-dir data/reruns/fresh50
```

The main CLI also supports demo, experiment, placements, test, and figures modes. Its default configuration is `config/full_matlab.json`; its default output directory is `data/reruns`. The cached workflow is preferred for reproducing the recorded evaluation. For plotting the general metrics from a results JSON, use:

```bash
python main.py --mode figures --results data/paper50/full_matlab_results.json --output-dir data/reruns/general_figures
```

## Configuration

| Parameter | Value |
|---|---|
| Satellites / planes | 60 / 4 |
| Altitude / inclination | 550 km / 53° |
| Ground stations | London, New York, Tokyo, Sydney, Paris |
| Slices / users per slice | 5 / 10 |
| Candidate ISL selection | Four nearest within 2,500 km, symmetrized |
| Minimum elevation | 10° |
| Epochs / interval | 15 / 60 s |
| Random seed | 42 |
| Chain length | 2–4, repeated types permitted |
| Function types | FW, IDS, ENC, TM, SIEM |
| E2E budgets | 75–150 ms |
| Directed link capacity | 20 unit flows |
| Objective weights (CPU, risk, migration) | (0.3, 0.5, 0.2) |
| SA | Initial temperature 1, final 0.01, up to 50,000 iterations, 10 s |
| MILP | 60 s construction/solution budget, 0.5% requested relative gap |

Separate SA and MILP limits do not enforce a hard end-to-end computation deadline. The modeled E2E delay is one-way access propagation, ISL propagation, and VNF processing; queueing, transmission, return-path latency and signaling are not modeled.

## Implementation

- `src/milp.py`: exact and coarse MILPs and shared constraints.
- `src/routing.py`: fixed paths, feasibility validation and objective.
- `src/preprocessing.py`: retention indicators and objective normalization.
- `src/sa.py`: greedy initialization and feasible SA.
- `src/baselines.py`: three comparison methods.
- `src/metrics.py`: exact exposure, bounds, CPU and reassignment metrics.
- `matlab/generate_topology.m`: orbital-coordinate processing.
- `matlab_topology_bridge.py`, `src/paper_cache.py`: MATLAB interface and strict cache loading.
- `run_matlab_cached.py`, `verify_matlab_results.py`: checkpointed evaluation and independent recomputation.
- `analysis/figures.py`, `reproduce_figures_50.py`: publication figure generation.

## Citation

```bibtex
@inproceedings{leo_sfc_provisioning,
  title     = {Cross-Slice Co-Location Risk-Aware SFC Provisioning in Multi-Slice LEO Satellite Networks},
  author    = {Mahyoub, Mohammed and Jaafar, Wael and Muhaidat, Sami and Yanikomeroglu, Halim},
  booktitle = {Proc. IEEE GLOBECOM},
  year      = {2026}
}
```

Released under the MIT License. See [LICENSE](LICENSE).
