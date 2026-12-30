# Global-MPPI

Global Sampling-Based Trajectory Optimization for Contact-Rich Manipulation
via KernelSOS.

Local sampling-based MPC gets stuck in the local minima of contact-rich costs.
GlobalMPPI adds a global step: candidate control-spline knots are rolled out,
scored, and passed to a [KernelSOS](https://github.com/Simple-Robotics/ksos-tools)
solver (the `ksos-tools` submodule), whose solution seeds MPPI.

Algorithms: `ps` (predictive sampling), `mppi`, `dial` (DIAL-MPC), `globalmppi`.
Tasks: **PushT** (push a T block with a point pusher) and **CubeRotation** (LEAP
hand).

## Installation

Requires Python >= 3.12 and an NVIDIA GPU with CUDA 12.

```bash
git clone --recurse-submodules <repo-url> && cd Global-MPPI
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e . && uv pip install -e ./ksos-tools
# video recording needs ffmpeg on PATH, e.g. the one bundled with imageio-ffmpeg:
ln -sf "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" ~/.local/bin/ffmpeg
```

Run everything from the repo root. To share a GPU between JAX jobs, set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## PushT

```bash
# Recommended: flow sampler + learned solver (NF + L2O), plain cost.
# Default: the learned KSOS solution or the best sample starts MPPI
PYTHONPATH=. python examples/pusht_nf.py --seeds 0,1,2 --near-goal-init \
  --ksos-sampling flow --ksos-solver learned globalmppi

# Single pass (no MPPI): the learned KSOS solution or the best sample
PYTHONPATH=. python examples/pusht_nf.py --seeds 0,1,2 --near-goal-init \
  --ksos-sampling flow --ksos-solver learned --single-pass globalmppi

# LSE cost instead of plain
PYTHONPATH=. python examples/pusht_nf.py --seeds 0,1,2 --near-goal-init \
  --ksos-sampling flow --ksos-solver learned --ksos-cost lse globalmppi

# Baseline: uniform candidates, Newton solver with restarts
PYTHONPATH=. python examples/pusht_nf.py --seeds 0,1,2 --near-goal-init globalmppi

# Other algorithms / CubeRotation
python examples/pusht.py ps
python examples/cube.py globalmppi
```

The plain cost scores each KSOS candidate with one rollout; LSE uses 100 noisy
rollouts. On 20 near-goal seeds, plain reached the goal 20/20 times against
15/20 for LSE, at 44 ms per replan instead of 54 ms. The learned models default
to the ones trained for the chosen cost (`sampler_plain_20ms` +
`sdp_solver_k2_plain_paper`, the paper's solver, or `sampler_lse_20ms` + `sdp_solver_k2`,
trained before the paper's solver changes); override with `--ksos-flow-dir` / `--ksos-solver-dir`.

Both start with a KSOS pass: flow candidates are rolled out once and the learned
solver solves on 32 of them. The default (32 candidates) then runs MPPI from the
KSOS solution, or from the best candidate if that is cheaper, and keeps the MPPI
result only if it beats its start: two more rollout passes. The single pass skips
MPPI: it rolls out 1024 candidates, the previous replan's KSOS solution among
them, gives the 32 cheapest to the solver and executes the cheapest candidate. The
plan is the KSOS solution or the best sample, whichever is cheaper, for one
rollout pass per replan; each KSOS solution is evaluated one replan late.

On 20 near-goal seeds (0-19), NF + learned solver (goal reached, median time to goal):

| Planner | Compute per replan | Replan every 20 ms | Every 40 ms (`--replan-steps 2`) |
| --- | --- | --- | --- |
| Default (MPPI) | 44 ms (p95 47 ms) | 20/20, 3.05 s | 20/20, 2.32 s |
| Single pass | 20 ms (p95 21 ms) | 20/20, 3.13 s | 20/20, 1.98 s |

| Flag | Meaning |
| --- | --- |
| `--seeds 0,1,2` | One episode per seed (default 0-5). |
| `--near-goal-init`, `--random-init`, `--init-qpos x,y,th,px,py` | Start state. |
| `--duration 10` | Episode length (s). |
| `--replan-steps 2` | Replan every 2 physics steps of 20 ms, i.e. every 40 ms (default 1: 20 ms). |
| `--goal-pos-tol 0.005 --goal-angle-tol 0.05` | Stop at the goal; `0` never stops. |
| `--ksos-sampling {uniform,sobol,flow}` | How KSOS candidates are drawn. |
| `--ksos-solver {newton,newton-rs,learned}` | KSOS dual solver (default `newton-rs`). |
| `--ksos-cost {plain,lse}` | KSOS candidate score (default `plain`). |
| `--single-pass` | No MPPI, one rollout pass of 1024 candidates per replan (see above). |
| `--no-headless`, `--wandb` | Open the viewer / log to Weights & Biases. |

Runs write per-seed histories and one combined video to
`logs/pushT_globalmppi_globalmppi/<timestamp>/`; timings go to
`test/log/globalmppi_timing.txt`.

### Training the learned parts (`ksos_l2o/`)

Both models depend on the physics, control range and cost: retrain them after
changing `pusht.xml` or the PushT cost.

```bash
# 1. Flow sampler (RealNVP) with the LSE cost ...
PYTHONPATH=. python -m ksos_l2o.train_state_sampler --output ksos_l2o/data/sampler_lse_20ms \
  --cost lse --sigma-lse 0.1 --layers 8 --hidden 256 \
  --goal-fraction 1.0 --goal-max 0.15 --near-start-prob 0 --rollout-fraction 0 \
  --pusher-clearance 0.05 --epochs 50 --steps-per-epoch 100 --batch-size 64 --val-size 128
# ... then fine-tuned for the plain cost
PYTHONPATH=. python -m ksos_l2o.train_state_sampler --init ksos_l2o/data/sampler_lse_20ms \
  --output ksos_l2o/data/sampler_plain_20ms --cost plain --layers 8 --hidden 256 --lr 1e-4 \
  --goal-fraction 1.0 --goal-max 0.15 --near-start-prob 0 --rollout-fraction 0 \
  --pusher-clearance 0.05 --epochs 20 --steps-per-epoch 100 --batch-size 64 --val-size 128

# 2. Learned dual solver: KSOS problems from the flow, then the unrolled solver
PYTHONPATH=. python -m ksos_l2o.generate_flow_dataset \
  --sampler-dir ksos_l2o/data/sampler_lse_20ms --out ksos_l2o/data/dual_dataset.npz
JAX_PLATFORMS=cpu PYTHONPATH=. python -m ksos_l2o.train_solver --newton-steps 2 --cost plain \
  --data ksos_l2o/data/dual_dataset.npz --output-dir ksos_l2o/data/sdp_solver_k2_plain_paper
# LSE solver: --cost lse --output-dir ksos_l2o/data/sdp_solver_k2
```

The sampler log's `ratio` is its best-of-32 cost relative to 32 uniform
candidates (lower is better). `train_solver --eval-only` re-scores a saved
solver, overwriting its `report.json`.

## M20 model

`global_mppi/models/m20push/` holds the M20 + box MuJoCo models used by the M20
box-pushing work in the separate RTWholeBodyMPPI repo; the task and runner live there.

## Plotting

```bash
# Success rate, time to goal, errors, paths and summary.csv for one or more runs
python examples/plot_results.py --run "plain=logs/pushT_globalmppi_globalmppi/<run1>" \
  --run "LSE=logs/pushT_globalmppi_globalmppi/<run2>" --out logs/results_cmp
# Computation time per replan (KSOS rollouts, KSOS solve, MPPI)
python examples/plot_timing.py --run-dir logs/pushT_globalmppi_globalmppi/<run>
```

Compare methods on the same 20+ seeds; with fewer, most differences are noise.

## Tests

```bash
uv pip install -e ".[dev]" && pytest tests/
```

## Citation

```bibtex
@article{wei2026global,
  title={Global Sampling-Based Trajectory Optimization for Contact-Rich Manipulation via KernelSOS},
  author={Wei, Zhongqi and Duembgen, Frederike},
  journal={arXiv preprint arXiv:2604.27175},
  year={2026}
}
```

MIT license, see [LICENSE](LICENSE). Built on
[hydrax](https://github.com/vincekurtz/hydrax).
