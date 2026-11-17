# Parallel processing validation

Validated on Dreambox4 on 2026-11-16 using generated inputs only, in an isolated
checkout. No camera recordings or existing dataset outputs were used or modified.

| Check | Result |
| --- | --- |
| Complete Linux test suite | 458 passed; 14 existing PyTorch deprecation warnings |
| Static typing | mypy passed for 66 source files |
| Lint and formatting | Ruff passed; 137 files formatted correctly |
| Lossless episode extraction | Compressed samples match full-remux output; timestamps differ by at most 1 ns; keyframe IDs match |
| Boundary cases | Start, middle, end, camera offsets, half-frame offsets, 30 and 29.97 fps |
| Preparation reuse | Generated dual-camera input loads each camera's telemetry once and resolves synchronization once per batch |
| Queue behavior | Distinct GPUs, bounded preparation, disk reservations, explicit hand identity, resume, rejection and failure handling |
| Native detector stress | 240 camera pools / 1,200 generated frames completed after bypassing AprilTag's unsafe internal worker pool |
| Two-GPU smoke test | Both isolated processes overlap; each processes two generated camera streams and solves a known linear system |

The GPU check recovered a two-pixel horizontal displacement as approximately
`[1.9999974, 0.0000011]` for all four camera streams. Both cuDSS solves returned
`[0.0909090909, 0.6363636364]`, satisfying the known system to within `1e-10`.

The queue tests simulate estimation/export subprocesses. The native GPU check
executes the optical-flow and linear-solver backends on generated inputs; it is
not an end-to-end camera trajectory accuracy test. Real-capture throughput and
trajectory quality still need measurement on a future recording. No speedup
factor is claimed from these synthetic checks.

Reproduce the main checks from a configured Linux checkout:

```bash
python -m pytest -q
python -m mypy
python -m ruff check .
python -m ruff format --check .
python scripts/check_gpu_workers.py --output logs/synthetic-gpu-check.json
```

The GPU check requires two visible NVIDIA GPUs with at least 8 GiB free each.
Generated test clips cover seeking and synchronization; camera metadata is
synthetic. Existing INSV originals are not needed.
