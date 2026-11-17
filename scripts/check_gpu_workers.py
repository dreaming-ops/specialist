"""Exercise two isolated GPU workers using generated images and known linear systems."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def child() -> dict[str, Any]:
  started = time.monotonic()
  import cupy
  import cv2
  import numpy as np
  import scipy.sparse as sp
  import torch

  from specialist.vi_ba import gpu_flow
  from specialist.vi_ba.gpu_lm import _Cudss

  assert torch.cuda.device_count() == 1
  rng = np.random.default_rng(12)
  texture = cv2.GaussianBlur(rng.integers(0, 256, (256, 256), np.uint8), (5, 5), 1.0)
  frames = [np.roll(texture, 2 * i, axis=1) for i in range(4)]

  def camera_flow() -> list[float]:
    engine = gpu_flow.prime(frames, fwd_vr=10, bwd_vr=2)
    flows = list(engine.iter_flows(frames, range(1, len(frames))))
    displacement = np.median(flows[0][0][32:-32, 32:-32], axis=(0, 1))
    np.testing.assert_allclose(displacement, [2.0, 0.0], atol=0.4)
    return list(displacement.tolist())

  try:
    with ThreadPoolExecutor(max_workers=2) as cameras:
      runs = [cameras.submit(camera_flow) for _ in range(2)]
      displacements = [run.result() for run in runs]
  finally:
    gpu_flow.shutdown()
  matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
  rhs = np.array([1.0, 2.0])
  solver = _Cudss()
  try:
    solver.factorize(sp.csr_matrix(matrix))
    answer = solver.to_host(solver.apply(cupy.asarray(rhs)))
    np.testing.assert_allclose(matrix @ answer, rhs, atol=1e-10)
  finally:
    solver.close()
  return dict(
    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
    visible_devices=1,
    started=started,
    finished=time.monotonic(),
    linear_solution=answer.tolist(),
    camera_displacements=displacements,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--child", action="store_true")
  parser.add_argument(
    "--output", type=Path, default=Path("logs/synthetic-gpu-check.json")
  )
  args = parser.parse_args()
  if args.child:
    print(json.dumps(child()), flush=True)
    return
  from specialist.episode_pipeline import available_gpus

  devices = available_gpus(2)
  if len(devices) != 2:
    raise SystemExit(
      "This check requires two visible GPUs with at least 8 GiB free each"
    )
  processes = [
    subprocess.Popen(
      [sys.executable, str(Path(__file__).resolve()), "--child"],
      env={
        **os.environ,
        "CUDA_VISIBLE_DEVICES": device,
        "SPECIALIST_CPU_BUDGET": "8",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
      },
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
    )
    for device in devices
  ]
  reports = []
  errors = []
  for process in processes:
    stdout, _ = process.communicate()
    print(stdout, end="")
    if process.returncode:
      errors.append(process.returncode)
    else:
      reports.append(json.loads(stdout.strip().splitlines()[-1]))
  if errors:
    raise SystemExit(f"Synthetic GPU worker failures: {errors}")
  assert max(r["started"] for r in reports) < min(r["finished"] for r in reports)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(
    json.dumps(
      dict(
        passed=True,
        inputs="Generated pixels and a known 2x2 system only",
        workers=reports,
      ),
      indent=2,
    )
    + "\n"
  )
  print(f"Synthetic GPU checks passed: {args.output}")


if __name__ == "__main__":
  main()
