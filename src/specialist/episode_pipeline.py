"""Bounded episode preparation with isolated, single-GPU subprocess workers."""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from queue import Queue
from typing import Any

from specialist_dataset.episodes import Episode

from specialist.ingest import DISK_RESERVE, read_json, write_json


def available_gpus(limit: int = 2) -> list[str]:
  """Respect inherited CUDA visibility; select at most two sufficiently free GPUs."""
  if limit not in (1, 2):
    raise ValueError("processing_workers must be 1 or 2")
  result = subprocess.run(
    [
      "nvidia-smi",
      "--query-gpu=index,uuid,memory.free",
      "--format=csv,noheader,nounits",
    ],
    check=True,
    capture_output=True,
    text=True,
  )
  visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
  allowed = None if visibility is None else {s.strip() for s in visibility.split(",")}
  candidates = []
  for line in result.stdout.splitlines():
    index, identifier, free = [s.strip() for s in line.split(",")]
    if allowed is not None and not any(
      s == index or (s.startswith("GPU-") and identifier.startswith(s)) for s in allowed
    ):
      continue
    if int(free) >= 8192:
      candidates.append((int(free), identifier))
  devices = [identifier for _, identifier in sorted(candidates, reverse=True)[:limit]]
  if not devices:
    raise ValueError("No visible NVIDIA GPU has at least 8 GiB free")
  # Two independent solves need room for decoded frames as well as GPU memory.
  if hasattr(os, "sysconf"):
    available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if available < 32 * 1024**3:
      devices = devices[:1]
  return devices


class DiskBudget:
  """Conservative outstanding allocations, in addition to bytes already on disk."""

  def __init__(self, folder: Path, stopped: threading.Event):
    self.folder, self.stopped = folder, stopped
    self.condition = threading.Condition()
    self.reserved: dict[str, int] = {}

  def reserve(self, key: str, amount: int) -> None:
    with self.condition:
      while True:
        if self.stopped.is_set():
          raise RuntimeError("Episode queue stopped after a worker failure")
        others = sum(v for k, v in self.reserved.items() if k != key)
        free = shutil.disk_usage(self.folder).free
        if free >= amount + others + DISK_RESERVE:
          self.reserved[key] = amount
          self.condition.notify_all()
          return
        if not others:
          raise ValueError(
            f"Need {(amount + DISK_RESERVE) / 1024**3:.1f} GiB free for the next "
            f"stage; only {free / 1024**3:.1f} GiB available. Free space and resume."
          )
        self.condition.wait(timeout=0.2)

  def release(self, key: str) -> None:
    with self.condition:
      self.reserved.pop(key, None)
      self.condition.notify_all()


class EpisodePipeline:
  """One producer, one worker per device, at most workers + 1 unfinished episodes."""

  def __init__(
    self,
    folder: Path,
    repo: Path,
    session_id: str,
    left_slot: str,
    job: dict[str, Any],
    progress: dict[str, Any],
    devices: list[str],
    status: Callable[..., None],
  ) -> None:
    if not devices or len(devices) > 2 or len(set(devices)) != len(devices):
      raise ValueError("Use one or two distinct GPU devices")
    self.folder, self.repo, self.session_id = folder, repo, session_id
    self.output = folder / "output"
    self.left_slot, self.job, self.progress = left_slot, job, progress
    self.status, self.devices = status, devices
    self.lock = threading.RLock()
    self.stopped = threading.Event()
    self.budget = DiskBudget(folder, self.stopped)
    self.gpus: Queue[str] = Queue()
    for device in devices:
      self.gpus.put(device)
    affinity = getattr(os, "sched_getaffinity", None)
    cores = len(affinity(0)) if affinity else (os.cpu_count() or 8)
    self.cpu_budget = max(1, (cores - max(1, cores // 8)) // len(devices))
    self.pool = ThreadPoolExecutor(max_workers=len(devices))
    self.futures: set[Future[None]] = set()
    self.active: dict[str, dict[str, Any]] = {}
    self.failure: BaseException | None = None
    self.preparation_started: dict[str, float] = {}
    self.progress.setdefault("rejected", {})
    self.progress.setdefault("timings", {})

  def _check(self) -> None:
    if self.failure is not None:
      raise self.failure

  def _stage(self, identifier: str, stage: str, gpu: str | None = None) -> None:
    with self.lock:
      self.active[identifier] = dict(stage=stage, gpu=gpu)
      self.status(
        "processing",
        active=dict(self.active),
        workers=len(self.devices),
        completed=len(self.progress["completed"]),
        rejected=len(self.progress["rejected"]),
      )

  def before_export(self, episode: Episode, base: Path) -> None:
    self._check()
    while len(self.futures) >= len(self.devices) + 1:
      done, self.futures = wait(self.futures, return_when=FIRST_COMPLETED)
      for future in done:
        future.result()
      self._check()
    identifier = episode.episode_id
    self._discard(base)
    # Even the compatibility path remuxes at most one lens before writing a base.
    raw_size = sum(
      int(f["size"]) for h in self.job["hands"].values() for f in h["files"]
    )
    self.budget.reserve(identifier, raw_size)
    self.preparation_started[identifier] = time.perf_counter()
    self._stage(identifier, "preparing")

  def after_export(self, episode: Episode, base: Path) -> None:
    identifier = episode.episode_id
    self._check()
    with self.lock:
      self.progress["timings"][identifier] = {
        "prepare_seconds": time.perf_counter()
        - self.preparation_started.pop(identifier)
      }
    # Covers staged lens videos and result layers; the 5 GiB reserve is global.
    self.budget.reserve(identifier, 2 * base.stat().st_size)
    self._stage(identifier, "ready")
    self.futures.add(self.pool.submit(self._process, episode, base))

  def _discard(self, base: Path) -> None:
    if base.parent != self.output / "base" or not base.resolve().is_relative_to(
      self.output.resolve()
    ):
      raise ValueError("Refusing to remove a base outside this job's output")
    base.unlink(missing_ok=True)

  def _run(
    self, script: str, arguments: list[str], env: dict[str, str], log: Path
  ) -> None:
    with log.open("a", encoding="utf-8") as stream:
      subprocess.run(
        [sys.executable, f"scripts/{script}.py", *arguments],
        cwd=self.repo,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        check=True,
      )

  def _process(self, episode: Episode, base: Path) -> None:
    identifier = episode.episode_id
    gpu = self.gpus.get()
    log = self.output / "processing_logs" / f"{self.session_id}_{identifier}.log"
    try:
      if self.stopped.is_set():
        return  # Keep a queued base for resume; drain only already-started work.
      self._check()
      log.parent.mkdir(parents=True, exist_ok=True)
      temp_root = self.folder / ".tmp"
      temp_root.mkdir(exist_ok=True)
      with tempfile.TemporaryDirectory(prefix=f"{identifier}-", dir=temp_root) as tmp:
        env = {
          **os.environ,
          "TMPDIR": tmp,
          "CUDA_VISIBLE_DEVICES": gpu,
          "SPECIALIST_CPU_BUDGET": str(self.cpu_budget),
          "TORCHINDUCTOR_CACHE_DIR": str(temp_root / "torchinductor_user"),
        }
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
          env[key] = str(self.cpu_budget)
        common = ["--base", str(base), "--output-dir", str(self.output), "--overwrite"]
        self._stage(identifier, "estimating", gpu)
        started = time.perf_counter()
        self._run(
          "estimate",
          [*common, "--anchor.tag-ids", *map(str, self.job.get("anchor_ids", [0, 1]))],
          env,
          log,
        )
        estimated = time.perf_counter()
        self._stage(identifier, "writing_state", gpu)
        rejection = self.output / "rejections" / f"{self.session_id}_{identifier}.json"
        rejection.unlink(missing_ok=True)
        report = None
        try:
          self._run(
            "state",
            [
              *common,
              "--left-slot",
              self.left_slot,
              "--rejection-report",
              str(rejection),
            ],
            env,
            log,
          )
        except subprocess.CalledProcessError as exc:
          if exc.returncode != 3 or not rejection.is_file():
            raise
          report = read_json(rejection)
          if not (
            report.get("version") == 1
            and report.get("check") == "initial_hold"
            and report.get("session_id") == f"{self.session_id}_{identifier}"
            and report.get("source_session") == self.session_id
            and report.get("episode_id") == identifier
            and isinstance(report.get("reason"), str)
          ):
            raise
        with self.lock:
          self.progress["timings"][identifier].update(
            estimate_seconds=estimated - started,
            state_seconds=time.perf_counter() - estimated,
            gpu=gpu,
          )
          if report is None:
            self.progress["completed"].append(identifier)
            self.progress["completed"].sort()
          else:
            self.progress["rejected"][identifier] = report
          write_json(self.folder / "progress.json", self.progress)
        self._discard(base)
        print(
          f"Episode {identifier}: {'rejected' if report else 'complete'} on {gpu}",
          flush=True,
        )
    except BaseException as exc:
      with self.lock:
        if self.failure is None:
          self.failure = RuntimeError(f"Episode {identifier} failed; see {log}: {exc}")
          self.failure.__cause__ = exc
      self.stopped.set()
      raise
    finally:
      with self.lock:
        self.active.pop(identifier, None)
      self.budget.release(identifier)
      self.gpus.put(gpu)

  def finish(self, *, failed: bool = False) -> None:
    """Drain started workers before reporting failure; no child outlives its job."""
    if failed:
      self.stopped.set()
    self.pool.shutdown(wait=True)
    self._check()
    for future in self.futures:
      future.result()
