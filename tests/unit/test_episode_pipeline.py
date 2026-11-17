"""Synthetic queue stages: no camera data, real GPUs or external services."""

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from specialist_dataset.episodes import Episode

from specialist import episode_pipeline as module
from specialist.episode_pipeline import DiskBudget, EpisodePipeline, available_gpus
from specialist.ingest import DISK_RESERVE


@pytest.fixture
def queue(tmp_path, monkeypatch):
  monkeypatch.setattr(
    module.shutil, "disk_usage", lambda _: SimpleNamespace(free=DISK_RESERVE + 100_000)
  )
  (tmp_path / "output/base").mkdir(parents=True)
  progress = dict(completed=[], rejected={})
  stages = []
  pipeline = EpisodePipeline(
    tmp_path,
    tmp_path,
    "session",
    "cam01",
    {"hands": {"left": {"files": [{"size": 1000}]}}},
    progress,
    ["GPU-A", "GPU-B"],
    lambda state, **info: stages.append((state, info)),
  )
  yield pipeline, progress, stages
  pipeline.pool.shutdown(wait=True)


def prepare(pipeline, number):
  ep = Episode(f"ep{number:04d}", number * 10.0, number * 10.0 + 4, number * 10.0 + 5)
  base = pipeline.output / "base" / f"session_{ep.episode_id}.rrd"
  pipeline.before_export(ep, base)
  base.write_bytes(b"synthetic-base")
  pipeline.after_export(ep, base)
  return base


def test_two_workers_overlap_and_each_keeps_both_hands_on_one_gpu(queue, monkeypatch):
  pipeline, progress, stages = queue
  both_started = threading.Barrier(2, timeout=5)
  records = []
  lock = threading.Lock()

  def run(script, arguments, env, log):
    name = Path(arguments[arguments.index("--base") + 1]).stem
    with lock:
      records.append((script, name, dict(env)))
    if script == "estimate" and name in {"session_ep0001", "session_ep0002"}:
      both_started.wait()
    if script == "state":
      assert arguments[arguments.index("--left-slot") + 1] == "cam01"

  monkeypatch.setattr(pipeline, "_run", run)
  bases = [prepare(pipeline, n) for n in range(1, 5)]
  pipeline.finish()
  assert progress["completed"] == [f"ep{n:04d}" for n in range(1, 5)]
  first = [
    r
    for r in records
    if r[0] == "estimate" and r[1] in {"session_ep0001", "session_ep0002"}
  ]
  assert {r[2]["CUDA_VISIBLE_DEVICES"] for r in first} == {"GPU-A", "GPU-B"}
  for identifier in progress["completed"]:
    calls = [r for r in records if r[1] == f"session_{identifier}"]
    assert [r[0] for r in calls] == ["estimate", "state"]
    assert calls[0][2] == calls[1][2]
    assert int(calls[0][2]["SPECIALIST_CPU_BUDGET"]) > 0
  assert len({r[2]["TMPDIR"] for r in records}) == 4
  assert len({r[2]["TORCHINDUCTOR_CACHE_DIR"] for r in records}) == 1
  assert all(not b.exists() for b in bases)
  assert (
    json.loads((pipeline.folder / "progress.json").read_text())["completed"]
    == progress["completed"]
  )
  assert max(len(info["active"]) for _, info in stages) <= 3
  assert not pipeline.budget.reserved


def test_preparation_stops_at_bounded_queue_capacity(queue, monkeypatch):
  pipeline, progress, _ = queue
  release = threading.Event()
  workers_started = threading.Barrier(3, timeout=5)
  fourth_prepared = threading.Event()

  def run(script, arguments, env, log):
    if script == "estimate" and any(f"ep{n:04d}" in arguments[1] for n in (1, 2)):
      workers_started.wait()
      assert release.wait(5)

  monkeypatch.setattr(pipeline, "_run", run)
  prepare(pipeline, 1)
  prepare(pipeline, 2)
  workers_started.wait()
  prepare(pipeline, 3)

  def producer():
    prepare(pipeline, 4)
    fourth_prepared.set()

  thread = threading.Thread(target=producer)
  thread.start()
  try:
    assert not fourth_prepared.wait(0.1)
    assert len(list((pipeline.output / "base").glob("*.rrd"))) == 3
  finally:
    release.set()
    thread.join(5)
  assert fourth_prepared.is_set()
  pipeline.finish()
  assert len(progress["completed"]) == 4


@pytest.mark.parametrize("malformed", [False, True])
def test_only_matching_structured_quality_rejections_are_checkpointed(
  queue, monkeypatch, malformed
):
  pipeline, progress, _ = queue

  def run(script, arguments, env, log):
    if script == "state":
      path = Path(arguments[arguments.index("--rejection-report") + 1])
      path.parent.mkdir(parents=True)
      path.write_text(
        json.dumps(
          dict(
            version=1,
            check="initial_hold",
            session_id="session_ep0001",
            source_session="wrong" if malformed else "session",
            episode_id="ep0001",
            reason="short hold",
          )
        )
      )
      raise subprocess.CalledProcessError(3, "synthetic state")

  monkeypatch.setattr(pipeline, "_run", run)
  base = prepare(pipeline, 1)
  if malformed:
    with pytest.raises(RuntimeError, match="failed"):
      pipeline.finish()
    assert not progress["rejected"] and base.exists()
  else:
    pipeline.finish()
    assert set(progress["rejected"]) == {"ep0001"}
    assert not base.exists()
  assert not progress["completed"]


def test_failed_worker_drains_active_sibling_and_preserves_retry_input(
  queue, monkeypatch
):
  pipeline, progress, _ = queue
  started = threading.Barrier(2, timeout=5)

  def run(script, arguments, env, log):
    if script == "estimate":
      started.wait()
      if "ep0001" in arguments[1]:
        raise subprocess.CalledProcessError(9, "synthetic solve")

  monkeypatch.setattr(pipeline, "_run", run)
  failed = prepare(pipeline, 1)
  succeeded = prepare(pipeline, 2)
  with pytest.raises(RuntimeError, match="ep0001 failed"):
    pipeline.finish()
  assert progress["completed"] == ["ep0002"]
  assert not progress["rejected"]
  assert failed.exists() and not succeeded.exists()
  assert not pipeline.budget.reserved
  assert all(f.done() for f in pipeline.futures)


def test_disk_budget_waits_for_other_work_and_preserves_reserve(tmp_path, monkeypatch):
  monkeypatch.setattr(
    module.shutil, "disk_usage", lambda _: SimpleNamespace(free=DISK_RESERVE + 100)
  )
  budget = DiskBudget(tmp_path, threading.Event())
  budget.reserve("first", 60)
  acquired = threading.Event()
  thread = threading.Thread(
    target=lambda: (budget.reserve("second", 60), acquired.set())
  )
  thread.start()
  try:
    assert not acquired.wait(0.1)
    budget.release("first")
    assert acquired.wait(3)
  finally:
    thread.join(3)
  budget.release("second")
  with pytest.raises(ValueError, match="Free space and resume"):
    budget.reserve("oversize", 101)


def test_producer_failure_drains_started_workers_without_starting_queued_work(
  queue, monkeypatch
):
  pipeline, progress, _ = queue
  started = threading.Barrier(3, timeout=5)
  release, drained = threading.Event(), threading.Event()

  def run(script, arguments, env, log):
    if script == "estimate":
      assert "ep0003" not in arguments[1]
      started.wait()
      assert release.wait(5)

  monkeypatch.setattr(pipeline, "_run", run)
  prepare(pipeline, 1)
  prepare(pipeline, 2)
  started.wait()
  queued = prepare(pipeline, 3)

  def finish():
    pipeline.finish(failed=True)
    drained.set()

  thread = threading.Thread(target=finish)
  thread.start()
  try:
    assert pipeline.stopped.wait(3)
    assert not drained.is_set()
  finally:
    release.set()
    thread.join(5)
  assert drained.is_set()
  assert progress["completed"] == ["ep0001", "ep0002"]
  assert queued.exists()
  assert not pipeline.budget.reserved


def test_gpu_selection_respects_visibility_and_free_memory(monkeypatch):
  monkeypatch.setattr(
    module.subprocess,
    "run",
    lambda *_a, **_kw: SimpleNamespace(
      stdout="0, GPU-A, 90000\n1, GPU-B, 70000\n2, GPU-C, 1000\n"
    ),
  )
  monkeypatch.setattr(
    module.os, "sysconf", lambda key: 64 * 1024**3 if key == "SC_AVPHYS_PAGES" else 1
  )
  monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
  assert available_gpus() == ["GPU-A", "GPU-B"]
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
  assert available_gpus() == ["GPU-B"]
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A")
  assert available_gpus() == ["GPU-A"]
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
  with pytest.raises(ValueError, match="No visible"):
    available_gpus()
  with pytest.raises(ValueError, match="1 or 2"):
    available_gpus(3)
