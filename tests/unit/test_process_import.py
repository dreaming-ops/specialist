"""Import resume and frozen-boundary checks with synthetic stage outputs."""

import json
from types import SimpleNamespace

import pytest
from scripts import convert, process_import
from specialist_dataset.episodes import Episode, manifest

from specialist import episode_pipeline
from specialist.ingest import digest
from specialist.loader import parse_insv


def test_resume_prepares_only_pending_episodes_and_keeps_completed_output(
  tmp_path, monkeypatch
):
  folder = tmp_path / "job"
  output = folder / "output"
  (output / "episodes").mkdir(parents=True)
  (output / "base").mkdir()
  (output / "state_s8_r100").mkdir()
  sid = "synthetic"
  data = manifest(
    sid,
    [],
    [Episode(f"ep{n:04d}", n * 10.0, n * 10.0 + 4, n * 10.0 + 5) for n in (1, 2, 3)],
    [],
  )
  data["reviewed"] = True
  review = output / "episodes/synthetic.json"
  review.write_text(json.dumps(data))
  original = output / "state_s8_r100/synthetic_ep0001.rrd"
  original.write_bytes(b"completed original")
  (folder / "import.json").write_text(
    json.dumps(
      {
        "hands": {
          "left": {"master": "left.insv", "files": [{"size": 100}]},
          "right": {"master": "right.insv", "files": [{"size": 100}]},
        }
      }
    )
  )
  progress = dict(
    detected=True,
    manifest=review.name,
    split=True,
    manifest_sha256=digest(review),
    completed=["ep0001"],
    rejected={},
  )
  (folder / "progress.json").write_text(json.dumps(progress))
  monkeypatch.setattr(process_import, "verify_job", lambda *_a: None)
  monkeypatch.setattr(
    process_import, "__file__", str(tmp_path / "scripts/process_import.py")
  )
  monkeypatch.setattr(
    parse_insv,
    "load_insv",
    lambda p: SimpleNamespace(
      capture={"serial_number": "B" if p.name == "left.insv" else "A"}
    ),
  )
  monkeypatch.setattr(
    episode_pipeline, "available_gpus", lambda _limit: ["GPU-A", "GPU-B"]
  )
  calls = []

  def convert_batch(args, *, before_export, after_export, temporary_dir):
    calls.append(args.episode_ids)
    for ep in data["episodes"]:
      if ep["episode_id"] not in args.episode_ids:
        continue
      episode = Episode(**ep)
      base = output / "base" / f"{sid}_{episode.episode_id}.rrd"
      before_export(episode, base)
      base.write_bytes(b"synthetic")
      after_export(episode, base)

  monkeypatch.setattr(convert, "main", convert_batch)
  monkeypatch.setattr(episode_pipeline.EpisodePipeline, "_run", lambda *_a: None)
  process_import.process(folder, resume=True)
  assert calls == [("ep0002", "ep0003")]
  assert json.loads((folder / "status.json").read_text())["state"] == "complete"
  assert json.loads((folder / "progress.json").read_text())["completed"] == [
    "ep0001",
    "ep0002",
    "ep0003",
  ]
  assert original.read_bytes() == b"completed original"
  process_import.process(folder, resume=True)
  assert len(calls) == 1  # Terminal resume does not prepare or re-run any episode.
  data["episodes"][0]["capture_start"] += 0.1
  review.write_text(json.dumps(data))
  with pytest.raises(ValueError, match="Boundaries changed"):
    process_import.process(folder, resume=True)
  assert original.read_bytes() == b"completed original"


def test_converter_exit_is_recorded_as_failure(tmp_path, monkeypatch):
  folder = tmp_path / "job"
  output = folder / "output"
  (output / "episodes").mkdir(parents=True)
  (output / "base").mkdir()
  data = manifest("synthetic", [], [Episode("ep0001", 1.0, 4.0, 5.0)], [])
  data["reviewed"] = True
  (output / "episodes/synthetic.json").write_text(json.dumps(data))
  (folder / "import.json").write_text(
    json.dumps(
      {
        "hands": {
          "left": {"master": "left.insv", "files": [{"size": 100}]},
          "right": {"master": "right.insv", "files": [{"size": 100}]},
        }
      }
    )
  )
  (folder / "progress.json").write_text(
    json.dumps(dict(detected=True, manifest="synthetic.json"))
  )
  monkeypatch.setattr(process_import, "verify_job", lambda *_a: None)
  monkeypatch.setattr(
    process_import, "__file__", str(tmp_path / "scripts/process_import.py")
  )
  monkeypatch.setattr(
    parse_insv,
    "load_insv",
    lambda p: SimpleNamespace(capture={"serial_number": p.name}),
  )
  monkeypatch.setattr(episode_pipeline, "available_gpus", lambda _n: ["GPU-test"])

  def fail(*_args, **_kwargs):
    raise SystemExit("invalid synthetic capture")

  monkeypatch.setattr(convert, "main", fail)
  with pytest.raises(SystemExit, match="invalid synthetic capture"):
    process_import.process(folder, resume=True)
  assert json.loads((folder / "status.json").read_text())["state"] == "failed"
