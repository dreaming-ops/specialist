"""A session names itself from the capture that defines its clock."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts import convert
from scripts.convert import session_name


def test_session_name_pairs_the_start_instant_with_the_device() -> None:
  master = Path("VID_20260908_044638_00_001.insv")
  assert session_name(master, "IAQEB2601UVVAJ") == "20260908_044638_IAQEB2601UVVAJ"
  assert session_name(master, "IAQEB2601UVVAJ") < session_name(
    Path("VID_20260908_044840_00_002.insv"), "IAQEB2601UVVAJ"
  )


def test_session_name_refuses_a_capture_it_cannot_name() -> None:
  with pytest.raises(SystemExit, match="no capture instant or serial"):
    session_name(Path("clip.insv"), "IAQEB2601UVVAJ")
  with pytest.raises(SystemExit, match="no capture instant or serial"):
    session_name(Path("VID_20260908_044638_00_001.insv"), "")


@pytest.mark.parametrize("sync_method", ["single", "audio", "imu"])
def test_split_preserves_clock_and_telemetry_windows(
  tmp_path, monkeypatch, sync_method
) -> None:
  """Exercise conversion orchestration without camera IO or a native solve."""
  import json

  from specialist_dataset.episodes import Episode, manifest

  source = Path("VID_20260908_044638_00_001.insv")
  other = Path("VID_20260908_044640_00_002.insv")
  name = session_name(source, "serial")
  episode = Episode("ep0001", 3.0, 12.0, 13.0, "stack")
  data = manifest(name, [], [episode], [])
  data["reviewed"] = True
  review = tmp_path / "episodes.json"
  review.write_text(json.dumps(data))
  monkeypatch.setattr(
    convert.sys,
    "stdout",
    SimpleNamespace(
      reconfigure=lambda **_kw: None, write=lambda _x: None, flush=lambda: None
    ),
  )
  monkeypatch.setattr(
    convert,
    "load_insv",
    lambda p: SimpleNamespace(
      capture={"serial_number": "serial" if p == source else "serial2"},
      imu_timestamps=None,
      accel=None,
    ),
  )

  def audio_sync(*_args):
    if sync_method == "imu":
      raise RuntimeError("audio alignment is ambiguous")
    return SimpleNamespace(offset=-1.87, peak_ratio=3)

  monkeypatch.setattr(convert, "sync_two_captures", audio_sync)
  monkeypatch.setattr(
    convert,
    "sync_two_imus",
    lambda *_args: SimpleNamespace(
      offset=-1.87, confidence=23, matches=23, residual_seconds=0.034
    ),
  )
  monkeypatch.setattr(
    convert, "probe_capture", lambda p: SimpleNamespace(duration=60, rear_path=p)
  )
  monkeypatch.setattr(convert, "normalize_h264", lambda _src, dst: dst)
  calls = []

  def video(mp4, entity, time_shift, window):
    calls.append(("video", time_shift, window))
    return None

  def telemetry(slot, insv, time_shift, window):
    calls.append(("telemetry", time_shift, window))
    return []

  monkeypatch.setattr(convert, "video_chunks", video)
  monkeypatch.setattr(convert, "imu_chunks", telemetry)
  monkeypatch.setattr(convert, "exposure_chunks", telemetry)
  monkeypatch.setattr(convert, "calibration_chunks", lambda *_a: [])
  clocks = []
  monkeypatch.setattr(convert, "capture_chunk", lambda *args: clocks.append(args[3:]))
  monkeypatch.setattr(convert, "write_review", lambda *_a: None)
  monkeypatch.setattr(
    convert, "write_base_recording", lambda path, *_a: path.write_bytes(b"test")
  )
  convert.main(
    convert.Args(
      input_insvs=(source,) if sync_method == "single" else (source, other),
      output_dir=tmp_path,
      episodes=review,
      imu_sync_fallback=sync_method == "imu",
    )
  )
  assert len(calls) == (4 if sync_method == "single" else 8)
  assert all(shift == 0 and window == (3, 13) for _, shift, window in calls[:4])
  assert all(shift == 1.87 and window == (3, 13) for _, shift, window in calls[4:])
  assert clocks[0][2] == "reference"
  if sync_method != "single":
    assert clocks[1] == (
      1.87,
      23 if sync_method == "imu" else 3,
      "imu_triple_taps" if sync_method == "imu" else "audio",
    )
  metadata = json.loads((tmp_path / "base" / f"{name}_ep0001.episode.json").read_text())
  assert metadata["task_end"] == 12
  assert metadata["task"] == "stack"
  assert metadata["source_session"] == name
  assert not (tmp_path / "base" / f"{name}.rrd").exists()


def test_batched_synthetic_video_and_telemetry_prepare_cameras_once(
  tmp_path, monkeypatch
):
  import json
  import shutil
  from dataclasses import replace

  import numpy as np
  from specialist_dataset import schema
  from specialist_dataset.episodes import Episode, manifest
  from specialist_dataset.read import Recording

  from tests.record_fixtures import encode_clip, synthetic_insv

  clip = encode_clip(tmp_path / "synthetic.mp4", 360, rate=30, gop=15)
  masters = tuple(tmp_path / f"VID_20260101_120000_00_00{i}.insv" for i in (1, 2))
  for master in masters:
    shutil.copyfile(clip, master)
    shutil.copyfile(clip, master.with_name(master.name.replace("_00_", "_10_")))
  loaded, sync_calls = [], []
  t = np.arange(0, 12, 0.01)

  def load(path):
    loaded.append(path)
    index = masters.index(path)
    return replace(
      synthetic_insv(),
      capture={"serial_number": f"synthetic{index}"},
      imu_timestamps=t,
      gyro=np.zeros((len(t), 3)),
      accel=np.tile([0.0, 0.0, 9.81], (len(t), 1)),
      exposure_timestamps=t,
      exposure_durations=np.full(len(t), 0.002),
    )

  def sync(*args):
    sync_calls.append(args)
    return SimpleNamespace(offset=0.27, peak_ratio=4.0)

  monkeypatch.setattr(convert, "load_insv", load)
  monkeypatch.setattr(convert, "sync_two_captures", sync)
  monkeypatch.setattr(
    convert.sys,
    "stdout",
    SimpleNamespace(
      reconfigure=lambda **_kw: None, write=lambda _s: None, flush=lambda: None
    ),
  )
  sid = session_name(masters[0], "synthetic0")
  episodes = [
    Episode("ep0001", 1.0, 4.0, 4.2),
    Episode("ep0002", 5.0, 8.0, 8.2),
    Episode("ep0003", 9.0, 11.1, 11.4),
  ]
  data = manifest(sid, [], episodes, [])
  data["reviewed"] = True
  review = tmp_path / "review.json"
  review.write_text(json.dumps(data))
  callbacks = []
  convert.main(
    convert.Args(
      input_insvs=masters,
      output_dir=tmp_path / "out",
      episodes=review,
      episode_ids=("ep0001", "ep0002"),
      low_disk=True,
    ),
    before_export=lambda ep, _path: callbacks.append(("before", ep.episode_id)),
    after_export=lambda ep, _path: callbacks.append(("after", ep.episode_id)),
  )
  assert loaded == list(masters) and len(sync_calls) == 1
  assert callbacks == [
    (phase, ep.episode_id) for ep in episodes[:2] for phase in ("before", "after")
  ]
  assert len(list((tmp_path / "out/base").glob("*.rrd"))) == 2
  for ep in episodes[:2]:
    with Recording(tmp_path / "out/base" / f"{sid}_{ep.episode_id}.rrd") as rec:
      for slot, shift in [("cam00", 0), ("cam01", -0.27)]:
        times, gyro = rec.scalars(schema.imu_signal(slot, "gyro"), 3)
        selected = (
          t[(t + shift >= ep.capture_start) & (t + shift <= ep.capture_end)] + shift
        )
        np.testing.assert_allclose(times, selected, atol=1e-9)
        assert np.all(gyro == 0)
        assert rec.row(schema.camera(slot))["clock_shift"] == [shift]
        assert rec.row(schema.lens(slot, "rear"))
        for lens in schema.LENSES:
          frames = rec.series(f"/{schema.video(slot, lens)}")
          assert frames.num_rows > 0
