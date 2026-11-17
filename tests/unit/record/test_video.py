"""Video ingest: SPS-normalizing remux and VideoStream chunk production."""

from pathlib import Path

import numpy as np
import pytest
from rerun.chunk import Chunk
from specialist_dataset import schema

from specialist.record.video import materialized_video, normalize_h264, video_chunks
from tests.record_fixtures import encode_clip

_FRAMES = 12
_RATE = 30
# Wide enough to keep every frame.
_WHOLE_CLIP = (-10.0, 10.0)


@pytest.fixture(scope="module")
def h264_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
  return encode_clip(
    tmp_path_factory.mktemp("clip") / "clip.mp4", _FRAMES, rate=_RATE, bframes=True
  )


@pytest.fixture(scope="module")
def clean_clip(tmp_path_factory: pytest.TempPathFactory, h264_clip: Path) -> Path:
  return normalize_h264(h264_clip, tmp_path_factory.mktemp("clean") / "clean.mp4")


def _samples(chunk: Chunk) -> bool:
  """Whether the chunk holds frames; sync-sample marks come in a chunk of their own."""
  return "VideoStream:sample" in chunk.to_record_batch().schema.names


def _collect(clip: Path, shift: float) -> tuple[list[object], list[int], list[bool]]:
  stream = video_chunks(clip, "image/cam/front", time_shift=shift, window=_WHOLE_CLIP)
  static, times, sync = [], [], []
  for chunk in stream.to_chunks():
    assert chunk.entity_path == "/image/cam/front"
    if chunk.is_static:
      static.append(chunk)
      continue
    batch = chunk.to_record_batch()
    names = batch.schema.names
    if "VideoStream:sample" in names:
      times += [v.value for v in batch.column(names.index("video_time"))]
    if "VideoStream:is_keyframe" in names:
      sync += [
        bool(v.as_py()) for v in batch.column(names.index("VideoStream:is_keyframe"))
      ]
  return static, times, sync


def _keyframe_frames(clip: Path, shift: float) -> list[tuple[int, int]]:
  """Every surviving video frame as ``(session time, keyframe index)``, sorted."""
  frames: list[tuple[int, int]] = []
  for chunk in video_chunks(
    clip, "image/t/front", time_shift=shift, window=(0.0, 10.0)
  ).to_chunks():
    if not _samples(chunk):
      continue
    batch = chunk.to_record_batch()
    names = batch.schema.names
    assert schema.KEYFRAME_TIMELINE in names, "keyframe index missing from chunk"
    t = batch.column(names.index(schema.TIMELINE))
    k = batch.column(names.index(schema.KEYFRAME_TIMELINE))
    frames.extend((t[i].value, k[i].as_py()) for i in range(batch.num_rows))
  frames.sort()
  return frames


def test_normalize_and_chunks(clean_clip: Path) -> None:
  static, times, sync = _collect(clean_clip, shift=0.0)
  assert len(static) == 1
  assert len(times) == _FRAMES
  assert times == sorted(times)
  assert times[0] == 0
  frame_ns = round(1e9 / _RATE)
  assert abs(times[1] - frame_ns) <= 1
  assert sync[0] is True


def test_materialized_lens_survives_deleted_temporary_mp4(
  h264_clip: Path, tmp_path: Path
) -> None:
  temporary = tmp_path / "temporary.mp4"
  stream = materialized_video(h264_clip, temporary, "image/cam/front", 0.5, _WHOLE_CLIP)
  assert not temporary.exists()
  assert h264_clip.exists()
  chunks = stream.to_chunks()
  rows = [
    row
    for c in chunks
    if _samples(c)
    for row in c.to_record_batch().column(schema.TIMELINE)
  ]
  assert len(rows) == _FRAMES
  assert rows[0].value == 500_000_000


def test_time_shift(clean_clip: Path) -> None:
  _, unshifted, _ = _collect(clean_clip, shift=0.0)
  _, shifted, _ = _collect(clean_clip, shift=0.5)
  assert shifted == [t + 500_000_000 for t in unshifted]


def test_window_keeps_and_drops_chunks(clean_clip: Path) -> None:
  def rows(window: tuple[float, float]) -> int:
    stream = video_chunks(clean_clip, "image/cam/front", time_shift=0.0, window=window)
    return sum(c.num_rows for c in stream.to_chunks() if _samples(c))

  # A chunk overlapping the window survives whole; one entirely outside drops.
  assert rows((0.0, 10.0)) == _FRAMES
  assert rows((0.2, 10.0)) == _FRAMES
  assert rows((100.0, 200.0)) == 0


def test_remux_failure_raises(tmp_path: Path) -> None:
  bogus = tmp_path / "bogus.mp4"
  bogus.write_bytes(b"not a video")
  with pytest.raises(RuntimeError, match="ffmpeg remux"):
    normalize_h264(bogus, tmp_path / "out.mp4")


def test_keyframe_timeline_buckets_on_the_session_clock(h264_clip: Path) -> None:
  """A capture shifted two frames into the session buckets by session frame number."""
  rows = _keyframe_frames(h264_clip, shift=2.0 / _RATE)
  period = float(np.median(np.diff([t for t, _ in rows])))
  stride = schema.keyframe_stride(schema.NS_PER_SECOND / period)
  expected = schema.keyframe_index(np.arange(len(rows)) + 2, stride)
  assert [k for _, k in rows] == expected.tolist()


def test_dropped_sync_sample_markers_fail_ingest(tmp_path: Path) -> None:
  """Transcoding a short-GOP B-frame clip marks only its first sync sample."""
  clip = encode_clip(tmp_path / "bframes.mp4", _RATE, rate=_RATE, gop=5, bframes=True)
  clean = normalize_h264(clip, tmp_path / "clean.mp4")
  stream = video_chunks(clean, "image/cam/front", time_shift=0.0, window=_WHOLE_CLIP)
  with pytest.raises(RuntimeError, match="randomly accessible"):
    stream.to_chunks()


@pytest.mark.parametrize("rate", [30.0, 30000 / 1001])
@pytest.mark.parametrize(
  "shift,window",
  [
    (0.0, (2.2, 4.3)),
    (-1.873, (1.4, 4.1)),
    (0.0, (0.0, 1.0)),
    (0.0, (8.8, 10.0)),
    (1 / 60, (2.2, 4.3)),
    (1001 / 60000, (8.8, 10.0)),
  ],
)
def test_windowed_remux_preserves_frames_and_session_clock(
  tmp_path: Path, rate: float, shift: float, window: tuple[float, float]
) -> None:
  """Real synthetic H.264: seek, GOP tails, fractional clocks, and end of file."""
  clip = encode_clip(tmp_path / "source.mp4", 300, rate=rate, gop=15)
  full = normalize_h264(clip, tmp_path / "full.mp4")

  def samples(stream):
    rows = []
    for chunk in stream.to_chunks():
      if not _samples(chunk):
        continue
      batch = chunk.to_record_batch()
      rows.extend(
        zip(
          [v.value for v in batch.column(schema.TIMELINE)],
          batch.column(schema.KEYFRAME_TIMELINE).to_pylist(),
          batch.column("VideoStream:sample").to_pylist(),
          strict=True,
        )
      )
    return rows

  expected = samples(video_chunks(full, "image/cam/front", shift, window))
  actual = samples(
    materialized_video(clip, tmp_path / "short.mp4", "image/cam/front", shift, window)
  )
  assert actual and len(actual) == len(expected)
  for (ta, ka, pa), (te, ke, pe) in zip(actual, expected, strict=True):
    assert abs(ta - te) <= 1
    assert ka == ke
    assert pa == pe  # Same compressed samples, without re-encoding.
  assert not (tmp_path / "short.mp4").exists()
  assert clip.exists()


def test_seeked_mp4_is_smaller_and_retains_absolute_packet_timestamps(
  tmp_path: Path,
) -> None:
  import av

  from specialist.record.video import _remux_window

  clip = encode_clip(tmp_path / "source.mp4", 1800, rate=30, gop=15)
  bounds = _remux_window(clip, (40.2, 42.3))
  assert bounds is not None
  partial = normalize_h264(clip, tmp_path / "short.mp4", seek=bounds[0], stop=bounds[1])
  assert partial.stat().st_size < clip.stat().st_size / 4
  with av.open(str(partial)) as container:
    packets = [p for p in container.demux(container.streams.video[0]) if p.size]
    assert packets[0].is_keyframe
    assert float(packets[0].pts * packets[0].time_base) == pytest.approx(40.0)
    assert float(packets[-1].pts * packets[-1].time_base) > 42.3


def test_b_frame_capture_uses_original_compatibility_path(h264_clip: Path) -> None:
  from specialist.record.video import _remux_window

  assert _remux_window(h264_clip, (0.1, 0.2)) is None
