"""Linux worker: verify an uploaded capture, detect episodes, then await review."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from specialist.ingest import (  # noqa: E402
  conversion_space,
  read_json,
  verify_job,
  write_json,
)


def require_space(folder: Path, required: int) -> None:
  free = shutil.disk_usage(folder).free
  if free < required:
    raise ValueError(
      f"Need {required / 1024**3:.1f} GiB free for the next stage; "
      f"only {free / 1024**3:.1f} GiB available. Free space and resume."
    )


def discard_base(path: Path, output: Path) -> None:
  """Release only a reconstructible generated base, never raw camera data."""
  if path.parent != output / "base" or not path.resolve().is_relative_to(
    output.resolve()
  ):
    raise ValueError("Refusing to remove a base outside this job's output")
  path.unlink(missing_ok=True)


def process(folder: Path, resume: bool) -> None:
  import fcntl

  folder = folder.resolve()
  repo = Path(__file__).resolve().parents[1]
  status_path = folder / "status.json"
  progress_path = folder / "progress.json"

  def status(state: str, **fields: object) -> None:
    write_json(status_path, dict(state=state, pid=os.getpid(), **fields))

  with (folder / "worker.lock").open("w") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      return
    try:
      status("queued")
      # One import job owns the checkout; its episode workers run concurrently.
      with (repo / ".import-processing.lock").open("w") as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX)
        status("verifying")
        job = read_json(folder / "import.json")
        verify_job(folder, job)
        progress = read_json(progress_path) if progress_path.exists() else {}
        output = folder / "output"
        temporary = folder / ".tmp"
        temporary.mkdir(exist_ok=True)
        masters = [
          str(folder / job["hands"][hand]["master"]) for hand in ("left", "right")
        ]

        def run(script: str, *arguments: str) -> None:
          print(f"Running {script}", flush=True)
          subprocess.run(
            [sys.executable, f"scripts/{script}.py", *arguments],
            cwd=repo,
            check=True,
            env={**os.environ, "TMPDIR": str(temporary)},
          )

        conversion = [
          "--input-insvs",
          *masters,
          "--output-dir",
          str(output),
          "--low-disk",
          "--imu-sync-fallback",
        ]
        if not progress.get("detected"):
          require_space(folder, conversion_space(job))
          status("detecting")
          run("convert", *conversion, "--detect-episodes", "--overwrite")
          candidates = list((output / "episodes").glob("*.json"))
          if len(candidates) != 1:
            raise ValueError("Expected exactly one episode manifest")
          progress.update(detected=True, manifest=candidates[0].name)
          write_json(progress_path, progress)
        manifest_path = output / "episodes" / progress["manifest"]
        manifest = read_json(manifest_path)
        if not resume or manifest.get("reviewed") is not True:
          status(
            "awaiting_review",
            manifest=str(manifest_path),
            candidates=len(manifest.get("episodes", [])),
          )
          return
        from specialist_dataset.episodes import read_manifest

        session_id = str(manifest["session_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
          raise ValueError("Invalid source session ID")
        # Validate all reviewed paths/ranges before deleting any generated file.
        read_manifest(manifest_path, session_id, (float("-inf"), float("inf")))
        from specialist.ingest import digest

        fingerprint = digest(manifest_path)
        from specialist_dataset.schema import camera_slots

        from specialist.loader.parse_insv import load_insv

        serials = [
          str(load_insv(Path(p)).capture.get("serial_number", "")) for p in masters
        ]
        left_slot = camera_slots(serials)[0]
        if progress.get("split") and progress.get("manifest_sha256") != fingerprint:
          raise ValueError(
            "Boundaries changed after export; create a new job to reprocess"
          )
        if not progress.get("split"):
          progress.update(split=True, manifest_sha256=fingerprint, completed=[])
          write_json(progress_path, progress)
        progress.setdefault("rejected", {})
        # Full review video is reconstructible from the retained INSV originals.
        discard_base(output / "base" / f"{session_id}.rrd", output)
        from scripts.convert import Args as ConvertArgs
        from scripts.convert import main as convert_episodes
        from specialist.episode_pipeline import EpisodePipeline, available_gpus

        pending = tuple(
          e["episode_id"]
          for e in manifest["episodes"]
          if e["episode_id"] not in progress["completed"]
          and e["episode_id"] not in progress["rejected"]
        )
        for episode in manifest["episodes"]:
          if episode["episode_id"] not in pending:
            discard_base(
              output / "base" / f"{session_id}_{episode['episode_id']}.rrd", output
            )
        if pending:
          devices = available_gpus(job.get("processing_workers", 2))
          pipeline = EpisodePipeline(
            folder, repo, session_id, left_slot, job, progress, devices, status
          )
          try:
            convert_episodes(
              ConvertArgs(
                input_insvs=tuple(Path(p) for p in masters),
                output_dir=output,
                episodes=manifest_path,
                episode_ids=pending,
                low_disk=True,
                imu_sync_fallback=True,
                overwrite=True,
              ),
              before_export=pipeline.before_export,
              after_export=pipeline.after_export,
              temporary_dir=temporary,
            )
          except BaseException:
            pipeline.finish(failed=True)
            raise
          else:
            pipeline.finish()
        status(
          "complete_with_rejections" if progress["rejected"] else "complete",
          episodes=len(progress["completed"]),
          rejected=len(progress["rejected"]),
          output=str(output),
        )
    except (Exception, SystemExit) as exc:
      status("failed", error=str(exc), log=str(folder / "worker.log"))
      traceback.print_exc()
      raise


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--job-dir", type=Path, required=True)
  parser.add_argument("--resume", action="store_true")
  args = parser.parse_args()
  process(args.job_dir, args.resume)
