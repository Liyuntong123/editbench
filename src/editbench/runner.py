import fcntl
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .datasets import dataset_digest, digest, file_digest, read_json
from .storage import git_state, write_image, write_json


def _source_state(config):
    source = Path(__file__).resolve().parent
    checkout = Path(config["upstream"]) if "upstream" in config else None
    files = {path.name: file_digest(path) for path in source.glob("*.py")}
    upstream_files = (
        {path.name: file_digest(path) for path in checkout.glob("*.py")}
        if checkout
        else {}
    )
    checkpoint = Path(config.get("backbone", {}).get("checkpoint", ""))
    configs = {}
    if checkpoint.is_absolute() and checkpoint.is_dir():
        for path in sorted(checkpoint.glob("*.json")) + sorted(
            checkpoint.glob("*/*.json")
        ):
            configs[str(path.relative_to(checkpoint))] = file_digest(path)
    return {
        "implementation_sha256": digest(
            {"framework": files, "upstream": upstream_files}
        ),
        "upstream": git_state(checkout),
        "checkpoint_config_sha256": digest(configs) if configs else None,
    }


def read_results(directory, samples):
    directory = Path(directory)
    records = {}
    for index, sample in enumerate(samples):
        record_path = directory / "records" / f"{index:06d}.json"
        row = read_json(record_path) if record_path.exists() else {"status": "pending"}
        if row["status"] == "ok":
            image_hash = file_digest(directory / row["image"])
            if not image_hash or image_hash != row.get("image_sha256"):
                row = {
                    "status": "failed",
                    "error": "Output image is missing or has changed",
                }
        records[sample["id"]] = row
    return records


def _run_locked(directory, config, dataset_type, samples):
    manifest = {
        "format_version": 1,
        "dataset": {
            "type": dataset_type,
            "sha256": dataset_digest(dataset_type, samples),
        },
        "config": config,
        "source": _source_state(config),
    }
    manifest_path = directory / "run.json"
    if manifest_path.exists() and manifest != read_json(manifest_path):
        raise ValueError(
            f"{directory} already contains a different run. Choose a new output directory."
        )
    write_json(directory / "samples.json", samples)
    write_json(manifest_path, manifest)
    (directory / "images").mkdir(exist_ok=True)
    (directory / "records").mkdir(exist_ok=True)
    rows = read_results(directory, samples)
    pending = [
        (index, sample)
        for index, sample in enumerate(samples)
        if rows[sample["id"]]["status"] not in {"ok", "skipped"}
    ]
    if pending:
        with TemporaryDirectory(dir=directory) as staging:
            job = Path(staging) / "job.json"
            write_json(job, {"config": config, "pending": pending})
            env = os.environ.copy()
            src = str(Path(__file__).resolve().parents[1])
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (src, env.get("PYTHONPATH", "")))
            )
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            with (directory / "worker.log").open("ab") as log:
                completed = subprocess.run(
                    [
                        config.get("python", sys.executable),
                        "-m",
                        "editbench.worker",
                        str(directory),
                        str(job),
                    ],
                    check=False,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            if completed.returncode:
                print(
                    f"{config['name']} worker exited {completed.returncode}. See {directory / 'worker.log'}.",
                    file=sys.stderr,
                )
    rows = read_results(directory, samples)
    ok = sum(row["status"] == "ok" for row in rows.values())
    print(f"{config['name']}: {ok}/{len(samples)} edited · {directory}", flush=True)
    return rows


def run_method(directory, config, dataset_type, samples):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A worker already owns {directory}") from error
        return _run_locked(directory, config, dataset_type, samples)


def edit_one(config, sample, output):
    from PIL import Image

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".png":
        raise ValueError("Use a .png output path")
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        row = run_method(root, config, "single", [sample])[sample["id"]]
        if row["status"] != "ok":
            log = root / "worker.log"
            if log.exists():
                print(
                    log.read_text(encoding="utf-8", errors="replace")[-16000:],
                    file=sys.stderr,
                )
            raise RuntimeError(row.get("error", "Worker exited without a result"))
        with Image.open(root / row["image"]) as image:
            write_image(output, image)
    return row
