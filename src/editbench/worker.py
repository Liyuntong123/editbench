import argparse
import importlib.metadata
import platform
import sys
import traceback
from pathlib import Path
from time import perf_counter

from PIL import Image

from .datasets import file_digest, read_json
from .methods import EditInput, SkipEdit, create_method
from .storage import write_image, write_json


def runtime_details(torch, device):
    packages = {}
    for name in ("Pillow", "torch", "diffusers", "transformers", "accelerate", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "packages": packages,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device is not None else None,
        "cuda": torch.version.cuda if torch is not None else None,
    }


def measure_edit(editor, request, torch, cuda):
    if cuda is not None:
        torch.cuda.synchronize(cuda)
        torch.cuda.reset_peak_memory_stats(cuda)
    start = perf_counter()
    result = editor.edit(request)
    if cuda is not None:
        torch.cuda.synchronize(cuda)
    seconds = perf_counter() - start
    memory = torch.cuda.max_memory_allocated(cuda) if cuda is not None else None
    return result, seconds, memory


def run_job(root, job_path):
    root = Path(root)
    job = read_json(job_path)
    config = job["config"]
    torch = None
    cuda = None
    try:
        editor = create_method(config)
        if config.get("device", "").startswith("cuda"):
            import torch

            cuda = torch.device(config["device"])
        details = runtime_details(torch, cuda)
        runtime_path = root / "runtime.json"
        if runtime_path.exists() and read_json(runtime_path) != details:
            raise ValueError(
                "Runtime changed since the original run. Use a new output directory."
            )
        write_json(runtime_path, details)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        for index, _ in job["pending"]:
            write_json(
                root / "records" / f"{index:06d}.json",
                {"status": "failed", "error": message},
            )
        raise

    for index, sample in job["pending"]:
        record_path = root / "records" / f"{index:06d}.json"
        image_path = root / "images" / f"{index:06d}.png"
        try:
            with Image.open(sample["image"]) as opened:
                image = opened.convert("RGB")
            conditions = {
                key: sample[key] for key in config["conditions"] if key in sample
            }
            request = EditInput(
                image,
                sample["source_prompt"],
                sample["target_prompt"],
                config["seed"],
                conditions,
            )
            result, seconds, memory = measure_edit(editor, request, torch, cuda)
            write_image(image_path, result.image)
            write_json(
                record_path,
                {
                    "status": "ok",
                    "image": image_path.relative_to(root).as_posix(),
                    "image_sha256": file_digest(image_path),
                    "steps": result.steps,
                    "nfe": result.nfe,
                    "seconds": seconds,
                    "peak_cuda_allocated_bytes": memory,
                    "image_size": list(result.image.size),
                    "conditions": sorted(
                        key for key, value in conditions.items() if value
                    ),
                    "details": result.details,
                },
            )
        except SkipEdit as reason:
            write_json(record_path, {"status": "skipped", "error": str(reason)})
        except Exception as error:  # noqa: BLE001 - preserve failures from editing plugins
            traceback.print_exc()
            write_json(
                record_path,
                {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("job")
    args = parser.parse_args()
    run_job(args.root, args.job)
