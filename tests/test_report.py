from PIL import Image

from editbench.datasets import digest, file_digest
from editbench.report import compare_runs
from editbench.storage import write_json


def _write_run(root, name, samples, scored_ids):
    root.mkdir()
    write_json(
        root / "run.json",
        {
            "dataset": {"type": "custom", "sha256": "same-dataset"},
            "config": {"name": name},
            "source": {},
        },
    )
    write_json(root / "samples.json", samples)
    (root / "records").mkdir()
    (root / "images").mkdir()
    scores = {}
    for index, sample in enumerate(samples):
        image_path = root / "images" / f"{index:06d}.png"
        Image.new("RGB", (8, 8), "blue").save(image_path)
        row = {
            "status": "ok",
            "image": f"images/{index:06d}.png",
            "image_sha256": file_digest(image_path),
            "steps": 0,
            "nfe": 0,
            "seconds": 0.1,
        }
        write_json(root / "records" / f"{index:06d}.json", row)
        if sample["id"] in scored_ids:
            scores[sample["id"]] = {
                "output_signature": digest(row),
                "metrics": {"score": float(index + 1)},
            }
    write_json(
        root / "scores.json",
        {"protocol": {"metrics": ["score"]}, "samples": scores},
    )


def test_compare_runs_distinguishes_success_from_scored(tmp_path):
    samples = []
    for index, sample_id in enumerate(["a", "b"]):
        image = tmp_path / f"source-{index}.png"
        Image.new("RGB", (8, 8), "red").save(image)
        samples.append(
            {
                "id": sample_id,
                "image": str(image),
                "image_sha256": file_digest(image),
                "source_prompt": "red",
                "target_prompt": "blue",
                "category": "color",
            }
        )
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_run(first, "first", samples, {"a", "b"})
    _write_run(second, "second", samples, {"a"})

    summary = compare_runs([first, second], tmp_path / "report")

    assert summary["common_success"] == 2
    assert summary["common_scored"] == 1
    assert summary["runs"]["first"]["common_scored"]["expected"] == 1
    assert summary["runs"]["second"]["common_scored"]["expected"] == 1
    assert "1 common scored edits" in (tmp_path / "report" / "index.html").read_text(
        encoding="utf-8"
    )
