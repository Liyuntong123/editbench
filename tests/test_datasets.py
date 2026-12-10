import json

import pytest
from PIL import Image

from editbench.datasets import dataset_digest, load_samples


def _write_dataset(root, samples):
    root.mkdir(parents=True)
    for sample in samples:
        Image.new("RGB", (8, 8), color=sample.get("color", "red")).save(
            root / sample["image_path"]
        )
    (root / "samples.json").write_text(json.dumps(samples), encoding="utf-8")


def test_custom_dataset_normalizes_and_fingerprints(tmp_path):
    root = tmp_path / "dataset"
    _write_dataset(
        root,
        [
            {
                "id": "b",
                "image_path": "b.png",
                "source_prompt": "cat",
                "target_prompt": "dog",
            },
            {
                "id": "a",
                "image_path": "a.png",
                "source_prompt": "day",
                "target_prompt": "night",
                "category": "light",
            },
        ],
    )

    samples = load_samples({"type": "custom", "root": root})

    assert [sample["id"] for sample in samples] == ["a", "b"]
    assert samples[0]["category"] == "light"
    assert samples[0]["image_sha256"]
    first = dataset_digest("custom", samples)
    samples[0]["target_prompt"] = "sunset"
    assert dataset_digest("custom", samples) != first


def test_custom_dataset_rejects_path_traversal(tmp_path):
    root = tmp_path / "dataset"
    _write_dataset(
        root,
        [
            {
                "id": "a",
                "image_path": "../outside.png",
                "source_prompt": "cat",
                "target_prompt": "dog",
            }
        ],
    )

    with pytest.raises(ValueError, match="dataset-relative"):
        load_samples({"type": "custom", "root": root})
