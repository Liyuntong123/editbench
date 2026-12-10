import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def file_digest(path):
    try:
        with Path(path).open("rb") as stream:
            result = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()
    except (FileNotFoundError, IsADirectoryError):
        return None


def _image_path(root, value):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a dataset-relative image path, got {value}")
    return str((root / relative).absolute())


def _parsed(value, default):
    if isinstance(value, str):
        return json.loads(value) if value.strip() else default
    return default if value is None else value


def _sample(sample_id, annotation, root, category, fields):
    source_key, target_key = fields
    raw_mask = annotation.get("mask")
    mask = (
        [int(part) for part in raw_mask.split()]
        if isinstance(raw_mask, str)
        else raw_mask
    )
    return {
        "id": str(sample_id),
        "image": _image_path(root, annotation["image_path"]),
        "source_prompt": annotation[source_key],
        "target_prompt": annotation[target_key],
        "category": str(category),
        "mask": mask,
        "instruction": annotation.get(
            "editing_instruction", annotation.get("instruction", "")
        ),
        "blend_words": annotation.get("blended_word", ""),
        "aspects": {
            "mapping": _parsed(annotation.get("aspect_mapping"), {}),
            "actions": _parsed(annotation.get("edit_action"), {}),
            "blend_words": _parsed(annotation.get("blended_words"), []),
        },
    }


def _pie(root):
    mapping = read_json(root / "mapping_file.json")
    return [
        _sample(
            key,
            item,
            root / "annotation_images",
            item["editing_type_id"],
            ("original_prompt", "editing_prompt"),
        )
        for key, item in mapping.items()
    ]


def _pie_plus_plus(root):
    samples = []
    monolithic = root / "annotation.json"
    paths = (
        [monolithic] if monolithic.is_file() else sorted(root.glob("*/annotation.json"))
    )
    for path in paths:
        mapping = read_json(path)
        records = (
            mapping.items()
            if isinstance(mapping, dict)
            else ((item["id"], item) for item in mapping)
        )
        for key, item in records:
            path_category = Path(item["image_path"]).parts[0].split("_", 1)[0]
            folder_category = path.parent.name.split("_", 1)[0]
            category = folder_category if path != monolithic else path_category
            samples.append(
                _sample(
                    key,
                    item,
                    path.parent,
                    item.get("editing_type_id", category),
                    ("source_prompt", "target_prompt"),
                )
            )
    return samples


def _custom(root):
    mapping = read_json(root / "samples.json")
    return [
        _sample(
            item["id"],
            item,
            root,
            item.get("category", "custom"),
            ("source_prompt", "target_prompt"),
        )
        for item in mapping
    ]


def load_samples(config, limit=None, *, hash_images=True):
    loaders = {"pie-bench": _pie, "pie-bench-pp": _pie_plus_plus, "custom": _custom}
    name = config["type"]
    if name not in loaders:
        raise ValueError(f"Unknown dataset: {name}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    samples = sorted(loaders[name](Path(config["root"])), key=lambda item: item["id"])
    ids = [sample["id"] for sample in samples]
    if not ids:
        raise ValueError(f"No samples found for {name} at {config['root']}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate sample IDs in {name}")
    samples = samples[:limit]
    if hash_images:
        for sample in samples:
            sample["image_sha256"] = file_digest(sample["image"])
    return samples


def dataset_digest(dataset_type, samples):
    portable = [
        {key: value for key, value in sample.items() if key != "image"}
        for sample in samples
    ]
    return digest({"type": dataset_type, "samples": portable})
