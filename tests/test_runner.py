from pathlib import Path

from PIL import Image

import editbench
from editbench.datasets import digest, file_digest
from editbench.runner import _plugin_state, _source_state, read_results
from editbench.storage import write_json


def test_source_state_hashes_complete_framework_tree():
    source = Path(editbench.__file__).resolve().parent
    framework = {
        path.relative_to(source).as_posix(): file_digest(path)
        for path in sorted(source.rglob("*.py"))
    }
    expected = digest({"framework": framework, "upstream": {}})

    assert "web/__init__.py" in framework
    assert _source_state({})["implementation_sha256"] == expected


def test_plugin_state_tracks_module_content(tmp_path, monkeypatch):
    module = tmp_path / "editbench_test_plugin.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    first = _plugin_state("editbench_test_plugin")
    module.write_text("VALUE = 2\n", encoding="utf-8")
    second = _plugin_state("editbench_test_plugin")

    assert first["module"] == "editbench_test_plugin"
    assert first["sha256"] != second["sha256"]


def test_read_results_degrades_corrupt_record(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    (records / "000000.json").write_text("{not-json", encoding="utf-8")

    row = read_results(tmp_path, [{"id": "sample"}])["sample"]

    assert row["status"] == "failed"
    assert row["error"].startswith("Invalid result record:")


def test_read_results_marks_missing_output_failed(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    write_json(
        records / "000000.json",
        {"status": "ok", "image": "images/missing.png", "image_sha256": "missing"},
    )

    row = read_results(tmp_path, [{"id": "sample"}])["sample"]

    assert row["status"] == "failed"
    assert row["error"] == "Output image is missing or has changed"


def test_read_results_keeps_valid_output(tmp_path):
    images = tmp_path / "images"
    records = tmp_path / "records"
    images.mkdir()
    records.mkdir()
    image_path = images / "000000.png"
    Image.new("RGB", (4, 4), "blue").save(image_path)
    write_json(
        records / "000000.json",
        {
            "status": "ok",
            "image": "images/000000.png",
            "image_sha256": file_digest(image_path),
        },
    )

    row = read_results(tmp_path, [{"id": "sample"}])["sample"]

    assert row["status"] == "ok"
