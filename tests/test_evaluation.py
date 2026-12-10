from PIL import Image

from editbench.datasets import file_digest
from editbench.evaluation import DIAGNOSTIC, score_run
from editbench.storage import write_json


def test_diagnostic_score_cache_reuses_valid_results(tmp_path):
    source = tmp_path / "source.png"
    output = tmp_path / "output.png"
    Image.new("RGB", (8, 8), "red").save(source)
    Image.new("RGB", (8, 8), "blue").save(output)
    sample = {
        "id": "sample",
        "image": str(source),
        "image_sha256": file_digest(source),
        "source_prompt": "red",
        "target_prompt": "blue",
        "category": "color",
    }
    row = {
        "status": "ok",
        "image": "output.png",
        "image_sha256": file_digest(output),
        "steps": 0,
        "nfe": 0,
        "seconds": 0.1,
    }
    write_json(tmp_path / "samples.json", [sample])
    write_json(
        tmp_path / "run.json",
        {"dataset": {"type": "custom", "sha256": "test"}},
    )
    (tmp_path / "records").mkdir()
    write_json(tmp_path / "records" / "000000.json", row)

    calls = []

    def evaluator(_sample, _source, _target, _metrics):
        calls.append(1)
        return {DIAGNOSTIC: 10.0}

    config = {"protocol": "diagnostic"}
    score_run(tmp_path, config, evaluator=evaluator)
    score_run(tmp_path, config, evaluator=evaluator)
    assert len(calls) == 1

    row["seconds"] = 0.2
    write_json(tmp_path / "records" / "000000.json", row)
    score_run(tmp_path, config, evaluator=evaluator)
    assert len(calls) == 2
