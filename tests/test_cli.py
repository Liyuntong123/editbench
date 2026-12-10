import json

from PIL import Image

from editbench.cli import main


def test_identity_bench_smoke(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    Image.new("RGB", (8, 8), "green").save(data / "sample.png")
    (data / "samples.json").write_text(
        json.dumps(
            [
                {
                    "id": "sample",
                    "image_path": "sample.png",
                    "source_prompt": "green",
                    "target_prompt": "blue",
                }
            ]
        ),
        encoding="utf-8",
    )
    method = tmp_path / "identity.yaml"
    method.write_text("method: identity\nname: identity\n", encoding="utf-8")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        "dataset:\n  type: custom\n  root: data\n"
        "methods:\n  - identity.yaml\noutput: runs\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"

    assert main(["bench", "--config", str(experiment), "--output", str(output)]) == 0

    summary = json.loads((output / "report" / "summary.json").read_text(encoding="utf-8"))
    assert summary["common_success"] == 1
    assert summary["common_scored"] == 0
    assert (output / "identity" / "images" / "000000.png").is_file()
