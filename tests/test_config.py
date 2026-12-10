
import pytest
import yaml

from editbench.config import expand, experiment_config, method_config


def test_expand_uses_environment_and_default(monkeypatch):
    monkeypatch.setenv("EDITBENCH_TEST_VALUE", "from-env")
    assert expand("${EDITBENCH_TEST_VALUE}") == "from-env"
    assert expand("${EDITBENCH_TEST_MISSING:-fallback}") == "fallback"
    with pytest.raises(ValueError, match="Set EDITBENCH_TEST_MISSING"):
        expand("${EDITBENCH_TEST_MISSING}")


def test_method_config_resolves_paths_and_conditions(tmp_path, monkeypatch):
    monkeypatch.setenv("EDITBENCH_CHECKPOINT", "./checkpoints/model")
    config_path = tmp_path / "method.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "method": "flowedit",
                "name": "flowedit_test",
                "upstream": "../upstream",
                "conditions": ["blend_words"],
                "backbone": {"checkpoint": "${EDITBENCH_CHECKPOINT}"},
                "params": {"n_min": 1},
            }
        ),
        encoding="utf-8",
    )

    config = method_config(config_path)

    assert config["upstream"] == str((tmp_path / "../upstream").resolve())
    assert config["backbone"]["checkpoint"] == str(tmp_path / "checkpoints/model")
    assert config["conditions"] == ["blend_words"]
    assert config["seed"] == 0


def test_experiment_rejects_duplicate_method_names(tmp_path):
    method = tmp_path / "method.yaml"
    method.write_text("method: identity\nname: duplicate\n", encoding="utf-8")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "dataset": {"type": "custom", "root": "data"},
                "methods": ["method.yaml", "method.yaml"],
                "output": "runs",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="distinct method runs"):
        experiment_config(experiment)
