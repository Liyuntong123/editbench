import math
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageStat

from .adapters import upstream_imports
from .datasets import digest, file_digest, read_json
from .runner import read_results
from .storage import git_state, write_json

PIE_METRICS = (
    "structure_distance",
    "psnr_unedit_part",
    "lpips_unedit_part",
    "mse_unedit_part",
    "ssim_unedit_part",
    "clip_similarity_source_image",
    "clip_similarity_target_image",
    "clip_similarity_target_image_edit_part",
)
DIAGNOSTIC = "pixel_mae_rgb_0_to_255"


def _serializable(number):
    number = float(number)
    if math.isnan(number):
        return None
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return number


def _diagnostic(_sample, source, target, _metrics):
    if source.size != target.size:
        raise ValueError(
            "The pixel diagnostic requires matching source and output sizes"
        )
    mean = ImageStat.Stat(ImageChops.difference(target, source)).mean
    return {DIAGNOSTIC: sum(mean) / len(mean)}


class OfficialPie:
    def __init__(self, config):
        import numpy as np

        self.np = np
        with upstream_imports(config, "evaluation/evaluate.py"):
            from evaluation import matrics_calculator
            from evaluation.evaluate import calculate_metric, mask_decode

        self.calculate = calculate_metric
        self.decode = mask_decode
        self.calculator = self._build(matrics_calculator, config)

    @staticmethod
    def _build(module, config):
        checkpoint = config.get("clip_checkpoint")
        if not checkpoint:
            return module.MetricsCalculator(config.get("device", "cuda:0"))
        from transformers import CLIPModel, CLIPProcessor

        original_clip_score = module.CLIPScore

        def load_clip():
            model = CLIPModel.from_pretrained(checkpoint, local_files_only=True)
            processor = CLIPProcessor.from_pretrained(checkpoint, local_files_only=True)

            def tensor_features(method):
                def features(*args, **kwargs):
                    result = method(*args, **kwargs)
                    return (
                        result.pooler_output
                        if hasattr(result, "pooler_output")
                        else result
                    )

                return features

            model.get_image_features = tensor_features(model.get_image_features)
            model.get_text_features = tensor_features(model.get_text_features)
            return model, processor

        def clip_score(*_args, **_kwargs):
            return original_clip_score(model_name_or_path=load_clip)

        with patch.object(module, "CLIPScore", clip_score):
            return module.MetricsCalculator(config.get("device", "cuda:0"))

    def __call__(self, sample, source, target, metrics):
        if not sample.get("mask"):
            raise ValueError("The official PIE evaluator requires an RLE mask")
        if source.size != (512, 512) or target.size != (512, 512):
            raise ValueError(
                "The official PIE evaluator requires 512x512 source and result images"
            )
        mask = self.np.repeat(self.decode(sample["mask"])[:, :, None], 3, axis=2)
        source_prompt, target_prompt = [
            sample[key].replace("[", "").replace("]", "")
            for key in ("source_prompt", "target_prompt")
        ]
        return {
            metric: _serializable(
                self.calculate(
                    self.calculator,
                    metric,
                    source,
                    target,
                    mask,
                    mask,
                    source_prompt,
                    target_prompt,
                )
            )
            for metric in metrics
        }


def score_run(directory, config, evaluator=None):
    directory = Path(directory)
    sample_list = read_json(directory / "samples.json")
    manifest = read_json(directory / "run.json")
    rows = read_results(directory, sample_list)
    protocol = config["protocol"]
    if protocol == "pie-official":
        if manifest["dataset"]["type"] != "pie-bench":
            raise ValueError("pie-official is defined for PIE-Bench")
        metric_names = config.get("metrics", list(PIE_METRICS))
        if not metric_names or not set(metric_names) <= set(PIE_METRICS):
            raise ValueError(f"Invalid PIE-Bench metric list: {metric_names}")
        provenance = dict(
            config, upstream_state=git_state(config["upstream"]), metrics=metric_names
        )
    elif protocol == "diagnostic":
        provenance = dict(config, metrics=[DIAGNOSTIC])
    else:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    previous = (
        read_json(directory / "scores.json")
        if (directory / "scores.json").exists()
        else {}
    )
    cached = (
        previous.get("samples", {}) if previous.get("protocol") == provenance else {}
    )
    output = {"protocol": provenance, "samples": {}}
    pending = []
    for sample in sample_list:
        key = sample["id"]
        row = rows[key]
        if row["status"] != "ok":
            continue
        signature = digest(row)
        if file_digest(sample["image"]) != sample["image_sha256"]:
            output["samples"][key] = {
                "output_signature": signature,
                "error": "Source image changed since inference",
            }
            continue
        prior = cached.get(key, {})
        if prior.get("output_signature") == signature and "metrics" in prior:
            output["samples"][key] = prior
        else:
            pending.append((sample, row, signature))
    score_path = directory / "scores.json"
    try:
        if pending and evaluator is None:
            evaluator = (
                OfficialPie(config) if protocol == "pie-official" else _diagnostic
            )
        for index, (sample, row, signature) in enumerate(pending, start=1):
            result = {"output_signature": signature}
            try:
                with (
                    Image.open(sample["image"]) as source,
                    Image.open(directory / row["image"]) as edited,
                ):
                    result["metrics"] = evaluator(
                        sample,
                        source.convert("RGB"),
                        edited.convert("RGB"),
                        provenance["metrics"],
                    )
            except Exception as error:  # noqa: BLE001 - preserve metric failures per sample
                result["error"] = f"{type(error).__name__}: {error}"
            output["samples"][sample["id"]] = result
            if index % 16 == 0:
                write_json(score_path, output)
    finally:
        write_json(score_path, output)
    return output, evaluator
