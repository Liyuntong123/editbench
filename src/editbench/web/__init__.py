import argparse
import logging
import os
from html import escape
from pathlib import Path

from PIL import Image

from ..config import method_config
from ..datasets import load_samples, read_json
from ..methods import EditInput
from .parameters import PARAMETERS, apply_parameters, parameter_values
from .style import CSS, model_styles

LOGGER = logging.getLogger(__name__)
METHOD_LABELS = {
    "chordedit": "ChordEdit",
    "flowedit": "FlowEdit",
    "infedit": "InfEdit",
    "identity": "Identity",
}
MODEL_LABELS = {
    "flowedit_sd3": "SD3 Medium",
    "infedit_lcm": "LCM DreamShaper v7",
    "chordedit_sd_turbo": "SD-Turbo",
    "identity": "Identity baseline",
}
DATASET_LABELS = {"pie-bench": "PIE-Bench", "pie-bench-pp": "PIE-Bench++"}
DATASET_ENV = {"pie-bench": "PIE_BENCH_ROOT", "pie-bench-pp": "PIE_BENCH_PP_ROOT"}
WEB_ASSETS = Path(__file__).resolve().parent / "assets"
EMPTY_RESULT = "<p>Run an edit to see its steps, inference time, and memory use.</p>"


def preset_label(config):
    name, method = config["name"], config["method"]
    model = MODEL_LABELS.get(name, name)
    return model if method == "identity" else f"{METHOD_LABELS.get(method, method)} · {model}"


def run_details(config, record):
    name = preset_label(config)
    values = [
        ("Seed", config["seed"]),
        ("Steps", record["steps"]),
        ("NFE", record["nfe"]),
        ("Inference", f"{record['seconds']:.2f} s"),
    ]
    values.append(("Server time", f"{record['server_seconds']:.2f} s"))
    if record["load_seconds"] is not None:
        values.append(("Model load", f"{record['load_seconds']:.2f} s"))
    memory = record["peak_cuda_allocated_bytes"]
    if memory is not None:
        values.append(("Peak VRAM", f"{memory / 1024**3:.2f} GiB"))
    items = "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>"
        for label, value in values
        if value is not None
    )
    values = parameter_values(config)
    fields = []
    for field in PARAMETERS.get(config["method"], ()):
        if field.key in values:
            value = values[field.key]
            text = ("On" if value else "Off") if isinstance(value, bool) else str(value)
            fields.append(
                f"<div><dt><code>{field.key}</code></dt><dd>{escape(text)}</dd></div>"
            )
    details = (
        f"<details><summary>Parameters used</summary><dl>{''.join(fields)}</dl></details>"
        if fields else ""
    )
    return f'<p class="run-name">{escape(name)}</p><dl>{items}</dl>{details}'


def select_examples(samples, limit=5):
    available = [sample for sample in samples if Path(sample["image"]).is_file()]
    by_category = {}
    for sample in available:
        by_category.setdefault(sample.get("category"), sample)
    examples = list(by_category.values())[:limit]
    selected = {sample["image"] for sample in examples}
    for sample in available:
        if len(examples) >= limit:
            break
        if sample["image"] not in selected:
            examples.append(sample)
            selected.add(sample["image"])
    return examples


def example_inputs(example):
    with Image.open(example["image"]) as image:
        source_image = image.convert("RGB")
    return (
        source_image,
        example["source_prompt"],
        example["target_prompt"],
        example.get("blend_words", ""),
    )


def build_lab(configs, examples=(), dataset_roots=None):
    import gradio as gr

    from .worker import LabWorker

    presets_by_method = {}
    for name, config in configs.items():
        presets_by_method.setdefault(config["method"], []).append(
            (MODEL_LABELS.get(name, name), name)
        )
    default_method = next(iter(presets_by_method))
    default = presets_by_method[default_method][0][1]
    dataset_roots = dataset_roots or {}
    default_dataset = next((kind for kind in DATASET_LABELS if dataset_roots.get(kind)), "pie-bench")
    preset_indices = {name: index for index, name in enumerate(configs)}
    worker = LabWorker()

    def generate(name, image, source, target, seed, blend_words, conditions, overrides, progress):
        if name not in configs:
            raise gr.Error("Choose an editing model.")
        if image is None:
            raise gr.Error("Upload a source image or load a benchmark sample.")
        preset = configs[name]
        source, target = (source or "").strip(), (target or "").strip()
        if preset["method"] != "identity" and (not source or not target):
            raise gr.Error("Enter both the source and target prompts.")
        config = dict(preset, seed=preset["seed"] if seed is None else seed)
        try:
            config = apply_parameters(config, overrides)
        except ValueError as error:
            raise gr.Error(str(error)) from error

        provided = dict(conditions, blend_words=(blend_words or "").strip())
        request = EditInput(
            image.convert("RGB"),
            source,
            target,
            config["seed"],
            {key: provided[key] for key in config["conditions"] if key in provided},
        )
        progress(0.1, desc=f"Running {preset_label(config)}")
        try:
            result, record = worker.edit(preset, request, config["params"])
        except (OSError, RuntimeError, ValueError) as error:
            LOGGER.exception("Edit failed for %s", name)
            message = str(error)
            if "out of memory" in message.lower():
                message = (
                    "The GPU ran out of memory. Try a smaller source image or "
                    "retry when it has more free memory."
                )
            else:
                message = message.strip().split("\n", 1)[0][:240]
            raise gr.Error(f"{preset_label(config)}: {message}") from error
        return result, run_details(config, record)

    fields = []

    def edit_preset(
        name, image, source, target, seed, blend_words, progress=gr.Progress()  # noqa: B008
    ):
        return generate(name, image, source, target, seed, blend_words, {}, {}, progress)

    def edit_experiment(
        name,
        image,
        source,
        target,
        seed,
        blend_words,
        conditions,
        progress=gr.Progress(),  # noqa: B008
        *values,
    ):
        overrides = {
            key: value
            for (preset, key, initial, _), value in zip(fields, values, strict=False)
            if preset == name and value != initial
        }
        return generate(name, image, source, target, seed, blend_words, conditions, overrides, progress)

    def choose_method(name):
        choices = presets_by_method.get(name, [])
        name = choices[0][1] if choices else None
        return (gr.update(choices=choices, value=name), *choose_model(name))

    def preset_marker(name):
        index = preset_indices.get(name, -1)
        return f'<span data-preset="{index}"></span>'

    def choose_model(name):
        return configs[name]["seed"] if name in configs else gr.skip(), preset_marker(name)

    def reset_parameters(name):
        if name not in configs:
            return (gr.skip(),) * (len(fields) + 1)
        return (
            configs[name]["seed"],
            *(initial if preset == name else gr.skip() for preset, _, initial, _ in fields),
        )

    def sample_inputs(sample):
        conditions = {key: sample[key] for key in ("mask", "instruction", "aspects") if key in sample}
        return (*example_inputs(sample), conditions, None, EMPTY_RESULT)

    def load_dataset(kind, directory):
        if kind not in DATASET_LABELS:
            raise gr.Error("Choose a benchmark dataset.")
        if not directory or not directory.strip():
            raise gr.Error("Enter the dataset directory on the machine running EditBench.")
        try:
            root = Path(directory.strip()).expanduser().resolve()
            if not root.is_dir():
                raise ValueError("The dataset directory does not exist.")
            samples = load_samples({"type": kind, "root": root}, hash_images=False)
            available = {
                sample["id"]: sample for sample in samples
                if Path(sample["image"]).is_file() and Path(sample["image"]).resolve().is_relative_to(root)
            }
            if not available:
                raise ValueError("No source images found in the dataset directory. Use the extracted dataset.")
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise gr.Error(f"{DATASET_LABELS[kind]}: {error}") from error
        choices = [
            (f"{sample_id} · {sample['target_prompt'][:100]}", sample_id)
            for sample_id, sample in available.items()
        ]
        status = f"{DATASET_LABELS[kind]} · {len(available):,} samples available"
        if len(available) != len(samples):
            status += f" · {len(samples) - len(available):,} missing or outside the dataset"
        return available, gr.update(choices=choices, value=None, interactive=True), status

    def choose_dataset_sample(sample_id, samples):
        if not sample_id:
            return (gr.skip(),) * 7
        try:
            return sample_inputs(samples[sample_id])
        except (KeyError, OSError) as error:
            raise gr.Error(f"Could not open benchmark sample {sample_id}: {error}") from error

    initial = example_inputs(examples[0]) if examples else (None, "", "", "")
    initial_image, initial_source, initial_target, initial_blend_words = initial

    with gr.Blocks(
        title="EditBench Lab", analytics_enabled=False, delete_cache=(3600, 86400)
    ) as lab:
        examples_link = '<a href="#examples">Browse examples ↓</a>' if examples else ""
        gr.Image(
            value=str(WEB_ASSETS / "editbench-banner.jpeg"),
            show_label=False,
            interactive=False,
            buttons=[],
            container=False,
            height=360,
            width="100%",
            elem_id="hero-banner",
        )
        with gr.Row(elem_id="lab-header"):
            gr.Image(
                value=str(WEB_ASSETS / "editbench-logo.jpeg"),
                show_label=False,
                interactive=False,
                buttons=[],
                container=False,
                height=56,
                width=56,
                elem_classes="brand-logo",
            )
            gr.HTML(
                '<div class="brand-copy"><h1>EditBench Lab</h1>'
                '<p>Training-free image editing</p></div>'
            )
            gr.HTML(examples_link, elem_classes="examples-link")
        with gr.Row(elem_id="edit-selectors"):
            method = gr.Dropdown(
                choices=[(METHOD_LABELS.get(name, name), name) for name in presets_by_method],
                label="Method",
                value=default_method,
                elem_id="method-picker",
            )
            model = gr.Dropdown(
                choices=presets_by_method[default_method],
                label="Model",
                value=default,
                elem_id="model-picker",
            )
        active_preset = gr.HTML(preset_marker(default), elem_id="active-preset")
        samples = gr.State({})
        selected_conditions = gr.State({})
        with gr.Accordion("Local benchmark", open=False, elem_id="local-benchmark"):
            with gr.Row(elem_id="dataset-location"):
                dataset = gr.Dropdown(
                    choices=[(label, kind) for kind, label in DATASET_LABELS.items()],
                    label="Dataset",
                    value=default_dataset,
                    scale=2,
                    min_width=145,
                    elem_id="dataset-picker",
                )
                dataset_path = gr.Textbox(
                    value=dataset_roots.get(default_dataset, ""),
                    label="Dataset directory",
                    placeholder="/path/to/extracted/dataset",
                    scale=5,
                    min_width=200,
                    elem_id="dataset-path",
                )
                load = gr.Button("Load dataset", scale=1, elem_id="load-dataset")
            sample_picker = gr.Dropdown(
                label="Sample", choices=[], interactive=False, filterable=True, elem_id="sample-picker"
            )
            dataset_status = gr.Markdown(elem_id="dataset-status")
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=7, min_width=0, elem_id="edit-panel", elem_classes="lab-card"):
                gr.Markdown("## Source and prompts", elem_classes="panel-heading")
                with gr.Row(elem_id="source-and-prompts"):
                    with gr.Column(scale=1, min_width=165, elem_id="source-preview"):
                        gr.Markdown("### Source image")
                        image = gr.Image(
                            value=initial_image,
                            label="Source image",
                            show_label=False,
                            type="pil",
                            format="png",
                            sources=["upload", "clipboard"],
                            buttons=["fullscreen"],
                            height=228,
                            elem_id="source-image",
                        )
                    with gr.Column(scale=1, min_width=200):
                        source = gr.Textbox(
                            value=initial_source, label="Source prompt", lines=2, max_lines=5
                        )
                        target = gr.Textbox(
                            value=initial_target, label="Target prompt", lines=2, max_lines=5
                        )
                        blend_words = gr.Textbox(
                            value=initial_blend_words,
                            label="Blend words",
                            placeholder="e.g. cat dog",
                            info="Optional source and target words, separated by a space.",
                            elem_id="blend-words",
                        )
                with gr.Column(elem_id="parameters"):
                    with gr.Row(elem_id="parameters-heading"):
                        gr.Markdown("## Parameters", elem_classes="panel-heading", scale=3)
                        seed = gr.Number(
                            label="Seed",
                            value=configs[default]["seed"],
                            precision=0,
                            minimum=0,
                            maximum=2**32 - 1,
                            min_width=112,
                            elem_id="seed",
                        )
                    for index, (name, config) in enumerate(configs.items()):
                        defaults = parameter_values(config)
                        available = [
                            field for field in PARAMETERS.get(config["method"], ())
                            if field.key in defaults
                        ]
                        if not available:
                            continue
                        with gr.Column(elem_id=f"parameters-{index}", elem_classes="parameter-group"):
                            with gr.Row(elem_classes="field-row"):
                                for field in available:
                                    value = defaults[field.key]
                                    elem_id = f"param-{name}-{field.key}"
                                    if field.minimum is None:
                                        component = gr.Checkbox(
                                            label=field.label, value=value, elem_id=elem_id,
                                            elem_classes="parameter-checkbox",
                                        )
                                    else:
                                        minimum, maximum = field.bounds(value)
                                        component = gr.Slider(
                                            minimum=minimum, maximum=maximum,
                                            step=field.step, value=value,
                                            label=field.label, min_width=154,
                                            elem_id=elem_id,
                                            elem_classes="parameter-slider",
                                            buttons=[],
                                        )
                                    fields.append((name, field.key, value, component))
                with gr.Row(elem_id="actions"):
                    reset = gr.Button("Reset parameters", variant="secondary")
                    run = gr.Button("Run edit", variant="primary", elem_id="run-edit", scale=2)
            with gr.Column(scale=3, min_width=0, elem_id="result-panel", elem_classes="lab-card"):
                gr.Markdown("## Result", elem_classes="panel-heading")
                result = gr.Image(
                    label="Edited image",
                    show_label=False,
                    format="png",
                    interactive=False,
                    buttons=["download", "fullscreen"],
                    placeholder="Your edited image will appear here",
                    height=292,
                    elem_id="edited-image",
                )
                details = gr.HTML(EMPTY_RESULT, elem_id="run-details")

        inputs_from_sample = [image, source, target, blend_words, selected_conditions, result, details]
        if examples:
            with gr.Column(elem_id="examples", elem_classes="lab-card"):
                gr.Markdown("## PIE-Bench examples")
                gr.HTML(
                    '<div class="example-head">'
                    '<span>Source Image</span><span>Source Prompt</span>'
                    '<span>Target Prompt</span><span></span></div>'
                )
                for index, sample in enumerate(examples):
                    source_image, source_prompt, target_prompt, _ = example_inputs(sample)
                    with gr.Row(
                        elem_id=f"example-row-{index}",
                        elem_classes="example-row",
                        equal_height=False,
                    ):
                        gr.Image(
                            value=source_image,
                            show_label=False,
                            interactive=False,
                            buttons=[],
                            height=84,
                            width=96,
                            min_width=0,
                            elem_classes="example-image",
                        )
                        gr.Textbox(
                            value=source_prompt,
                            show_label=False,
                            interactive=False,
                            lines=2,
                            max_lines=3,
                            min_width=0,
                            elem_classes="example-prompt",
                        )
                        gr.Textbox(
                            value=target_prompt,
                            show_label=False,
                            interactive=False,
                            lines=2,
                            max_lines=3,
                            min_width=0,
                            elem_classes="example-prompt",
                        )
                        load_example = gr.Button(
                            "Load",
                            variant="secondary",
                            min_width=72,
                            elem_classes="example-load",
                        )
                        load_example.click(
                            lambda sample=sample: (*sample_inputs(sample), gr.update(value=None)),
                            outputs=inputs_from_sample + [sample_picker],
                            queue=False,
                            api_visibility="private",
                        )

        model_settings = [seed, active_preset]
        method.change(
            choose_method,
            inputs=method,
            outputs=[model, *model_settings],
            queue=False,
            api_visibility="private",
        )
        model.input(
            choose_model,
            inputs=model,
            outputs=model_settings,
            queue=False,
            api_visibility="private",
        )
        dataset.change(
            lambda kind: (
                dataset_roots.get(kind, ""), {},
                gr.update(choices=[], value=None, interactive=False), "",
            ),
            inputs=dataset,
            outputs=[dataset_path, samples, sample_picker, dataset_status],
            queue=False,
            api_visibility="private",
        )
        gr.on(
            [load.click, dataset_path.submit],
            load_dataset,
            inputs=[dataset, dataset_path],
            outputs=[samples, sample_picker, dataset_status],
            concurrency_id="load-dataset",
            api_visibility="private",
        )
        sample_picker.input(
            choose_dataset_sample,
            inputs=[sample_picker, samples],
            outputs=inputs_from_sample,
            queue=False,
            api_visibility="private",
        )
        reset.click(
            reset_parameters,
            inputs=model,
            outputs=[seed, *(component for _, _, _, component in fields)],
            queue=False,
            api_visibility="private",
        )
        image.input(
            lambda: (None, EMPTY_RESULT, {}, gr.update(value=None)),
            outputs=[result, details, selected_conditions, sample_picker],
            queue=False,
            api_visibility="private",
        )
        common = [model, image, source, target, seed, blend_words]
        gr.on(
            [],
            edit_preset,
            inputs=common,
            outputs=[result, details],
            api_name="edit",
            concurrency_id="editbench",
        )
        gr.on(
            [run.click, target.submit],
            edit_experiment,
            inputs=common + [selected_conditions, *(component for _, _, _, component in fields)],
            outputs=[result, details],
            api_name="run_experiment",
            concurrency_id="editbench",
            show_progress="full",
            show_progress_on=[result],
        )
    return lab.queue(default_concurrency_limit=1)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="editbench-web", description="Launch the EditBench Gradio lab"
    )
    parser.add_argument(
        "--config",
        action="append",
        type=Path,
        help="Model preset YAML. Repeat to provide multiple presets.",
    )
    parser.add_argument(
        "--example-samples", type=Path,
        help="Load up to five examples from an EditBench run's samples.json",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("runs/web-lab"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    paths = args.config or [Path("configs") / f"{name}.yaml" for name in MODEL_LABELS]
    configs = {}
    for path in paths:
        config = method_config(path)
        if config["name"] in configs:
            parser.error(f"Duplicate preset name: {config['name']}")
        configs[config["name"]] = config
    examples = []
    if args.example_samples:
        examples = select_examples(read_json(args.example_samples))
        if not examples:
            parser.error("--example-samples must contain at least one accessible image")

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GRADIO_TEMP_DIR", str(work_dir / "cache"))
    try:
        import gradio as gr
    except ImportError as error:
        parser.exit(
            1,
            f"Install the web dependencies with python -m pip install -e '.[web]': {error}\n",
        )

    dataset_roots = {kind: os.environ.get(variable, "") for kind, variable in DATASET_ENV.items()}
    lab = build_lab(configs, examples, dataset_roots)
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="stone",
        radius_size="md",
        spacing_size="sm",
        font=["Inter", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#f4f2ee",
        body_text_color_subdued="#625e57",
        block_label_background_fill="transparent",
        block_label_text_color="#38352f",
        block_label_border_width="0px",
        block_title_background_fill="transparent",
        block_title_text_color="#38352f",
        block_title_border_width="0px",
        block_padding="7px 9px",
        background_fill_secondary="#edeae4",
        block_background_fill="#ffffff",
        block_border_color="#e5e0d9",
        border_color_primary="#e0dbd3",
        button_primary_background_fill="#4533a6",
        button_primary_background_fill_hover="#362883",
        button_primary_text_color="#ffffff",
    )
    lab.launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        ssr_mode=False,
        max_file_size="25mb",
        footer_links=[],
        theme=theme,
        css=CSS + model_styles(configs),
    )
