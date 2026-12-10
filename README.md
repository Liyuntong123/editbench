<div align="center">

<img src="docs/assets/editbench-logo.jpeg" alt="EditBench logo" width="88" />

# EditBench

**A reproducible workbench for training-free, text-guided image editing.**

One Python API, one CLI, and one interactive lab for running, scoring, and comparing editing methods — without losing the thread between an input image and its final metric.

<img src="docs/assets/editbench-banner.jpeg" alt="EditBench — reproducible benchmarking for training-free image editing" width="100%" />

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![Status: Research Preview](https://img.shields.io/badge/Status-Research%20Preview-f59e0b?style=for-the-badge)](#project-status)
[![GitHub stars](https://img.shields.io/github/stars/Liyuntong123/editbench?style=for-the-badge)](https://github.com/Liyuntong123/editbench/stargazers)
[![Tests](https://github.com/Liyuntong123/editbench/actions/workflows/tests.yml/badge.svg)](https://github.com/Liyuntong123/editbench/actions/workflows/tests.yml)

[Quick start](#-quick-start) · [Methods](#-supported-methods) · [Web lab](#-interactive-lab) · [Plugin API](#-add-a-method) · [Roadmap](#project-status)

</div>

---

> **Research preview.** This repository ships the framework, method presets, and evaluation pipeline. Datasets, model weights, upstream checkouts, and historical run artifacts are intentionally kept outside the repository.

## ✨ Why EditBench?

Training-free editing research is easy to demo and hard to compare. EditBench makes the boring parts — provenance, failure handling, resumability, and paired evaluation — part of the default workflow.

- **One method contract.** Implement `EditInput → EditResult` and register a class. Built-in adapters and external plugins share the same path.
- **Isolated by design.** Each method runs in its own worker process, so incompatible Diffusers versions and upstream repositories can coexist.
- **Every sample accounted for.** Successful, failed, skipped, and unfinished samples remain visible in reports instead of disappearing from aggregates.
- **Reproducible runs.** Effective configuration, dataset fingerprints, upstream state, runtime versions, output hashes, NFE, latency, and peak CUDA memory are recorded.
- **Resume without guessing.** Valid outputs are reused; missing or corrupted PNGs are detected and regenerated.
- **From CLI to browser.** The same presets power batch benchmarks and a Gradio lab with live parameter controls.

## 🧭 Architecture

```mermaid
flowchart LR
    A["Method YAML"] --> C["Experiment manifest"]
    B["PIE-Bench / PIE-Bench++ / Custom JSON"] --> D["Normalized samples"]
    C --> E["Per-method worker"]
    D --> E
    E --> F["PNG + atomic record"]
    F --> G["Official PIE scorer"]
    G --> H["CSV + HTML comparison"]
    F --> I["Gradio lab"]
    I --> E
```

The CLI is intentionally thin. The important logic lives in small, testable modules: configuration loading, dataset normalization, method adapters, worker execution, scoring, and reporting.

## 🚀 Quick start

Requires Linux and Python 3.10 or newer. The CLI and Identity baseline only need Pillow and PyYAML.

### 1. Install

```bash
git clone https://github.com/Liyuntong123/editbench.git
cd editbench
python -m pip install -e .
```

### 2. Run a CPU-only smoke benchmark

```bash
editbench bench \
  --config experiments/pie_bench_baselines.yaml \
  --methods identity \
  --limit 3 \
  --skip-evaluation \
  --output runs/quickstart
```

Open `runs/quickstart/report/index.html` to inspect the generated report.

### 3. Edit a single image

```bash
editbench edit \
  --config configs/chordedit_sd_turbo.yaml \
  --image input.png \
  --source "a photo of a cat" \
  --target "a photo of a dog" \
  --output runs/cat-to-dog.png
```

## 🧩 Supported methods

| Method | Starter checkpoint | Default preset | NFE | Extra input conditions |
|---|---|---|---:|---|
| **FlowEdit** | SD3 Medium | 50-step schedule, 33 active edits | 33 | — |
| **InfEdit** | LCM DreamShaper v7 | 12 inference steps | 12 | PIE-Bench blend words |
| **ChordEdit** | SD-Turbo | 1 edit step with cleanup | 2 | — |
| **Identity** | None | Returns the source image | 0 | — |

The starter configurations use each upstream method's own settings. Treat them as **end-to-end system comparisons**, not controlled same-checkpoint studies. For a controlled experiment, align checkpoint, resolution, precision, seed policy, input conditions, and offload strategy in a new YAML.

## ⚙️ GPU setup

Install the shared FlowEdit/ChordEdit and evaluation dependencies:

```bash
python -m pip install -r requirements/flow-chord.txt -r requirements/pie-metrics.txt
```

InfEdit expects an older Diffusers stack, so use an isolated environment:

```bash
python -m venv .venv-infedit
.venv-infedit/bin/python -m pip install -r requirements/infedit.txt
export INFEDIT_PYTHON="$PWD/.venv-infedit/bin/python"
```

Clone the upstream repositories into `upstream/`:

```bash
mkdir -p upstream
git clone https://github.com/fallenshock/FlowEdit.git upstream/FlowEdit
git clone https://github.com/sled-group/InfEdit.git upstream/InfEdit
git clone https://github.com/ChordEdit/ChordEdit.git upstream/ChordEdit
git clone https://github.com/cure-lab/PnPInversion.git upstream/PnPInversion
```

<details>
<summary><b>Pinned upstream revisions</b></summary>

The adapters were developed against these revisions:

| Upstream | Revision |
|---|---|
| FlowEdit | `2620a9364f0f9c21368c36266e6200ff250273ec` |
| InfEdit | `eaac91e139cbb6736934b4be7954fb2ae04bbb0b` |
| ChordEdit | `a33d8cc26108851c6545b998c0e939006f89c9bd` |
| PnPInversion evaluator | `07f97f448150e2ca220bebd54c8f687c5c50c67a` |

For nonzero SD3 FlowEdit final-sampling steps (`n_min > 0`), apply the included dtype correction:

```bash
git -C upstream/FlowEdit apply "$PWD/patches/flowedit-sd3-final-sampling.patch"
```

</details>

### Environment variables

| Variable | Purpose |
|---|---|
| `FLOWEDIT_MODEL` | Local path or Hub ID for SD3 Medium |
| `INFEDIT_MODEL` | Local path or Hub ID for LCM DreamShaper v7 |
| `CHORDEDIT_MODEL` | Local path or Hub ID for SD-Turbo |
| `FLOWEDIT_PYTHON` / `INFEDIT_PYTHON` / `CHORDEDIT_PYTHON` | Optional isolated interpreter |
| `PIE_BENCH_ROOT` | PIE-Bench dataset root |
| `PIE_BENCH_PP_ROOT` | Extracted PIE-Bench++ root |
| `PIE_EVALUATOR_REPO` | PnPInversion evaluator checkout |
| `PIE_CLIP_MODEL` | Local CLIP checkpoint for offline scoring |
| `TORCH_HOME` | Torch cache for DINO / LPIPS assets |

## 📊 Evaluation

Official PIE-Bench scoring runs at 512 × 512 and reports eight metrics: structure distance, PSNR, LPIPS, MSE, SSIM, and three CLIP similarities. Ground-truth masks are used for scoring unless a method explicitly declares mask input.

For environments where inference and scoring need different packages, split the workflow:

```bash
editbench bench \
  --config experiments/pie_bench_baselines.yaml \
  --skip-evaluation

editbench score \
  --config configs/pie_metrics.yaml \
  runs/pie-bench-baselines/{identity,flowedit_sd3,infedit_lcm,chordedit_sd_turbo}

editbench compare \
  runs/pie-bench-baselines/{identity,flowedit_sd3,infedit_lcm,chordedit_sd_turbo} \
  --output runs/pie-bench-baselines/report
```

Each report includes overall coverage, the common successful subset, the common scored subset, per-category summaries, per-sample CSV rows, source images, prompts, edited outputs, and metric errors.

## 🖥️ Interactive lab

Install the optional web dependencies and launch the Gradio interface:

```bash
python -m pip install -e '.[web]'
editbench-web --port 8766
```

The lab binds to loopback by default. On a remote server, forward the port over SSH.

- Upload an image or load a sample from PIE-Bench / PIE-Bench++.
- Switch between method presets and model checkpoints.
- Tune method-specific parameters with validation and reset controls.
- Reuse the loaded model when only editing parameters or seed change.
- Inspect actual settings, NFE, latency, load time, and peak allocated VRAM.
- Download the edited PNG.

Repeat `--config` to expose custom presets, or pass `--example-samples` to show clickable examples from an existing run.

## 🔌 Add a method

Create an importable module that registers a class:

```python
from editbench import EditResult, register_method


@register_method("my_method")
class MyMethod:
    def __init__(self, config):
        self.model = load_model(config["backbone"])

    def edit(self, request):
        output = self.model.edit(
            request.image,
            request.source_prompt,
            request.target_prompt,
            seed=request.seed,
        )
        return EditResult(output)
```

Reference it from YAML:

```yaml
method: my_method
name: my_method
plugin: my_package.my_method
backbone:
  checkpoint: path-or-hub-id
params: {}
```

Then add the YAML to an experiment. A runnable, model-free example is available in [examples/](examples/).

## 🗂️ Run artifacts

```text
runs/my-run/
├── run.json          # effective config, dataset and source fingerprints
├── runtime.json      # Python, package, GPU, and CUDA versions
├── samples.json      # exact input list and source image hashes
├── records/          # per-sample status, timing, NFE, and output hash
├── images/           # edited PNGs
├── scores.json       # cached per-sample metrics and errors
└── report/
    ├── index.html
    ├── samples.csv
    └── summary.json
```

Repeating the same command resumes failed or unfinished samples and reuses valid outputs. Use a **new output directory** whenever source code, upstream code, configuration, dataset, or runtime changes.

## 🧪 Reproducibility checklist

- Pin Hub revisions and keep upstream checkouts unchanged for publication runs.
- Record the exact seed policy, precision, resolution, input conditions, and offload strategy.
- Keep failures in the denominator; never silently drop unsupported samples.
- Compare methods on the common scored subset as well as the full expected set.
- Source fingerprints cover the full framework tree, plugin entry module, and upstream Python content.
- Preserve `run.json`, `runtime.json`, `samples.json`, `records/`, and `scores.json` with released results.
- Treat timing comparisons as configuration-specific, especially when CPU offload differs.

## 🛣️ Project status

- [x] Unified Python method API and CLI
- [x] FlowEdit, InfEdit, ChordEdit, and Identity presets
- [x] PIE-Bench and PIE-Bench++ dataset normalization
- [x] Official PIE-Bench metric pipeline
- [x] Atomic records, output validation, locks, and resume support
- [x] Gradio interactive lab with resident model workers
- [x] PIE-Bench++ batch inference and sample selection
- [ ] Public full-size, three-method PIE-Bench result release
- [ ] PIE-Bench++ multi-object / multi-attribute scoring
- [x] Automated regression suite and CI
- [ ] Controlled same-checkpoint benchmark presets

## 🧰 Development

The project keeps a deliberately small CPU-only development loop:

```bash
python -m pip install -e '.[dev]'
ruff check .
pytest
```

Tests cover configuration, dataset normalization, source fingerprints, corrupt-record recovery, score caching, report semantics, and an end-to-end Identity benchmark.

## 🤝 Contributing

Issues and pull requests are welcome. Good first contributions include dataset adapters, evaluation protocols, documentation, validation tests, and new method plugins.

Before opening a PR:

1. Keep the method contract in [methods.py](src/editbench/methods.py) stable.
2. Add or update tests for changed behavior.
3. Document new configuration fields and environment variables.
4. Avoid committing datasets, model weights, virtual environments, or run artifacts.

## 📄 License

EditBench is released under the [MIT License](LICENSE).

Upstream methods, evaluators, datasets, and model checkpoints retain their respective licenses and terms. Review those terms before redistributing weights or derived artifacts.

## 📚 Citation

```bibtex
@misc{editbench2026,
  title        = {EditBench: Reproducible Benchmarking for Training-Free Image Editing},
  author       = {EditBench contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/Liyuntong123/editbench}}
}
```

## 🙏 Acknowledgments

Built on work from [FlowEdit](https://github.com/fallenshock/FlowEdit), [InfEdit](https://github.com/sled-group/InfEdit), [ChordEdit](https://github.com/ChordEdit/ChordEdit), [PnPInversion](https://github.com/cure-lab/PnPInversion), [PIE-Bench](https://github.com/cure-lab/PnPInversion), and the open diffusion ecosystem.

---

<div align="center">

**Built for reproducible image-editing research.**

[Report a bug](https://github.com/Liyuntong123/editbench/issues) · [Request a method](https://github.com/Liyuntong123/editbench/issues/new) · [Star the project](https://github.com/Liyuntong123/editbench)

</div>
