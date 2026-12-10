import random
import sys
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from .methods import EditResult, register_method


@contextmanager
def upstream_imports(config, entry_file):
    """Resolve flat imports such as utils.py against the requested checkout."""
    root = Path(config["upstream"])
    if not (root / entry_file).is_file():
        raise FileNotFoundError(
            f"Expected {entry_file} in the upstream checkout at {root}"
        )
    names = {path.stem for path in root.glob("*.py")}
    previous = {name: sys.modules.pop(name) for name in names & sys.modules.keys()}
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.remove(str(root))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


@contextmanager
def forward_count(module):
    calls = []

    def count(*args):
        calls.append(1)

    handle = module.register_forward_pre_hook(count)
    try:
        yield calls
    finally:
        handle.remove()


def load_options(config):
    backbone = config["backbone"]
    return {"revision": backbone["revision"]} if backbone.get("revision") else {}


class TorchMethod:
    def __init__(self, config):
        import torch

        self.config = config
        self.torch = torch
        self.device = torch.device(config.get("device", "cuda:0"))
        self.dtype = {
            "fp16": torch.float16,
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
        }[config.get("precision", "fp32")]
        self.params = config["params"]
        self.checkpoint = config["backbone"]["checkpoint"]
        if self.device.type == "cuda":
            if self.device.index is None:
                self.device = torch.device("cuda:0")
            torch.cuda.set_device(self.device)


@register_method("flowedit")
class FlowEdit(TorchMethod):
    def __init__(self, config):
        super().__init__(config)
        from diffusers import StableDiffusion3Pipeline

        if config["backbone"]["type"] != "sd3":
            raise ValueError("The FlowEdit adapter expects an SD3 backbone")
        with upstream_imports(config, "FlowEdit_utils.py"):
            self.flowedit = import_module("FlowEdit_utils").FlowEditSD3
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            self.checkpoint, torch_dtype=self.dtype, **load_options(config)
        )
        self.cpu_offload = self.params.get("cpu_offload", False)
        if self.cpu_offload == "sequential":
            self.pipe.enable_sequential_cpu_offload(device=self.device)
        elif self.cpu_offload is True:
            self.pipe.enable_model_cpu_offload(device=self.device)
        elif not self.cpu_offload:
            self.pipe.to(self.device)
        else:
            raise ValueError("cpu_offload must be false, true, or sequential")
        self.scheduler_config = self.pipe.scheduler.config

    def edit(self, request):
        import numpy as np

        torch, pipe = self.torch, self.pipe
        random.seed(request.seed)
        np.random.seed(request.seed)
        torch.manual_seed(request.seed)
        pipe.scheduler = type(pipe.scheduler).from_config(self.scheduler_config)
        image = request.image
        width, height = image.size
        if size := self.params.get("image_size"):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
            width, height = image.size
        if min(width, height) < 16:
            raise ValueError(
                "FlowEdit requires an image at least 16 pixels wide and tall"
            )
        image = image.crop((0, 0, width - width % 16, height - height % 16))
        source, target = request.source_prompt, request.target_prompt
        if self.params.get("strip_prompt_brackets", True):
            source, target = [
                prompt.replace("[", "").replace("]", "") for prompt in (source, target)
            ]
        autocast = (
            torch.autocast("cuda", dtype=self.dtype)
            if (self.device.type == "cuda" and self.dtype != torch.float32)
            else nullcontext()
        )
        with torch.inference_mode(), autocast, forward_count(pipe.transformer) as calls:
            pixels = pipe.image_processor.preprocess(image).to(self.device, self.dtype)
            source_latent = pipe.vae.encode(pixels).latent_dist.mode()
            shift, scale = pipe.vae.config.shift_factor, pipe.vae.config.scaling_factor
            edited_latent = self.flowedit(
                pipe,
                pipe.scheduler,
                (source_latent - shift) * scale,
                source,
                target,
                self.params.get("negative_prompt", ""),
                self.params["T_steps"],
                self.params["n_avg"],
                self.params["src_guidance_scale"],
                self.params["tar_guidance_scale"],
                self.params["n_min"],
                self.params["n_max"],
            )
            decoded = pipe.vae.decode(edited_latent / scale + shift, return_dict=False)[
                0
            ]
            result = pipe.image_processor.postprocess(decoded)[0]
        if self.cpu_offload:
            pipe.maybe_free_model_hooks()
        return EditResult(result, steps=self.params["n_max"], nfe=len(calls))


@register_method("chordedit")
class ChordEdit(TorchMethod):
    def __init__(self, config):
        super().__init__(config)
        from huggingface_hub import snapshot_download

        if config["backbone"]["type"] != "sd-turbo":
            raise ValueError("The ChordEdit adapter expects an SD-Turbo backbone")
        with upstream_imports(config, "pipeline_chord.py"):
            pipeline = import_module("pipeline_chord").ChordEditPipeline
        model = Path(self.checkpoint)
        if not model.is_absolute() and not model.is_dir():
            model = Path(
                snapshot_download(
                    self.checkpoint,
                    **load_options(config),
                    allow_patterns=[
                        "unet/*.json",
                        "unet/diffusion_pytorch_model.safetensors",
                        "vae/*.json",
                        "vae/diffusion_pytorch_model.safetensors",
                        "text_encoder/*.json",
                        "text_encoder/model.safetensors",
                        "tokenizer/*",
                        "scheduler/*",
                    ],
                )
            )
        components = {
            f"{name}_path": str(model / name)
            for name in ("unet", "scheduler", "text_encoder", "tokenizer", "vae")
        }
        self.pipe = pipeline.from_local_weights(
            component_paths=components,
            default_edit_config=self.params["edit"],
            device=str(self.device),
            torch_dtype=self.dtype,
            compute_dtype=self.dtype,
            image_size=self.params.get("image_size", 512),
            use_center_crop=self.params.get("center_crop", True),
            use_attention_mask=self.params.get("use_attention_mask", False),
            use_safety_checker=self.params.get("use_safety_checker", False),
        )

    def edit(self, request):
        with forward_count(self.pipe.unet) as calls:
            result = self.pipe(
                image=request.image,
                source_prompt=request.source_prompt,
                target_prompt=request.target_prompt,
                edit_config=self.params["edit"],
                seed=request.seed,
                output_type="pil",
            ).images[0]
        return EditResult(result, steps=self.params["edit"]["n_steps"], nfe=len(calls))


@register_method("infedit")
class InfEdit(TorchMethod):
    def __init__(self, config):
        super().__init__(config)
        from diffusers import LCMScheduler

        if config["backbone"]["type"] != "lcm":
            raise ValueError("The InfEdit adapter expects an LCM backbone")
        options = load_options(config)
        with upstream_imports(config, "run_pie_bench.py"):
            pipeline = import_module("pipeline_ead").EditPipeline
            load_pipeline = pipeline.from_pretrained
            load_scheduler = LCMScheduler.from_config

            def configured_scheduler(_original_checkpoint, **kwargs):
                return load_scheduler(
                    LCMScheduler.load_config(
                        self.checkpoint, subfolder="scheduler", **options
                    )
                )

            def configured_pipeline(_original_checkpoint, **kwargs):
                kwargs.pop("use_auth_token", None)
                return load_pipeline(
                    self.checkpoint, **dict(kwargs, torch_dtype=self.dtype), **options
                )

            with (
                patch.object(
                    LCMScheduler, "from_config", side_effect=configured_scheduler
                ),
                patch.object(
                    pipeline, "from_pretrained", side_effect=configured_pipeline
                ),
            ):
                self.upstream = import_module("run_pie_bench")
        self.pipe = self.upstream.pipe.to(self.device)
        self.upstream.device = str(self.device)
        self.upstream.torch_dtype = self.dtype
        self.scheduler_config = self.pipe.scheduler.config
        self._adapt_attention_projections()

    def _adapt_attention_projections(self):
        from diffusers.models.attention_processor import Attention

        def accept_default_scale(_module, args, kwargs):
            # InfEdit passes the old LoRA scale argument to every output projection.
            # Diffusers uses plain Linear when its PEFT backend is available.
            if kwargs.pop("scale", 1.0) != 1.0:
                raise ValueError("Plain InfEdit attention projections require scale=1")
            return args, kwargs

        for layer in self.pipe.unet.modules():
            if isinstance(layer, Attention) and layer.to_out is not None:
                projection = layer.to_out[0]
                if type(projection) is self.torch.nn.Linear:
                    projection.register_forward_pre_hook(
                        accept_default_scale, with_kwargs=True
                    )

    def edit(self, request):
        opts = dict(self.params)
        blend = request.conditions.get("blend_words", "").split()
        local = opts.pop("local", blend[1] if len(blend) > 1 else "")
        self.pipe.scheduler = type(self.pipe.scheduler).from_config(
            self.scheduler_config
        )
        with self.torch.no_grad(), forward_count(self.pipe.unet) as calls:
            result = self.upstream.inference(
                source_prompt=request.source_prompt,
                target_prompt=request.target_prompt,
                positive_prompt=opts.pop("positive_prompt", ""),
                negative_prompt=opts.pop("negative_prompt", ""),
                local=local,
                mutual=opts.pop("mutual", ""),
                seed=request.seed,
                img=request.image,
                **opts,
            )
        return EditResult(result, steps=len(calls), nfe=len(calls))
