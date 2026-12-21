import hashlib
import logging
import math
import statistics
import time

import numpy as np
import torch

import comfy.model_sampling
import comfy.samplers
import comfy.utils
import node_helpers
import nodes
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import ComfyExtension, io, ui

from .gemm import BF16Gemm


class Qwen21EncodePositive(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Qwen21EncodePositive",
            display_name="Qwen Image 2.1 Encode Positive (CFG 1)",
            category="model/conditioning/qwen image",
            description="Encode a single prompt for BasicGuider or CFG 1. Use the standard encoder for a separate negative prompt.",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Int.Input("resolution", default=1024, min=0, max=4096, step=32,
                             tooltip="Reference side at equal area. Zero keeps the input size rounded to multiples of 32."),
                io.Autogrow.Input("images", template=io.Autogrow.TemplatePrefix(
                    io.Image.Input("image", optional=True), prefix="image_", min=0, max=100,
                ), optional=True),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, clip, prompt, resolution, vae=None, images=None):
        vision, latents = [], []
        for name in sorted(images or {}, key=lambda k: int(k.removeprefix("image_"))):
            if images[name] is None:
                continue
            image = images[name][:1]
            h, w = image.shape[1:3]
            ratio = w / h
            width = math.sqrt(resolution ** 2 * ratio) if resolution else w
            height = math.sqrt(resolution ** 2 / ratio) if resolution else h
            width, height = max(1, round(width / 32)) * 32, max(1, round(height / 32)) * 32
            if (width, height) != (w, h):
                image = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
            rgb = image[..., :3]
            if image.shape[-1] > 3:
                alpha = image[..., 3:]
                rgb = rgb * alpha + (1.0 - alpha)
            vision.append(rgb)
            if vae is not None:
                latents.append(vae.encode(image))

        tokens = clip.tokenize(prompt, images=vision, keep_vision=not latents, prevent_empty_text=True)
        positive = clip.encode_from_tokens_scheduled(tokens)
        if latents:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": latents}, append=True)
        return io.NodeOutput(positive)


class Qwen21ReferenceSigmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Qwen21ReferenceSigmas",
            display_name="Qwen Image 2.1 Reference Sigmas",
            category="model/sampling/schedulers",
            description="FlowMatch schedule for the base Qwen Image 2.1 checkpoint. Use Euler with CFG 1. Turbo has a separate schedule.",
            inputs=[
                io.Int.Input("steps", default=40, min=1, max=10000),
                io.Int.Input("width", default=2048, min=16, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=2048, min=16, max=nodes.MAX_RESOLUTION, step=32),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, steps, width, height):
        tokens = (width // 16) * (height // 16)
        mu = 0.5 + (tokens - 256) * (0.9 - 0.5) / (8192 - 256)
        sigmas = np.linspace(1.0, 1 / steps, steps, dtype=np.float32)
        if steps > 1:
            sigmas = comfy.model_sampling.flux_time_shift(mu, 1.0, sigmas)
            # The base checkpoint stretches the last nonzero sigma to 0.02.
            sigmas = 1 - (1 - sigmas) / ((1 - sigmas[-1]) / (1 - 0.02))
        return io.NodeOutput(torch.from_numpy(np.pad(sigmas, (0, 1))))


class QwenSamplerBenchmark(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QwenSamplerBenchmark",
            display_name="Qwen Sampler Benchmark (CUDA)",
            category="model/conditioning/qwen image",
            is_output_node=True,
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_image"),
                io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff),
                io.Int.Input("steps", default=25, min=1, max=10000),
                io.Int.Input("test_steps", default=4, min=1, max=10000,
                             tooltip="Stop after this many steps of the original schedule, without decoding or saving."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0),
            ],
            outputs=[io.String.Output(display_name="report")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, model, positive, negative, latent_image, seed, steps, test_steps, cfg, sampler_name, scheduler, denoise):
        if model.load_device.type != "cuda":
            raise ValueError("Qwen Sampler Benchmark requires a CUDA device.")
        events = []

        def measure(executor, x, *args, **kwargs):
            stream = torch.cuda.current_stream(x.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            result = executor(x, *args, **kwargs)
            end.record(stream)
            events.append((start, end))
            return result

        m = model.clone()
        m.add_wrapper(WrappersMP.DIFFUSION_MODEL, measure)
        start = time.perf_counter()
        latent = nodes.common_ksampler(m, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
                                        denoise=denoise, last_step=test_steps)[0]["samples"]
        torch.cuda.synchronize(m.load_device)
        elapsed = time.perf_counter() - start
        times = [a.elapsed_time(b) for a, b in events]
        digest = hashlib.sha256(latent.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        report = f"Sampler: {elapsed:.3f} s | DiT calls (ms): " + ", ".join(f"{t:.1f}" for t in times)
        if len(times) > 1:
            report += f" | Median after first: {statistics.median(times[1:]):.1f} ms"
        report += f"\nLatent {tuple(latent.shape)} {latent.dtype} SHA256: {digest}"
        logging.info(report)
        return io.NodeOutput(report, ui=ui.PreviewText(report))


class Qwen21Optimizer(ComfyExtension):
    async def get_node_list(self):
        return [Qwen21EncodePositive, Qwen21ReferenceSigmas, QwenSamplerBenchmark, BF16Gemm]


async def comfy_entrypoint():
    return Qwen21Optimizer()
