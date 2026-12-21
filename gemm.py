import logging
import statistics

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_prefetch
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import io


def _linear(x, weight, bias, batches):
    if batches == 1:
        return F.linear(x, weight, bias)
    # Split independent rows only. The reduction dimension stays intact.
    a = x.view(batches, -1, weight.shape[1])
    b = weight.t().expand(batches, -1, -1)
    y = torch.bmm(a, b) if bias is None else torch.baddbmm(bias, a, b)
    return y.view(*x.shape[:-1], weight.shape[0])


def _tune(x, weight, bias, rows):
    candidates = [p for p in (2, 4) if rows % p == 0]
    output_bytes = rows * weight.shape[0] * x.element_size()
    if not candidates or comfy.model_management.get_free_memory(x.device) < 3 * output_bytes + (256 << 20):
        return 1

    reference = F.linear(x, weight, bias).view(torch.int16)
    valid = [1]
    for p in candidates:
        if torch.equal(_linear(x, weight, bias, p).view(torch.int16), reference):
            valid.append(p)
    del reference
    if len(valid) == 1:
        return 1

    stream = torch.cuda.current_stream(x.device)
    timings = {p: [] for p in valid}
    for _ in range(5):
        for p in valid:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            _linear(x, weight, bias, p)
            end.record(stream)
            timings[p].append((start, end))
        valid.append(valid.pop(0))
    stream.synchronize()
    ms = {p: [a.elapsed_time(b) for a, b in events] for p, events in timings.items()}
    best = min(ms, key=lambda p: statistics.median(ms[p]))
    if sum(t < base * 0.92 for t, base in zip(ms[best], ms[1])) >= 4:
        return best
    return 1


def _compatible(tensor, x):
    return (type(tensor) in (torch.Tensor, torch.nn.Parameter)
            and tensor.device == x.device and tensor.dtype == x.dtype and tensor.is_contiguous())


class _GemmMode(torch.overrides.TorchFunctionMode):
    def __init__(self, plans):
        self.plans = plans

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not F.linear or kwargs or len(args) not in (2, 3):
            return func(*args, **(kwargs or {}))
        x, weight = args[:2]
        bias = args[2] if len(args) == 3 else None
        if (torch.is_grad_enabled() or torch.is_autocast_enabled() or type(x) is not torch.Tensor
                or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 2 or not x.is_contiguous()
                or not _compatible(weight, x) or weight.ndim != 2
                or (bias is not None and (not _compatible(bias, x) or bias.shape != weight.shape[:1]))):
            return F.linear(*args)

        n, k = weight.shape
        if k < 1024 or n < 1024 or x.shape[-1] != k:
            return F.linear(*args)
        # A contiguous slice can start between 16-byte vector boundaries.
        if x.data_ptr() % 16 or weight.data_ptr() % 16 or (bias is not None and bias.data_ptr() % 16):
            return F.linear(*args)
        rows = x.numel() // k
        key = (x.device, rows, k, n, bias is not None)
        # Bound calibration time and temporary output memory even on long sequences.
        if key not in self.plans and len(self.plans) < 64 and rows >= 1024 and rows * k * n <= 2 ** 38 and rows * n <= 2 ** 26:
            with torch.cuda.device(x.device):
                if not torch.cuda.is_current_stream_capturing():
                    with comfy.model_prefetch.pause_malloc_graph():
                        self.plans[key] = _tune(x, weight, bias, rows)
                    logging.debug("BF16 GEMM %s batches=%d", key, self.plans[key])
        return _linear(x, weight, bias, self.plans.get(key, 1))


class BF16Gemm(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BF16Gemm",
            display_name="BF16 GEMM Autotune (CUDA)",
            category="model/optimization",
            description="Time row batches on the first use of each large BF16 linear shape. Keep only faster batches matching the first result bit for bit.",
            inputs=[io.Model.Input("model")],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model):
        plans = {}

        def optimize(executor, *args, **kwargs):
            with _GemmMode(plans):
                return executor(*args, **kwargs)

        m = model.clone()
        if m.load_device.type == "cuda" and torch.version.cuda is not None:
            m.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, "bf16_gemm")
            m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "bf16_gemm", optimize)
        return io.NodeOutput(m)
