#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Benchmark script: diffusers vs vllm-omni for Index-AniSora I2V.

Measures VRAM peak and end-to-end latency for:
  - V1 (5B CogVideoX-based): AniSoraI2VCogVideoXPipeline
  - V2 (14B Wan2.1-based):   AniSoraV2I2VPipeline

Usage:
    # V1, both backends
    python benchmark_anisora.py --model v1 --backend both

    # V2, vllm-omni only
    python benchmark_anisora.py --model v2 --backend vllm

    # V1, vllm-omni with TP=2
    python benchmark_anisora.py --model v1 --backend vllm --tp 2
"""

import argparse
import threading
import time

import PIL.Image
import torch

MODEL_V1_DIFFUSERS = "Disty0/Index-anisora-5B-diffusers"
MODEL_V2_VLLM = "aardsoul-music/Wan2.1-Anisora-14B"
# Official diffusers V1 (same weights, official repo)
MODEL_V1_OFFICIAL = "THUDM/CogVideoX1.5-5B-I2V"

DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 720
DEFAULT_FRAMES = 49
DEFAULT_STEPS = 50
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# VRAM helpers
# ---------------------------------------------------------------------------


def _reset_vram():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _peak_vram_gib() -> float:
    return torch.cuda.max_memory_allocated() / (1024**3)


class _NvmlVRAMMonitor:
    """Poll peak GPU VRAM via pynvml — captures subprocess allocations too."""

    def __init__(self, device_indices: list[int] | None = None, interval: float = 0.25):
        self._indices = device_indices or list(range(torch.cuda.device_count()))
        self._interval = interval
        self._peak: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self._indices]
        except Exception:
            self._handles = []
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        import pynvml

        while self._running:
            try:
                total = sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in self._handles)
                gib = total / (1024**3)
                if gib > self._peak:
                    self._peak = gib
            except Exception:
                pass
            time.sleep(self._interval)

    def stop(self) -> float:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        return self._peak


# ---------------------------------------------------------------------------
# Diffusers backend
# ---------------------------------------------------------------------------


def run_diffusers_v1(args) -> dict:
    from diffusers import CogVideoXImageToVideoPipeline

    print("\n[diffusers] Loading V1 pipeline...")
    _reset_vram()
    t0 = time.perf_counter()

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        MODEL_V1_OFFICIAL,
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    image = PIL.Image.new("RGB", (args.width, args.height), color=(100, 149, 237))
    generator = torch.Generator("cuda").manual_seed(args.seed)

    result = pipe(
        image=image,
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        generator=generator,
        use_dynamic_cfg=True,
    )
    t1 = time.perf_counter()
    peak = _peak_vram_gib()
    del pipe
    torch.cuda.empty_cache()

    return {
        "backend": "diffusers",
        "model": "V1 (5B)",
        "latency_s": round(t1 - t0, 2),
        "peak_vram_gib": round(peak, 2),
        "frames": len(result.frames[0]),
    }


# ---------------------------------------------------------------------------
# vllm-omni backend
# ---------------------------------------------------------------------------


def run_vllm_v1(args) -> dict:
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    quant_label = f"+{args.quantization}" if args.quantization else ""
    par_label = f"SP={args.sp}" if args.sp > 1 else f"TP={args.tp}"
    print(f"\n[vllm-omni] Loading V1 pipeline ({par_label}{quant_label})...")

    if args.sp > 1:
        parallel_config = DiffusionParallelConfig(sequence_parallel_size=args.sp, ulysses_degree=args.sp)
    elif args.tp > 1:
        parallel_config = DiffusionParallelConfig(tensor_parallel_size=args.tp)
    else:
        parallel_config = None
    model = Omni(model=MODEL_V1_DIFFUSERS, parallel_config=parallel_config, quantization=args.quantization)

    image = PIL.Image.new("RGB", (args.width, args.height), color=(100, 149, 237))
    sampling_params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=6.0,
        generator=torch.Generator(current_omni_platform.device_type).manual_seed(args.seed),
    )

    if args.warmup:
        print("[vllm-omni] Warmup run (torch.compile JIT)...")
        model.generate({"prompt": args.prompt, "multi_modal_data": {"image": image}}, sampling_params)

    monitor = _NvmlVRAMMonitor()
    monitor.start()
    t0 = time.perf_counter()
    model.generate({"prompt": args.prompt, "multi_modal_data": {"image": image}}, sampling_params)
    t1 = time.perf_counter()
    peak = monitor.stop()
    del model
    torch.cuda.empty_cache()

    quant_label = f"+{args.quantization}" if args.quantization else ""
    par_label = f"SP={args.sp}" if args.sp > 1 else f"TP={args.tp}"
    return {
        "backend": f"vllm-omni ({par_label}{quant_label})",
        "model": "V1 (5B)",
        "latency_s": round(t1 - t0, 2),
        "peak_vram_gib": round(peak, 2),
    }


def run_vllm_v2(args) -> dict:
    from vllm_omni.diffusion.data import DiffusionParallelConfig
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    quant_label = f"+{args.quantization}" if args.quantization else ""
    print(f"\n[vllm-omni] Loading V2 pipeline (TP={args.tp}{quant_label})...")

    parallel_config = DiffusionParallelConfig(tensor_parallel_size=args.tp) if args.tp > 1 else None
    model = Omni(model=MODEL_V2_VLLM, parallel_config=parallel_config, quantization=args.quantization)

    image = PIL.Image.new("RGB", (args.width, args.height), color=(100, 149, 237))
    sampling_params = OmniDiffusionSamplingParams(
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=5.0,
        generator=torch.Generator(current_omni_platform.device_type).manual_seed(args.seed),
    )

    if args.warmup:
        print("[vllm-omni] Warmup run (torch.compile JIT)...")
        model.generate({"prompt": args.prompt, "multi_modal_data": {"image": image}}, sampling_params)

    monitor = _NvmlVRAMMonitor()
    monitor.start()
    t0 = time.perf_counter()
    model.generate({"prompt": args.prompt, "multi_modal_data": {"image": image}}, sampling_params)
    t1 = time.perf_counter()
    peak = monitor.stop()
    del model
    torch.cuda.empty_cache()

    quant_label = f"+{args.quantization}" if args.quantization else ""
    return {
        "backend": f"vllm-omni (TP={args.tp}{quant_label})",
        "model": "V2 (14B)",
        "latency_s": round(t1 - t0, 2),
        "peak_vram_gib": round(peak, 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def print_results(results: list[dict]):
    print("\n" + "=" * 65)
    print(f"{'Model':<14} {'Backend':<22} {'VRAM (GiB)':<14} {'Latency (s)'}")
    print("-" * 65)
    for r in results:
        print(f"{r['model']:<14} {r['backend']:<22} {r['peak_vram_gib']:<14.2f} {r['latency_s']:.2f}")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Benchmark AniSora: diffusers vs vllm-omni")
    parser.add_argument("--model", choices=["v1", "v2", "both"], default="v1")
    parser.add_argument("--backend", choices=["diffusers", "vllm", "both"], default="both")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size for vllm-omni")
    parser.add_argument("--sp", type=int, default=1, help="Sequence parallel size (Ulysses) for vllm-omni V1")
    parser.add_argument("--quantization", default=None, help="Quantization method for vllm-omni (e.g. fp8)")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run one untimed warmup inference to trigger torch.compile before measuring",
    )
    parser.add_argument("--prompt", default="A cat sitting on a wooden floor, gently moving its tail.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--num-frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--num-inference-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    results = []

    if args.model in ("v1", "both"):
        if args.backend in ("diffusers", "both"):
            results.append(run_diffusers_v1(args))
        if args.backend in ("vllm", "both"):
            results.append(run_vllm_v1(args))

    if args.model in ("v2", "both"):
        if args.backend in ("vllm", "both"):
            results.append(run_vllm_v2(args))

    print_results(results)


if __name__ == "__main__":
    main()
