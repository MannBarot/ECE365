"""Synthetic RGB -> Depth Anything -> Method C benchmark. No hardware I/O."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from method_c_interface import MethodCInterface


def synthetic_rgb() -> np.ndarray:
    """Deterministic synthetic RGB image; not a camera frame."""
    yy, xx = np.indices((126, 224), dtype=np.uint16)
    image = np.stack(
        ((xx + yy) % 256, (2 * yy + xx // 2) % 256, (3 * xx + yy // 3) % 256),
        axis=-1,
    ).astype(np.uint8)
    image[36:88, 82:144] = (215, 45, 30)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.offline and os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("--offline requires HF_HUB_OFFLINE=1")

    rgb = synthetic_rgb()
    config = json.loads((Path(__file__).resolve().parent / "model_config.json").read_text())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this RGB test")

    policy = MethodCInterface(depth_device="cuda")
    policy.warmup(rgb, repetitions=3)
    estimator = policy._get_depth_estimator()
    depth_parameter_device = next(estimator.model.parameters()).device.type
    method_c_parameter_device = next(policy.model.parameters()).device.type
    assert depth_parameter_device == "cuda"
    assert method_c_parameter_device == "cpu"
    policy.reset()

    state = dict(
        goal_distance_m=12.0,
        goal_bearing_rad=0.0,
        body_velocity_mps=(0.0, 0.0, 0.0),
        heading_rad=0.0,
        altitude_agl_m=1.5,
    )
    torch.cuda.reset_peak_memory_stats()
    timings_ms = []
    for _ in range(args.samples):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = policy.step_rgb(rgb, **state)
        torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    report = {
        "status": "PASS",
        "input": "synthetic RGB uint8 (126, 224, 3) and synthetic state",
        "offline": args.offline,
        "revision": config["depth_model_revision"],
        "depth_device": depth_parameter_device,
        "method_c_device": method_c_parameter_device,
        "gpu": torch.cuda.get_device_name(0),
        "samples": args.samples,
        "mean_ms": round(float(np.mean(timings_ms)), 2),
        "p95_ms": round(float(np.percentile(timings_ms, 95)), 2),
        "gpu_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 2),
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        "output": result.as_dict(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()