"""Capture one DFSM frame and inspect the exact Method C inputs; no control I/O."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from autonomy_bridge import ScreenSource, to_model_rgb  # noqa: E402
from method_c_interface import MethodCInterface  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True, help="screen left,top,width,height")
    parser.add_argument("--output-dir", type=Path, default=Path("autonomy/logs/dfsm_input"))
    args = parser.parse_args()

    source = ScreenSource(args.region, 1)
    rgb = to_model_rgb(source.read())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.output_dir / "model_rgb.png")
    Image.fromarray(rgb).resize((896, 504), Image.Resampling.NEAREST).save(
        args.output_dir / "model_rgb_preview.png"
    )

    policy = MethodCInterface()
    depth = policy._get_depth_estimator()(rgb)
    depth_image = Image.fromarray((depth * 255).astype(np.uint8))
    depth_image.save(args.output_dir / "normalized_depth.png")
    depth_image.resize((896, 504), Image.Resampling.NEAREST).save(
        args.output_dir / "normalized_depth_preview.png"
    )
    np.save(args.output_dir / "normalized_depth_float32.npy", depth)

    baseline = dict(goal_distance_m=20.0, goal_bearing_rad=0.0,
                    body_velocity_mps=(0.0, 0.0, 0.0), heading_rad=0.0,
                    altitude_agl_m=1.5)
    states = {
        "bridge_baseline": baseline,
        "altitude_23_5": {**baseline, "altitude_agl_m": 23.5},
        "goal_5m": {**baseline, "goal_distance_m": 5.0},
        "goal_100m": {**baseline, "goal_distance_m": 100.0},
        "velocity_0_5mps": {**baseline, "body_velocity_mps": (0.5, 0.0, 0.0)},
        "bearing_left_45deg": {**baseline, "goal_bearing_rad": -np.pi / 4},
        "bearing_right_45deg": {**baseline, "goal_bearing_rad": np.pi / 4},
    }
    results = {}
    for name, state in states.items():
        policy.reset()
        for _ in range(11):
            output = policy.step_depth(depth, **state)
        results[name] = output.as_dict()

    report = {
        "region": args.region,
        "depth_summary": {
            "min": float(depth.min()), "median": float(np.median(depth)),
            "max": float(depth.max()),
            "top_mean": float(depth[:42].mean()),
            "middle_mean": float(depth[42:84].mean()),
            "bottom_mean": float(depth[84:].mean()),
        },
        "checkpoint_threshold": policy.threshold,
        "state_sweep": results,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
