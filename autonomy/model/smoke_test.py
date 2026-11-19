"""CPU-only interface and checkpoint smoke test; no camera, serial, or flight I/O."""

from pathlib import Path

import numpy as np

from method_c_interface import ACTION_NAMES, MethodCInterface


def main():
    root = Path(__file__).resolve().parent
    policy = MethodCInterface(root / "model.pt", root / "model_config.json")
    depth = np.linspace(0.0, 1.0, 126 * 224, dtype=np.float32).reshape(126, 224)
    kwargs = dict(
        goal_distance_m=12.0,
        goal_bearing_rad=0.0,
        body_velocity_mps=(0.0, 0.0, 0.0),
        heading_rad=0.0,
        altitude_agl_m=1.5,
    )
    first = policy.step_depth(depth, **kwargs)
    assert first.action == "RIGHT" and first.action_id == 2 and first.all_high
    assert first.action_id == ACTION_NAMES.index(first.action)
    assert len(first.risks) == 3 and all(0.0 <= x <= 1.0 for x in first.risks)
    assert np.allclose(
        first.risks,
        (0.6984764337539673, 0.551769495010376, 0.47168615460395813),
        rtol=0.0,
        atol=1e-6,
    )
    assert set(first.as_dict()["risks"]) == set(ACTION_NAMES)
    for _ in range(10):
        policy.step_depth(depth, **kwargs)
    assert len(policy._history) == 11
    policy.reset()
    assert policy.last_output is None and not policy._history
    print("PASS", first.as_dict())


if __name__ == "__main__":
    main()
