"""Self-contained inference interface for the final Method C model.

This module deliberately stops at semantic actions. It never opens a serial
port and never sends PWM, voltage, RC, arming, or flight commands.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ACTION_NAMES = ("LEFT", "STRAIGHT", "RIGHT")


@dataclass(frozen=True)
class MethodCOutput:
    """One model decision. Risks are ordered LEFT, STRAIGHT, RIGHT."""

    action: str
    action_id: int
    risks: tuple[float, float, float]
    all_high: bool

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "action_id": self.action_id,
            "risks": dict(zip(ACTION_NAMES, self.risks)),
            "all_high": self.all_high,
        }


@dataclass(frozen=True)
class _Spec:
    action_ids: tuple[int, ...]
    stack_k: int
    image_hw: tuple[int, int]
    distance_scale_m: float
    velocity_scale_mps: float
    altitude_scale_m: float


class _ActionRiskNetwork(nn.Module):
    """Architecture frozen in the published Method C checkpoint."""

    def __init__(self, spec: _Spec):
        super().__init__()
        self.spec = spec
        self.visual = nn.Sequential(
            nn.Conv2d(spec.stack_k, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.state_encoder = nn.Sequential(nn.Linear(9, 32), nn.ReLU())
        n = len(spec.action_ids)
        self.register_buffer("action_codes", torch.eye(n))
        self.head = nn.Sequential(nn.Linear(128 + 32 + n, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, depth: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        obs = torch.cat((self.visual(depth), self.state_encoder(features)), dim=1)
        batch, n = depth.shape[0], len(self.spec.action_ids)
        joined = torch.cat(
            (obs[:, None, :].expand(batch, n, -1),
             self.action_codes[None, :, :].expand(batch, -1, -1)),
            dim=2,
        )
        return self.head(joined).squeeze(-1)


class _DepthAnythingV2:
    """The exact Depth Anything preprocessing used by the benchmark policy."""

    def __init__(self, model_id: str, revision: str, output_hw: tuple[int, int], device: str):
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise RuntimeError(
                "RGB inference requires transformers; install requirements.txt"
            ) from exc

        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, revision=revision).to(
            device=self.device, dtype=self.dtype
        ).eval()
        probe = processor(images=np.zeros((*output_hw, 3), np.uint8), return_tensors="pt")
        self.native_hw = tuple(probe["pixel_values"].shape[-2:])
        self.mean = torch.tensor(processor.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=self.device).view(1, 3, 1, 1)
        self.output_hw = output_hw

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = F.interpolate(x, size=self.native_hw, mode="bicubic", align_corners=False)
        x = ((x - self.mean) / self.std).to(self.dtype)
        with torch.inference_mode():
            pred = self.model(pixel_values=x).predicted_depth
            pred = F.interpolate(
                pred.unsqueeze(1), size=self.output_hw, mode="bilinear", align_corners=False
            ).squeeze().float().cpu().numpy()
        lo, hi = float(pred.min()), float(pred.max())
        return np.clip((pred - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


class MethodCInterface:
    """Load the final model and return LEFT/STRAIGHT/RIGHT decisions.

    ``step_rgb`` is the normal deployment entry point. ``step_depth`` bypasses
    Depth Anything and exists for integration tests or an upstream process that
    already reproduces the documented normalized inverse-depth representation.
    This object is stateful because the policy uses temporal depth history.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        *,
        depth_device: str | None = None,
        verify_hash: bool = True,
    ):
        base = Path(__file__).resolve().parent
        self.model_path = Path(model_path) if model_path is not None else base / "model.pt"
        self.config_path = Path(config_path) if config_path is not None else base / "model_config.json"
        self.config = json.loads(self.config_path.read_text())
        if self.config.get("format") != "method-c-hardware-interface-v1":
            raise ValueError("Unsupported model_config.json format")
        if verify_hash:
            actual = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            if actual != self.config["checkpoint_sha256"]:
                raise ValueError(f"model.pt SHA256 mismatch: {actual}")

        payload = torch.load(self.model_path, map_location="cpu", weights_only=True)
        required = {
            "format", "spec", "context", "threshold", "progress_scores",
            "optimizer_steps", "state_dict",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("Unexpected checkpoint contents")
        if payload["format"] != "method-c-depth-risk-v1":
            raise ValueError("Unexpected checkpoint format")

        raw = payload["spec"]
        self.spec = _Spec(
            action_ids=tuple(raw["action_ids"]),
            stack_k=int(raw["stack_k"]),
            image_hw=tuple(raw["image_hw"]),
            distance_scale_m=float(raw["distance_scale_m"]),
            velocity_scale_mps=float(raw["velocity_scale_mps"]),
            altitude_scale_m=float(raw["altitude_scale_m"]),
        )
        if self.spec.action_ids != (0, 1, 2) or self.spec.stack_k != 3:
            raise ValueError("This interface requires the final LEFT/STRAIGHT/RIGHT K=3 model")
        if list(self.spec.image_hw) != self.config["input"]["rgb_hw"]:
            raise ValueError("Config/checkpoint image-size mismatch")
        if payload["context"]["depth_model_id"] != self.config["depth_model_id"]:
            raise ValueError("Config/checkpoint depth-model mismatch")

        self.model = _ActionRiskNetwork(self.spec).cpu().eval()
        expected = self.model.state_dict()
        state = payload["state_dict"]
        if set(state) != set(expected):
            raise ValueError("Checkpoint weight-key mismatch")
        for key, value in state.items():
            if value.shape != expected[key].shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint tensor: {key}")
        if not torch.equal(state["action_codes"], torch.eye(3)):
            raise ValueError("Checkpoint action order mismatch")
        self.model.load_state_dict(state, strict=True)

        self.threshold = float(payload["threshold"])
        self.progress_scores = tuple(float(x) for x in payload["progress_scores"])
        if self.progress_scores != (0.0, 0.5, 0.0):
            raise ValueError("Unexpected action progress scores")

        if depth_device is None:
            depth_device = "cuda" if torch.cuda.is_available() else "cpu"
        if depth_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("depth_device='cuda' requested but CUDA is unavailable")
        self.depth_device = depth_device
        self._depth_estimator: _DepthAnythingV2 | None = None
        self._history: list[np.ndarray] = []
        self.last_output: MethodCOutput | None = None
        torch.set_num_threads(1)

    def reset(self) -> None:
        """Clear temporal history. Call before every new flight/episode."""
        self._history.clear()
        self.last_output = None

    def _get_depth_estimator(self) -> _DepthAnythingV2:
        if self._depth_estimator is None:
            self._depth_estimator = _DepthAnythingV2(
                self.config["depth_model_id"], self.config["depth_model_revision"], self.spec.image_hw, self.depth_device
            )
        return self._depth_estimator

    def warmup(self, rgb: np.ndarray | None = None, repetitions: int = 3) -> None:
        """Load and warm Depth Anything before arming; temporal state is reset afterwards."""
        if repetitions < 1:
            raise ValueError("repetitions must be positive")
        if rgb is None:
            rgb = np.zeros((*self.spec.image_hw, 3), dtype=np.uint8)
        for _ in range(repetitions):
            self.step_rgb(
                rgb,
                goal_distance_m=10.0,
                goal_bearing_rad=0.0,
                body_velocity_mps=(0.0, 0.0, 0.0),
                heading_rad=0.0,
                altitude_agl_m=1.5,
            )
        self.reset()

    def step_rgb(
        self,
        rgb: np.ndarray,
        *,
        goal_distance_m: float,
        goal_bearing_rad: float,
        body_velocity_mps: Sequence[float],
        heading_rad: float,
        altitude_agl_m: float,
    ) -> MethodCOutput:
        """Infer from one RGB frame plus navigation/state telemetry.

        ``rgb`` must already be rectified and resized by the camera adapter to
        RGB uint8 shape (126, 224, 3). BGR input silently changes predictions,
        so it is rejected only by convention, not detectable from the array.
        """
        rgb = np.asarray(rgb)
        expected = (*self.spec.image_hw, 3)
        if rgb.shape != expected or rgb.dtype != np.uint8:
            raise ValueError(f"rgb must be RGB uint8 with shape {expected}; got {rgb.shape}/{rgb.dtype}")
        depth = self._get_depth_estimator()(np.ascontiguousarray(rgb))
        return self.step_depth(
            depth,
            goal_distance_m=goal_distance_m,
            goal_bearing_rad=goal_bearing_rad,
            body_velocity_mps=body_velocity_mps,
            heading_rad=heading_rad,
            altitude_agl_m=altitude_agl_m,
        )

    def step_depth(
        self,
        normalized_inverse_depth: np.ndarray,
        *,
        goal_distance_m: float,
        goal_bearing_rad: float,
        body_velocity_mps: Sequence[float],
        heading_rad: float,
        altitude_agl_m: float,
    ) -> MethodCOutput:
        """Infer from one normalized inverse-depth frame and public state."""
        depth = np.asarray(normalized_inverse_depth, dtype=np.float32)
        velocity = np.asarray(body_velocity_mps, dtype=np.float32)
        scalars = np.asarray(
            [goal_distance_m, goal_bearing_rad, heading_rad, altitude_agl_m], dtype=np.float64
        )
        if depth.shape != self.spec.image_hw:
            raise ValueError(f"depth must have shape {self.spec.image_hw}")
        if velocity.shape != (3,):
            raise ValueError("body_velocity_mps must contain vx, vy, vz")
        if not np.isfinite(depth).all() or not np.isfinite(velocity).all() or not np.isfinite(scalars).all():
            raise ValueError("All inputs must be finite")
        if float(depth.min()) < 0.0 or float(depth.max()) > 1.0:
            raise ValueError("normalized_inverse_depth must lie in [0, 1], with larger = closer")
        if goal_distance_m < 0.0 or altitude_agl_m < 0.0:
            raise ValueError("Distance and altitude must be nonnegative")

        frame = np.ascontiguousarray(depth.copy())
        history_len = int(self.config["input"]["history_buffer_frames"])
        stride = int(self.config["input"]["history_stride_steps"])
        if not self._history:
            self._history = [frame.copy() for _ in range(history_len)]
        else:
            self._history = self._history[1:] + [frame]
        stack = np.stack([self._history[i * stride] for i in range(self.spec.stack_k)])

        features = np.array(
            [
                goal_distance_m / self.spec.distance_scale_m,
                math.sin(goal_bearing_rad), math.cos(goal_bearing_rad),
                *(velocity / self.spec.velocity_scale_mps),
                math.sin(heading_rad), math.cos(heading_rad),
                altitude_agl_m / self.spec.altitude_scale_m,
            ],
            dtype=np.float32,
        )
        with torch.inference_mode():
            logits = self.model(
                torch.from_numpy(stack).unsqueeze(0),
                torch.from_numpy(features).unsqueeze(0),
            )
            risks = tuple(float(x) for x in torch.sigmoid(logits)[0].tolist())
        low = [i for i, risk in enumerate(risks) if risk < self.threshold]
        if low:
            chosen = min(low, key=lambda i: (-self.progress_scores[i], risks[i], i))
            all_high = False
        else:
            chosen = min(
                range(3), key=lambda i: (risks[i], -self.progress_scores[i], i)
            )
            all_high = True
        result = MethodCOutput(ACTION_NAMES[chosen], chosen, risks, all_high)
        self.last_output = result
        return result

