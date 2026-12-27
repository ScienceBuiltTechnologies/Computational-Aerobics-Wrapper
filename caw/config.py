from __future__ import annotations
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

@dataclass(frozen=True)
class Config:
    seed: int = 1729
    adapter: str = "toy"
    model_dir: str = ""
    layer_path: str = ""
    device: str = "cpu"
    dtype: str = "float32"
    profile_count: int = 80
    calibration_count: int = 16
    evaluation_count: int = 24
    workload_blocks: int = 24
    interval_blocks: int = 5
    jitter: float = 0.2
    max_sessions: int = 4
    exercise_per_session: int = 6
    alpha: float = 0.01
    threshold_scale: float = 0.5
    screening_pool: int = 24
    screening_probes: int = 4
    screening_max_probability_shift: float = 0.12
    profile_max_gap: float = 0.5
    directions_per_trial: int = 3
    targeted_fraction: float = 0.35
    uniform_exploration_probability: float = 0.15
    max_forward_calls: int = 5000
    max_seconds: int = 300
    basis: str = "coordinate"
    canary_file: str = ""
    canary_screen_count: int = 3
    canary_holdout_count: int = 4
    canary_max_probability_shift: float = 0.08
    recovery_count: int = 4
    archive_count: int = 8
    expected_checkpoint_sha256: str = ""
    hf_repeatability_probes: int = 4
    hf_repeatability_repeats: int = 3
    hf_repeatability_ceiling: float = 1e-5
    hf_repeatability_multiplier: float = 2.0
    capture_activations: bool = False
    include_massed: bool = True
    include_zero_hook: bool = True
    include_unmatched_baseline: bool = True

    @classmethod
    def load(cls, path: str | None) -> "Config":
        obj = cls()
        if path:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                raise ValueError("configuration must be a JSON object")
            allowed = {f.name for f in fields(cls)}
            if set(raw) - allowed:
                raise ValueError("unknown configuration keys: " + ", ".join(sorted(set(raw) - allowed)))
            obj = cls(**raw)
        obj.validate()
        return obj

    def validate(self):
        integer_ranges = {
            "hf_repeatability_probes":(2,16),"hf_repeatability_repeats":(3,8),
            "canary_screen_count": (1, 16), "canary_holdout_count": (1, 32), "recovery_count": (1, 64), "archive_count": (2, 128), "seed": (0, 2**32-1), "profile_count": (8, 2048),
            "calibration_count": (4, 256), "evaluation_count": (4, 512),
            "workload_blocks": (1, 5000), "interval_blocks": (1, 5000),
            "max_sessions": (1, 20), "exercise_per_session": (1, 100),
            "screening_pool": (2, 128), "screening_probes": (1, 16),
            "directions_per_trial": (1, 32), "max_forward_calls": (1, 100000),
            "max_seconds": (1, 86400),
        }
        for name, (lo, hi) in integer_ranges.items():
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
        float_ranges = {
            "hf_repeatability_ceiling":(0,.001),"hf_repeatability_multiplier":(1,4),
            "canary_max_probability_shift": (0,.5), "jitter": (0, .5), "alpha": (0, .02), "threshold_scale": (.01, 5),
            "screening_max_probability_shift": (0, .5),
            "profile_max_gap": (0, 1), "targeted_fraction": (.01, 1),
            "uniform_exploration_probability": (0, 1),
        }
        for name, (lo, hi) in float_ranges.items():
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")
        for name in ("capture_activations", "include_massed", "include_zero_hook", "include_unmatched_baseline"):
            if type(getattr(self, name)) is not bool: raise ValueError(f"{name} must be boolean")
        for name in ("adapter", "model_dir", "layer_path", "device", "dtype", "basis", "canary_file", "expected_checkpoint_sha256"):
            if not isinstance(getattr(self, name), str): raise ValueError(f"{name} must be a string")
        if self.basis not in ("coordinate","covariance"): raise ValueError("unsupported basis")
        if self.basis=="covariance" and self.profile_count>512: raise ValueError("covariance profile limited to 512 samples")
        if self.basis=="covariance" and self.adapter=="hf" and self.dtype!="float32": raise ValueError("covariance HF pilot requires float32")
        if self.canary_file and (self.adapter!="hf" or not Path(self.canary_file).is_file()): raise ValueError("curated canaries require local file and HF adapter")
        if self.expected_checkpoint_sha256 and (len(self.expected_checkpoint_sha256)!=64 or any(x not in "0123456789abcdef" for x in self.expected_checkpoint_sha256)): raise ValueError("expected checkpoint must be lowercase SHA256")
        if self.adapter not in ("toy", "hf"): raise ValueError("adapter must be toy or hf")
        if self.device not in ("cpu", "cuda"): raise ValueError("device must be cpu or cuda")
        if self.dtype not in ("float32", "float16", "bfloat16"): raise ValueError("unsupported dtype")
        if self.adapter == "toy" and (self.device != "cpu" or self.dtype != "float32" or self.model_dir or self.layer_path):
            raise ValueError("toy requires cpu, float32 config (internal float64), and empty model_dir/layer_path")
        if self.adapter == "hf":
            if not self.model_dir or not Path(self.model_dir).is_dir(): raise ValueError("hf requires an existing local model directory")
            if not self.layer_path: raise ValueError("hf requires an explicit layer_path, e.g. model.layers.5")
            if self.device == "cpu" and self.dtype != "float32": raise ValueError("CPU pilot requires float32")
        if self.screening_probes > self.calibration_count: raise ValueError("screening_probes exceeds calibration_count")
        if self.directions_per_trial > self.screening_pool: raise ValueError("directions_per_trial exceeds screening_pool")
        if self.interval_blocks > self.workload_blocks: raise ValueError("interval_blocks exceeds workload_blocks")
        if self.capture_activations and self.adapter == "hf": raise ValueError("full activation capture restricted to bounded toy fixture in v0.2")
        if self.max_sessions * self.exercise_per_session > 2000: raise ValueError("exercise budget too large")
