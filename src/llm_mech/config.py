from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json
import yaml


@dataclass
class ModelConfig:
    model_id: str
    dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = True
    attn_implementation: str | None = None
    force_think_prefix: bool = False
    think_prefix: str = "<think>\n"
    enable_thinking: bool | None = None


@dataclass
class GenerationConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    max_new_tokens: int = 4096
    do_sample: bool = True
    seeds: list[int] = field(default_factory=lambda: [11, 23])


@dataclass
class PrefixConfig:
    coarse_step: int = 64
    coarse_k: int = 4
    refine_step: int = 32
    refine_k: int = 8
    suff_threshold: float = 0.80
    stability_points: int = 2
    close_think_cue: str = "\n</think>\nBased on the reasoning above, stop thinking now and provide only the final answer. Put the final answer in \\boxed{...}."

    drop_threshold: float = 0.5
    max_refine_events: int = 4

    beta_prior: str = "uniform"

    cue: str = "hybrid"


    rollout_mode: str = "cached"


@dataclass
class ProbeConfig:
    val_fraction: float = 0.20
    test_fraction: float = 0.20
    c_grid: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])
    random_state: int = 17
    stop_horizons: list[int] = field(default_factory=lambda: [32, 64, 128])


@dataclass
class InterventionConfig:
    alpha_grid: list[float] = field(default_factory=lambda: [-2.0, -1.0, 0.0, 1.0, 2.0])
    window_start: int = -32
    window_end: int = 64
    random_controls: int = 5


@dataclass
class ExperimentConfig:
    experiment: str
    model: ModelConfig
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    prefix: PrefixConfig = field(default_factory=PrefixConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    output_dir: str = "results"
    cache_dir: str | None = None
    datasets: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls, value: dict[str, Any] | None):
    value = value or {}
    return cls(**value)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    known = {"experiment", "model", "generation", "prefix", "probe", "intervention", "output_dir", "cache_dir", "datasets"}
    extra = {k: v for k, v in raw.items() if k not in known}
    return ExperimentConfig(
        experiment=raw["experiment"],
        model=_merge_dataclass(ModelConfig, raw["model"]),
        generation=_merge_dataclass(GenerationConfig, raw.get("generation")),
        prefix=_merge_dataclass(PrefixConfig, raw.get("prefix")),
        probe=_merge_dataclass(ProbeConfig, raw.get("probe")),
        intervention=_merge_dataclass(InterventionConfig, raw.get("intervention")),
        output_dir=raw.get("output_dir", "results"),
        cache_dir=raw.get("cache_dir"),
        datasets=raw.get("datasets", {}),
        extra=extra,
    )


def save_resolved_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)


def dump_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
