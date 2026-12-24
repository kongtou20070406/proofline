"""Declarative model catalogs and frontends for native specs and Hugging Face configurations."""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_type_hints

from proofline._compat import publish_records
from proofline._native.model_shape import ModelShape
from proofline.config import Catalog, ConfigError

if TYPE_CHECKING:
    from torch import nn


def _default(name: str) -> Any:
    # Resolve at construction, not import, so task-local overlays reach direct API callers too.
    return field(default_factory=lambda: MODEL_FORMATS["native"]["defaults"][name])


def mlp_matrix_count(mlp_type: str) -> int:
    matrices: Mapping[str, int] = MODEL_FORMATS["native"]["mlp_matrices"]
    return matrices.get(mlp_type.lower(), matrices["default"])


@dataclass(frozen=True)
class LLMConfig:
    """Architectural hyperparameters for dense or MoE autoregressive Transformers (MHA / GQA / MQA)."""

    name: str = _default("name")
    n_layers: int = _default("n_layers")
    d_model: int = _default("d_model")
    n_q_heads: int = _default("n_q_heads")
    n_kv_heads: int | None = None
    d_head: int | None = None
    d_ff: int = _default("d_ff")
    mlp_type: str = _default("mlp_type")
    vocab_size: int = _default("vocab_size")
    tie_word_embeddings: bool = False
    prefill_full_logits: bool = False
    # Optional Mixture-of-Experts FFN parameters
    n_routed_experts: int = 0
    top_k: int = 0
    n_shared_experts: int = 0
    d_expert: int | None = None
    first_k_dense_replace: int = 0
    moe_layer_freq: int = 1
    # Multi-Head Latent Attention (MLA: DeepSeek-V2/V3/R1, Kimi-K2)
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    # Sliding-window attention (Mistral, Gemma 2/3)
    sliding_window: int = 0
    sliding_window_pattern: int = 0
    # Optional VLM Vision Encoder (when loaded from multimodal HF configs)
    vision_tokens_per_image: int = 0
    vision_params: int = 0
    vision_flops_per_image: float = 0.0
    # Hybrid Linear-Attention / Gated-DeltaNet + Sparse Attention (QSA) + N-gram / MTP extensions
    d_head_v: int | None = None
    full_attention_interval: int = 1
    ssm_state_size: int = 0
    ssm_heads: int = 0
    ssm_inner_size: int = 0
    sparse_attn_kv_budget: int = 0
    ngram_params: int = 0
    ngram_lookup_rows_per_tok: int = _default("ngram_lookup_rows_per_tok")
    mtp_params: int = 0
    num_sliding_layers: int | None = None
    num_full_layers: int | None = None
    mla_rope_default: int = _default("mla_rope_default")
    # Optional HF quantization metadata (linear-only quantizers leave embeddings/lm_head unquantized)
    unquantized_lm_head: bool = False
    unquantized_embeddings: bool = False
    base_dtype: str | None = None

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Existing pickles predate the configurable rotary fallback and skip
        # the constructor. Populate missing factory fields once at this boundary.
        vars(self).update(state)
        for key in _DEFAULT_KEYS.difference(state):
            object.__setattr__(self, key, MODEL_FORMATS["native"]["defaults"][key])
        for key, fallback in (
            ("unquantized_lm_head", False),
            ("unquantized_embeddings", False),
            ("base_dtype", None),
        ):
            if key not in state:
                object.__setattr__(self, key, fallback)

    @property
    def rope_width(self) -> int:
        return native_shape(self, self.mlp_matrix_count).rope_width()

    @property
    def kv_heads(self) -> int:
        return native_shape(self, self.mlp_matrix_count).kv_heads()

    @property
    def head_dim(self) -> int:
        return native_shape(self, self.mlp_matrix_count).head_dim()

    @property
    def value_head_dim(self) -> int:
        return native_shape(self, self.mlp_matrix_count).value_head_dim()

    @property
    def gqa_group_size(self) -> float:
        return native_shape(self, self.mlp_matrix_count).gqa_group_size()

    @property
    def mlp_matrix_count(self) -> int:
        return mlp_matrix_count(self.mlp_type)

    @property
    def is_moe(self) -> bool:
        return native_shape(self, self.mlp_matrix_count).is_moe()

    @property
    def is_mla(self) -> bool:
        return native_shape(self, self.mlp_matrix_count).is_mla()

    def effective_moe_layers(self) -> int:
        return native_shape(self, self.mlp_matrix_count).effective_moe_layers()

    def kv_elements_per_token_per_layer(self) -> int:
        return native_shape(
            self, self.mlp_matrix_count
        ).kv_elements_per_token_per_layer()

    def full_attn_param_count(self) -> int:
        return native_shape(self, self.mlp_matrix_count).full_attn_param_count()

    def sliding_layer_split(self, n_full: int) -> tuple[int, int]:
        """Return `(n_global_attn_layers, n_sliding_attn_layers)` summing to `n_full`."""
        return native_shape(self, self.mlp_matrix_count).sliding_layer_split(n_full)


@lru_cache(maxsize=256)
def native_shape(cfg: LLMConfig, matrices: int) -> ModelShape:
    """Snapshot geometry outside the pickled model record.

    The scoped matrix count is part of the key so nested catalog overrides
    obtain the same geometry for both property access and full model planning.
    """
    return ModelShape(cfg, matrices)


def qwen3_8_flash_next_config() -> LLMConfig:
    return MODEL_PRESETS["qwen3.8-flash-next"]


def qwen3_5_122b_a10b_config() -> LLMConfig:
    return MODEL_PRESETS["qwen3.5-122b-a10b"]


def deepseek_v3_config() -> LLMConfig:
    return MODEL_PRESETS["deepseek-v3"]


_FIELDS: dict[str, Any] = get_type_hints(LLMConfig)
_DEFAULT_KEYS: frozenset[str] = frozenset(
    f.name for f in fields(LLMConfig) if f.default_factory is not MISSING
)
_POSITIVE: frozenset[str] = frozenset(
    {
        "d_model",
        "n_layers",
        "n_q_heads",
        "n_kv_heads",
        "d_head",
        "d_head_v",
        "mla_rope_default",
        "vocab_size",
        "full_attention_interval",
        "moe_layer_freq",
    }
)


def _integer(value: Any, source: str, minimum: int = 0) -> int:
    try:
        if isinstance(value, bool) or (
            isinstance(value, float) and not value.is_integer()
        ):
            raise ValueError
        parsed: int = int(value)
        if parsed >= minimum:
            return parsed
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError(f"{source}: expected an integer >= {minimum}, got {value!r}")


def _field_value(key: str, value: Any, source: str) -> Any:
    kind: Any = _FIELDS.get(key)
    if kind is None:
        raise ValueError(f"{source}: unknown model parameter {key!r}")
    if value is None and kind in (int | None, str | None):
        return None
    if kind in (str, str | None):
        if isinstance(value, str) and value.strip():
            return value
        raise ValueError(f"{source}: expected a nonempty string")
    if kind is bool:
        if isinstance(value, bool):
            return value
        if str(value).lower() in {"true", "1", "false", "0"}:
            return str(value).lower() in {"true", "1"}
        raise ValueError(f"{source}: expected true or false")
    if kind is float:
        try:
            number: float = float(value)
            if not isinstance(value, bool) and math.isfinite(number) and number >= 0:
                return number
        except (TypeError, ValueError, OverflowError):
            pass
        raise ValueError(f"{source}: expected a finite nonnegative number")
    return _integer(value, source, int(key in _POSITIVE))


def _decode_model(key: str, row: Mapping[str, Any]) -> LLMConfig:
    kwargs: dict[str, Any] = {
        name: _field_value(name, value, f"models.{key}.{name}")
        for name, value in row.items()
    }
    kwargs.setdefault("name", key)
    model: LLMConfig = LLMConfig(**kwargs)
    if model.top_k > model.n_routed_experts:
        raise ValueError(f"models.{key}.top_k exceeds n_routed_experts")
    if model.num_sliding_layers is not None or model.num_full_layers is not None:
        model.sliding_layer_split(model.n_layers // model.full_attention_interval)
    return model


_VISION_FIELDS: frozenset[str] = frozenset(
    {
        "hidden_size",
        "depth",
        "intermediate_size",
        "image_size",
        "patch_size",
        "spatial_merge_size",
    }
)


def _decode_format(key: str, row: Mapping[str, Any]) -> Mapping[str, Any]:
    source: str = f"model_formats.{key}"
    if key not in {"native", "module", "huggingface", "vision"}:
        raise ValueError(f"{source}: unknown model frontend")
    for field_name, value in row.items():
        path: str = f"{source}.{field_name}"
        if field_name == "aliases":
            _check_aliases(key, value, path)
        elif field_name in ("defaults", "mlp_matrices"):
            _check_constants(key, field_name, value, path)
        elif field_name in (
            "gated_activations",
            "global_layers",
            "local_layers",
            "block_tags",
        ):
            _strings(value, path)
        elif field_name in (
            "d_model",
            "vocab_size",
            "head_width",
            "moe_top_k",
            "min_ssm_value_width",
            "ffn_expansion",
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{path}: expected a positive integer")
        else:
            raise ValueError(f"{path}: unknown setting")
    return row


def _check_constants(key: str, field_name: str, value: Any, path: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path}: expected an object")
    if field_name == "mlp_matrices" and "default" not in value:
        raise ValueError(f"{path}: missing default matrix count")
    for name, item in value.items():
        if field_name == "defaults" and key == "native":
            if name not in _DEFAULT_KEYS:
                raise ValueError(f"{path}.{name}: unsupported model default")
            _field_value(name, item, f"{path}.{name}")
            if type(item) is not _FIELDS[name]:
                raise ValueError(f"{path}.{name}: expected {_FIELDS[name].__name__}")
        elif key == "vision" and name not in _VISION_FIELDS:
            raise ValueError(f"{path}.{name}: unknown vision parameter")
        elif type(item) is not int or item < 1:
            raise ValueError(f"{path}.{name}: expected a positive integer")


def _check_aliases(key: str, value: Any, path: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path}: expected an object")
    for name, item in value.items():
        if key == "native":
            if not isinstance(item, str) or item not in _FIELDS:
                raise ValueError(f"{path}.{name}: unknown model field {item!r}")
            continue
        if key == "vision" and name not in _VISION_FIELDS:
            raise ValueError(f"{path}.{name}: unknown vision parameter")
        if (
            key == "huggingface"
            and name not in _FIELDS
            and name
            not in {"ssm_v_dim", "activation", "layer_types", "shared_expert_width"}
        ):
            raise ValueError(f"{path}.{name}: unknown model parameter")
        _strings(item, f"{path}.{name}")


def _strings(value: Any, path: str) -> None:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or not all(isinstance(s, str) and s for s in value)
    ):
        raise ValueError(f"{path}: expected a nonempty array of strings")


MODEL_FORMATS: Catalog[Mapping[str, Any]] = Catalog("model_formats", _decode_format)
MODEL_PRESETS: Catalog[LLMConfig] = Catalog("models", _decode_model)


def _preset_key(spec: str) -> str:
    # Preserve user case and underscores before trying the original CLI normalization.
    return spec if spec in MODEL_PRESETS else spec.lower().replace("_", "-")


def is_llm_like(target: str) -> bool:
    """Classify a CLI target without importing its model or opening a remote connection."""
    raw: str = target.strip()
    low: str = raw.lower()
    if low.endswith((".py", ".onnx", ".gguf", ".ptx")):
        return False
    if ":" in raw:
        return low.endswith(".json")
    return (
        low.endswith(".json")
        or "=" in raw
        or "/" in raw
        or _preset_key(raw) in MODEL_PRESETS
        or (Path(raw) / "config.json").is_file()
    )


def resolve_llm_config(spec: str, *, allow_hub: bool = False) -> LLMConfig:
    """Resolve local configuration > catalog > Hub repo ID > inline model fields."""
    raw: str = spec.strip()
    if os.path.isfile(raw) or os.path.isfile(os.path.join(raw, "config.json")):
        return load_hf_config(raw, allow_hub=allow_hub)
    key: str = _preset_key(raw)
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    if "/" in raw and "=" not in raw:
        return load_hf_config(raw, allow_hub=allow_hub)
    if "=" in raw:
        aliases: Mapping[str, str] = MODEL_FORMATS["native"]["aliases"]
        kwargs: dict[str, str] = {}
        for part in raw.split(","):
            if not part.strip():
                continue
            field_name, sep, value = part.partition("=")
            name: str = aliases.get(field_name.strip(), field_name.strip())
            if not sep or not name or name in kwargs:
                raise ValueError(f"invalid or duplicate --llm option {part!r}")
            kwargs[name] = value.strip()
        return _decode_model("Custom-LLM", kwargs)
    raise ValueError(
        f"unknown --llm preset {spec!r}; choose from: {', '.join(sorted(MODEL_PRESETS))}, "
        "pass a config.json / HF repo ID, or key=val pairs"
    )


def _find_cached_hf_config(repo_id: str) -> Path | None:
    """Prefer the cached branch reference; snapshot hashes have no chronological ordering."""
    roots: list[Path] = [
        Path(os.environ[k])
        for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
        if os.environ.get(k)
    ]
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    slug: str = "models--" + repo_id.strip("/").replace("/", "--")
    for root in roots:
        repo: Path = root / slug
        snaps: Path = repo / "snapshots"
        if not snaps.is_dir():
            continue
        ref: Path = repo / "refs/main"
        if ref.is_file():
            # https://huggingface.co/docs/huggingface_hub/guides/manage-cache#refs
            revision: str = ref.read_text(encoding="utf-8").strip()
            candidate: Path = snaps / revision / "config.json"
            if revision and Path(revision).name == revision and candidate.is_file():
                return candidate
            # A different cached revision need not describe the same architecture.
            continue
        for snap in sorted(snaps.iterdir(), reverse=True):
            if (snap / "config.json").is_file():
                return snap / "config.json"
    return None


def _read_hf(
    source: str | os.PathLike[str] | Mapping[str, Any], allow_hub: bool, timeout: float
) -> tuple[Mapping[str, Any], str, str]:
    if isinstance(source, Mapping):
        return source, "", "<mapping>"
    raw: str = str(source).strip()
    path: Path = Path(raw)
    hint: str
    where: str
    if path.is_dir():
        path = path / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"no config.json found in directory {path.parent}")
    if path.is_file():
        hint = path.parent.name if path.name == "config.json" else path.stem
    elif (
        "/" in raw
        and not path.is_absolute()
        and not raw.startswith(("http://", "https://", "./", "../"))
    ):
        hint = raw
        cached: Path | None = _find_cached_hf_config(raw)
        if cached is not None:
            path = cached
        elif not allow_hub:
            raise FileNotFoundError(
                f"HF repo {raw!r} not in local cache; pass a local config.json path or set allow_hub=True (--online)"
            )
    else:
        raise FileNotFoundError(f"HF config source not found: {source!r}")
    if path.is_file():
        where = str(path)
        content: str = path.read_text(encoding="utf-8")
    else:
        import urllib.request

        where = f"https://huggingface.co/{raw}/raw/main/config.json"
        request: urllib.request.Request = urllib.request.Request(
            where, headers={"User-Agent": "proofline"}
        )
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            content = response.read().decode("utf-8")
    try:
        data: Any = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a JSON object")
    return data, hint, where


def _canonical(
    raw: Mapping[str, Any], fmt: Mapping[str, Any], source: str
) -> dict[str, Any]:
    """Resolve aliases in declared order; an explicit malformed value is not a missing value."""
    result: dict[str, Any] = {}
    for key, aliases in fmt["aliases"].items():
        for alias in aliases:
            value: Any = raw.get(alias)
            if value is None:
                continue
            path: str = f"{source}.{alias}"
            if key in ("activation", "layer_types"):
                result[key] = value
            elif key in ("image_size", "patch_size") and isinstance(
                value, (list, tuple)
            ):
                if len(value) != 2:
                    raise ValueError(f"{path}: expected a scalar or height/width pair")
                result[key] = tuple(_integer(v, path, 1) for v in value)
            elif _FIELDS.get(key) in (str, bool, float):
                result[key] = _field_value(key, value, path)
            else:
                result[key] = _integer(value, path)
            break
    return result


def _attention_layout(
    kinds: Any, policy: Mapping[str, Any], attrs: dict[str, Any]
) -> None:
    if (
        not isinstance(kinds, (tuple, list))
        or not kinds
        or not all(isinstance(s, str) for s in kinds)
    ):
        return
    local: int = sum(
        any(tag in kind.lower() for tag in policy["local_layers"]) for kind in kinds
    )
    full: int = sum(
        any(tag in kind.lower() for tag in policy["global_layers"]) for kind in kinds
    )
    depth: int = attrs["n_layers"] // max(1, attrs.get("full_attention_interval", 1))
    if local + full == len(kinds) == depth:
        attrs.update(num_sliding_layers=local, num_full_layers=full)
    if (
        attrs.get("sliding_window")
        and not attrs.get("sliding_window_pattern")
        and 0 < full < len(kinds)
    ):
        attrs["sliding_window_pattern"] = max(2, round(len(kinds) / full))


def _vision(
    vision: Mapping[str, Any], width: int, expansion: int, where: str
) -> dict[str, int | float]:
    policy: Mapping[str, Any] = MODEL_FORMATS["vision"]
    config: dict[str, Any] = {**policy["defaults"], **_canonical(vision, policy, where)}
    d: int = config["hidden_size"]
    image: int | tuple[int, int] = config["image_size"]
    patch: int | tuple[int, int] = config["patch_size"]
    height, width_px = (image, image) if isinstance(image, int) else image
    patch_h, patch_w = (patch, patch) if isinstance(patch, int) else patch
    patches: int = (height // max(1, patch_h)) * (width_px // max(1, patch_w))
    params: int = (
        config["depth"]
        * (4 * d * d + 2 * d * config.get("intermediate_size", d * expansion))
        + d * width
    )
    return {
        "vision_tokens_per_image": max(
            1, patches // max(1, config["spatial_merge_size"]) ** 2
        ),
        "vision_params": params,
        "vision_flops_per_image": float(
            2 * patches * params + config["depth"] * 4 * patches * patches * d
        ),
    }


_HF_DTYPE_ALIASES: Mapping[str, str] = {
    "float16": "fp16",
    "fp16": "fp16",
    "half": "fp16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "fp32",
    "fp32": "fp32",
    "float": "fp32",
}


def _detect_hf_quant_metadata(
    raw: Mapping[str, Any], text: Any
) -> dict[str, Any]:
    """Detect base dtype and unquantized embedding / lm_head hints from HF config.json."""
    meta: dict[str, Any] = {}
    section: Mapping[str, Any] = text if isinstance(text, Mapping) else {}
    raw_dtype: Any = (
        section.get("torch_dtype")
        or section.get("dtype")
        or raw.get("torch_dtype")
        or raw.get("dtype")
    )
    if isinstance(raw_dtype, str):
        norm: str | None = _HF_DTYPE_ALIASES.get(
            raw_dtype.strip().lower().removeprefix("torch.")
        )
        if norm is not None:
            meta["base_dtype"] = norm

    qcfg: Any = section.get("quantization_config") or raw.get("quantization_config")
    if isinstance(qcfg, Mapping) and qcfg:
        ignored: list[str] = []
        for key in ("ignore", "modules_to_not_convert", "ignored_layers"):
            items: Any = qcfg.get(key)
            if isinstance(items, (list, tuple)):
                ignored.extend(
                    item.strip().lower() for item in items if isinstance(item, str)
                )
        if qcfg.get("lm_head") is False or any(
            entry == "lm_head" or "lm_head" in entry for entry in ignored
        ):
            meta["unquantized_lm_head"] = True
        has_linear_quantizer: bool = bool(
            qcfg.get("quant_method")
            or qcfg.get("config_groups")
            or qcfg.get("bits")
            or qcfg.get("quant_algo")
        )
        if has_linear_quantizer or any("embed" in entry for entry in ignored):
            meta["unquantized_embeddings"] = True
    return meta


def load_hf_config(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    allow_hub: bool = False,
    timeout: float = 10.0,
) -> LLMConfig:
    """Parse a model file, directory, mapping or cached Hub ID without downloading weights."""
    raw, hint, where = _read_hf(source, allow_hub, timeout)
    text: Any = raw.get("text_config")
    nested: bool = isinstance(text, Mapping)
    path: str = f"{where}.text_config" if nested else where
    fmt: Mapping[str, Any] = MODEL_FORMATS["huggingface"]
    defaults: Mapping[str, Any] = MODEL_FORMATS["native"]["defaults"]
    attrs: dict[str, Any] = _canonical(text if nested else raw, fmt, path)
    core: tuple[str, ...] = ("d_model", "n_layers", "n_q_heads")
    if not any(k in attrs for k in core):
        raise ValueError(
            f"{path}: no recognized model dimensions; expected hidden_size, num_hidden_layers, "
            "num_attention_heads or a configured alias"
        )
    missing: list[str] = [k for k in core if k not in attrs]
    if missing:
        detail: str = ", ".join(f"{k}={defaults[k]}" for k in missing)
        warnings.warn(
            f"{path}: using model_formats.native.defaults for {detail}",
            UserWarning,
            stacklevel=2,
        )
        attrs.update({k: defaults[k] for k in missing})
    if nested:
        for key in ("vocab_size", "tie_word_embeddings"):
            if key not in attrs:
                for alias in fmt["aliases"][key]:
                    if raw.get(alias) is not None:
                        attrs[key] = _field_value(key, raw[alias], f"{where}.{alias}")
                        break
    width: int = attrs["d_model"]
    attrs.setdefault("n_kv_heads", attrs["n_q_heads"])
    if attrs.get("d_head_v") == 0:
        attrs.pop("d_head_v")
    if not attrs.get("d_head"):
        attrs["d_head"] = max(1, width // max(1, attrs["n_q_heads"]))
    attrs.setdefault("d_ff", width * fmt["ffn_expansion"])
    if "activation" in attrs:
        activation: str = str(attrs.pop("activation")).lower()
        attrs.setdefault(
            "mlp_type",
            "swiglu"
            if any(tag in activation for tag in fmt["gated_activations"])
            else "gelu",
        )
    if attrs.get("n_routed_experts"):
        attrs.setdefault("top_k", min(fmt["moe_top_k"], attrs["n_routed_experts"]))
        if not attrs.get("d_expert"):
            attrs["d_expert"] = attrs["d_ff"]
    else:
        # Legacy generation configs also use top_k as a sampler knob on dense models.
        attrs.pop("top_k", None)
    if attrs.pop("shared_expert_width", 0) and not attrs.get("n_shared_experts"):
        attrs["n_shared_experts"] = 1
    latent_width: int = attrs.get("qk_nope_head_dim", 0) + attrs.get(
        "qk_rope_head_dim", 0
    )
    if attrs.get("kv_lora_rank") and latent_width:
        attrs["d_head"] = latent_width
    _attention_layout(attrs.pop("layer_types", None), fmt, attrs)
    state_width: int = attrs.pop(
        "ssm_v_dim", max(fmt["min_ssm_value_width"], attrs.get("ssm_state_size", 0))
    )
    if (
        attrs.get("full_attention_interval", 1) > 1
        and attrs.get("ssm_heads")
        and not attrs.get("ssm_inner_size")
    ):
        attrs["ssm_inner_size"] = attrs["ssm_heads"] * state_width
    vision: Any = raw.get("vision_config")
    if isinstance(vision, Mapping) and vision:
        attrs.update(
            _vision(vision, width, fmt["ffn_expansion"], f"{where}.vision_config")
        )
    attrs["name"] = (
        str(raw.get("_name_or_path") or "").strip()
        or hint
        or str(
            (text if nested else raw).get("model_type")
            or raw.get("model_type")
            or "HF-LLM"
        )
    )
    attrs.update(_detect_hf_quant_metadata(raw, text))
    return _decode_model(path, attrs)


def llm_config_from_module(
    model: nn.Module, *, name: str | None = None, vocab_size: int | None = None
) -> LLMConfig:
    """Prefer architecture metadata; only import PyTorch for structural estimation."""
    config: Any = getattr(model, "config", None)
    label: str = name or model.__class__.__name__
    if config is not None:
        if isinstance(config, Mapping):
            raw: dict[str, Any] = dict(config)
        elif callable(getattr(config, "to_dict", None)):
            raw = dict(config.to_dict())
        else:
            aliases: Mapping[str, tuple[str, ...]] = MODEL_FORMATS["huggingface"][
                "aliases"
            ]
            raw = {
                k: getattr(config, k)
                for keys in aliases.values()
                for k in keys
                if hasattr(config, k)
            }
        raw["_name_or_path"] = label
        if vocab_size is not None:
            if isinstance(raw.get("text_config"), Mapping):
                raw["text_config"] = {**raw["text_config"], "vocab_size": vocab_size}
            else:
                raw["vocab_size"] = vocab_size
        return load_hf_config(raw)

    from torch import nn

    policy: Mapping[str, Any] = MODEL_FORMATS["module"]
    emb: nn.Embedding | None = next(
        (m for m in model.modules() if isinstance(m, nn.Embedding)), None
    )
    linear: list[nn.Linear] = [m for m in model.modules() if isinstance(m, nn.Linear)]
    width: int = (
        emb.embedding_dim
        if emb
        else (linear[0].in_features if linear else policy["d_model"])
    )
    vocab: int = vocab_size or (emb.num_embeddings if emb else policy["vocab_size"])
    layers: int = sum(
        m is not model
        and any(t in m.__class__.__name__.lower() for t in policy["block_tags"])
        for m in model.modules()
    )
    heads: int = max(1, width // policy["head_width"])
    ffn: int = max(
        (
            m.out_features
            for m in linear
            if m.in_features == width and m.out_features != vocab
        ),
        default=MODEL_FORMATS["huggingface"]["ffn_expansion"] * width,
    )
    return LLMConfig(
        name=label,
        n_layers=max(1, layers),
        d_model=width,
        n_q_heads=heads,
        n_kv_heads=heads,
        d_head=width // heads,
        d_ff=ffn,
        mlp_type="gelu",
        vocab_size=vocab,
    )


publish_records("proofline.llm_moe", LLMConfig)
