"""Architecture information shared by Qwen2-MoE and OLMoE experiments."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoConfig


SUPPORTED = {"qwen2_moe", "olmoe"}
PROJECTIONS = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


def model_spec(config):
    kind = config.model_type
    if kind not in SUPPORTED:
        raise ValueError(f"unsupported MoE model_type: {kind}")
    hidden = int(config.hidden_size)
    intermediate = int(config.moe_intermediate_size if kind == "qwen2_moe"
                       else config.intermediate_size)
    experts = int(config.num_experts)
    top_k = int(config.num_experts_per_tok)
    if not (hidden > 0 and intermediate > 0 and experts > 0 and 0 < top_k <= experts):
        raise ValueError("invalid routed MoE dimensions")
    activation = getattr(config, "hidden_act", "silu")
    if activation != "silu":
        raise ValueError(f"unsupported routed expert activation: {activation}")
    return {"model_type": kind, "num_layers": int(config.num_hidden_layers),
            "num_experts": experts, "top_k": top_k, "hidden_size": hidden,
            "intermediate_size": intermediate,
            "projection_shapes": {"gate": [intermediate, hidden],
                                  "up": [intermediate, hidden],
                                  "down": [hidden, intermediate]},
            "shared_expert": bool(getattr(config, "shared_expert_intermediate_size", 0)),
            "norm_topk_prob": bool(getattr(config, "norm_topk_prob", False)),
            "activation": activation}


def model_spec_from_path(path):
    path = Path(path).expanduser()
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"model config missing: {path / 'config.json'}")
    return model_spec(AutoConfig.from_pretrained(str(path), trust_remote_code=True))


def validate_model(model):
    spec = model_spec(model.config)
    layers = model.model.layers
    if len(layers) != spec["num_layers"]:
        raise ValueError("decoder layer count differs from model config")
    for index, layer in enumerate(layers):
        block = layer.mlp
        if not hasattr(block, "experts") or len(block.experts) != spec["num_experts"]:
            raise ValueError(f"layer {index}: routed expert count differs from config")
        if (block.top_k != spec["top_k"] or
                bool(block.norm_topk_prob) != spec["norm_topk_prob"] or
                hasattr(block, "shared_expert") != spec["shared_expert"]):
            raise ValueError(f"layer {index}: router/shared expert semantics differ from config")
        for expert in block.experts:
            for key, attr in PROJECTIONS.items():
                if tuple(getattr(expert, attr).weight.shape) != tuple(spec["projection_shapes"][key]):
                    raise ValueError(f"layer {index}: {key} shape differs from config")
    return spec


def manifest_architecture(spec):
    """Keep legacy Qwen manifests byte-compatible; its config hash identifies it."""
    return {} if spec["model_type"] == "qwen2_moe" else {"architecture": spec}
