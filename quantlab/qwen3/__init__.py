"""A single, matched Qwen3-0.6B experiment from BF16 to packed inference."""

from pathlib import Path

CASE = Path(__file__).resolve().parents[2] / "cases" / "qwen3-0.6b"
VERSIONS = tuple(f"V{i}" for i in range(7))
SCORED = (*VERSIONS, "V8")

# (output channels, input channels), from the pinned configuration.
SHAPES = {
    "self_attn.q_proj": (2048, 1024),
    "self_attn.k_proj": (1024, 1024),
    "self_attn.v_proj": (1024, 1024),
    "self_attn.o_proj": (1024, 2048),
    "mlp.gate_proj": (3072, 1024),
    "mlp.up_proj": (3072, 1024),
    "mlp.down_proj": (1024, 3072),
}
TARGETS = {
    f"model.layers.{i}.{key}": shape for i in range(28) for key, shape in SHAPES.items()
}


def descriptor(version):
    from .inputs import MODEL_REV

    return dict(
        schema="quantlab.qwen3.v1",
        version=version,
        revision=MODEL_REV,
        tied=True,
        precision="bf16",
        grouping={"V0": "dense", "V1": "tensor", "V2": "row"}.get(version, 128),
        codes={"V0": "none", "V1": "int8", "V2": "int8"}.get(
            version, "int4-offset8-high-first"
        ),
    )
