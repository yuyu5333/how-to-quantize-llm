"""Execute the V6 codes through PyTorch 2.6's CUDA INT4 weight-only operator."""

import torch
from torch import nn

from . import TARGETS
from .quantize import GROUP


def scale_pairs(s):
    """The kernel expects [input groups, output rows, (scale, offset)]."""
    t = s.T
    return torch.stack((t, torch.zeros_like(t)), dim=-1).contiguous()


class Packed(nn.Module):
    def __init__(self, record):
        super().__init__()
        codes = record["codes"]
        if (
            codes.dtype != torch.uint8
            or not codes.is_cuda
            or set(record) != {"codes", "scales"}
        ):
            raise ValueError("this path requires symmetric packed INT4 on CUDA")
        self.register_buffer(
            "tiles", torch.ops.aten._convert_weight_to_int4pack(codes.contiguous(), 8)
        )
        self.register_buffer("pairs", scale_pairs(record["scales"]))

    def forward(self, x):
        y = torch.ops.aten._weight_int4pack_mm(
            x.reshape(-1, x.shape[-1]).contiguous(), self.tiles, GROUP, self.pairs
        )
        return y.reshape(*x.shape[:-1], y.shape[-1])


def install(model, data):
    """Check every coordinate via the operator before using actual activations."""
    identities = {}
    for name, (_, width) in TARGETS.items():
        parent, attr = name.rsplit(".", 1)
        container = model.get_submodule(parent)
        dense = getattr(container, attr)
        packed = Packed({k: data[name + "." + k] for k in ("codes", "scales")})
        if width not in identities:
            identities[width] = torch.eye(width, device="cuda", dtype=torch.bfloat16)
        if not torch.equal(packed(identities[width]), dense.weight.T):
            raise ValueError(f"native reconstruction differs for {name}")
        setattr(container, attr, packed)
    model.eval()
    return model
