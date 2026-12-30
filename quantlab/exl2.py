"""Run one ExLlamaV2 adaptive GPTQ projection or replay its byte ledger."""

import argparse
import math
from pathlib import Path

from .gguf import CASE, rows

WIDTH = 512
GROUP = 128
# Each entry covers 128 consecutive channels in descending Hessian-diagonal order.
PLANS = {
    "uniform3": (3, 3, 3, 3),
    "mixed3": (4, 4, 2, 2),
    "mixed3.5": (4, 4, 3, 3),
    "uniform4": (4, 4, 4, 4),
}


def ledger(bits):
    if len(bits) * GROUP != WIDTH:
        raise ValueError("incomplete allocation")
    return dict(
        q_weight=sum(bits) * GROUP * WIDTH // 8,
        q_scale=len(bits) * WIDTH // 2,  # two 4-bit scales per byte
        q_scale_max=2 * len(bits),  # FP16 per group
        q_groups=4 * len(bits),  # two int16 fields per group
        q_invperm=4 * WIDTH,  # int32 input-channel map
    )


def replay(path=CASE / "exl2.csv"):
    data = rows(path)
    if [r["plan"] for r in data] != list(PLANS):
        raise ValueError("incomplete EXL2 run")
    print("plan        code_bpw  payload_bpw  payload_B  file_B  relative_output_error")
    for r in data:
        p = r["plan"]
        fields = ledger(PLANS[p])
        size = sum(fields.values())
        if (
            any(int(r[k]) != v for k, v in fields.items())
            or int(r["file_B"]) <= size
            or not 0 <= float(r["relative_error"]) < math.inf
        ):
            raise ValueError(f"inconsistent EXL2 byte counts for {p}")
        print(
            f"{p:<12}{8 * fields['q_weight'] / WIDTH**2:8.2f} {8 * size / WIDTH**2:11.5f}"
            f" {size:11} {r['file_B']:>7} {float(r['relative_error']):.4%}"
        )


def run(folder):
    import numpy as np
    import torch
    from exllamav2 import ext
    from exllamav2.conversion.adaptivegptq import AdaptiveGPTQ
    from exllamav2.conversion.qparams import QParams
    from safetensors.torch import load_file, save_file
    from .llama import write_rows

    if torch.cuda.device_count() != 1:
        raise ValueError("select one visible GPU")
    folder.mkdir(parents=True, exist_ok=False)

    def sample(seed, n):
        rng = np.random.Generator(np.random.PCG64(seed))
        values = rng.integers(-96, 97, (n, WIDTH), dtype=np.int16)
        return torch.from_numpy(values.astype(np.float32) / 1024).half().cuda()

    weight = sample(1304, WIDTH)
    gains = torch.ones(WIDTH, device="cuda", dtype=torch.half)
    gains[::4] = 4
    calibration = sample(1305, 1024) * gains
    x = sample(1306, 64) * gains
    y = x.double() @ weight.double().T
    records = []
    for p, bits in PLANS.items():
        widths = list(dict.fromkeys(bits))
        params = QParams(GROUP, widths, [bits.count(b) / len(bits) for b in widths], 4)
        layer = torch.nn.Linear(
            WIDTH, WIDTH, bias=False, device="cuda", dtype=torch.half
        )
        layer.weight.data.copy_(weight)
        solver = AdaptiveGPTQ(layer)
        solver.configure(**params.get_dict())
        solver.add_batch(calibration)
        solver.prepare()
        solver.quantize(keep_qweight=True)
        # pack updates offsets in the inference tensors created by quantize.
        with torch.inference_mode():
            tensors = solver.pack("proj", params)
        path = folder / (p + ".safetensors")
        save_file(tensors, str(path))
        w = {
            k.split(".")[1]: v for k, v in load_file(str(path), device="cuda:0").items()
        }
        sizes = {k: v.numel() * v.element_size() for k, v in w.items()}
        if ledger(bits) != sizes or tuple(w["q_groups"][::2].tolist()) != bits:
            raise ValueError(f"unexpected EXL2 allocation for {p}")
        # Restore the forward permutation from the inverse saved on disk.
        w["q_perm"] = torch.argsort(w["q_invperm"]).short()
        scratch = torch.empty(WIDTH**2, device="cuda", dtype=torch.half)
        handle = ext.make_q_matrix(w, scratch, max_dq_rows=WIDTH)
        try:
            matrix = torch.empty_like(weight)
            ext.ext_c.reconstruct(handle, matrix)
            torch.testing.assert_close(
                matrix, solver.quant[solver.invperm, :].half(), atol=0, rtol=0
            )
            error = (x.double() @ matrix.double() - y).norm() / y.norm()
            if not torch.isfinite(error):
                raise ValueError("nonfinite projection")
            records.append(
                dict(
                    plan=p,
                    **{k: sizes[k] for k in ledger(bits)},
                    file_B=path.stat().st_size,
                    relative_error=f"{error.item():.8f}",
                )
            )
        finally:
            ext.ext_c.free_q_matrix(handle)
    write_rows(folder / "exl2.csv", records)
    replay(folder / "exl2.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, help="run ExLlamaV2 on CUDA in a new output directory"
    )
    args = ap.parse_args()
    if args.out:
        run(args.out)
    else:
        replay()


if __name__ == "__main__":
    main()
