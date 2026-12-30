# 12 · Pack a real projection from a checkpoint

The [checkpoint lab](../quantlab/checkpoint.py) applies the symmetric INT4 rule from [lesson 02](02-grouping.md) to **one matrix** in a local [Safetensors](https://huggingface.co/docs/safetensors/index) shard. It accepts FP16, BF16 and FP32 matrices. There is no model download or remote code execution.

## Install the optional dependencies

Start in the repository root with Python 3.12. Use a fresh output filename. The writer refuses to overwrite an existing file.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-checkpoint.txt
python -m unittest tests.test_checkpoint -v
```

For a quick run without a checkpoint, create this small fixture in a fresh directory under the repository root.

```bash
mkdir -p outputs
python - <<'PY'
from pathlib import Path
import numpy as np
from safetensors.numpy import save

w = np.arange(-256, 256, dtype=np.float16).reshape(2, 256) / 128
with Path("outputs/tiny.safetensors").open("xb") as f:
    f.write(save({"layer.q_proj.weight": w}))
PY
```

## Look up a name, then convert

```bash
python -m quantlab.checkpoint outputs/tiny.safetensors
python -m quantlab.checkpoint outputs/tiny.safetensors \
    --key layer.q_proj.weight --group-size 128 --output outputs/q_proj.npz
```

For your own model, find the shard containing the intended key in `model.safetensors.index.json`. Replace the filename and key above. The listing shows two-dimensional tensors, including embeddings. Choose an unpacked linear projection deliberately. The converter holds that matrix and temporary arrays in RAM.

The fixture stores 512 FP16 values in 1,024 bytes. Its packed codes take 256 bytes and its four FP16 scales take 8 bytes. The program prints the actual archive length separately. On tiny examples the NumPy container can outweigh the savings.

## Read the bytes back

```python
from pathlib import Path
from quantlab.checkpoint import restore

weight = restore(Path("outputs/q_proj.npz"))
print(weight.shape, weight[0, :8])
```

The archive records the key, logical shape, group size, packed codes and scales. Groups restart at each row. The encoder trims temporary group padding before packing the flattened codes. Its tests compare the actual bytes with the scalar implementation across odd widths and partial groups.

A serving engine needs a specific tensor layout, scale convention and loader. This archive is for learning and inspection. For a full export, inventory every target, preserve untouched tensors, update the shard index and quantization metadata, then [validate a fresh load](../cases/qwen-27b/README.md).

**Continue with real loaders.** [Read one GGUF directory](../cases/gguf/README.md) and check which layers stayed at higher precision. Then [change an EXL2 group allocation](../toolkits/exl2.md) without increasing the file size.

**Finish the loop.** [Open seven Qwen3 packages in a new process](../cases/qwen3-0.6b/README.md#rebuild-the-models), then run one of them with dense and packed operators. What changes even when the file is identical?

[Back to How to Quantize an LLM](../README.md)
