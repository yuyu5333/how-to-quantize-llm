# EXL2 · Can two three-bit projections behave differently?

Four 128-channel groups can use `[3, 3, 3, 3]` bits or `[4, 4, 2, 2]` bits. Both cost three code bits per weight. Predict which allocation helps when a quarter of the input channels have four times the amplitude.

```bash
# Recompute the storage ledger with the standard library. Errors are recorded.
python3 -m quantlab.exl2
```

[ExLlamaV2](https://github.com/turboderp-org/exllamav2/tree/6a2d8311408aa23af34e8ec32e28085ea68dada7) provides a separate mixed-bit representation and CUDA implementation. This experiment uses the upstream [adaptive GPTQ solver and packer](https://github.com/turboderp-org/exllamav2/blob/6a2d8311408aa23af34e8ec32e28085ea68dada7/exllamav2/conversion/adaptivegptq.py) and [native reconstruction](https://github.com/turboderp-org/exllamav2/blob/6a2d8311408aa23af34e8ec32e28085ea68dada7/exllamav2/ext.py). We supply the group allocations ourselves. The scope is one projection, without whole-model allocation search or a text generator.

## Read the comparison

| Plan | Group bits in activation order | Code bpw | Payload B | File B | Relative output error |
| --- | --- | ---: | ---: | ---: | ---: |
| uniform3 | 3, 3, 3, 3 | 3.0 | 101,400 | 101,784 | 15.5789% |
| mixed3 | 4, 4, 2, 2 | 3.0 | 101,400 | 101,784 | 12.7769% |
| mixed3.5 | 4, 4, 3, 3 | 3.5 | 117,784 | 118,168 | 8.3657% |
| uniform4 | 4, 4, 4, 4 | 4.0 | 134,168 | 134,552 | 7.2241% |

The first two rows match in both payload and file bytes. The other rows spend more. Each input has 512 channels. We multiply every fourth channel by four in both the calibration and held-out inputs. The solver orders channels by the descending diagonal of its calibration Hessian. The first 128 channels after sorting have high energy, so the mixed plan can protect them. This synthetic distribution intentionally favors nonuniform allocation.

The [driver](../quantlab/exl2.py) uses independent PCG64 streams for one 512 × 512 F16 matrix (1304), 1,024 calibration rows (1305) and 64 held-out rows (1306). It packs each allocation into a separate Safetensors file. On reload it restores the forward permutation from the stored inverse, runs the EXL2 CUDA decoder and checks exact equality with the pre-pack F16 reconstruction. All rows use the same held-out ratio `‖X Ŵᵀ − X Wᵀ‖F / ‖X Wᵀ‖F` with FP64 evaluation. This is a layer error. It cannot be compared to the [GGUF model KL](../cases/gguf/README.md).

For mixed3.5 start at **114,688 code bytes**. Add 1,024 bytes for packed scales, eight for four FP16 maxima, 16 for four group descriptors and 2,048 for the int32 inverse permutation. This gives 117,784 payload bytes, or **3.59448 bpw**. Safetensors adds another 384 bytes. The [ledger](../cases/gguf/exl2.csv) keeps these fields separate. Temporary CUDA buffers are outside both sizes.

## Run the upstream projection

Use a fresh Linux environment with Python 3.12, a C++ compiler, CUDA toolkit 12.4 and one compatible GPU. These commands use the CUDA 12.4 PyTorch build and target compute capability 8.9. Adjust the device and architecture for other hardware. The initial import builds a native extension, which can take several minutes. Run from the course repository root.

```bash
mkdir -p outputs
git clone --depth 1 --branch v0.3.2 https://github.com/turboderp-org/exllamav2.git outputs/exllamav2
test "$(git -C outputs/exllamav2 rev-parse HEAD)" = "6a2d8311408aa23af34e8ec32e28085ea68dada7"
python3.12 -m venv outputs/exl-env
source outputs/exl-env/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'setuptools<81' wheel numpy==2.2.6 safetensors==0.6.2 \
  transformers==4.51.3 sentencepiece==0.2.1 pandas ninja fastparquet pygments websockets regex rich pillow
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 PYTHONPATH="$PWD/outputs/exllamav2" \
  python -m quantlab.exl2 --out outputs/exl2
```

Use a fresh output directory each time. Compare the resulting `exl2.csv` with the saved ledger. The integer payload counts must match. Floating-point solvers can change some codes on a different stack.

[GGUF and llama.cpp](llama-cpp.md) · [GPTQ error compensation](../lessons/06-awq-gptq.md) · [Course](../README.md)
