# llama.cpp · From a tensor type to a working GGUF

A file named `Q4_K_M.gguf` can contain Q6_K tensors. Find them before you estimate its size. The [worked example](../cases/gguf/README.md) uses a deliberately small model so you can run every conversion on a CPU.

## Inspect the result first

From the course repository root, Python 3.9+ can replay the saved layouts without installing anything.

```bash
python3 -m quantlab.gguf
python3 -m quantlab.gguf --tensors
python3 -m quantlab.gguf --timing
```

The first two commands reconstruct sizes from 39 tensor entries per file and decode a saved block. They print **recorded** KL measurements. The third reduces the individual recorded GPU times. To produce new measurements, follow the steps below.

## Rebuild the native tools

Use a separate environment for this extension. The tested setup used Linux x86-64, Python 3.12, Git, GCC, CMake and Ninja. The first installation needs network access. Run the following commands in one Bash session at the repository root. The outputs directory is ignored by Git.

```bash
mkdir -p outputs
git clone --depth 1 --branch b7999 https://github.com/ggml-org/llama.cpp.git outputs/llama.cpp
test "$(git -C outputs/llama.cpp rev-parse HEAD)" = "0c1f39a9ae68d502bc73b2901e6985ae9f4557a1"
python3.12 -m venv outputs/gguf-env
source outputs/gguf-env/bin/activate
python -m pip install numpy==2.2.6 ./outputs/llama.cpp/gguf-py
cmake -S outputs/llama.cpp -B outputs/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build outputs/cpu -j4 --target llama-quantize llama-imatrix llama-perplexity
```

## Run all conversions and reloads

```bash
# Use a fresh output path. The experiment refuses to overwrite an earlier run.
python -m quantlab.llama --bin outputs/cpu/bin --out outputs/gguf --check
python -m quantlab.gguf --file outputs/gguf/Q4_K_M.gguf --tensors
```

The [driver](../quantlab/llama.py) writes a synthetic F16 model directly with the official GGUF writer. It needs no downloaded tokenizer or model. The input is already a valid reference checkpoint. For an existing Hugging Face model, [upstream conversion](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/convert_hf_to_gguf.py) is a separate architecture-dependent step.

1. `llama-imatrix` collects per-channel activation statistics on synthetic calibration tokens. `--process-output` includes the final projection. The lookup table has no corresponding matrix multiplication.
2. `llama-quantize` always starts from the **same** F16 source. For the controlled series we pin the embedding with `--token-embedding-type f16`. `--pure` turns off automatic type selection within the eligible matrices. The S and M presets get their usual mixed policies. Two additional stock runs release the embedding override.
3. The course reader independently calculates every tensor offset and byte count. The driver checks these, the shapes and types against the upstream GGUF reader. It also compares 256 reconstructed values with the upstream Q4_K decoder.
4. `llama-perplexity` writes reference log probabilities and token IDs once. Each reload reads that same file to compute KL divergence. The driver disables CUDA for this comparison. It validates layouts and byte counts exactly and compares measured mean KL to the saved run with an absolute tolerance of 0.005 nats. This is a smoke test for numerical drift. Different CPUs, quantizer revisions and numerical kernels can produce different codes. Inspect any discrepancy before using a new result.

To see one command in isolation, run this **after** the sweep. The output is a new file. Keep the importance matrix from that exact reference model.

```bash
(
  cd outputs/gguf
  ../cpu/bin/llama-quantize --pure --token-embedding-type f16 --imatrix importance.gguf \
    F16.gguf example.gguf Q4_K 1
  cmp example.gguf Q4_K.gguf
)
```

The last argument sets the quantizer thread count. The `cmp` check compares two runs on the same host with the same toolchain. For different backends compare the type map, sizes and numerical outputs separately.

## Time the same files on CUDA

Optional. Use the previous output directory. The recorded run used one RTX 5880 Ada, CUDA 12.4 and architecture 89. Select an available device yourself. Change the architecture when building for a different GPU.

```bash
cmake -S outputs/llama.cpp -B outputs/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build outputs/cuda -j4 --target llama-bench
CUDA_VISIBLE_DEVICES=0 python -m quantlab.llama --bin outputs/cuda/bin --out outputs/gguf --bench
python -m quantlab.gguf --timing outputs/gguf/timing.csv
python -m quantlab.gguf --audit outputs/gguf
```

The benchmark writes logs and replaces `timing.csv` and `manifest.json` in the specified run. It requires the pinned revision and all five offloadable layers on one CUDA device. It checks the model layout and the tool's JSON fields against the expected protocol. Requested batch and microbatch limits are 2,048 and 512. The two effective limits are both 128 for prompt processing and both 64 for generation, as verified in the runtime log. The [warmup](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/tools/llama-bench/llama-bench.cpp#L2159-L2186) uses a full prompt or one generated token. The [upstream benchmark](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/tools/llama-bench/README.md) measures synthetic prompt processing and generation separately. Its token streams are distinct from the held-out KL inputs. Keep the environment, model files and logs with your run locally. The [portable audit](../cases/gguf/README.md#audit-a-run) needs only the four small records and manifest.

[File specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Quantizer options](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/tools/quantize/quantize.cpp) · [Per-tensor policy](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/src/llama-quant.cpp) · [GGML layouts](https://github.com/ggml-org/llama.cpp/blob/0c1f39a9ae68d502bc73b2901e6985ae9f4557a1/ggml/src/ggml-common.h)
