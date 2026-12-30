# How to Quantize an LLM

[![Tutorial checks](https://github.com/yuyu5333/how-to-quantize-llm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yuyu5333/how-to-quantize-llm/actions/workflows/ci.yml) · [MIT License](LICENSE)

**Why does a 27B model still take 18.56 GiB at four bits?** Storing every parameter in four bits would take **12.94 GiB**. In the archived Qwen export, keeping some parameters in BF16 added **4.16 GiB** above that estimate. Block scales added **1.44 GiB**. [Follow the remaining bytes](cases/qwen-27b/README.md#reconcile-the-nvfp4-package).

This guide follows the same question from a single dot product to a packed checkpoint. Each lesson gives you a number to predict, a small experiment to run or a real export to inspect.

[First experiment](#run-your-first-experiment) · [Qwen3 V0–V8](#quantize-a-trained-model) · [Compare formats](#compare-quantization-formats) · [GGUF and EXL2](#local-inference-with-gguf-and-exl2) · [Extreme low-bit experiments](#extreme-low-bit-quantization) · [Research](research/README.md) · [Toolkits](#choose-a-quantization-toolkit) · [Public configurations](models/README.md) · [Audit a run](#how-to-audit-an-experiment)

![Qwen3.8-27B full package size in GiB and top-1 agreement with BF16 for BF16, FP8 and AWQ NVFP4](cases/qwen-27b/comparison.svg)

Top-1 agreement measures how often the model chose the same token as BF16 across 561 answer positions in 12 held-out examples. A match can still be wrong. FP8 covered 400 main-model projections and NVFP4 covered 606. [Rebuild the chart and inspect the coverage difference](cases/qwen-27b/README.md).

## Run your first experiment

You need Git and **Python 3.9+**. The core labs run offline on a CPU after cloning. They use the standard library and include their own example data.

```bash
git clone https://github.com/yuyu5333/how-to-quantize-llm.git
cd how-to-quantize-llm
python3 -m quantlab
```

Run all subsequent commands from this directory. [Follow the eight weights](lessons/01-rounding.md) through one dot product. The reference stores FP16 inputs and weights and accumulates in Python floats.

The last input is zero. Its weight still sets the scale for the entire row. Watch what changes when the first four weights get their own scale.

| Encoding | Codes and scales | Dot product | Absolute error |
| --- | ---: | ---: | ---: |
| FP16 | 16 B | 1.1875 | 0 |
| INT8 per row | 10 B | 1.1968 | 0.0093 |
| INT4 per row | 6 B | 0.0000 | 1.1875 |
| INT4 in groups of four | 8 B | 1.1875 | 0 |

Try `python3 -m quantlab --group-size 2`. Here the INT4 row grows from 8 to 12 bytes and the absolute error rises from 0 to 0.0178. [Work through the rounding](lessons/02-grouping.md).

## Quantize a trained model

**Three four-bit files have the same size. Which one predicts the next token better?** The [Qwen3-0.6B lab](cases/qwen3-0.6b/README.md) follows one public checkpoint from BF16 through INT8, grouped INT4, clipping, activation-aware scaling, GPTQ, reload and native inference. All scores use the same 298,493 WikiText-2 targets.

| Question | Controlled comparison |
| --- | --- |
| Can a different rounding rule improve quality at the same size? | [V3 → V6](cases/qwen3-0.6b/methods.md) keeps the scales and 549,867,745-byte packages fixed. Perplexity falls from 40.876 to 32.153. |
| Do better calibration results guarantee better test results? | [V4 → V5](cases/qwen3-0.6b/methods.md#where-the-local-objective-breaks-down) improves local output error for 188 projections, but test perplexity rises. |
| Does keeping the weights packed save time? | [V6 → V8](cases/qwen3-0.6b/performance.md) uses one file. On an RTX 5880 Ada, 512-token prefill uses about half the peak allocated memory and takes 14.17 → 23.06 ms. |

```bash
# Recompute the Qwen3 tables and check the inference chart offline.
make qwen3
```

[Run V0–V8 from public weights](cases/qwen3-0.6b/README.md#rebuild-the-models) · [Inspect a 16-to-17-row kernel change](cases/qwen3-0.6b/performance.md)

## Five model case studies

| Model | Experiment | What to check |
| --- | --- | --- |
| [Qwen3.8-27B](cases/qwen-27b/README.md) | Archived checkpoint comparison | Reconcile all 18.56 GiB and explain 64 unused scale keys after reload. |
| [DeepSeek-V4-Flash](cases/deepseek-v4-flash/README.md) | Mixed FP4 and FP8 tiles | Hold a pair of tiles at 25,089 bytes and compare output error on the expert tile. |
| [GLM-5.1](cases/glm-5.1/README.md) | Split and stacked experts | See how 75 missing keys hide 19,200 matrices. |
| [Kimi-K2.5](cases/kimi-k2.5/README.md) | Packed INT4 conversion | Trace a one-code difference through two rounds of quantization. |
| [MiniMax-M3](cases/minimax-m3/README.md) | Fixed routing and FP8 activations | Separate the cost of 128 stored experts from four active experts. |

The 27B case uses archived measurements. The other four cases use **pinned public configurations and synthetic inputs**. Their tables describe small arithmetic experiments or projected payloads. They cannot establish model accuracy, speed or GPU memory use.

```bash
# Recompute the four synthetic studies and compare their saved outputs.
python3 -m quantlab.cases all --check

# Recalculate the archived Qwen metrics from the included CSV files.
python3 -m quantlab.report
```

**What does `--check` verify?** For each synthetic case it checks local assumptions, two CSV files, the SVG chart, the main results table and the source link. Run one with `deepseek`, `glm`, `kimi` or `minimax` in place of `all`. Use `--write` to replace its CSV files and chart. To check the excerpt against a publisher file, see [configuration checks](#before-converting-a-checkpoint).

The 27B report only summarizes saved measurements. The repository omits the original samples and model weights, so it cannot replay those forward passes. The separate Qwen3-0.6B lab above can be rebuilt from its public inputs.

<a id="compare-the-floating-point-formats"></a>

## Compare quantization formats

**BF16 is the baseline.** Both size columns count bytes for one weight tensor, including all scales listed. The last column compares each **256 × 256** matrix with the same matrix in BF16. Smaller percentages mean fewer stored bytes.

| Format | Element | Scale storage | 1 × 32 (B) | 256 × 256 (B) | % of BF16 |
| --- | --- | --- | ---: | ---: | ---: |
| **BF16** | BF16 | None | **64** | **131,072** | **100%** |
| [INT8](lessons/02-grouping.md) | Signed INT8 | FP16 per 1 × 32 | 34 | 69,632 | 53.125% |
| [INT4](lessons/02-grouping.md) | Signed INT4 | FP16 per 1 × 32 | 18 | 36,864 | 28.125% |
| [FP8 (unscaled)](lessons/09-mxfp8.md#plain-fp8) | E4M3 or E5M2 | None | 32 | 65,536 | 50% |
| [FP8 per tensor](lessons/09-mxfp8.md#scaled-fp8) | E4M3 | FP32 per tensor | 36 | 65,540 | 50.0031% |
| [FP8 1D block](lessons/09-mxfp8.md#scaled-fp8) | E4M3 | FP32 per 1 × 128 | — | 67,584 | 51.5625% |
| [FP8 2D block](lessons/09-mxfp8.md#scaled-fp8) | E4M3 | FP32 per 128 × 128 | — | 65,552 | 50.0122% |
| [MXFP8](lessons/09-mxfp8.md#mxfp8) | E4M3 or E5M2 | E8M0 per 1 × 32 | 33 | 67,584 | 51.5625% |
| [Raw FP4](lessons/07-nvfp4.md) | E2M1 | None | 16 | 32,768 | 25% |
| [NVFP4](lessons/07-nvfp4.md) | E2M1 | E4M3 per 1 × 16 + FP32 per tensor | 22 | 36,868 | 28.1281% |
| [MXFP4](lessons/08-mxfp4.md) | E2M1 | E8M0 per 1 × 32 | 17 | 34,816 | 26.5625% |

**FP8 can use block scaling.** E4M3 and E5M2 describe individual numbers. A separate choice determines which numbers share a scale. FP8 with 1 × 128 blocks and MXFP8 happen to use the same bytes here, but their scales have different precisions and cover different groups.

A dash means the tensor is too small for one complete block. The integer examples use symmetric quantization without stored zero points. Raw FP4 and unscaled FP8 count element codes alone. These logical payloads exclude padding, alignment and file headers.

```bash
# Recalculate storage for all 11 layouts, including the bytes used by scales.
python3 -m quantlab.storage

# Compare reconstruction RMSE for five floating-point layouts on 32 weights.
python3 -m quantlab.formats
```

**Read the units first.** `code B` counts bytes. For example, MXFP4 packs 32 codes into 16 bytes and adds one scale byte. The five rows use unscaled FP8, MXFP8 (both E4M3), raw FP4, NVFP4 and MXFP4.

**RMSE includes rounding and clipping.** Raw FP4 saturates four inputs of 12 at 6. Those four values account for 144 of the 144.5625 total squared error (99.61%). This example mostly measures what happens when the input exceeds the range of raw FP4. [Lower just the four peaks to isolate rounding](lessons/07-nvfp4.md#separate-clipping-from-rounding).

### Why try 12.00 and 12.01?

**Format.** An MXFP4 block stores 32 four-bit E2M1 numbers and one shared E8M0 scale. The largest E2M1 magnitude is 6. The scale is a power of two.

**Scale selection.** The last 16 inputs repeat `[-0.5, 1.0, 3.0, peak]` four times. `--peak` sets those four input values. The demo then picks the smallest power of two `S` for which `6 × S` covers the largest magnitude in the whole block. At 12.01 this gives 4. The exponent alignment rule in OCP §6.3 gives 2 on the same inputs and clips the peak to 12.

```bash
# A scale of 2 covers inputs up to 6 × 2 = 12.
python3 -m quantlab.formats --format mxfp4 --peak 12.00

# With this demo's policy, 12.01 pushes the shared scale from 2 to 4.
python3 -m quantlab.formats --format mxfp4 --peak 12.01
```

**Element rounding.** The demo rounds each weight divided by `S` to the nearest E2M1 value. Watch the unchanged weight 1.0. At scale 2, `1 / 2 = 0.5` fits exactly. At scale 4, `1 / 4 = 0.25` is halfway between 0 (`0000`) and 0.5 (`0001`). Ties go to the code ending in zero, so the weight decodes to 0. [Compare both policies step by step](lessons/08-mxfp4.md#cross-a-boundary).

**[One scale byte changed 26 codes on H20](cases/mxfp4-boundary/README.md)**. Run `python3 -m quantlab.mxfp4_boundary` to reproduce the effect on a CPU. The example separates a deliberate scale change from a device-specific observation.

[Storage calculator](quantlab/storage.py) · [Floating-point lab](quantlab/formats.py) · [Integer lab](lessons/02-grouping.md)

## Local inference with GGUF and EXL2

**Why does a Q4_K_M file cost 4.94 bits per weight?** A Q4_K block costs 4.5. Our stock llama.cpp export contains 25 Q4_K tensors, five Q6_K tensors and nine F32 norms. Together they cost 4.8967 bits per stored value. With the directory and alignment the file costs 4.9396. [Account for every byte](cases/gguf/README.md).

```bash
# Both files occupy 1,835,136 bytes. Does lower KL also mean faster generation?
python3 -m quantlab.gguf --compare Q4_0 Q4_K
# Decode a Q4_K block and recompute tensor and file sizes for 19 GGUF files.
python3 -m quantlab.gguf
# Reduce seven recorded CUDA timings per workload and file.
python3 -m quantlab.gguf --timing
# Check four EXL2 bit allocations on a separate 512 × 512 layer.
python3 -m quantlab.exl2
```

Compare `pp128` (prompt processing) with `tg64` (generation). Which median changes direction? [Check the range of the seven trials](cases/gguf/README.md#does-a-smaller-file-decode-faster) before drawing a conclusion.

**Follow the kernels.** A [six-block Q4_0 versus Q4_K comparison](cases/gguf/pair/README.md) reverses file order, checks the first sample with and without warmup, and identifies matrix and vector kernels in separate Nsight traces.

These commands replay saved results offline. To generate new measurements, [build the pinned llama.cpp tools](toolkits/llama-cpp.md) or [run the EXL2 CUDA packer](toolkits/exl2.md). The GGUF lab uses a synthetic untrained model. The EXL2 lab measures one matrix. Their error metrics answer different questions.

## Extreme low-bit quantization

**Can a two-bit representation exceed a three-bit budget?** Compare packed indices, learned codebooks, scales and sparse exceptions in [ten layer-level experiments](cases/extreme/README.md). Follow the same 256 × 256 matrix from GPTQ and AWQ through vector codebooks, ternary training, binary weights and sub-bit factors.

```bash
# Predict which count of E8 exceptions exceeds the three-bit payload.
python3 -m quantlab.extreme --escapes 457 458
# Check the saved byte ledger, three-seed table and chart.
python3 -m quantlab.extreme --check
```

Find the two 25,744-byte files, `rtn3` and `gptq3`. Which fits the calibration inputs better? Does it still win on held-out inputs? Check each seed in the [raw results](cases/extreme/metrics.csv).

[Fit, pack and reload all 54 synthetic projections](cases/extreme/README.md#repeat-the-entire-comparison) with the [optional dependencies](requirements-extreme.txt). The [implementation notes](cases/extreme/methods.md) identify the mechanism tested and the parts of each paper outside the experiment. Layer errors cannot establish the accuracy of a trained LLM.

## Quantization methods and research

The [research guide](research/README.md) groups **39 papers and technical reports** by the question they help answer. Use the [searchable CSV catalog](research/papers.csv) to look up a method, first submission year or paper title.

| Question | Reading path |
| --- | --- |
| Which weights need more precision? | [RTN, GPTQ, AWQ, SpQR and codebooks](research/README.md#weight-reconstruction) |
| How can a model use less than one bit per original weight? | [Extreme low-bit quantization](research/README.md#extreme-low-bit-quantization) |
| How can we handle outliers? | [Mixed precision, smoothing and rotations](research/README.md#activations-and-outliers) |
| What changes when the scale format changes? | [FP4, FP8 and block scaling](research/README.md#fp4-and-fp8-formats) |
| What if a few experts see most tokens? | [MoE calibration and allocation](research/README.md#mixture-of-experts) |
| What limits long-context throughput? | [KV cache and serving](research/README.md#kv-cache-and-serving) |
| When is training worth the cost? | [QAT, QLoRA, ternary weights and distillation](research/README.md#training-and-distillation) |
| What should calibration cover beyond text? | [Vision transformers, diffusion and vision-language models](research/other-models.md) |

## Choose a quantization toolkit

| Reading guide | Start here when you want to… | First thing to verify |
| --- | --- | --- |
| [LLM Compressor](toolkits/llm-compressor.md) · [Upstream](https://github.com/vllm-project/llm-compressor) | Apply a recipe to a Transformers model or use data-free conversion on Safetensors shards for deployment with vLLM | Which logical matrices the recipe selects, especially inside stacked experts |
| [NVIDIA Model Optimizer](toolkits/modelopt.md) · [Upstream](https://github.com/NVIDIA/Model-Optimizer) | Inspect PyTorch quantizers, control calibration or export a quantized Hugging Face checkpoint | Whether the stored codes and scales reproduce the simulated outputs after reload |
| [llama.cpp](toolkits/llama-cpp.md) · [Upstream](https://github.com/ggml-org/llama.cpp) | Convert, inspect, reload and benchmark a GGUF | Whether the actual tensor types match your intended coverage |
| [ExLlamaV2](toolkits/exl2.md) · [Upstream](https://github.com/turboderp-org/exllamav2) | Allocate different bit widths across EXL2 groups | What the scales, group descriptors and inverse permutation cost |

Each guide includes an offline exercise. Only the dedicated GGUF and EXL2 labs run their respective native tools. The four synthetic model-family cases above use the course reference code.

## Before converting a checkpoint

Read the configuration first. Each model family illustrates a different failure you can catch before loading a single weight.

| Public model | Question to ask |
| --- | --- |
| [DeepSeek-V4-Flash](models/README.md#deepseek--read-both-precision-declarations) | Can FP4 experts and an FP8 quantization method coexist? |
| [GLM-5.1](models/README.md#glm--exclude-dense-layers-before-counting-experts) | How many layers actually contain routed experts? |
| [Kimi-K2.5](models/README.md#kimi--look-inside-the-text-model) | Where does the checkpoint declare packed four-bit weights? |
| [MiniMax-M3](models/README.md#minimax--count-stored-experts-separately-from-active-experts) | Why does counting only the active experts underestimate storage? |

Start with a bundled excerpt. This works without a network connection.

```bash
python3 -m quantlab.inspect_config cases/kimi-k2.5/source.json
```

Look for symmetric INT4 weights, groups of 32 and six exclusion rules. The excerpt contains selected fields. An omitted field tells you nothing about the full checkpoint.

**Optional source check.** If you have the [publisher configuration](models/README.md#optional-comparison-with-the-publishers-file) saved as `outputs/kimi.json`, run `python3 -m quantlab.cases kimi --check --config outputs/kimi.json`. This compares every excerpt field with the local file and allows extra fields. Use the linked revision to avoid comparing different releases. Neither command downloads a model or verifies the origin of a local file.

## Follow the lessons

| Step | Question | What you will use |
| --- | --- | --- |
| [01 · Rounding](lessons/01-rounding.md) | How can a weight multiplied by zero erase an output? | Symmetric INT8 and INT4 |
| [02 · Grouping](lessons/02-grouping.md) | What does a second scale buy? | Group size, tail groups and stored bytes |
| [03 · Activations](lessons/03-activations.md) | Which rounding errors matter? | SmoothQuant, W8A8 and channel scaling |
| [04 · Packing](lessons/04-packing.md) | How do two signed values fit into a byte? | Two's complement, nibble order and padding |
| [05 · Data-free PTQ](lessons/05-data-free.md) | Which experts should be quantized? | MoE coverage and public model configurations |
| [06 · AWQ and GPTQ](lessons/06-awq-gptq.md) | What changes when calibration data is available? | Channel search, error compensation and coverage |
| [07 · FP4 and NVFP4](lessons/07-nvfp4.md) | How do you decode a floating-point nibble? | E2M1 and two levels of scaling |
| [08 · MXFP4](lessons/08-mxfp4.md) | When does a small change double the scale? | Block layout, scale selection and rounding |
| [09 · FP8 and MXFP8](lessons/09-mxfp8.md) | When does an extra fraction bit help? | E4M3, E5M2 and the block axis |
| [10 · QAD](lessons/10-qad.md) | When should the student learn under quantization? | Full updates, scale-only training and export |
| [11 · KV cache](lessons/11-kv-cache.md) | What grows after the weights fit? | KVBit, group headers and the RoPE tail |
| [12 · Checkpoint lab](lessons/12-checkpoint.md) | Can you pack a projection from your own model? | Local Safetensors, INT4 and a clean reload |

## Two short exercises

- **[Which layer gets the extra scales?](cases/coverage.md)** · Allocate a 47-byte budget between two synthetic INT4 layers.
- **[Can a closer vector give a worse sum?](cases/deployment.md)** · See how rounding errors cancel in a four-number example.

## How to audit an experiment

```bash
# Offline, from the repository root. No CUDA or downloaded checkpoints required.
make audit
```

1. **Check the denominator.** Compare identical tensors, samples and token positions. A partial GGUF timing file needs an explicit `--partial` flag. [Try a missing or duplicated row](cases/gguf/README.md#audit-a-run).
2. **Check the artifact.** Count a shared tensor once in every variant. Include scales, headers and auxiliary files. Check the [freshly loaded weights](cases/qwen3-0.6b/methods.md#v7--follow-two-codes-through-a-byte) before scoring.
3. **Check the execution.** Separate prompt processing, cached decoding and isolated kernels. Retain every recorded trial. Compare ratios within matched blocks. [Inspect the GPU evidence](cases/qwen3-0.6b/performance.md).

The GGUF and Qwen3 manifests tie public settings to SHA-256 file digests. Offline checks catch changed files, incomplete records and stale result tables. They cannot authenticate the source of a measurement or establish performance on another machine. The individual labs explain how to collect fresh evidence.

## Reproduce and verify

The `make` shortcuts require Make. For the test suite you can also run `python3 -m unittest discover -s tests -v`. A standard-library environment skips the optional checkpoint and projection tests.

| Command | Purpose |
| --- | --- |
| `make run GROUP=4 OUTLIER=8` | Compare the same input across integer encodings |
| `python3 -m quantlab.storage` | Compare full weight payloads against BF16 |
| `make formats` | Compare reconstruction RMSE and bytes for five floating-point layouts |
| `make synthetic` | Reproduce both short exercises |
| `make cases` | Verify the four public-configuration experiments offline |
| `make lowbit` | Replay GGUF, EXL2 and extreme low-bit records offline |
| `make qwen3` | Verify Qwen3-0.6B model, layer and inference records |
| `make audit` | Run the offline case checks and compare the new result tables with their records |
| `make report` | Recompute the archived Qwen 27B metrics from grouped measurements |
| `python3 -m quantlab.report --plot` | Regenerate the 27B chart |
| `make test` | Run the unit tests. The [checkpoint lab](lessons/12-checkpoint.md) adds optional dependencies. |

The experiment-by-experiment approach was inspired by [how-to-optimize-gemm](https://github.com/tpoisonooo/how-to-optimize-gemm). The matched controls and boundary studies also draw on [BBuf's CUDA experiments](https://github.com/BBuf/how-to-optim-algorithm-in-cuda).
