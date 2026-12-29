# How to Quantize an LLM

**Why does a 27B model still take 18.56 GiB at four bits?** In one export, 5.54 GiB went to parameters that stayed in BF16 and another 1.44 GiB went to block scales. The four-bit codes tell only part of the story.

This guide follows the same question from a single dot product to a packed checkpoint. Each lesson gives you a number to predict, a small experiment to run or a real export to inspect.

[Start with eight weights](lessons/01-rounding.md) · [Methods and research](research/README.md) · [Choose a toolkit](README.md#choose-a-quantization-toolkit) · [Inspect public configurations](models/README.md) · [Compare FP4 and FP8 formats](lessons/07-nvfp4.md) · [Audit the 27B checkpoint](cases/qwen-27b/README.md)

![Qwen3.8-27B full package size in GiB and top-1 agreement with BF16 for BF16, FP8 and AWQ NVFP4](cases/qwen-27b/comparison.svg)

The chart uses 561 answer positions from 12 held-out multimodal examples. FP8 covered 400 main-model projections and NVFP4 covered 606. [Rebuild the chart and inspect the coverage difference](cases/qwen-27b/README.md).

## Five model case studies

| Model | Experiment | What to check |
| --- | --- | --- |
| [Qwen3.8-27B](cases/qwen-27b/README.md) | Archived checkpoint comparison | Reconcile all 18.56 GiB and explain 64 unused scale keys after reload. |
| [DeepSeek-V4-Flash](cases/deepseek-v4-flash/README.md) | Mixed FP4 and FP8 tiles | Compare MXFP4 with INT4 at exactly 25,089 bytes. |
| [GLM-5.1](cases/glm-5.1/README.md) | Split and stacked experts | See how 75 missing keys hide 19,200 matrices. |
| [Kimi-K2.5](cases/kimi-k2.5/README.md) | Packed INT4 conversion | Trace a one-code difference through two rounds of quantization. |
| [MiniMax-M3](cases/minimax-m3/README.md) | Fixed routing and FP8 activations | Separate the cost of 128 stored experts from four active experts. |

Qwen uses archived measurements. The other four cases use **pinned public configurations and synthetic inputs**. Their tables describe small arithmetic experiments or projected payloads. They cannot establish model accuracy, speed or GPU memory use.

Run `python3 -m quantlab.cases all --check` from the repository root. It recomputes each CSV, chart and table using the standard library. Replace `all` with `deepseek`, `glm`, `kimi` or `minimax` to run one case. Use `--write` instead of `--check` to regenerate the two CSV files and SVG in each selected directory.

## Run your first experiment

The core labs use **Python 3.9+** and its standard library. Clone with GitHub SSH access, then run offline without model weights or a GPU.

```bash
git clone git@github.com:yuyu5333/how-to-quantize-llm.git
cd how-to-quantize-llm
python3 -m quantlab
```

The last input is zero. Its weight still sets the scale for the entire row. Watch what changes when the first four weights get their own scale.

| Encoding | Codes and scales | Dot product | Absolute error |
| --- | ---: | ---: | ---: |
| FP16 | 16 B | 1.1875 | 0 |
| INT8 per row | 10 B | 1.1968 | 0.0093 |
| INT4 per row | 6 B | 0.0000 | 1.1875 |
| INT4 in groups of four | 8 B | 1.1875 | 0 |

Try `python3 -m quantlab --group-size 2`. On this input, the extra scales cost more bytes **and** give a worse answer. [Work through the rounding](lessons/02-grouping.md).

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
# Recalculate the table above, including the bytes used by scales.
python3 -m quantlab.storage

# Compare rounding errors on the same 32 sample weights.
python3 -m quantlab.formats
```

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

[Storage calculator](quantlab/storage.py) · [Floating-point lab](quantlab/formats.py) · [Integer lab](lessons/02-grouping.md)

## Quantization methods and research

The [research guide](research/README.md) groups **34 papers and technical reports** by the question they help answer. Use the [searchable CSV catalog](research/papers.csv) to look up a method, first submission year or paper title.

| Question | Reading path |
| --- | --- |
| Which weights need more precision? | [RTN, GPTQ, AWQ, SpQR and codebooks](research/README.md#weight-reconstruction) |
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

Both guides include an offline exercise. The four synthetic case studies use this repository's reference code. They do not benchmark either toolkit or certify support for a particular model, runtime or GPU.

## Before converting a checkpoint

Read the configuration first. Each model family illustrates a different failure you can catch before loading a single weight.

| Public model | Question to ask |
| --- | --- |
| [DeepSeek-V4-Flash](models/README.md#deepseek--read-both-precision-declarations) | Can FP4 experts and an FP8 quantization method coexist? |
| [GLM-5.1](models/README.md#glm--exclude-dense-layers-before-counting-experts) | How many layers actually contain routed experts? |
| [Kimi-K2.5](models/README.md#kimi--look-inside-the-text-model) | Where does the checkpoint declare packed four-bit weights? |
| [MiniMax-M3](models/README.md#minimax--count-stored-experts-separately-from-active-experts) | Why does counting only the active experts underestimate storage? |

Run `python3 -m quantlab.inspect_config path/to/config.json` with a local file. The [walkthrough](models/README.md) includes links to all four publishers' configurations.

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

## Reproduce and verify

| Command | Purpose |
| --- | --- |
| `make run GROUP=4 OUTLIER=8` | Compare the same input across integer encodings |
| `python3 -m quantlab.storage` | Compare full weight payloads against BF16 |
| `make formats` | Compare encoding error and payload bytes on a fixed vector |
| `make synthetic` | Reproduce both short exercises |
| `make cases` | Verify the four public-configuration experiments offline |
| `make report` | Recompute the Qwen table from the included grouped measurements |
| `python3 -m quantlab.report --plot` | Regenerate the chart |
| `make test` | Run the unit tests. The [checkpoint lab](lessons/12-checkpoint.md) adds optional dependencies. |

The experiment-by-experiment approach was inspired by [how-to-optimize-gemm](https://github.com/tpoisonooo/how-to-optimize-gemm).
