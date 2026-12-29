# How to Quantize an LLM

**Why does a 27B model still take 18.56 GiB at four bits?** In one export, 5.54 GiB went to parameters that stayed in BF16 and another 1.44 GiB went to block scales. The four-bit codes tell only part of the story.

This guide follows the same question from a single dot product to a packed checkpoint. Each lesson gives you a number to predict, a small experiment to run or a real export to inspect.

[Start with eight weights](lessons/01-rounding.md) · [Explore four model families](models/README.md) · [Compare FP4 and FP8 formats](lessons/07-nvfp4.md) · [Audit the 27B checkpoint](cases/qwen-27b/README.md)

![Qwen3.8-27B full package size in GiB and top-1 agreement with BF16 for BF16, FP8 and AWQ NVFP4](cases/qwen-27b/comparison.svg)

The chart uses 561 answer positions from 12 held-out multimodal examples. FP8 covered 400 main-model projections and NVFP4 covered 606. [Rebuild the chart and inspect the coverage difference](cases/qwen-27b/README.md).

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

## Compare the floating-point formats

```bash
python3 -m quantlab.formats
python3 -m quantlab.formats --format mxfp4 --peak 12.01
```

| Format | Element | Values per block | Block scale | Bytes for one 32-value tensor |
| --- | --- | ---: | --- | ---: |
| [Raw FP4](lessons/07-nvfp4.md) | E2M1 | — | None | 16 |
| [NVFP4](lessons/07-nvfp4.md) | E2M1 | 16 | E4M3, plus one FP32 multiplier per tensor | 22 |
| [MXFP4](lessons/08-mxfp4.md) | E2M1 | 32 | E8M0 | 17 |
| [MXFP8](lessons/09-mxfp8.md) | E4M3 or E5M2 | 32 | E8M0 | 33 |

The [encoder](quantlab/formats.py) prints the data bytes, scale bytes and reconstructed values for a selected format. These are finite-number reference examples with linear storage. The byte counts exclude hardware alignment and file headers.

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
| [08 · MXFP4](lessons/08-mxfp4.md) | How can a small change double a scale? | Power-of-two scales and custom group sizes |
| [09 · MXFP8](lessons/09-mxfp8.md) | When does an extra fraction bit help? | E4M3, E5M2 and the block axis |
| [10 · QAD](lessons/10-qad.md) | When should the student learn under quantization? | Full updates, scale-only training and export |
| [11 · KV cache](lessons/11-kv-cache.md) | What grows after the weights fit? | KVBit, group headers and the RoPE tail |
| [12 · Checkpoint lab](lessons/12-checkpoint.md) | Can you pack a projection from your own model? | Local Safetensors, INT4 and a clean reload |

## Work through three cases

- **[Qwen3.8-27B](cases/qwen-27b/README.md)** · Reconcile every byte of a real export, explain 64 unused scale keys and compare simulation with a reloaded checkpoint.
- **[Which layer gets the extra scales?](cases/coverage.md)** · Allocate a 47-byte budget between two synthetic INT4 layers.
- **[Can a closer vector give a worse sum?](cases/deployment.md)** · See how rounding errors cancel in a four-number example.

The Qwen comparison uses archived measurements. Both synthetic examples run locally with `python3 -m quantlab.synthetic`.

## Reproduce and verify

| Command | Purpose |
| --- | --- |
| `make run GROUP=4 OUTLIER=8` | Compare the same input across integer encodings |
| `make formats` | Compare encoding error and payload bytes on a fixed vector |
| `make synthetic` | Reproduce both synthetic case tables |
| `make report` | Recompute the Qwen table from the included grouped measurements |
| `python3 -m quantlab.report --plot` | Regenerate the chart |
| `make test` | Run the unit tests. The [checkpoint lab](lessons/12-checkpoint.md) adds optional dependencies. |

The experiment-by-experiment approach was inspired by [how-to-optimize-gemm](https://github.com/tpoisonooo/how-to-optimize-gemm).
