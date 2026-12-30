# Quantization Methods & Research

Choose a problem, then compare two methods under the same constraints. Each entry links to a primary paper or technical report. Dates use the first arXiv submission. The checks below are proposed experiments. The small labs in this repository illustrate individual mechanisms and make no claim to reproduce a published benchmark.

[Browse the paper catalog](papers.csv) · [Vision, diffusion and multimodal studies](other-models.md) · [Tutorial home](../README.md)

## Start with a symptom

| What you observe | Where to start | Try it here |
| --- | --- | --- |
| Four-bit weights fit, but layer outputs drift | [Weight reconstruction](README.md#weight-reconstruction) | [Kimi conversion paths](../cases/kimi-k2.5/README.md) |
| A file exceeds its nominal bit budget | [GGUF type selection](../toolkits/llama-cpp.md) | [Check the Q4_K_M ledger](../cases/gguf/README.md) |
| Two-bit indices leave little space for side data | [Extreme low-bit quantization](README.md#extreme-low-bit-quantization) | [Pack and reload 54 projections](../cases/extreme/README.md) |
| One input channel sets the scale for the whole row | [Activations and outliers](README.md#activations-and-outliers) | [Activation scaling](../lessons/03-activations.md) |
| Two four-bit formats have different storage costs | [FP4 and FP8 formats](README.md#fp4-and-fp8-formats) | [DeepSeek mixed tiles](../cases/deepseek-v4-flash/README.md) |
| Some experts receive almost no calibration tokens | [Mixture of experts](README.md#mixture-of-experts) | [GLM inventory](../cases/glm-5.1/README.md) |
| Memory keeps growing during generation | [KV cache and serving](README.md#kv-cache-and-serving) | [Cache accounting](../lessons/11-kv-cache.md) |
| A fixed post-training recipe misses the quality target | [Training and distillation](README.md#training-and-distillation) | [Quantization-aware distillation](../lessons/10-qad.md) |
| Text quality holds up, but image tasks degrade | [Other model families](other-models.md) | [Qwen coverage](../cases/qwen-27b/README.md) |

**Read the notation first.** W4A8 describes four-bit weights and eight-bit activations. KV4 adds a four-bit cache. These labels leave the number format, grouping axis, scale precision, exceptions and kernel unspecified. PTQ starts with a trained checkpoint. A calibration step may still optimize a small set of variables. QAT puts simulated rounding in the training path. Distillation describes the learning signal and can accompany QAT.

## Weight reconstruction

Start with round-to-nearest (RTN). Choose a scale from the weights in each group and round independently. It needs no calibration examples. The [first lab](../lessons/02-grouping.md) shows why the best group size can depend on the input.

| Paper | What changes | What to supply or check |
| --- | --- | --- |
| [GPTQ](https://arxiv.org/abs/2210.17323) · 2022 | Uses approximate curvature to compensate for rounding in the remaining weights | Collect layer inputs. Compare reconstruction on held-out inputs at fixed group size. |
| [AWQ](https://arxiv.org/abs/2306.00978) · 2023 | Uses activations to find weight channels that merit finer effective precision | Calibrate channel scales. Verify equivalent outputs before applying rounding. |
| [SpQR](https://arxiv.org/abs/2306.03078) · 2023 | Stores exceptional weights separately from a low-bit bulk representation | Price outlier values, positions and scale metadata alongside dense codes. |
| [AQLM](https://arxiv.org/abs/2401.06118) · 2024 | Represents groups of weights by sums of learned codebook vectors | Budget for codebook fitting and lookup tables. Compare at equal bytes per weight. |
| [QuIP#](https://arxiv.org/abs/2402.04396) · 2024 | Combines Hadamard-based mixing with lattice vector quantization | Check transform overhead, vector decoding and whether the deployment path supports both. |

**First comparison.** Run RTN, AWQ and GPTQ from the same floating-point source. Use the same eligible modules and hold out a second set of inputs. Log both weight error and output error. A small weight perturbation on an active channel can dominate a projection. [Work through AWQ and GPTQ](../lessons/06-awq-gptq.md).

## Extreme low-bit quantization

The [layer experiments](../cases/extreme/README.md#run-one-method) cover GPTQ, AWQ, AQLM and QuIP# from the preceding section, BitNet b1.58 from [training and distillation](README.md#training-and-distillation), and the five papers below. Each experiment implements a specified part of the method. The results are synthetic. Use the original papers for model-level claims.

| Paper | What to count | Experiment |
| --- | --- | --- |
| [E8-QAT](https://arxiv.org/abs/2610.27699) · 2026 | Core indices and exception positions plus coordinates | [Measure the escaped vectors](../cases/extreme/methods.md#e8-projection-and-exceptions) |
| [QTEA](https://arxiv.org/abs/2609.00224) · 2026 | Ternary codes, parameters, selected columns, local indices and FP8 values | [Add sparse corrections to a fixed base](../cases/extreme/methods.md#sparse-ternary-correction) |
| [BWLA](https://arxiv.org/abs/2605.00422) · 2026 | Sign bits, rotations, row parameters and residual factors | [Change the activation precision separately](../cases/extreme/methods.md#binary-weights-and-activations) |
| [NanoQuant](https://arxiv.org/abs/2602.06694) · 2026 | Binary factor sizes and per-channel scales | [Divide by the original parameter count](../cases/extreme/methods.md#less-than-one-bit-per-original-weight) |
| [ShamAN-Q](https://arxiv.org/abs/2609.38521) · 2026 | The same factor budget with dense curvature during fitting | [Compare at fixed rank](../cases/extreme/methods.md#less-than-one-bit-per-original-weight) |

**First comparison.** Check RTN3 and GPTQ3 on the same seeds. [Read the calibration and held-out errors](../cases/extreme/README.md#read-the-results) before looking at lower bit widths. Then examine which extra tensors make two nominally two-bit representations occupy different file sizes.

## Activations and outliers

| Paper | Mechanism | Suggested control |
| --- | --- | --- |
| [LLM.int8()](https://arxiv.org/abs/2208.07339) · 2022 | Routes outlier features through higher-precision multiplication | Track the size and time cost of the exceptional path alongside INT8 work. |
| [ZeroQuant](https://arxiv.org/abs/2206.01861) · 2022 | Combines grouped weights and token-wise activation quantization with optional layer-wise distillation | Separate the data-free result from any recovery obtained with teacher outputs. |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) · 2022 | Moves part of the activation range into the weights through a reversible channel rescaling | Use representative activations. Sweep smoothing strength and measure both new ranges. |
| [OmniQuant](https://arxiv.org/abs/2308.13137) · 2023 | Learns clipping limits and equivalent transformations during calibration | Test clipping alone, transforms alone and both, on the same held-out tokens. |
| [QuaRot](https://arxiv.org/abs/2404.00456) · 2024 | Rotates feature coordinates so that large values are less concentrated | Check full-precision equivalence, then time any online transforms. |
| [SpinQuant](https://arxiv.org/abs/2405.16406) · 2024 | Optimizes rotations instead of fixing a random draw | Compare learned rotations against several random seeds and include optimization cost. |

**First comparison.** Change just the activations, then just the weights, then both. Keep routes and accumulation precision fixed. The [MiniMax case](../cases/minimax-m3/README.md) explains why the combined error need not equal the sum of the isolated errors.

## FP4 and FP8 formats

A format defines representable values. A quantizer decides which scale and codes to use. Two encoders can write the same file layout and make different rounding decisions.

| Paper | Decision to investigate | Suggested control |
| --- | --- | --- |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) · 2022 | Trade exponent range against fraction precision in E4M3 and E5M2 | Count clipping and underflow separately on one fixed vector. |
| [Microscaling Data Formats](https://arxiv.org/abs/2310.10537) · 2023 | Share scale metadata over small blocks | Change the grouping axis while preserving the original matrix values. |
| [LLM-FP4](https://arxiv.org/abs/2310.16836) · 2023 | Search exponent allocation and clipping range for low-bit floating point | Isolate clipping effects from channel-wise rescaling. |
| [Four Over Six](https://arxiv.org/abs/2512.02010) · 2025 | Adapt how blocks use the upper levels of the NVFP4 grid | Compare block errors when a peak is placed near four or six on the grid. |
| [MXFP4 for LLM Inference](https://arxiv.org/abs/2611.32873) · 2026 | Studies interactions among scale choice, rotation and error correction | Repeat the same ablations for MXFP4 and NVFP4 before transferring a recipe. |

**First comparison.** Run `python3 -m quantlab.formats --format mxfp4 --peak 12`, then repeat with `--peak 12.01`. The lab rounds the required scale up to a power of two. [Compare that choice with exponent alignment](../lessons/08-mxfp4.md#cross-a-boundary) while keeping the same E2M1 rounding rule. [NVFP4](../lessons/07-nvfp4.md) · [MXFP4](../lessons/08-mxfp4.md) · [MXFP8](../lessons/09-mxfp8.md)

## Mixture of experts

| Paper | Decision to investigate | Suggested control |
| --- | --- | --- |
| [Mixture Compressor](https://arxiv.org/abs/2410.06270) · 2024 | Distributes a bit budget unevenly across experts by estimated importance | Compare with a uniform allocation at equal total weight bytes and keep routing fixed. |
| [MoEQuant](https://arxiv.org/abs/2505.03804) · 2025 | Improves expert coverage in calibration and accounts for token-to-expert affinity | Log the distribution of examples per expert and error on rarely selected experts. |

**First comparison.** Audit physical keys and logical expert instances separately. Then record how often each expert ran. A perfect [coverage audit](../cases/glm-5.1/README.md) can still leave many experts without calibration observations. Repeat quality checks first with recorded routes and then with live routing.

## KV cache and serving

| Paper | Mechanism | Suggested control |
| --- | --- | --- |
| [Atom](https://arxiv.org/abs/2310.19102) · 2023 | Combines selective precision for outliers with low-bit serving kernels | Measure batch throughput and per-request latency separately. |
| [KVQuant](https://arxiv.org/abs/2401.18079) · 2024 | Studies per-channel keys, quantization before rotary embeddings and sparse outliers | Track additional metadata and compare long-context retrieval across token positions. |
| [KIVI](https://arxiv.org/abs/2402.02750) · 2024 | Quantizes keys per channel and values per token, retaining recent entries at higher precision | Vary the residual window while holding context and batch size fixed. |
| [QServe](https://arxiv.org/abs/2405.04532) · 2024 | Designs a W4A8KV4 path around the cost of unpacking and dequantization | Compare actual prefill and decode kernels, including conversion costs. |

**First comparison.** Hold the weights fixed and double context length at constant batch size. Account for cached key and value codes, scales, residual entries and page rounding. Compare the measured memory increment with the [logical cache budget](../lessons/11-kv-cache.md).

## Training and distillation

| Paper | What is updated | What to budget |
| --- | --- | --- |
| [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153) · 2019 | Learns quantization step sizes with weights during training | Track training stability and clipping rates per layer. |
| [QLoRA](https://arxiv.org/abs/2305.14314) · 2023 | Trains low-rank adapters through a frozen four-bit base using NF4 | Account for adapter state and optimizer memory. Evaluate any merged export separately. |
| [LLM-QAT](https://arxiv.org/abs/2305.17888) · 2023 | Distills a quantized student using samples generated by a pretrained model | Include generation and teacher cost even when original training data are unavailable. |
| [BitNet b1.58](https://arxiv.org/abs/2402.17764) · 2024 | Trains a language model with ternary weights | Compare training budgets and actual ternary storage. A ternary training result does not predict post-training rounding quality. |
| [ParetoQ](https://arxiv.org/abs/2502.02631) · 2025 | Studies training choices across binary, ternary and multi-bit weights | Compare parameter count and training tokens at a fixed package budget. |
| [NVFP4 quantization-aware distillation](https://arxiv.org/abs/2601.20088) · 2026 | Uses a full-precision teacher distribution to guide the low-precision student | Keep the evaluation inputs and export path identical before and after recovery. |

**First comparison.** Start from a calibrated baseline. Track quality before training, after training with simulated rounding, and after a fresh export and reload. Use the [ModelOpt walkthrough](../toolkits/modelopt.md) to locate these stages. Check [LLM Compressor](../toolkits/llm-compressor.md) for data-free and calibrated PTQ paths.

## Record a study

When adding a paper, link to the original publication, identify the model family and tensor being quantized, explain the key change, and propose a control. Keep the [CSV catalog](papers.csv) in sync. Record any reproduction separately with the checkpoint revision, calibration split, eligible tensors, storage layout, runtime and measured workload. Use public or synthetic inputs and distinguish calculated byte estimates from hardware measurements.
