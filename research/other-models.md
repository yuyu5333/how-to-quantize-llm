# Quantization beyond text-only models

What should a calibration set cover? For an image classifier, start with the range of values inside an attention map. For a diffusion model, add time. For a vision-language model, ask how much each modality contributes to the answer.

The six papers below describe post-training quantization. Each **proposed experiment** is a reading exercise. We have not run these comparisons.

## Vision transformers

**[PTQ4ViT](https://arxiv.org/abs/2111.12293)** divides activations after softmax and GELU into two ranges, each with its own uniform grid. This lets small attention probabilities occupy more codes. To rank candidate scales, the authors weight squared output errors by squared gradients. Their ImageNet setup uses 32 unlabeled training images and predictions from the floating-point network. Even without labels, calibration here requires a backward pass.

**[FQ-ViT](https://arxiv.org/abs/2111.13824)** addresses channels with very different ranges at the input to LayerNorm. Each channel can adjust a shared scale by a power of two. The paper also represents attention probabilities with a four-bit logarithmic grid. The authors calibrate on 1,000 training images from ImageNet or COCO, depending on the task.

**Proposed experiment.** Save one attention matrix and its value vectors. Round the probabilities with uniform and logarithmic four-bit grids. Count how many entries become zero, then compare the two attention outputs against the original weighted sum. Does preserving more small probabilities improve that sum?

## Diffusion models

**[Q-Diffusion](https://arxiv.org/abs/2302.04304)** collects intermediate inputs from the full-precision denoiser at regular intervals during sampling. This gives calibration examples at several noise levels. At U-Net shortcuts, it quantizes the two branches separately before concatenation so each can use its own range.

**[PTQD](https://arxiv.org/abs/2305.10657)** compares quantized and full-precision noise predictions during sampling. It fits the part of the error that varies linearly with the reference prediction. It then uses the residual statistics to correct channel biases and adjust how much random noise the sampler adds.

**Proposed experiment.** Fix the number of calibration states. Draw them either from the middle of sampling or across the full schedule. With fresh seeds shared between the two runs, plot prediction error by timestep and compare final images. Keep the sampler and shortcut quantizers fixed.

## Vision-language models

**[Q-VLM](https://arxiv.org/abs/2410.08119)** uses activation entropy to estimate when adjacent layers benefit from choosing their rounding parameters together. The authors sampled 64 image-text pairs for calibration and allowed up to three layers per search block.

**[MBQ](https://arxiv.org/abs/2412.19509)** asks how sensitive an answer is to changes in vision and language features. Gradients of the caption loss guide how much weight each modality receives during reconstruction. The authors formatted 128 image-caption pairs with each model's conversation template.

**Proposed experiment.** Hold the calibration pairs and bit widths fixed. Compare equal token weights with modality-dependent weights. Score reading text in images and answering spatial questions separately on held-out examples. Where does the ranking change?

[Research index](README.md) · [Activation scales](../lessons/03-activations.md)
