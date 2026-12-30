# What the low-bit experiments actually implement

[Commands and results](README.md) · [Per-seed measurements](metrics.csv) · [Every saved tensor in bytes](fields.csv)

A short reference implementation should make three decisions visible. How are values chosen? Which bits go into the file? Which tensors enter the output calculation? The following experiments isolate those decisions on **one** synthetic linear layer. They share a [data generator and reload path](../../quantlab/extreme/experiment.py). They use a local storage convention. Loading these files requires the course decoder.

## Three-bit scalar grids

Start with one group of 128 weights. Split the range from minus the largest magnitude to plus that magnitude into seven equal intervals. Save the step as FP16 before rounding. With 3-bit code `q`, the reconstructed value is `(q − 3.5) × step`. Zero falls between the central levels. The two-bit control uses three intervals with center 1.5. The step has a small positive floor to handle all-zero groups. This grid differs from the signed zero-preserving format in [lesson 2](../../lessons/02-grouping.md).

**[GPTQ](https://arxiv.org/abs/2210.17323).** Keep these steps fixed. Take the calibration Gram matrix `H = XᵀX / N`, add 1% of its mean diagonal to the diagonal and compute an upper factor `UᵀU = H⁻¹` of the damped inverse. At column j, finalize its codes, divide the column residual by `U[j,j]` and subtract its outer product with the rest of row j of U from the remaining columns. With orthogonal calibration columns this reduces to ordinary rounding. The test suite checks that limit. The implementation uses natural column order without activation ordering or layerwise tuning.

**[AWQ](https://arxiv.org/abs/2306.00978).** Search 21 exponents from 0 to 1 on the channel-wise mean absolute calibration activations. Normalize each scale vector by the geometric mean of its minimum and maximum. Multiply the weight columns by the FP16-rounded scales before RTN and divide those columns by the same scales after decoding. Score each candidate by the total squared output residual on calibration inputs. Exponent zero gives the identity control. This layer has no preceding normalization into which to fold the inverse. The stored 256 FP16 values add 512 bytes. There is no clipping search here.

[Scalar solvers](../../quantlab/extreme/scalar.py) · [Gram matrix and bit packing](../../quantlab/extreme/codec.py)

## Additive codebooks

**[AQLM](https://arxiv.org/abs/2401.06118).** Break each row into vectors of eight. Learn a 256-entry codebook with seven iterations of k-means, subtract its reconstruction, then fit a second book to the residual. Store both in FP16. A single vector now needs two one-byte indices. Its decoded value is the sum of the two selected vectors.

Start with residual k-means assignments. Change one index at a time by evaluating every replacement under the input Gram matrix with other indices held fixed. This is a width-one local search. Refine the books for four alternating gradient passes at fixed indices. Export the rounded books and both index streams. The two books cost `2 × 256 × 8 × 2 = 8,192` bytes. The same books amortized over a larger matrix would cost fewer bits per weight. This lab omits a wide beam, block tuning and cross-layer optimization.

## QuIP and E8P

**[QuIP#](https://arxiv.org/abs/2402.04396).** Random signs and normalized Hadamard transforms mix both matrix axes. Apply the matching input transform to calibration vectors. In groups of eight columns, choose the nearest E8P point and propagate residuals to later groups with the corresponding block of the inverse factor. Undo the transforms at decode. Both sign vectors cost 64 bytes in total. One FP16 multiplier costs two more.

E8P has 227 absolute half-integer vectors of squared norm at most ten and 29 additional shell vectors from the [published E8P definition](https://github.com/Cornell-RelaxML/quip-sharp/blob/main/lib/codebook/latticee8_padded12.py). For each magnitude pattern, choose seven signs and infer the eighth to make the sum even. A shift by plus or minus one quarter gives `256 × 128 × 2 = 65,536` possibilities. The decoder regenerates this fixed table. The lab enumerates the points for nearest-neighbor search and uses a local 16-bit index order. It omits fine-tuning and the specialized lookup kernel.

## E8 projection and exceptions

**[E8-QAT](https://arxiv.org/abs/2610.27699).** Use the same mixing, scalar normalization and block compensation as above with a different grid. Sort E8 by squared norm and then lexicographically. Keep the first 65,536 points. All 56,881 points through squared norm ten fit. Only part of the shell at twelve fits. A norm test alone misclassifies some exceptions.

The initial latent vectors start at the chosen finite-core points. In each of 24 updates, compute the nearest even-sum integer point and the nearest even-sum half-integer point. For each candidate, correct odd parity by changing the coordinate with the largest rounding residual. Take the nearer candidate, preferring the integer candidate in a tie. The forward pass uses the projected weights. Backpropagation uses an identity straight-through estimator (STE), a surrogate derivative. The lab updates normalized latent coordinates on a squared linear-output loss and keeps the rotation and scale fixed.

Every group has a 16-bit index. For an escaped point the decoder replaces the fallback with the exact stored coordinates. Each override uses a 32-bit position and eight signed 16-bit doubled coordinates. This costs 20 bytes. At seed 11 the file has 781 escapes, giving `16,384 + 66 + 20 × 781 = 32,070` tensor bytes. Unlike a language-model training run, this example uses FP64 arithmetic for the solver and has no decoder stack, learned channel scales or token loss. The high escape rate is an observed limitation of this setup.

[Vector solvers and decoders](../../quantlab/extreme/vector.py)

## Ternary training

**[BitNet b1.58](https://arxiv.org/abs/2402.17764).** A randomly initialized student sees the same calibration inputs and their teacher outputs. Divide the shadow weights by the FP16-rounded global mean absolute weight, round to nearest even and clamp to −1, 0 or +1. Multiply the ternary codes by that scale. Simulate signed INT8 per-token activations and take 80 identity-STE steps using squared output error. The two reported checkpoints use the initial and final shadow matrices. Focus on the A8 column for this experiment. This is a synthetic linear regression control for BitLinear, without language-model pretraining.

**Why 1.58, 1.6 and 1.625 can all appear.** The alphabet has three symbols. Its maximum entropy under a uniform distribution is `log₂(3) ≈ 1.585` bits per symbol. Five trits have 243 patterns, so they fit in a byte. Our encoder stores the first trit as the least significant base-three digit after adding one to each symbol. Full bytes cost 1.6 bpw. Restart each 256-element row at a byte boundary and the cost becomes `52 × 8 / 256 = 1.625` bpw. Add one two-byte scale for the entire layer. A different packing convention changes the cost even for identical numerical weights.

## Sparse ternary correction

**[QTEA](https://arxiv.org/abs/2609.00224).** Fit a scale and offset per row group of 128 values. During sequential GPTQ-style rounding, refine one multiplier per input column twice. Exponentially attenuate compensation using position within the group and the normalized inverse-Hessian diagonal. Keep the resulting ternary base fixed in both rows.

Rank columns by maximum squared weight times squared mean activation energy. Select 13 of 256 columns, the closest integer to 5%. For every group of four output rows within those columns, retain the largest residual by magnitude. The FP8 E4M3FN values cost 832 bytes. Their two-bit positions cost 208 bytes. The column bitmap costs 32 bytes. This totals 1,072 additional bytes. The local group fit, row padding and explicit FP16 headers explain why this example should not be labeled a 1.7 bpw file. The lab uses a dense decoder without the paper's optimized lookup kernel.

[Ternary solvers](../../quantlab/extreme/scalar.py) · [Packing](../../quantlab/extreme/__init__.py)

## Binary weights and activations

**[BWLA](https://arxiv.org/abs/2605.00422).** The one-bit control uses a row scale times a sign. The rotation experiment learns two 16 × 16 orthogonal factors using centered rows, a symmetric two-component Gaussian mixture and eight alternating Procrustes updates. Reuse their rounded FP16 values on both weights and activations. The output matrix in original coordinates is `Ŵrot Rᵀ`. The second experiment fits a rank-two residual in rotated coordinates using five proximal truncated-SVD steps. Quantize the remainder with per-row means and binary scales. Keep the two FP16 residual factors in the file.

Compare the rotation row to the residual row in the same column. Then move from held-out to A6 within a row. This isolates simulated low-bit activations from the extra weight representation. This is a simplified mixture fit without the paper's balance regularizer or model-level optimization. We simulate the correction with a dense product. Specialized W1A6 latency and peak memory remain unmeasured.

## Less than one bit per original weight

**[NanoQuant](https://arxiv.org/abs/2602.06694).** Store signs of two 256 × 64 factors and a pair of FP16 scale vectors. The represented matrix is `diag(s₁) sign(U) sign(V)ᵀ diag(s₂)`. The signs cost 4,096 bytes and the scales cost 1,024 bytes. Dividing by the **original** 65,536 weights gives 0.625 bpw. Each factor entry still uses a whole bit. Rank is capped at 64, which can discard a great deal of signal.

For an m × n layer at rank r with byte-aligned factors, the same payload formula is `(r + 16)(m + n) / (mn)` bpw. At 4,096 × 4,096 and rank 1,024 the factors alone cost 0.5 bpw. Including the scales gives **0.5078125 bpw**, before any file header.

**[ShamAN-Q](https://arxiv.org/abs/2609.38521).** Both runs use the same teacher, input samples and synthetic gradients. The first uses diagonal moments. The second fits a Kronecker model of curvature with three alternating KL-Shampoo updates. Each update weights one side's second moment by inverse quadratic forms from the other side. Shrink by 20% toward the mean diagonal, normalize the coordinates, then apply a trace-preserving square root to temper the transported statistics.

Both variants use the same 16-step latent binary ADMM initialization, a linear penalty schedule, rank-one magnitude projections and final scale balancing. For dense curvature each continuous factor update solves `L Z R + α Z = B` in the joint eigenbasis. The identity-left limit yields the one-sided solve. The tests verify both equations. The lab stops after initialization and packing. It omits cross-layer rank allocation, latent fine-tuning, curvature refreshes and scale distillation. A sub-bit storage result says nothing by itself about a network's accuracy or the cost of two factor products.

[Rotation and factor solvers](../../quantlab/extreme/factors.py) · [Back to the experiments](README.md)
