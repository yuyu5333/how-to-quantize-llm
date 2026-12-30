# How each Qwen3 projection is quantized

**Try a prediction.** If the error in the weights increases, must the error in their outputs also increase? In the [reloaded model](README.md), V6 has the largest median weight error of all six quantizers. It has the smallest median calibration output error of the four-bit methods.

[Projection solver](../../quantlab/qwen3/quantize.py) · [Calibration hooks](../../quantlab/qwen3/archive.py) · [Projection records](layers/layers.csv) · [Performance](performance.md)

## V0 · Check the baseline before changing a weight

The model has 28 layers. Each contains Q, K, V and output projections, plus gate, up and down projections. We check the [full target map](../../quantlab/qwen3/__init__.py) against the loaded model. The output head shares the input embedding. The loader checks equality before removing the duplicate tensor and verifies the tie after construction.

For a matrix `W` with `N` rows and `K` columns and a batch `X` with `K` features, write the projection as `X Wᵀ`. Record one BF16 teacher pass over the training windows. Q, K and V share inputs, as do gate and up. Each matrix is fitted to the **original** teacher activations. No solver sees the held-out windows or the errors introduced by earlier quantized layers during fitting.

## V1–V3 · Fix the grid, then round

| Path | Values sharing a scale | Signed range | Stored scales for one 2,048 × 1,024 Q matrix |
| --- | --- | --- | ---: |
| V1 | Entire matrix | −127 to 127 | 1 |
| V2 | One output row | −127 to 127 | 2,048 |
| V3 | 128 adjacent entries in one row | −7 to 7 | 16,384 |

For each set, let `L` be 127 or 7. Compute `s = BF16(max(abs(w)) / L)`, using 1 for an all-zero set. The BF16 conversion happens **before** choosing codes. Divide by that stored scale in FP32, round ties to even and clamp to `[−L, L]`. Decode to `BF16(q × s)`.

For example, `[-7, -2.5, -1.5, 0.5, 1.5, 7]` with unit step becomes `[-7, -2, -2, 0, 2, 7]`. This symmetric grid leaves the most negative two's-complement value unused. Changing how bytes encode the codes cannot recover information lost during rounding.

## V4 · Let the calibration signal choose the clipping threshold

Start with the same 128-weight groups. For each group try peak multiples `1.00, 0.95, …, 0.50`. A smaller peak shrinks the step and may saturate the largest weights. Score each candidate using its **decoded BF16** error vector `e`.

For the full matrix of teacher inputs, form `H = Xᵀ X / 8192`. A group's score is `eᵀ Hgg e`, using the corresponding 128 × 128 diagonal block. This equals the mean squared error contributed by that group on the training windows. It ignores interactions **between** groups. Keep the lowest score, breaking ties in favor of the first, larger threshold. Store only the resulting scales and codes.

**Check the assumption.** If the largest weight multiplies a channel that is always zero during calibration, clipping it has no cost in this objective. It may matter on new inputs. The [small controls](../../tests/test_qwen3.py) include that case.

## V5 · Add a channel-gain search

This teaching variant borrows the activation-aware rescaling idea from [AWQ](https://arxiv.org/abs/2306.00978). It makes a separate choice per projection.

1. Let `a` be the mean absolute activation per input channel, floored at `10⁻⁶`. Try `g = a^α` for `α` in `{0, 0.25, 0.5, 0.75, 1}`. Divide by `sqrt(min(g) × max(g))` and round the gains to BF16.
2. Apply V4's threshold search to `W × g` columnwise. Evaluate the error in the original coordinates, after dividing the reconstructed columns by `g` and rounding to BF16.
3. Score the whole candidate with the full `H`, including cross-group terms, summing `eᵀ H e` over output rows. The identity candidate recovers V4. The solver retains the first minimizer.

The package includes one BF16 gain per input channel of each matrix. That adds 573,440 payload bytes plus 20,984 extra header bytes. The loader applies the inverse gains while materializing BF16 weights. This path does not fuse a scale into a shared normalization or benchmark a production AWQ kernel.

## V6 · Hold the V3 scales fixed and compensate for rounding

[GPTQ](https://arxiv.org/abs/2210.17323) uses curvature to propagate error into weights that are still free to change. Here is the precise variant used in the lab.

1. Start from V0 weights and V3's stored group scales. Add `0.01 × max(mean(diag(H)), 10⁻⁹)` to every diagonal entry. Compute an upper triangular Cholesky factor `U` of the inverse of this damped matrix, so `Uᵀ U` equals that inverse.
2. Visit columns in natural input order. Round the current column to the fixed grid. Compute `r = (current − BF16(q × s)) / U[j,j]`. Subtract `r × U[j,k]` from each later column `k`.
3. Update later columns in the current tile immediately. Accumulate the effect on the remaining tiles and apply it with one matrix multiplication after 128 columns. The solver tile width and the storage group size happen to be equal here.

No activation-order permutation, sequential layer refit or test-driven scale selection is used. Compare V6 to V3 to isolate compensation. [Work through two correlated columns](../../lessons/06-awq-gptq.md#gptq-changes-the-weights-still-waiting-to-be-rounded).

### Count the changed codes in the reloaded files

For a direct check, run this after [building the packages](README.md#rebuild-the-models). It reads the files independently of the course loader. Count both nibbles separately and require exact equality for every other tensor.

```bash
# Use the Python environment and run variable from the rebuild instructions.
python - "$run/models" <<'PY'
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

root = Path(sys.argv[1])
with safe_open(root / "V3/model.safetensors", framework="pt") as a, safe_open(
    root / "V6/model.safetensors", framework="pt"
) as b:
    assert a.keys() == b.keys()
    changed = total = scales = 0
    for key in a.keys():
        x, y = a.get_tensor(key), b.get_tensor(key)
        if key.endswith(".codes"):
            delta = x.numpy() ^ y.numpy()
            # A byte can have zero, one or two changed nibbles.
            changed += np.count_nonzero(delta >> 4) + np.count_nonzero(delta & 15)
            total += 2 * delta.size
        else:
            assert x.equal(y), key
            scales += int(key.endswith(".scales"))
    assert (scales, total) == (196, 440401920)
    print(f"{changed:,} of {total:,} codes changed ({changed / total:.2%})")
PY
```

On the recorded run, **90,484,172 of 440,401,920 codes changed (20.55%)**. All 196 scale tensors and the untouched BF16 tensors matched. Compare that with the perplexity change. A changed code alone does not say whether the new prediction is better.

## V7 · Follow two codes through a byte

For INT4, add 8 to each signed code. Put the even column in the high nibble and the odd column in the low nibble. For `[-7, 7]` the stored byte is `0x1f`. Subtracting the bias after unpacking recovers the two codes. The packer checks the complete integer round trip. This encoding is specific to this loader.

Before serialization, record a digest over sorted tensor names and decoded weights, plus the final logits vector for the first training window. In a fresh scoring process, verify package membership, lengths, public auxiliary files, tensor shapes and code ranges. Recompute both fingerprints. The [reload ledger](quality/reload.csv) records the checks. A match establishes fidelity to the fitted representation. It cannot establish fidelity to V0.

## V8 · Change the operator and check again

The [packed layer](../../quantlab/qwen3/native.py) rearranges V6 bytes with `aten::_convert_weight_to_int4pack` and feeds `aten::_weight_int4pack_mm` a BF16 scale and a zero offset for each group. [PyTorch 2.6's CUDA implementation](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/int4mm.cu#L1113-L1170) specifies that layout. For each projection, multiplying an identity matrix by the native layer must recover the full decoded V6 matrix transposed, exactly.

That coordinate check isolates a wrong nibble order, scale axis or tile layout. A real dot product sums many terms. BF16 dense and packed execution can accumulate and round differently. We therefore evaluate V8 again on all 298,493 targets. The V8 line of `reload.csv` checks the V6 source **before** installing packed modules. Its `native_matrices` column reports the separate identity checks.

## Where the local objective breaks down

```bash
python3 -m quantlab.qwen3.layers
```

For each reloaded matrix `W′`, [compute the residual directly](../../quantlab/qwen3/layers.py) using FP32 matrix products and FP64 norms. The weight error is `‖W′ − W‖F / ‖W‖F`. The output error is `‖X (W′ − W)ᵀ‖F / ‖X Wᵀ‖F`. Each projection gets one vote in each median. These are calibration measurements, with the same teacher inputs for all variants.

| Path | Median weight error | Median calibration output error |
| --- | ---: | ---: |
| V1 | 3.136% | 3.013% |
| V2 | 0.912% | 0.951% |
| V3 | 12.125% | 11.976% |
| V4 | 11.666% | 8.597% |
| V5 | 11.477% | 8.200% |
| V6 | 16.356% | 5.397% |

The next table counts projections with lower, unchanged or higher output error, then counts **test** windows with strictly smaller summed NLL. The last column sums the NLL differences and divides by 298,493. A negative value favors the new path.

| Change | Local error lower / tied / higher | Lower NLL windows | Δ NLL per token |
| --- | ---: | ---: | ---: |
| V1 → V2 | 196 / 0 / 0 | 556 / 585 | -0.031496 |
| V3 → V4 | 196 / 0 / 0 | 585 / 585 | -0.230235 |
| V4 → V5 | 188 / 8 / 0 | 221 / 585 | +0.013899 |
| V3 → V6 | 196 / 0 / 0 | 585 / 585 | -0.240055 |
| V4 → V6 | 196 / 0 / 0 | 338 / 585 | -0.009819 |
| V6 → V8 | — | 286 / 585 | -0.000062 |

V5 improves local calibration error at 188 sites and ties at eight, yet only 221 test windows improve. The local search holds earlier activations fixed and sees no test input. During inference, earlier errors change later inputs, and changes in the logits affect the probability of the true token. These are plausible reasons the objectives can disagree. This experiment does not apportion the gap among them.

V6 reduces the local output error relative to V3 at every site despite a higher median error in the weights. V8 changes execution only. The dash leaves its local comparison unscored. Its tiny aggregate NLL difference has mixed signs across windows, so it gives no reason to prefer one kernel for quality.

[Run the complete experiment](README.md#rebuild-the-models) · [Time the very same file](performance.md)
