# 06 · What does calibration change in AWQ and GPTQ?

Start with round-to-nearest (RTN) and a fixed list of matrices. Keep that list when you add calibration. If the list changes, record a second experiment. An algorithm comparison needs the same model revision, inputs, activation precision, packing rules and evaluation path.

## AWQ changes the grid before rounding

[AWQ](https://arxiv.org/abs/2306.00978) uses activation statistics to identify important weight channels. The [two-input example](03-activations.md) shows why increasing the range allotted to one column can help. In a larger model, try candidate scales and score each one against the unmodified block output.

The Qwen3.8-27B implementation used the following procedure.

1. Collect absolute peaks over **all** observed tokens for every projection. Keep only a sample of rows for the candidate search. Report any projection with no calibration observations.
2. Group consumers by shared normalization. Try the identity and two families of channel scales derived from mean absolute activations, with and without a weight statistic. Keep complete K blocks when sampling output rows.
3. Simulate both W4 and A4 for each candidate. Normalize each projection's mean squared output error by the energy of its reference output. Include the identity so the search can reject harmful scaling.
4. Apply the chosen scales to the full matrices. Recompute the input multipliers in the transformed coordinates and fold the inverse change into the producer. Reload the packed checkpoint in a fresh process.

The [27B export](../cases/qwen-27b/README.md) had **246 search groups**, **236 changed normalization tensors** and **606 low-precision projections**. Those counts answer different questions.

## GPTQ changes the weights still waiting to be rounded

[GPTQ](https://arxiv.org/abs/2210.17323) uses approximate second-order information from the calibration inputs. For one row, the sum of squared output errors is `eᵀ Xᵀ X e`, where e is the residual between the original and reconstructed weights. Off-diagonal terms tell us when errors can cancel.

Consider two identical input columns, a weight row `[0.49, 0.49]` and a fixed unit quantization step. Independent rounding gives `[0, 0]`. If we round the first weight to zero and move its residual into the second, we round 0.98 to 1. For input `[1, 1]` the error falls from 0.98 to 0.02. For `[1, −1]` the compensated result is worse. This simplified example shows why calibration coverage matters.

In a practical solver, accumulate a Gram matrix, add damping to its diagonal, and use a factorization to propagate error to remaining columns. A **128-column solver block** can contain **eight 16-weight NVFP4 scale groups**. Solver scheduling and numerical format are independent choices.

## A fair comparison starts with the same inputs

Imagine two calibration streams, each containing twelve rows. Stream A repeats one row twelve times. Stream B contains twelve distinct rows. With one repeated row, the Gram matrix has rank at most one regardless of how many copies you add. A larger sample count alone cannot guarantee coverage.

For a fair AWQ and GPTQ comparison, keep the calibration examples and their order fixed. Record how many distinct examples and valid tokens were observed, and check which expert paths were activated. Compare the same target set and activation policy with a disjoint holdout through the same loader. The [public model guide](../models/README.md) gives four ways to check a target set before collecting statistics.

**Try both on one layer.** The [three-bit comparison](../cases/extreme/README.md#run-one-method) keeps the grid and inputs fixed. Compare GPTQ with RTN at identical file sizes, then locate the extra AWQ scales in the [byte ledger](../cases/extreme/fields.csv).

**Now check a trained model.** On [Qwen3-0.6B](../cases/qwen3-0.6b/methods.md#where-the-local-objective-breaks-down), compare the local objective on 196 matrices with held-out perplexity. Predict which moves when every projection gets an equal vote.

[Next · Decode a floating-point nibble](07-nvfp4.md) · [Guide](../README.md)
