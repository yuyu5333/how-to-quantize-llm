# Qwen3-0.6B · From BF16 to a running INT4 model

**Three checkpoints occupy exactly 549,867,745 bytes. Why does their perplexity range from 32.153 to 40.876?** Try predicting the effect of changing only the rounding rule, then look at the same weights running through two different kernels.

[Rebuild the models](#rebuild-the-models) · [Inspect the solvers](methods.md) · [Measure inference](performance.md) · [Back to the guide](../../README.md)

## Start with the evidence

These commands use only Python 3.9+ and the checked-in records. Run them at the repository root. They recompute the tables without downloading weights.

```bash
# Verify the fixed test stream fingerprint, coverage, bytes and reload records.
python3 -m quantlab.qwen3 audit

# Compare calibration residuals and held-out losses on matching projections and windows.
python3 -m quantlab.qwen3.layers

# Reconstruct the time, memory, profiler and isolated projection tables.
python3 -m quantlab.qwen3 performance
python3 -m quantlab.qwen3.dispatch
```

## Nine steps, seven packages

| Step | What changes | Comparison to make |
| --- | --- | --- |
| V0 | Original BF16, tied output weight stored once | Fix the denominator and the task before compressing anything. |
| V1 | INT8, one scale per projection | How much does a single outlier affect the other rows? |
| V2 | INT8, one scale per output row | Compare with V1 at the same code precision. |
| V3 | INT4, one scale for each 128 consecutive input weights per row | This changes both precision and grouping relative to V2. It is the common INT4 control. |
| V4 | V3 with calibration-based clipping | Change only the scale search. Keep the code range and group boundaries. |
| V5 | V4 plus a search over input-channel gains | Count the gains. Compare local calibration error with the test loss. |
| V6 | GPTQ with **V3's scales** and natural column order | Start from V3 again. Isolate error compensation at the same byte count. |
| V7 | Open all seven packages in a new process | Check decoded weights and a logits probe against their pre-save values. There is no eighth checkpoint. |
| V8 | Feed V6's codes to a CUDA weight-only INT4 operator | Change the execution path. Recalculate accuracy before measuring speed. |

Each solver starts from V0. V1–V6 decode to BF16 **before** the dense forward pass. V8 keeps the 196 projections packed during inference. V7 is a check on every package. The [method notes](methods.md) explain how each scale is chosen, stored and used.

## Results on the same 298,493 targets

| Path | Package B | NLL | Perplexity | Next-token hits | Agreement with V0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 | 1,203,568,370 | 3.35493 | 28.644 | 40.451% | 100.000% |
| V1 | 763,187,299 | 3.39148 | 29.710 | 40.116% | 87.618% |
| V2 | 763,875,624 | 3.35999 | 28.789 | 40.371% | 96.045% |
| V3 | 549,867,745 | 3.71055 | 40.876 | 35.716% | 67.368% |
| V4 | 549,867,745 | 3.48031 | 32.470 | 38.472% | 76.587% |
| V5 | 550,462,169 | 3.49421 | 32.924 | 38.518% | 78.769% |
| V6 | 549,867,745 | 3.47049 | 32.153 | 38.486% | 79.001% |
| V8 | 549,867,745 | 3.47043 | 32.151 | 38.499% | 79.002% |

**First, change just the scale granularity.** V2 adds 688,325 package bytes over V1 and recovers most of the gap to BF16. That observation applies to this checkpoint and test stream.

**Then hold storage fixed.** V3 and V6 have the same scales. Allowing each rounding error to affect the remaining columns [changes 20.55% of the codes](methods.md#count-the-changed-codes-in-the-reloaded-files) and lowers perplexity by about 8.72. V4 reaches 32.470 with a different scale search. V4 versus V6 compares two complete recipes, so the gap cannot be attributed to a single change.

**Keep the counterexample.** V5 agrees with V0 more often than V4 and has a slightly higher hit rate. Its perplexity is worse. Argmax ignores the probability assigned to the correct token when the winning token stays the same. [Follow the calibration and test errors](methods.md#where-the-local-objective-breaks-down).

**Recheck the kernel.** V8 and V6 differ on 6,218 top-1 choices even though the perplexities differ by only 0.002. Both agreement columns in the table use V0 as the reference. The direct V8 versus V6 count comes from `v6_agrees` in the [window ledger](quality/windows.csv).

### What counts as one prediction?

The frozen [Qwen3-0.6B checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) use the public [WikiText-2 raw splits](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). Join the text rows of each split in order with `"\n\n"`, retaining empty rows. Tokenize once per split without special tokens or a chat template.

- **Train** has 2,518,423 tokens. Take the centered 256 tokens of each of 32 equal intervals. These disjoint windows supply 8,192 BF16 teacher inputs per projection. The same activations feed V4–V6. V1–V3 use weights alone.
- **Test** has 299,078 tokens. Reset positions and context at every non-overlapping 512-token window. Feed the ground-truth prefix and predict each following token once. Use batches of four equal-length windows where possible, without padding. The final 70 tokens contribute 69 targets. That gives `584 × 511 + 69 = 298,493`.
- **Scoring** uses BF16 activations, SDPA and no KV reuse across windows. Compute cross-entropy from FP32 logits, sum losses in FP64 and divide by the total target count. NLL is in nats per target. Perplexity is `exp(NLL)`. Averaging window perplexities would give a different answer.
- **Hits** compare the top-1 prediction with the next token. **Agreement** compares it with V0 on the same prefix. Neither is a chat, reasoning or instruction-following score. Compare external numbers only with the same tokenizer, corpus processing and context policy.

### Follow every byte

The publisher file contains both embedding and output tensors. We check equality, remove one copy in **every** package and restore the tie. This leaves 596,049,920 unique parameters. Of these, the 28 layers contribute 196 quantized matrices with 440,401,920 weights. The embedding, shared output head and norms stay in BF16.

| V6 component | Bytes |
| --- | ---: |
| 440,401,920 four-bit codes | 220,200,960 |
| One BF16 scale per 128 weights | 6,881,280 |
| Remaining BF16 weights, counted once | 311,296,000 |
| Safetensors header including length | 56,184 |
| Tokenizer, tokenizer settings, model config and format descriptor | 11,433,321 |
| **Total** | **549,867,745** |

The [storage ledger](quality/storage.csv) counts each standalone model directory. It excludes the shared Python loader, libraries and experiment records. The files use a [course-specific loader](../../quantlab/qwen3/archive.py). They are not drop-in Transformers exports. V8 uses the V6 file on disk. Its kernel layout includes an additional BF16 zero offset per group in device memory. See [what stays resident](performance.md).

## Rebuild the models

The measured path used Linux x86-64, Python 3.12, one RTX 5880 Ada, driver 580.95.05, PyTorch 2.6.0 with CUDA 12.4 and Transformers 4.51.3. The native path uses private PyTorch operators, so keep the pinned build. Choose a free CUDA device and leave it idle apart from this run. The input files and seven local packages together need about 6.5 GB before the Python environment and caches.

```bash
# Run in one Bash session from the repository root. Use a fresh output directory.
mkdir -p outputs
python3.12 -m venv outputs/qwen-env
source outputs/qwen-env/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-qwen3.txt
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
run=outputs/qwen3

# Download six pinned public files. Existing files are checked, never overwritten.
python -m quantlab.qwen3.inputs "$run/inputs" --download
```

If the Hub is unreachable, rerun the download command with `--endpoint` and the HTTPS origin of a Hub mirror you trust. The revision and SHA-256 checks stay fixed. You can also put the four model files under `$run/inputs/model/` and rename the two raw Parquet files to `$run/inputs/wiki/train.parquet` and `$run/inputs/wiki/test.parquet`. [Exact names, revisions and checksums](../../quantlab/qwen3/inputs.py). The model is distributed under Apache-2.0 and the dataset under CC BY-SA 3.0. The repository contains aggregate measurements without weights or source text.

```bash
# Everything below reads local files. Each collecting command requires a new destination.
python -m quantlab.qwen3.inputs "$run/inputs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m unittest tests.test_qwen3 tests.test_qwen_perf

# Fit from the original BF16 model. A second Python process opens the packages.
python -m quantlab.qwen3 build --inputs "$run/inputs" --out "$run/models"
python -m quantlab.qwen3 score --inputs "$run/inputs" --models "$run/models" --out "$run/quality"
python -m quantlab.qwen3 audit "$run/quality"

# Recompute local errors from the loaded weights on the training windows.
python -m quantlab.qwen3.layers "$run/layers" --inputs "$run/inputs" --models "$run/models" --quality "$run/quality"

# Measure the same verified packages and replay the resulting records.
python -m quantlab.qwen3 benchmark --inputs "$run/inputs" --models "$run/models" --quality "$run/quality" --out "$run/performance"
python -m quantlab.qwen3 performance "$run/performance" --quality "$run/quality"

# Separate controls for a frozen prefix and the 16-to-17-row boundary.
python -m quantlab.qwen3.dispatch "$run/dispatch" --inputs "$run/inputs" --models "$run/models" --quality "$run/quality"
```

[Input fingerprints](quality/inputs.json) · [Reload checks](quality/reload.csv) · [Protocol and SHA-256 records](quality/manifest.json) · [What the audit can establish](../../README.md#how-to-audit-an-experiment)
