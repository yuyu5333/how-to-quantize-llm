# Can two-bit codes take more space than three-bit weights?

Start with 65,536 weights. Two bits per weight gives 16,384 bytes. Add 66 bytes for signs and a scale. Each group of eight weights outside the [E8 core](methods.md#e8-projection-and-exceptions) needs a 20-byte record. How many of these exceptions fit in the 25,600-byte three-bit budget?

```bash
# Standard library. Change the count and keep every other field fixed.
python3 -m quantlab.extreme --escapes 457 458
```

The payload is `16,450 + 20 × n` bytes. At 457 exceptions it is **25,590 B**, ten bytes under budget. At 458 it is **25,610 B**, ten over. Both counts are hypothetical. The three runs after training produced **781, 808 and 795** exceptions. Compare payload with payload here. The 25,744-byte RTN3 file also includes a header.

![Two-bit indices, codebook and scale bytes, and the cost of sparse E8 records compared with three-bit rounding](storage.svg)

[Try one method](#run-one-method) · [Compare the measured files](#read-the-results) · [Equations and simplifications](methods.md) · [Individual runs](metrics.csv) · [Bytes by field](fields.csv)

## Run one method

From the repository root, start with the standard library. This decodes five trits per byte, checks the archived ledger, regenerates the table and chart in memory, and compares them to this page. It does not fit any weights.

```bash
python3 -m quantlab.extreme --check
```

To **fit, pack, save and reload** each method, use the tested Python 3.12 stack. These small CPU experiments use synthetic data. Once the dependencies are installed they need no network, model download or GPU.

```bash
python3.12 -m venv outputs/lowbit-env
source outputs/lowbit-env/bin/activate
python -m pip install -r requirements-extreme.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Start with one seed. The three-bit reference is included automatically.
python -m quantlab.extreme --run gptq --seed 11 --check
```

Use any command below in the same environment. Each command includes BF16, three- and two-bit round-to-nearest (RTN) and one-bit sign controls. Without `--out` the files live in a temporary directory through reload. Defaults are seeds **11, 23 and 37**.

| Experiment | Command | Change to isolate |
| --- | --- | --- |
| [GPTQ](methods.md#three-bit-scalar-grids) | `python -m quantlab.extreme --run gptq --check` | Compensate remaining columns on the RTN grid |
| [AWQ](methods.md#three-bit-scalar-grids) | `python -m quantlab.extreme --run awq --check` | Search and store input-channel scales |
| [AQLM](methods.md#additive-codebooks) | `python -m quantlab.extreme --run aqlm --check` | Add two learned vectors per group |
| [QuIP#](methods.md#quip-and-e8p) | `python -m quantlab.extreme --run quip --check` | Mix coordinates and select from E8P |
| [E8-QAT](methods.md#e8-projection-and-exceptions) | `python -m quantlab.extreme --run e8 --check` | Compare the finite initial grid with unrestricted projection after updates |
| [BitNet b1.58](methods.md#ternary-training) | `python -m quantlab.extreme --run bitnet --check` | Train a ternary linear student on synthetic targets |
| [QTEA](methods.md#sparse-ternary-correction) | `python -m quantlab.extreme --run qtea --check` | Preserve the ternary base and add one residual per four rows of selected columns |
| [BWLA](methods.md#binary-weights-and-activations) | `python -m quantlab.extreme --run bwla --check` | Compare a rotation alone with a low-rank correction, then quantize activations |
| [NanoQuant](methods.md#less-than-one-bit-per-original-weight) | `python -m quantlab.extreme --run nanoquant --check` | Pack two binary factors with FP16 scale vectors |
| [ShamAN-Q](methods.md#less-than-one-bit-per-original-weight) | `python -m quantlab.extreme --run shaman --check` | Switch to dense two-sided curvature at the same rank |

These are **layer-level experiments** implementing selected mechanisms from the papers. The code uses local encodings and short optimization schedules. It does not run the authors’ full training pipelines, reproduce paper benchmarks or export model checkpoints suitable for an inference engine.

## Repeat the entire comparison

```bash
# Use a new directory. This writes 54 small Safetensors files and two CSVs.
python -m quantlab.extreme --run all --out outputs/extreme --check
# A separate interpreter starts with no quantizer state.
python -m quantlab.extreme.verify outputs/extreme
```

The verification step compares the byte ledger and errors against new measurements from the files. A missing projection or a changed field size fails the check. The method name in each filename selects the [decoder](../../quantlab/extreme/experiment.py). Keep the files with their names and the CSVs. The reference comparison checks byte counts and escape counts exactly, and tolerates an absolute difference of 0.0005 in each error ratio (0.05 percentage points). A different numerical stack can change discrete assignments, especially the E8 escape count. If the check fails, keep both CSVs and inspect the affected seeds.

For a new random sample, leave off `--check` and supply a different nonnegative seed.

```bash
python -m quantlab.extreme --run shaman --seed 101
```

Optional CUDA cross-check on Linux with a compatible driver, in the same environment as the CPU run. Choose an available GPU. The recorded check used one RTX 5880 Ada.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
CUDA_VISIBLE_DEVICES=0 python -m quantlab.extreme.verify outputs/extreme --cuda
```

The CUDA check repeats the held-out matrix products in FP64 after CPU decoding and activation simulation. Its absolute error tolerance against each saved ratio is 0.0000001. It measures numerical agreement. For native packed inference timings, use the [separate llama.cpp benchmark](../gguf/README.md#does-a-smaller-file-decode-faster).

## Read the results

Each row uses the same **256 × 256** teacher and input streams within a seed. Calibration uses 512 vectors. The 128 held-out vectors never enter fitting. The [generator](../../quantlab/extreme/experiment.py) rounds the Gaussian teacher and inputs to BF16. It adds correlation between neighboring channels and triples the amplitude of every sixteenth channel. A separate synthetic target supplies output gradients for the curvature experiments.

- **Codes B** counts packed codes or binary signs. **Side B** covers all other tensors, including scales, learned tables, rotations, masks and residuals. **Payload bpw** is `8 × (codes + side) / 65,536`. **File B** also includes the Safetensors header. The reference stores the exact BF16 bit patterns in a uint16 array. Fixed mathematical tables generated by the decoder cost no file bytes. Their runtime memory and setup cost are outside this measurement.
- **Weight** is the relative Frobenius error of the effective matrix. **Calib.** and **Held out** are relative output errors, `‖Ŷ − Y‖F / ‖Y‖F`, on the two splits. The common reference is the BF16-rounded input times the transpose of the BF16-rounded teacher, evaluated in FP64. **Held out** uses the same inputs without further activation quantization.
- **A8** and **A6** change only the candidate's held-out activations. Each input vector gets its own absmax scale, nearest-even rounding and a symmetric signed grid of ±127 or ±31. BWLA applies this step after the rotation. The reference remains unchanged. No transient activation bytes enter the file columns.
- Errors are the unweighted means of **three per-seed ratios**. Ranges show the minimum and maximum bytes or bpw when they differ across seeds. Smaller errors mean closer reconstruction of this projection. Measuring task accuracy or perplexity would require a trained model and evaluation data.

| Run | Codes B | Side B | Payload bpw | File B | Weight | Calib. | Held out | A8 | A6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 | 131,072 | 0 | 16.0000 | 131,152 | 0.000% | 0.000% | 0.000% | 1.149% | 4.691% |
| rtn3 | 24,576 | 1,024 | 3.1250 | 25,744 | 23.465% | 23.549% | 23.600% | 23.629% | 24.107% |
| rtn2 | 16,384 | 1,024 | 2.1250 | 17,552 | 55.226% | 55.290% | 55.211% | 55.226% | 55.488% |
| binary | 8,192 | 512 | 1.0625 | 8,840 | 60.159% | 60.272% | 60.214% | 60.224% | 60.340% |
| gptq3 | 24,576 | 1,024 | 3.1250 | 25,744 | 30.477% | 19.128% | 25.690% | 25.720% | 26.184% |
| awq3 | 24,576 | 1,536 | 3.1875 | 26,320 | 24.040% | 22.696% | 22.758% | 22.790% | 23.292% |
| aqlm | 16,384 | 8,192 | 3.0000 | 24,728 | 36.663% | 23.919% | 29.687% | 29.702% | 30.024% |
| quip | 16,384 | 66 | 2.0081 | 16,722 | 38.915% | 24.843% | 32.030% | 32.057% | 32.390% |
| e8-initial | 16,384 | 66 | 2.0081 | 16,850 | 38.634% | 24.884% | 31.808% | 31.828% | 32.170% |
| e8-ste | 16,384 | 15,686–16,226 | 3.9148–3.9807 | 32,486–33,026 | 38.757% | 36.351% | 37.990% | 38.009% | 38.313% |
| bitnet-initial | 13,312 | 2 | 1.6252 | 13,450 | 119.788% | 119.726% | 119.413% | 119.414% | 119.458% |
| bitnet-ste | 13,312 | 2 | 1.6252 | 13,450 | 62.773% | 60.136% | 60.280% | 60.291% | 60.469% |
| qtea-base | 13,312 | 2,560 | 1.9375 | 16,144 | 49.382% | 37.369% | 44.318% | 44.327% | 44.532% |
| qtea | 13,312 | 3,632 | 2.0684 | 17,424 | 48.747% | 35.651% | 41.553% | 41.562% | 41.786% |
| bwla-rotation | 8,192 | 2,048 | 1.2500 | 10,576 | 59.756% | 59.760% | 59.811% | 59.814% | 59.857% |
| bwla | 8,192 | 4,096 | 1.5000 | 12,752 | 58.547% | 58.576% | 58.387% | 58.391% | 58.438% |
| nanoquant | 4,096 | 1,024 | 0.6250 | 5,400 | 83.325% | 74.699% | 74.766% | 74.774% | 74.805% |
| shaman | 4,096 | 1,024 | 0.6250 | 5,400 | 88.376% | 76.410% | 79.662% | 79.670% | 79.720% |

## Four comparisons to try

1. **Same bytes, different split.** RTN3 and GPTQ3 occupy 25,744 file bytes each. GPTQ lowers calibration error from 23.549% to 19.128% here, while held-out error rises from 23.600% to 25.690%. This reversal occurs in [all three seeds](metrics.csv). A better fit on calibration inputs can generalize poorly.
2. **Same two-bit indices, different bills.** AQLM adds two 256 × 8 FP16 codebooks. QuIP# regenerates its fixed grid in the decoder. E8 after the straight-through updates stores 781, 808 and 795 exceptions. On this small layer the extra records outweigh the saving over RTN3. The updates also increased error. This is a failure case for this local schedule.
3. **Same ternary base, extra corrections.** QTEA adds 1,072 payload bytes. Held-out error falls from 44.318% to 41.553%. Compare those two rows, then inspect the [bitmap and residual costs](methods.md#sparse-ternary-correction). The nominal ternary label leaves out both scales and corrections.
4. **Same rank, different geometry.** NanoQuant and ShamAN-Q each store 5,120 payload bytes. Both discard substantial signal in this random dense matrix. The denser curvature estimate did worse here. One layer and three seeds cannot rank full-model methods.

[Implementation notes](methods.md) · [Research guide](../../research/README.md#extreme-low-bit-quantization) · [Return to the course](../../README.md)
