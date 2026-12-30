"""Batch-one eager inference, separate CUDA traces and graph-replayed linear operators."""

import gc
from time import perf_counter_ns

import torch
from torch.profiler import ProfilerActivity, profile

from ..audit import digest, read_json, require_same, save_manifest
from ..records import write_rows
from . import timings as t
from .archive import WEIGHTS, environment, initialize, tensor_digest
from .inputs import tokens
from .score import check_ids, reloaded


def prefill(model, prompt):
    return model(prompt, use_cache=True, logits_to_keep=1).past_key_values


def decode(model, pieces, cache):
    # Replay the ground truth, including the first token after the prompt.
    # Sampling the predictions would change the inputs of subsequent steps.
    for token in pieces:
        cache = model(
            token, past_key_values=cache, use_cache=True, logits_to_keep=1
        ).past_key_values
    return cache


def timed(fn, *args):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    end.record()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = perf_counter_ns()
    start.record()
    cache = fn(*args)
    end.record()
    end.synchronize()
    wall = perf_counter_ns() - before
    return cache, dict(
        wall_ns=wall,
        cuda_ns=round(start.elapsed_time(end) * 1e6),
        peak_B=torch.cuda.max_memory_allocated(),
    )


def inputs(ids, c):
    return ids[:, :c], ids[:, c : c + t.DECODE].split(1, dim=1)


def trial(model, ids, c):
    prompt, pieces = inputs(ids, c)
    cache, pp = timed(prefill, model, prompt)
    if type(cache).__name__ != "DynamicCache" or cache.get_seq_length() != c:
        raise ValueError("unexpected prompt cache")
    cache, tg = timed(decode, model, pieces, cache)
    if cache.get_seq_length() != c + t.DECODE:
        raise ValueError("wrong decode length")
    return pp, tg


def full_models(models, calib, ids):
    for block, order in enumerate(t.ORDERS):
        for slot, v in enumerate(order):
            model = reloaded(models, v, calib)
            gc.collect()
            torch.cuda.empty_cache()
            size = sum(a.nbytes for a in (*model.parameters(), *model.buffers()))
            if size != t.resident(v):
                raise ValueError("unexpected resident tensor bytes")
            for c in t.contexts(block):
                for _ in range(t.WARMUP):
                    trial(model, ids, c)
                for i in range(t.TRIALS):
                    pp, tg = trial(model, ids, c)
                    for phase, count, record in (
                        ("prefill", c, pp),
                        ("decode", t.DECODE, tg),
                    ):
                        yield dict(
                            block=block,
                            slot=slot,
                            version=v,
                            context=c,
                            trial=i,
                            phase=phase,
                            tokens=count,
                            model_B=size,
                            **record,
                        )
            del model
            print(
                f"Timed block {block + 1} / {len(t.ORDERS)}, slot {slot + 1}, {v}",
                flush=True,
            )


def observe(fn, *args):
    # Keep the raw trace in process. Only numeric counts and durations leave it.
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        cache = fn(*args)
        torch.cuda.synchronize()
    events = prof.events()

    def calls(name):
        return [e for e in events if e.name == name and "CPU" in str(e.device_type)]

    def duration(ops):
        return round(sum(e.device_time_total for e in ops) * 1000)

    dense = calls("aten::linear")
    packed = calls("aten::_weight_int4pack_mm")
    sdpa = calls("aten::scaled_dot_product_attention")
    device = [e for e in events if "CUDA" in str(e.device_type)]
    # The final linear invocation is the unquantized tied LM head.
    return cache, dict(
        linear_calls=len(dense),
        packed_calls=len(packed),
        tinygemm=sum("tinygemm_m16n8k16_chunk_kernel" in e.name for e in device),
        sdpa_calls=len(sdpa),
        cuda_events=len(device),
        projection_ns=duration(dense[:-1] + packed),
        head_ns=duration(dense[-1:]),
        attention_ns=duration(sdpa),
    )


def trace(models, calib, ids):
    for v in t.PATHS:
        model = reloaded(models, v, calib)
        for c in t.CONTEXTS:
            prompt, pieces = inputs(ids, c)
            decode(model, pieces[:1], prefill(model, prompt))
            cache, pp = observe(prefill, model, prompt)
            cache, tg = observe(decode, model, pieces[:1], cache)
            if cache.get_seq_length() != c + 1:
                raise ValueError("unexpected profile length")
            for p, stats in zip(t.PHASES, (pp, tg)):
                yield dict(version=v, context=c, phase=p, **stats)
            del cache
        del model


def capture(op, x, ref):
    # The caller uses a side stream. Warm up before capture, then keep the
    # captured output alive and verify it after replay against the same FP32 oracle.
    for _ in range(5):
        op(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(t.GRAPH_CALLS):
            result = op(x)
    graph.replay()
    delta = result.float() - ref
    relative = (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(ref)).item()
    if not 0 <= relative <= t.MAX_ERROR:
        raise ValueError(f"FP32 relative L2 check failed: {relative}")
    return (
        graph,
        result,
        dict(relative_l2=f"{relative:.9g}", max_abs=f"{delta.abs().max().item():.9g}"),
    )


def one_shape(dense, packed, m):
    x = torch.randn((m, dense.in_features), device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x.float(), dense.weight.float())
    captures = {"V6": capture(dense, x, ref), "V8": capture(packed, x, ref)}
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    end.record()
    end.synchronize()
    for i in range(t.GRAPH_TRIALS):
        for slot, v in enumerate(("V6", "V8") if i % 2 == 0 else ("V8", "V6")):
            graph, _, error = captures[v]
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            yield dict(
                version=v,
                trial=i,
                slot=slot,
                elapsed_ns=round(start.elapsed_time(end) * 1e6),
                **error,
            )


def sweep(models, calib):
    dense, packed = [reloaded(models, v, calib).model.layers[0] for v in ("V6", "V8")]
    torch.manual_seed(0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name in t.SHAPES_TO_TIME:
            for m in t.M:
                for row in one_shape(
                    dense.get_submodule(name), packed.get_submodule(name), m
                ):
                    yield dict(layer=name, m=m, **row)
    stream.synchronize()


def matched_inputs(root, models, quality, config):
    gpu, driver = environment()
    if (gpu, driver) != (config["gpu"], config["driver"]):
        raise ValueError("inference and quality environments differ")
    hashes = read_json(quality / "inputs.json")
    for v in ("V0", "V6"):
        require_same(
            digest(models / v / WEIGHTS), hashes["packages"][v], "timed weights"
        )
    calib = check_ids(root, models)
    ids = tokens(root, "test")
    if (
        tensor_digest(calib) != hashes["calibration"]
        or tensor_digest(ids) != hashes["test"]
    ):
        raise ValueError("test or calibration stream changed")
    return calib, ids[: max(t.CONTEXTS) + t.DECODE].cuda()[None, :]


@torch.inference_mode()
def benchmark(root, models, quality, out):
    initialize()
    config = t.protocol(quality)
    calib, ids = matched_inputs(root, models, quality, config)
    out.mkdir(parents=True, exist_ok=False)
    for file, run, verify in zip(
        t.EVIDENCE,
        (full_models, trace, sweep),
        (t.verify_times, t.verify_profiles, t.verify_micro),
    ):
        print(f"Collecting {file} ...", flush=True)
        samples = list(
            run(models, calib, ids) if run != sweep else sweep(models, calib)
        )
        verify(samples)
        write_rows(out / file, samples)
    save_manifest(out, config, t.EVIDENCE)
    print(t.render(*t.audit(out, quality)))
