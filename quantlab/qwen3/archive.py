"""Build local Safetensors packages and restore them without a teacher checkpoint."""

import hashlib
import shutil
import subprocess
from importlib.metadata import version as installed

import torch

from ..audit import digest, read_json, require_same, write_json
from ..records import rows, write_rows
from . import TARGETS, VERSIONS, descriptor
from .inputs import CALIBRATION, FILES, calibration_starts, tokens
from .quantize import GROUP, decode, fit

EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
AUX = ("tokenizer.json", "tokenizer_config.json", "config.json")
WEIGHTS = "model.safetensors"


def tensor_digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


def deduplicate(weights):
    if not torch.equal(weights[HEAD], weights[EMBED]):
        raise ValueError("the output projection is not tied")
    return {k: t for k, t in weights.items() if k != HEAD}


def check_record(t, version, shape):
    n, k = shape
    scale_shape = {"V1": (1, 1), "V2": (n, 1)}.get(version, (n, k // GROUP))
    w8 = version in ("V1", "V2")
    expected = dict(
        codes=((n, k), torch.int8) if w8 else ((n, k // 2), torch.uint8),
        scales=(scale_shape, torch.bfloat16),
    )
    if version == "V5":
        expected["gain"] = ((k,), torch.bfloat16)
    if {name: (tuple(v.shape), v.dtype) for name, v in t.items()} != expected:
        raise ValueError("wrong fields, dimensions or dtypes")
    for key, v in t.items():
        if key == "codes":
            bad = v == -128 if w8 else ((v >> 4) == 0) | ((v & 15) == 0)
        else:
            bad = (v <= 0) | ~torch.isfinite(v)
        if bad.any():
            raise ValueError(f"invalid {key} in {version}")


def initialize():
    if torch.cuda.device_count() != 1:
        raise ValueError("select exactly one CUDA device")
    if (
        torch.__version__.split("+")[0] != "2.6.0"
        or torch.version.cuda != "12.4"
        or installed("transformers") != "4.51.3"
    ):
        raise ValueError("use the pinned Torch, CUDA build and Transformers versions")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_num_threads(1)


def environment():
    drivers = set(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).split()
    )
    if len(drivers) != 1:
        raise ValueError("ambiguous driver version")
    return torch.cuda.get_device_name(), drivers.pop()


def construct(folder, states):
    """Strict load, including every norm, then explicitly restore weight tying."""
    from transformers import AutoConfig, Qwen3ForCausalLM
    from transformers.modeling_utils import no_init_weights

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    if cfg.model_type != "qwen3" or not cfg.tie_word_embeddings:
        raise ValueError("unexpected configuration")
    cfg._attn_implementation = "sdpa"
    with no_init_weights():
        model = Qwen3ForCausalLM(cfg)
    model.load_state_dict({**states, HEAD: states[EMBED]}, strict=True, assign=True)
    model.tie_weights()
    model.eval().cuda()
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise ValueError("model lost its tied output weight")
    if any(t.dtype != torch.bfloat16 for t in model.parameters()):
        raise ValueError("expected BF16 weights")
    return model


def calibration(model, ids):
    """A single teacher pass. Q/K/V share one input and gate/up share another."""
    sources = {}
    sharing = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}
    for name in TARGETS:
        parent, leaf = name.rsplit(".", 1)
        sources[name] = parent + "." + sharing.get(leaf, leaf)
    saved = {name: [] for name in dict.fromkeys(sources.values())}
    hooks = []
    for name, items in saved.items():

        def collect(module, args, bucket=items):
            bucket.append(args[0].flatten(0, 1).detach().contiguous())

        hooks.append(model.get_submodule(name).register_forward_pre_hook(collect))
    try:
        for batch in ids.split(4):
            model.model(batch, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    bank = {key: torch.cat(views) for key, views in saved.items()}
    return {name: bank[key] for name, key in sources.items()}


def state_digest(states):
    h = hashlib.sha256()
    for name in sorted(states):
        h.update(name.encode("ascii"))
        h.update(bytes.fromhex(tensor_digest(states[name])))
    return h.hexdigest()


def restore(version, tensors):
    if version == "V0":
        return tensors
    weights = {k: v for k, v in tensors.items() if k.endswith(".weight")}
    if any(name + ".weight" in weights for name in TARGETS):
        raise ValueError("both a dense and a quantized copy were found")
    grouped = {name: {} for name in TARGETS}
    for key, t in tensors.items():
        if key not in weights:
            name, field = key.rsplit(".", 1)
            grouped[name][field] = t
    for name, record in grouped.items():
        check_record(record, version, TARGETS[name])
        weights[name + ".weight"] = decode(record)
    return weights


def probe(model, ids):
    return tensor_digest(model(ids[:1], use_cache=False, logits_to_keep=1).logits)


def save_package(folder, source, version, data):
    from safetensors.torch import save_file

    folder.mkdir()
    for file in AUX:
        shutil.copyfile(source / file, folder / file)
    write_json(folder / "format.json", descriptor(version))
    save_file(data, folder / WEIGHTS)
    return inventory(folder, version, data)


def inventory(folder, version, data):
    if set(p.name for p in folder.iterdir()) != {*AUX, "format.json", WEIGHTS} or any(
        not p.is_file() or p.is_symlink() for p in folder.iterdir()
    ):
        raise ValueError("unexpected package inventory")
    payload = sum(x.nbytes for x in data.values())
    size = (folder / WEIGHTS).stat().st_size
    return dict(
        version=version,
        payload_B=payload,
        header_B=size - payload,
        weights_B=size,
        package_B=sum(f.stat().st_size for f in folder.iterdir()),
    )


def verify_storage(folder, version, data, record):
    actual = inventory(folder, version, data)
    if {k: str(v) for k, v in actual.items()} != {k: str(v) for k, v in record.items()}:
        raise ValueError(f"size changed for {version}")


def read_package(folder, version):
    from safetensors.torch import load_file

    require_same(
        read_json(folder / "format.json"), descriptor(version), "package format"
    )
    for filename in AUX:
        if digest(folder / filename) != FILES["model/" + filename]:
            raise ValueError(f"changed component: {filename}")
    data = load_file(folder / WEIGHTS, device="cuda:0")
    ledger = rows(folder.parent / "storage.csv")
    if [r["version"] for r in ledger] != list(VERSIONS):
        raise ValueError("incomplete storage inventory")
    verify_storage(folder, version, data, ledger[VERSIONS.index(version)])
    return data


@torch.inference_mode()
def build(root, out):
    from safetensors.torch import load_file

    initialize()
    out.mkdir(parents=True, exist_ok=False)
    source = root / "model"
    # Start from the publisher's actual BF16 tensors. Never requantize a previous stage.
    original = deduplicate(load_file(source / WEIGHTS))
    teacher = construct(source, {k: t.cuda() for k, t in original.items()})
    found = {
        name: tuple(m.weight.shape)
        for name, m in teacher.named_modules()
        if isinstance(m, torch.nn.Linear) and name != "lm_head"
    }
    if found != TARGETS:
        raise ValueError("projection coverage differs from the pinned model")
    train = tokens(root, "train")
    ids = torch.stack(
        [train[i : i + CALIBRATION[1]] for i in calibration_starts(len(train))]
    ).cuda()
    x = calibration(teacher, ids)
    common = {
        k: v for k, v in original.items() if k.removesuffix(".weight") not in TARGETS
    }
    archives = {v: dict(common) for v in VERSIONS[1:]}
    rows = []
    for index, (name, shape) in enumerate(TARGETS.items()):
        w = teacher.get_submodule(name).weight
        if tuple(x[name].shape) != (ids.numel(), shape[1]):
            raise ValueError(f"incomplete calibration for {name}")
        variants = fit(w, x[name])
        for version, tensors in variants.items():
            for key, t in tensors.items():
                archives[version][name + "." + key] = t.cpu().contiguous()
        if (index + 1) % 7 == 0:
            print(f"Fit {index + 1} / {len(TARGETS)} projections", flush=True)
    del x, teacher
    # Compute independent pre-serialization fingerprints for V7 to check later.
    refs = {"calibration": tensor_digest(ids), "models": {}}
    for version in VERSIONS:
        data = original if version == "V0" else archives.pop(version)
        dense = restore(version, {k: t.cuda() for k, t in data.items()})
        model = construct(source, dense)
        refs["models"][version] = {
            "dense": state_digest(dense),
            "probe": probe(model, ids),
        }
        del model, dense
        row = save_package(out / version, source, version, data)
        rows.append(row)
        print(version, row["package_B"], "package bytes", flush=True)
    write_rows(out / "storage.csv", rows)
    write_json(out / "reference.json", refs)
