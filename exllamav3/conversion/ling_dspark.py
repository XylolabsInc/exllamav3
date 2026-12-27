"""Compile a namespaced companion without opening the target shards for writing."""
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

from ..loader import SafetensorsCollection
from ..loader.safetensors_alt import save_file
from ..version import __version__


def check_mtp_bits(bits):
    if bits not in (4, 6, 8, 16):
        raise ValueError("Ling DSpark requires --mtp_bits 4, 6, 8 or 16.")


def _read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def check_destination(directory):
    directory = Path(directory)
    config = _read_json(directory / "config.json")
    if (config.get("quantization_config") or {}).get("quant_method") != "exl3":
        raise ValueError(f"Expected a compiled EXL3 target at {directory}.")
    if "dspark_config" in config or any(directory.glob("dspark.*")):
        raise FileExistsError(f"Ling DSpark files or metadata already exist at {directory}.")
    return config


def _group_shards(keys, sizes, max_bytes):
    shard, used = [], 0
    for key in keys:
        size = sizes[key]
        if shard and used + size > max_bytes:
            yield shard
            shard, used = [], 0
        shard.append(key)
        used += size
    if shard:
        yield shard


def _draft_tensors(draft, converted, bits):
    source = draft.config.stc
    if bits == 16:
        return {key: source for key in draft.source_shapes}
    # EXL3 contributes signs, trellis and an optional codebook marker per eligible linear.
    # Everything else is taken verbatim from the publisher's checkpoint.
    required = {key.removesuffix(".weight") for key in draft.quantizable_keys}
    suffixes = defaultdict(set)
    for key in converted.tensor_file_map:
        prefix, suffix = key.rsplit(".", 1)
        if prefix not in required or suffix not in {"trellis", "su", "suh", "sv", "svh", "mcg", "mul1"}:
            raise ValueError(f"Unexpected converted Ling DSpark tensor {key}.")
        suffixes[prefix].add(suffix)
    for prefix in sorted(required):
        keys = suffixes[prefix]
        if "trellis" not in keys or not keys & {"su", "suh"} or not keys & {"sv", "svh"}:
            raise ValueError(f"Incomplete EXL3 conversion of {prefix}.")
        shape = converted.get_tensor_meta(f"{prefix}.trellis")[f"{prefix}.trellis"]["shape"]
        if shape[-1] != 16 * bits:
            raise ValueError(f"Converted {prefix} is not stored at {bits} bpw.")
    return {**{key: source for key in draft.source_shapes if key not in draft.quantizable_keys},
            **dict.fromkeys(converted.tensor_file_map, converted)}


def _target_index(directory, target_stc):
    filename = directory / "model.safetensors.index.json"
    index = _read_json(filename) if filename.is_file() else {}
    actual = {key: Path(file).name for key, file in target_stc.tensor_file_map.items()}
    if not actual:
        raise ValueError(f"No target weights found at {directory}.")
    weight_map = index.setdefault("weight_map", {})
    for key, name in weight_map.items():
        if actual.get(key) != name:
            raise ValueError(f"Target index disagrees with the shards for {key}.")
    weight_map.update(actual)
    index.setdefault("metadata", {})["total_size"] = sum(target_stc.get_tensor_size(key) for key in actual)
    return index


def _write_draft(stage, sources, bits, max_bytes):
    sizes = {key: stc.get_tensor_size(key) for key, stc in sources.items()}
    by_shard, storage = {}, {}
    plan = list(_group_shards(sorted(sources), sizes, max_bytes))
    for i, keys in enumerate(plan):
        name = "dspark.safetensors" if len(plan) == 1 else f"dspark.model-{i + 1:05}-of-{len(plan):05}.safetensors"
        tensors = {}
        for key in keys:
            stc = sources[key]
            tensors[key] = stc.get_tensor(key, torch.device("cpu"), allow_bf16=True).contiguous()
            prefix, suffix = key.rsplit(".", 1)
            info = storage.setdefault(prefix, {"stored_tensors": {}})
            info["stored_tensors"].update(stc.get_tensor_meta(key))
            if suffix == "trellis":
                info.update(quant_format="exl3", bits_per_weight=bits)
            elif suffix in ("mcg", "mul1"):
                info[f"{suffix}_multiplier"] = tensors[key].view(torch.uint32).item()
            by_shard[key] = name
        print(f" -- Writing {name}")
        save_file(tensors, str(stage / name))
        del tensors
    return by_shard, sum(sizes.values()), storage


def _publish(stage, directory, shards, manifests):
    """Stage all metadata first and publish config.json last as the discovery marker."""
    originals = {}
    for name, content in manifests.items():
        path = directory / name
        if path.exists():
            backup = stage / f"old-{name}"
            backup.write_bytes(path.read_bytes())
            originals[name] = backup
        (stage / name).write_text(json.dumps(content, indent=4) + "\n", encoding="utf-8")

    linked, replaced = [], []
    try:
        for name in sorted(shards):
            path = directory / name
            os.link(stage / name, path)  # Same filesystem, and fails if the destination exists.
            linked.append(path)
        for name in manifests:
            os.replace(stage / name, directory / name)
            replaced.append(name)
    except BaseException:
        for name in reversed(replaced):
            if name in originals:
                os.replace(originals[name], directory / name)
            else:
                (directory / name).unlink()
        for path in linked:
            path.unlink()
        raise


def install_draft(args, draft, converted_directory=None):
    """Append DSpark shards and merge only their entries into the target manifests."""
    check_mtp_bits(args["mtp_bits"])
    bits = int(args["mtp_bits"])
    directory = Path(args["out_dir"])
    config = check_destination(directory)
    target_stc = SafetensorsCollection(str(directory), load_method="python")
    converted = None if bits == 16 else SafetensorsCollection(str(converted_directory), load_method="python")
    sources = _draft_tensors(draft, converted, bits)
    index = _target_index(directory, target_stc)
    qpath = directory / "quantization_config.json"
    qmanifest = _read_json(qpath) if qpath.is_file() else dict(config["quantization_config"])
    codebook = args.get("codebook", "mul1")
    metadata = dict(draft.config.dspark_bundle.metadata)
    metadata["dspark_config"] = dict(metadata["dspark_config"])
    metadata["dspark_config"]["quantization_config"] = (
        None if bits == 16 else {"quant_method": "exl3", "version": __version__, "bits": bits, "codebook": codebook}
    )

    # Work on the same filesystem so shard publication and each manifest replacement are atomic.
    lock = directory / "dspark-install.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f"A Ling DSpark install is already staged at {directory}.") from exc
    try:
        check_destination(directory)
        with tempfile.TemporaryDirectory(prefix="dspark-", dir=directory) as staging:
            stage = Path(staging)
            weight_map, total, storage = _write_draft(stage, sources, bits, args["shard_size"] * 1024**2)
            index["weight_map"].update(weight_map)
            index["metadata"]["total_size"] += total
            qmanifest["mtp_bits"] = bits
            qmanifest.setdefault("tensor_storage", {}).update(storage)
            config["quantization_config"]["mtp_bits"] = bits
            config.update(metadata)
            _publish(stage, directory, set(weight_map.values()), {
                "model.safetensors.index.json": index,
                "quantization_config.json": qmanifest,
                "config.json": config,
            })
    finally:
        lock.rmdir()
        for stc in set(sources.values()):
            stc.close()
    print(f" -- Installed Ling DSpark at {directory}")
