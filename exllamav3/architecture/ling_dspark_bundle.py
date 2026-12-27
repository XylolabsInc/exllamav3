import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LingDSparkBundle:
    metadata: dict
    shards: tuple[Path, ...]

    @classmethod
    def discover(cls, directory, target_config, publisher_dir=None):
        """A co-located companion, with metadata inline or in the publisher's config sidecar."""
        directory = Path(directory)
        if publisher_dir is not None:
            publisher_dir = Path(publisher_dir)
            metadata_file = publisher_dir / "config.json"
            shards = (publisher_dir / "draft_model.safetensors",)
            with metadata_file.open(encoding="utf-8") as f:
                source = json.load(f)
        else:
            shards = tuple(sorted(directory.glob("dspark.*.safetensors")))
            single = directory / "dspark.safetensors"
            if single.is_file():
                shards = (single, *shards)
            metadata_file = directory / "dspark.config.json"
            source = target_config
            if "dspark_config" not in source and metadata_file.is_file():
                with metadata_file.open(encoding="utf-8") as f:
                    source = json.load(f)
            elif ("dspark_config" not in source and not shards
                  and "dspark_bundle_version" not in source and "dspark_bundle_format" not in source):
                return None
            if not any(k in source for k in ("dspark_config", "dspark_bundle_version", "dspark_bundle_format")):
                raise FileNotFoundError(f"Missing Ling DSpark metadata in {directory / 'config.json'} or {metadata_file}")

        version = source.get("dspark_bundle_version")
        if type(version) is not int or version != 1:
            raise ValueError(f"Unsupported Ling DSpark bundle version {version!r}. Expected version 1.")
        fmt = source.get("dspark_bundle_format")
        if fmt != "namespaced_safetensors":
            raise ValueError(f"Unsupported Ling DSpark bundle format {fmt!r}. Expected namespaced_safetensors.")
        draft = source.get("dspark_config")
        if not isinstance(draft, dict) or draft.get("architectures") != ["LingV3ForCausalLMDSparkMLA"]:
            raise ValueError("Expected dspark_config for LingV3ForCausalLMDSparkMLA in the bundle config.")
        quant = draft.get("quantization_config")
        if quant is not None and (not isinstance(quant, dict) or quant.get("quant_method") != "exl3"
                                  or quant.get("bits") not in (4, 6, 8)):
            raise ValueError("Ling DSpark weights must use the published unquantized format or EXL3 at 4, 6 or 8 bpw.")
        if not shards or any(not path.is_file() for path in shards):
            expected = shards[0] if shards else directory / "dspark.*.safetensors"
            raise FileNotFoundError(f"Missing Ling DSpark weights: expected {expected}")
        index = directory / "model.safetensors.index.json"
        if publisher_dir is None and index.is_file():
            with index.open(encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
            actual = {path.name for path in shards}
            for key, name in weight_map.items():
                if key.startswith("dspark.") and name not in actual:
                    raise FileNotFoundError(f"Missing Ling DSpark shard {name} for {key} in {directory}")
        return cls({
            "dspark_bundle_format": fmt,
            "dspark_bundle_version": version,
            "dspark_config": draft,
        }, shards)

    def validate_namespace(self, stc):
        """Only the named draft shards may supply DSpark keys, each exactly once."""
        paths = {p.resolve() for p in self.shards}
        seen = set()
        for name, header in stc.file_headers.items():
            is_draft = Path(name).resolve() in paths
            for key in header:
                if key in ("__metadata__", "_header_offset"):
                    continue
                if key.startswith("dspark.") != is_draft:
                    raise ValueError(f"Ling DSpark tensor {key!r} in the wrong shard: {name}")
                if is_draft:
                    if key in seen:
                        raise ValueError(f"Duplicate Ling DSpark tensor {key!r} in {name}")
                    seen.add(key)
        if not seen:
            raise ValueError("Ling DSpark bundle contains no dspark.* tensors.")
