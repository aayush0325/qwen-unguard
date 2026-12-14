# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface-hub==2.4.0"]
# ///
"""Stage the pinned, public source model and verify each file against its Hub digest."""

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def verify(path, entry):
    size = path.stat().st_size
    if size != entry.size:
        raise ValueError(f"Wrong size: {entry.rfilename}")
    # Large files use SHA-256. Small files use Git's blob hash, including its header.
    if entry.lfs:
        expected = entry.lfs.sha256
        digest = hashlib.sha256()
    else:
        expected = entry.blob_id
        digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {entry.rfilename}")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="Skip weight shards")
    args = parser.parse_args()
    model = tomllib.loads((ROOT / "experiment.toml").read_text())["model"]
    source = dict(repo_id=model["id"], revision=model["revision"], token=False)
    info = HfApi().model_info(**source, files_metadata=True)
    if info.sha != model["revision"]:
        raise ValueError("Hub revision does not match experiment.toml")
    files = {f.rfilename: f for f in info.siblings}
    shards = {name for name in files if name.endswith(".safetensors")}
    selected = sorted(files.keys() - shards if args.metadata_only else files)
    dest = ROOT / "artifacts" / "base" / info.sha
    snapshot_download(**source, local_dir=dest, allow_patterns=selected)
    verified = {name: verify(dest / name, files[name]) for name in selected}
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    if not shards or set(index["weight_map"].values()) != shards:
        raise ValueError("Weight index and Hub shard list disagree")
    config = json.loads((dest / "config.json").read_text())
    print(json.dumps({
        "model": model["id"],
        "revision": info.sha,
        "verification": "metadata-only" if args.metadata_only else "full",
        "layers": config["num_hidden_layers"],
        "hidden_size": config["hidden_size"],
        "dtype": config["torch_dtype"],
        "indexed_tensor_bytes": index["metadata"]["total_size"],
        "expected_shard_bytes": sum(files[name].size for name in shards),
        "verified_shards": len(shards.intersection(verified)),
        "verified_files": verified,
    }, indent=2))


if __name__ == "__main__":
    main()
