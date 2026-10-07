"""Prepare memory-mapped int32 caches without changing the supplied dataset."""

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "data/tokens.npz"
    destination = ROOT / "data/cache"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    stat = source.stat()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["source_size_bytes"] == stat.st_size
            and manifest["source_mtime_ns"] == stat.st_mtime_ns
            and all((destination / f"{name}-int32.npy").exists() for name in ("train", "val"))
        ):
            print(json.dumps({"status": "cache_exists", **manifest}, indent=2))
            return

    started = time.monotonic()
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    manifest = {
        "source": "data/tokens.npz",
        "source_size_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "source_sha256": digest.hexdigest(),
        "vocabulary_size": 50257,
        "arrays": {},
    }
    with zipfile.ZipFile(source) as archive:
        for name in ("train", "val"):
            temporary = destination / f"{name}-int32.npy.tmp"
            final = destination / f"{name}-int32.npy"
            with archive.open(f"{name}.npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY version: {version}")
                if len(shape) != 1 or dtype.hasobject or fortran:
                    raise ValueError("Expected a one-dimensional numeric token array")
                output = np.lib.format.open_memmap(
                    temporary, mode="w+", dtype=np.int32, shape=shape
                )
                minimum, maximum = 50257, -1
                chunk_tokens = 4 * 1024 * 1024
                for offset in range(0, shape[0], chunk_tokens):
                    count = min(chunk_tokens, shape[0] - offset)
                    raw = stream.read(count * dtype.itemsize)
                    if len(raw) != count * dtype.itemsize:
                        raise ValueError(f"Truncated {name} array")
                    values = np.frombuffer(raw, dtype=dtype)
                    minimum = min(minimum, int(values.min()))
                    maximum = max(maximum, int(values.max()))
                    if minimum < 0 or maximum >= 50257:
                        raise ValueError("Token ID outside the GPT-2 vocabulary")
                    output[offset:offset + count] = values
                output.flush()
                del output
            os.replace(temporary, final)
            manifest["arrays"][name] = {
                "path": str(final.relative_to(ROOT)),
                "shape": list(shape),
                "dtype": "int32",
                "minimum_token_id": minimum,
                "maximum_token_id": maximum,
                "size_bytes": final.stat().st_size,
            }
            print(f"Prepared {name}: {shape[0]:,} tokens", flush=True)
    manifest["preparation_seconds"] = time.monotonic() - started
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary_manifest, manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
