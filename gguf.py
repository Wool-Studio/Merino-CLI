#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Merino Contributors
# See the LICENSE file for the full AGPL-3.0 text.
"""Merino GGUF tunnel: package the stack as a real GGUF v3 container.

A merino "model" is not weights \u2014 it is a routing manifest (tokenizer +
router + expert adapters). This module writes that manifest into a *valid*
GGUF v3 file (zero tensors, metadata-only) so merino-compatible apps can
discover and load the tunnel: LM Studio lists the file, `merino serve
--model-dir x.gguf` reads the embedded manifest, and requests are piped
into tokenizer \u2192 router \u2192 experts. `package_dropin_zip` bundles the gguf
with launchers and an LM Studio readme so a user can unzip it straight into
their models folder.

Privacy: the manifest is stored as an **encoded blob** (`merino.payload`),
not plaintext JSON. Casual inspection of the .gguf (strings, hex editor)
reveals only generic keys \u2014 model name, endpoint, base model, quant, and
the expert COUNT \u2014 never expert ids, names, registry paths, or router
locations. This is obfuscation, not cryptography: anyone with the CLI (which
holds the decoder) can read it, but LM Studio and similar apps see nothing.
"""
import base64
import json
import os
import struct
import zipfile
import zlib

# XOR key for the payload blob: hides plaintext JSON/paths from `strings`.
_OBF_KEY = b"merino-tunnel-v1"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF metadata value types (gguf-py / llama.cpp common.h)
T_UINT32 = 4
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_UINT64 = 10


def _key(k: str) -> bytes:
    kb = k.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb


def _value_str(v: str) -> bytes:
    vb = v.encode("utf-8")
    return struct.pack("<Q", len(vb)) + vb


def write_gguf(path: str, metadata: dict) -> None:
    """Write a metadata-only GGUF v3 file (zero tensors)."""
    kvs = []
    for k, v in metadata.items():
        if isinstance(v, bool):
            kvs.append(_key(k) + struct.pack("<I", T_BOOL) + struct.pack("<B", int(v)))
        elif isinstance(v, int):
            kvs.append(_key(k) + struct.pack("<I", T_UINT64) + struct.pack("<Q", int(v)))
        elif isinstance(v, float):
            kvs.append(_key(k) + struct.pack("<I", T_FLOAT32) + struct.pack("<f", float(v)))
        elif isinstance(v, str):
            kvs.append(_key(k) + struct.pack("<I", T_STRING) + _value_str(v))
        else:
            raise TypeError(f"unsupported metadata value for {k!r}: {type(v)}")
    body = (GGUF_MAGIC
            + struct.pack("<I", GGUF_VERSION)
            + struct.pack("<Q", 0)            # tensor_count
            + struct.pack("<Q", len(kvs)))    # metadata_kv_count
    body += b"".join(kvs)
    body += b"\x00" * ((-len(body)) % 32)     # 32-byte alignment tail
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(body)
    os.replace(tmp, path)


def read_gguf(path: str) -> dict:
    """Parse a metadata-only GGUF back into {version, tensor_count, metadata}."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file (bad magic)")
    version = struct.unpack_from("<I", data, 4)[0]
    tensor_count, kv_count = struct.unpack_from("<QQ", data, 8)
    if tensor_count:
        raise ValueError(f"{path}: tensor data not supported by merino reader")
    off = 24  # magic(4) + version(4) + tensor_count(8) + kv_count(8)
    meta = {}
    for _ in range(kv_count):
        klen = struct.unpack_from("<Q", data, off)[0]
        off += 8
        key = data[off:off + klen].decode("utf-8")
        off += klen
        typ = struct.unpack_from("<I", data, off)[0]
        off += 4
        if typ == T_STRING:
            vlen = struct.unpack_from("<Q", data, off)[0]
            off += 8
            val = data[off:off + vlen].decode("utf-8")
            off += vlen
        elif typ == T_UINT32:
            val = struct.unpack_from("<I", data, off)[0]
            off += 4
        elif typ == T_UINT64:
            val = struct.unpack_from("<Q", data, off)[0]
            off += 8
        elif typ == T_BOOL:
            val = bool(data[off])
            off += 1
        elif typ == T_FLOAT32:
            val = struct.unpack_from("<f", data, off)[0]
            off += 4
        else:
            raise ValueError(f"{path}: unsupported GGUF type {typ} for key {key!r}")
        meta[key] = val
    return {"version": version, "tensor_count": tensor_count, "metadata": meta}


# ---------------------------------------------------------------- tunnel ---

TUNNEL_FORMAT = "merino-tunnel"
TUNNEL_VERSION = 2


def _xor(data: bytes) -> bytes:
    klen = len(_OBF_KEY)
    return bytes(b ^ _OBF_KEY[i % klen] for i, b in enumerate(data))


def _encode_manifest(manifest: dict) -> str:
    raw = _xor(json.dumps(manifest, sort_keys=True).encode("utf-8"))
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _decode_manifest(blob: str) -> dict:
    # encode was: xor -> compress -> b64, so decode is: b64 -> decompress -> xor
    return json.loads(_xor(zlib.decompress(base64.b64decode(blob))).decode("utf-8"))


def write_tunnel(path: str, manifest: dict, endpoint: str = "http://localhost:8899/v1") -> dict:
    """Write a merino tunnel GGUF embedding `manifest` as an encoded blob.

    Only generic metadata is exposed in plaintext; expert ids/names, registry
    and router paths live inside the encoded `merino.payload`.
    """
    meta = {
        "general.architecture": "merino-moe",
        "general.name": manifest.get("name", "merino-moe"),
        "merino.format": TUNNEL_FORMAT,
        "merino.tunnel_version": TUNNEL_VERSION,
        "merino.endpoint": endpoint,
        "merino.base_model": manifest.get("base_model", ""),
        "merino.quant": manifest.get("quant", "int4"),
        "merino.max_experts": int(manifest.get("max_experts", 4) or 4),
        "merino.experts": len(manifest.get("retained_experts", [])),
        "merino.payload": _encode_manifest(manifest),
    }
    write_gguf(path, meta)
    return meta


def manifest_from_gguf(path: str) -> dict:
    """Read the embedded merino manifest out of a tunnel GGUF."""
    info = read_gguf(path)
    meta = info["metadata"]
    if meta.get("merino.format") != TUNNEL_FORMAT:
        raise ValueError(f"{path}: not a merino tunnel (format={meta.get('merino.format')!r})")
    if "merino.payload" in meta:
        return _decode_manifest(meta["merino.payload"])
    # legacy v1 tunnels stored the manifest as plaintext JSON
    if "merino.manifest" in meta:
        return json.loads(meta["merino.manifest"])
    raise ValueError(f"{path}: tunnel has no embedded manifest")


# --------------------------------------------------- manifest / stats / build ---

def compute_stats(work_dir: str) -> dict:
    """Scan a runs/ tree and summarise what's actually there.

    Goes into the tunnel manifest so the exported model carries live numbers
    (retained/dropped experts, router + student state, data volume).
    """
    stats = {"scanned_experts": 0, "retained": 0, "dropped": 0,
             "router_trained": False, "student_trained": False,
             "data_files": 0, "work_dir_exists": os.path.isdir(work_dir)}
    if not stats["work_dir_exists"]:
        return stats
    for entry in sorted(os.listdir(work_dir)):
        d = os.path.join(work_dir, entry)
        mp = os.path.join(d, "metrics.json")
        if entry in ("router", "tune", "data", "_feedback.jsonl") or not os.path.isdir(d):
            continue
        if os.path.exists(mp):
            try:
                with open(mp, encoding="utf-8") as fh:
                    m = json.load(fh)
            except Exception:
                continue
            stats["scanned_experts"] += 1
            if m.get("retain"):
                stats["retained"] += 1
            else:
                stats["dropped"] += 1
    stats["router_trained"] = os.path.isdir(
        os.path.join(work_dir, "router", "adapters"))
    stats["student_trained"] = os.path.isdir(
        os.path.join(work_dir, "tune", "student", "adapters"))
    data_dir = os.path.join(work_dir, "data")
    if os.path.isdir(data_dir):
        stats["data_files"] = sum(1 for f in os.listdir(data_dir) if f.endswith(".jsonl"))
    return stats


def build_manifest(name: str, registry: str, work_dir: str,
                   base_model: str = None, quant: str = "int4") -> dict:
    """Build the virtual-model manifest from the registry + runs/ state.

    Shared by `merino export`, `merino gguf`, and the automatic post-train
    export in `merino train`. Retention comes from per-expert metrics.json;
    router/max-experts overrides come from the saved config (config menu).
    """
    import ux
    from registry_parser import Registry

    reg_path = registry if os.path.exists(registry) else \
        (os.path.join(os.path.dirname(os.path.abspath(__file__)), "merino_experts.json")
         if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "merino_experts.json")) else registry)
    reg = Registry.load(reg_path)

    retained = []
    for e in reg.experts:
        mp = os.path.join(work_dir, e.slug, "metrics.json")
        if os.path.exists(mp):
            try:
                with open(mp, encoding="utf-8") as fh:
                    if json.load(fh).get("retain"):
                        retained.append(e.id)
            except Exception:
                pass

    cfg = ux.load_config()
    if not base_model:
        base_model = cfg.get("student_model") or cfg.get("teacher_model") \
            or "Qwen/Qwen4-35B-A3B"
    router_dir = cfg.get("router_dir") or os.path.join(os.path.abspath(work_dir), "router")

    return {
        "format": "merino-virtual-model", "version": 1,
        "name": name,
        "base_model": base_model,
        "tokenizer": base_model,
        "quant": quant,
        "registry": os.path.abspath(reg_path),
        "work_dir": os.path.abspath(work_dir),
        "router_dir": router_dir,
        "student_dir": os.path.join(os.path.abspath(work_dir), "tune", "student"),
        "retained_experts": retained,
        "max_experts": int(cfg.get("max_experts", 4) or 4),
        "stats": compute_stats(work_dir),
    }


def build_tunnel(registry: str, work_dir: str, name: str = "merino-moe",
                 quant: str = "int4", base_model: str = None,
                 endpoint: str = "http://localhost:8899/v1",
                 out_dir: str = ".", max_experts: int = 0,
                 with_zip: bool = True) -> tuple:
    """Manifest -> tunnel .gguf (+ drop-in zip). Returns (gguf_path, manifest)."""
    manifest = build_manifest(name, registry, work_dir, base_model, quant)
    if max_experts:
        manifest["max_experts"] = int(max_experts)
    os.makedirs(out_dir, exist_ok=True)
    gguf_path = os.path.join(out_dir, f"{name}.gguf")
    write_tunnel(gguf_path, manifest, endpoint=endpoint)
    if with_zip:
        package_dropin_zip(os.path.join(out_dir, f"{name}-gguf.zip"),
                           gguf_path, manifest, endpoint=endpoint)
    return gguf_path, manifest


# ------------------------------------------------------- drop-in package ---

def package_dropin_zip(zip_path: str, gguf_path: str, manifest: dict,
                       endpoint: str = "http://localhost:8899/v1") -> list:
    """Bundle the tunnel gguf with launchers + readme into a drop-in zip."""
    name = manifest.get("name", "merino-moe")
    gguf_base = os.path.basename(gguf_path)
    sh = (
        "#!/usr/bin/env bash\n"
        "# Starts the merino tunnel: app requests are piped into\n"
        "# tokenizer -> router -> experts and answered as one model.\n"
        "cd \"$(dirname \"$0\")\" || exit 1\n"
        "exec merino serve --model-dir \"$PWD/" + gguf_base + "\" --port \"${MERINO_PORT:-8899}\"\n"
    )
    bat = (
        "@echo off\r\n"
        "rem Starts the merino tunnel for this model.\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if \"%MERINO_PORT%\"==\"\" set MERINO_PORT=8899\r\n"
        f"merino serve --model-dir \"%CD%\\{gguf_base}\" --port %MERINO_PORT%\r\n"
        "pause\r\n"
    )
    readme = f"""# {name} \u2014 merino tunnel model

This `.gguf` is a **tunnel container**, not raw weights. The model itself is a
routing manifest: tokenizer + trained MoE router + {len(manifest.get('retained_experts', []))} expert
adapters (base: `{manifest.get('base_model', '?')}`, {manifest.get('quant', 'int4')}). The manifest
is embedded in the GGUF metadata as an encoded blob \u2014 expert identities,
registry paths, and router locations are **not** exposed in the file.

## Drop it into LM Studio

1. Unzip this archive anywhere, e.g. `~/.lmstudio/models/<you>/`.
2. Keep the folder together (the gguf + this readme + the launchers).
3. Start the tunnel: `./start-tunnel.sh` (macOS/Linux) or `start-tunnel.bat`
   (Windows). It runs `merino serve --model-dir {gguf_base}` on port
   ${{MERINO_PORT:-8899}}.
4. Point any OpenAI-compatible app at `http://localhost:8899/v1`
   (model id: `{name}`).

## Serve manually

```
merino serve --model-dir {gguf_base} --port 8899
```

Max experts activated per query: {manifest.get('max_experts', 4)} (change it via `merino config`).
"""
    def _zi(filename, data: bytes, executable=False):
        zi = zipfile.ZipInfo(filename, date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = ((0o755 if executable else 0o644) << 16) | 0x10
        return zi

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        with open(gguf_path, "rb") as fh:
            z.writestr(_zi(gguf_base, b""), fh.read())
        # NOTE: no plaintext manifest in the zip — expert ids/paths stay hidden
        # inside the encoded gguf blob only
        z.writestr(_zi("start-tunnel.sh", b"", True), sh.encode())
        z.writestr(_zi("start-tunnel.bat", b""), bat.encode())
        z.writestr(_zi("README-LMSTUDIO.md", b""), readme.encode())
        return [i.filename for i in z.infolist()]
