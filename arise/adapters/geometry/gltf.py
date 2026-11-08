"""Self-contained GLB container IO, retaining opaque chunks and binary payloads."""

from __future__ import annotations

import json
import struct
from pathlib import Path


def read_glb(source: Path):
    """Read one self-contained glTF 2 container, retaining opaque chunks verbatim."""
    source = Path(source)
    if source.suffix.lower() != ".glb" or not source.is_file():
        raise ValueError("source must be an existing self-contained .glb file")
    raw = source.read_bytes()
    if len(raw) < 20 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("invalid GLB 2 header or length")
    chunks, offset = [], 12
    while offset < len(raw):
        if offset + 8 > len(raw):
            raise ValueError("truncated GLB chunk header")
        size, kind = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if size % 4 or offset + size > len(raw):
            raise ValueError("invalid GLB chunk length")
        chunks.append((kind, raw[offset : offset + size]))
        offset += size
    if chunks[0][0] != b"JSON" or sum(k == b"JSON" for k, _ in chunks) != 1:
        raise ValueError("GLB requires a single initial JSON chunk")
    if sum(k == b"BIN\0" for k, _ in chunks) > 1:
        raise ValueError("GLB requires at most one binary chunk")
    document = json.loads(chunks[0][1])
    buffers = document.get("buffers", [])
    if (
        len(buffers) > 1
        or any("uri" in b for b in buffers)
        or any(
            "uri" in image and not image["uri"].startswith("data:")
            for image in document.get("images", [])
        )
    ):
        raise ValueError("GLB must embed its buffer and images; external resources unsupported")
    binary = next((v for k, v in chunks if k == b"BIN\0"), b"")
    if buffers and buffers[0]["byteLength"] > len(binary):
        raise ValueError("GLB buffer exceeds binary chunk")
    return document, chunks, binary


def write_glb(output: Path, document, chunks, binary):
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    result = [(b"JSON", encoded)]
    had_binary = False
    for kind, data in chunks[1:]:
        if kind == b"BIN\0":
            data, had_binary = binary, True
        result.append((kind, data))
    if binary and not had_binary:
        result.insert(1, (b"BIN\0", binary))
    body = b"".join(struct.pack("<I4s", len(data), kind) + data for kind, data in result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body)


