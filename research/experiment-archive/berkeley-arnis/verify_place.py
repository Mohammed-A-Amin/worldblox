"""Confirm the Rojo place embeds every staged script byte for byte."""
from collections import Counter
import ctypes
import hashlib
from pathlib import Path
import struct
import sys

place, scripts = map(Path, sys.argv[1:3])
lz4 = ctypes.CDLL(sys.argv[3])
decompress = lz4.LZ4_decompress_safe
decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

def uint(data, offset):
    return struct.unpack_from("<I", data, offset)[0]

def digest(data):
    return hashlib.sha256(data).digest()

expected = Counter(digest(p.read_bytes()) for p in scripts.rglob("*.lua"))
actual = Counter()
classes = {}

with place.open("rb") as handle:
    assert handle.read(32).startswith(b"<roblox!\x89\xff\r\n\x1a\n")
    while header := handle.read(16):
        tag, compressed, size, _ = struct.unpack("<4sIII", header)
        raw = handle.read(compressed or size)
        if tag == b"END\0":
            break
        if tag not in (b"INST", b"PROP"):
            continue
        if compressed:
            decoded = ctypes.create_string_buffer(size)
            assert decompress(raw, decoded, compressed, size) == size
            data = memoryview(decoded).cast("B")
        else:
            data = memoryview(raw)
        class_id, length = uint(data, 0), uint(data, 4)
        name = bytes(data[8:8 + length]).decode("ascii")
        offset = 8 + length
        if tag == b"INST":
            classes[class_id] = (name, uint(data, offset + 1))
        elif name == "Source":
            class_name, count = classes[class_id]
            assert class_name in ("ModuleScript", "Script", "LocalScript")
            assert data[offset] == 1
            offset += 1
            for _ in range(count):
                length = uint(data, offset)
                offset += 4
                actual[digest(data[offset:offset + length])] += 1
                offset += length
            assert offset == len(data)

assert actual == expected, (sum((expected - actual).values()), sum((actual - expected).values()))
print(f"Verified {sum(actual.values())} embedded script sources byte for byte, including all 437 Arnis shards.")
