"""Feed upstream's raw RGBA module contract using losslessly compressed payloads."""
from base64 import b64encode
from pathlib import Path
import subprocess
import sys

source, destination = map(Path, sys.argv[1:])
destination.mkdir(parents=True, exist_ok=True)
tiles = sorted(source.glob("*.rgba"))
assert len(tiles) == 437, len(tiles)
for tile in tiles:
    data = tile.read_bytes()
    assert len(data) == 512 * 512 * 4, tile.name
    compressed = subprocess.run(["zstd", "-3", "-q", "-c", f"--stream-size={len(data)}"], input=data, stdout=subprocess.PIPE, check=True).stdout
    assert subprocess.run(["zstd", "-q", "-dc"], input=compressed, stdout=subprocess.PIPE, check=True).stdout == data
    blob = b64encode(compressed).decode("ascii")
    name = "Texture_" + tile.stem.replace("-", "neg")
    (destination / (name + ".lua")).write_text(
        'local encoding = game:GetService("EncodingService")\n'
        f'local compressed = encoding:Base64Decode(buffer.fromstring("{blob}"))\n'
        'return buffer.tostring(encoding:DecompressBuffer(compressed, Enum.CompressionAlgorithm.Zstd))\n'
    )
print(f"Round-tripped and packaged {len(tiles)} full-resolution RGBA textures.")
