"""Read native mesh metadata, then decode only named blobs on demand."""
import base64
import json
import re

import numpy as np


def item_value(package, name):
    tag = rb'<string name="Name">' + re.escape(name.encode()) + rb'</string><string name="Value">(.*?)</string>'
    return re.search(tag, package, re.DOTALL).group(1)


def read_native(path):
    package = path.read_bytes()
    manifest = json.loads(item_value(package, "manifest"))
    return package, manifest


def triangles(package, entry, scale, origin):
    header = b'<Properties><string name="Name">' + entry["key"].encode() + b'</string></Properties>'
    start = package.index(header) + len(header)
    pattern = rb'<Item class="StringValue"><Properties><string name="Name">\d+</string><string name="Value">([^<]+)</string></Properties></Item>'
    chunks = []
    while match := re.compile(pattern).match(package, start):
        chunks.append(match[1])
        start = match.end()
    blob = base64.b64decode(b"".join(chunks), validate=True)
    widths = (3, 3, 2, 4)
    offsets = [count * width * (4 if i < 3 else 1)
               for i, (count, width) in enumerate(zip(entry["counts"], widths))]
    positions = np.frombuffer(blob, dtype="<f4", count=entry["counts"][0]*3).reshape(-1, 3)
    indices = np.frombuffer(blob, dtype="<u2", offset=sum(offsets)).reshape(entry["faces"], 3, len(offsets))
    return (positions[indices[:, :, 0]].astype(float) + entry["center"]) * scale + origin
