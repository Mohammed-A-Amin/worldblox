"""Test local straight casing lines on frozen historical elevation proposals."""
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image

REF = Path(__file__).resolve().parents[2] / "berkeley/measured-elevations/third-building"
sys.path.insert(0, str(REF))
from grade import report


def snap(image, box):
    x0, y0, x1, y1 = box
    def edge(sheet, position, low, high, width):
        margin = (high - low) * 0.15
        strip = sheet[int(low + margin):int(high - margin)]
        radius = min(10, max(2, round(width * 0.08)))
        cols = np.arange(max(2, round(position) - radius),
                         min(sheet.shape[1] - 2, round(position) + radius + 1))
        if not len(cols) or not len(strip):
            return position
        response = (strip[:, cols - 2] + strip[:, cols + 2]) / 2 - strip[:, cols]
        strength = np.mean(np.clip(response, 0, 180), axis=0)
        best = np.argmax(strength - 2 * np.abs(cols - position))
        return float(cols[best]) if strength[best] >= 12 else position
    return [edge(image,x0,y0,y1,x1-x0), edge(image.T,y0,x0,x1,y1-y0),
            edge(image,x1,y0,y1,x1-x0), edge(image.T,y1,x0,x1,y1-y0)]


if __name__ == "__main__":
    results = {}
    for folder, label in [(REF,"third-building"), (REF/"guarded","third-building-guarded")]:
        image = np.asarray(Image.open(Path("build")/label/"drawing.png").convert("L"), float)
        proposals = json.loads((folder/"frozen-request.json").read_bytes())["zero"]
        adjusted = [dict(p,box=snap(image,p["box"])) for p in proposals]
        oracle = json.loads((folder/"oracle.json").read_bytes())
        truth = oracle["visible_assemblies"]
        scale = oracle["scale_bar"]["metres_per_px"]
        results[label] = {name: report(boxes,truth,0.5,scale) for name,boxes in [
            ("original",proposals),("line_fit",adjusted)]}
    print(json.dumps(results, indent=2))
