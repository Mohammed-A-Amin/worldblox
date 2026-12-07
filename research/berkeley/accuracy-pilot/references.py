"""Fetch credited type references and score them with SigLIP 2."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote, urlencode

REFERENCES = {
    "Durant Hall - 2015-07-25.JPG": ("academic", "w24025026"),
    "Wheeler Hall--UC Berkeley--Panoramic.jpg": ("academic", "r7981332"),
    "Soda Hall exterior 1.JPG": ("modern", None),
    "2025-05-03 Gilman Exterior 0008a.jpg": ("storefront", None),
}
CLASSES = {
    "academic": "an exterior of a traditional academic building, with articulated masonry walls and repeated windows",
    "modern": "an exterior of a modern academic or office building with a regular window grid and simple wall planes",
    "storefront": "an exterior of a retail storefront, with large street-level windows and a shop entrance",
    "generic": "an exterior of a simple small building with a plain wall and ordinary windows",
}
CHECKPOINT = "google/siglip2-base-patch16-224"
AGENT = "Worldblox/0.1 Berkeley exterior research"


def fetch(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "25", "-A", AGENT, url])


def download(cache):
    query = urlencode(dict(
        action="query", titles="|".join("File:"+name for name in REFERENCES), prop="imageinfo",
        iiprop="url|extmetadata", iiextmetadatafilter="LicenseShortName|LicenseUrl|Artist",
        format="json", formatversion=2,
    ))
    data = json.loads(fetch("https://commons.wikimedia.org/w/api.php?"+query))
    assets = []
    cache.mkdir(parents=True, exist_ok=True)
    for page in data["query"]["pages"]:
        if not page.get("imageinfo"):
            continue
        name = page["title"].removeprefix("File:")
        info = page["imageinfo"][0]
        label, fid = REFERENCES[name]
        suffix = Path(name).suffix
        output = cache / (hashlib.sha256(name.encode()).hexdigest()[:16]+suffix)
        if not output.exists():
            output.write_bytes(fetch(info["url"]))
        metadata = info["extmetadata"]
        assets.append(dict(title=name, feature=fid, label=label, source=info["descriptionurl"],
                           license=metadata.get("LicenseShortName",{}).get("value"),
                           artist=re.sub("<[^>]+>","",metadata.get("Artist",{}).get("value","")),
                           image=output.name, sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    return sorted(assets,key=lambda a:a["title"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,default=Path(".cache/berkeley-pilot/references"))
    args=parser.parse_args()
    from PIL import Image, ImageOps
    from transformers import AutoModel, AutoProcessor
    import torch

    records=download(args.cache)
    processor=AutoProcessor.from_pretrained(CHECKPOINT)
    model=AutoModel.from_pretrained(CHECKPOINT).eval()
    torch.set_num_threads(4)
    for asset in records:
        with Image.open(args.cache/asset["image"]) as original:
            im=ImageOps.exif_transpose(original).convert("RGB")
            im.thumbnail((768,768))
        inputs=processor(text=list(CLASSES.values()),images=[im],return_tensors="pt",
                         padding="max_length",max_length=64)
        with torch.inference_mode():
            logits=model(**inputs).logits_per_image[0]
        asset["scores"]=dict(zip(CLASSES,logits.tolist(),strict=True))
        asset["predicted"]=max(asset["scores"],key=asset["scores"].get)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(checkpoint=CHECKPOINT,
                                revision=getattr(model.config,"_commit_hash",None), references=records),indent=2)+"\n")
    print(f"Scored {len(records)} Berkeley type references using {CHECKPOINT}",flush=True)


if __name__=="__main__":
    main()
