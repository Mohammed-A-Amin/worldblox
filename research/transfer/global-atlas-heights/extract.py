"""Stream only intersecting row groups from the LoD1 GeoParquet conversion."""

import json
from pathlib import Path

import pyarrow.dataset as ds
from pyarrow import fs

HERE = Path(__file__).resolve().parent
regions = json.loads((HERE.parent / "global-height-prior/regions.json").read_text())[
    "evaluation"
]
tiles = {"berkeley": "w125_n40_w120_n35", "nairobi": "e035_n00_e040_s05"}
for city, (w, s, e, n) in regions.items():
    path = (
        "us-west-2.opendata.source.coop/tge-labs/globalbuildingatlas-lod1/"
        + tiles[city]
        + ".parquet"
    )
    data = ds.dataset(
        path,
        filesystem=fs.S3FileSystem(region="us-west-2", anonymous=True),
        format="parquet",
    )
    query = (
        (ds.field("bbox", "xmin") <= e)
        & (ds.field("bbox", "xmax") >= w)
        & (ds.field("bbox", "ymin") <= n)
        & (ds.field("bbox", "ymax") >= s)
    )
    rows = data.to_table(
        filter=query, columns=["source", "id", "height", "var", "geometry"]
    ).to_pylist()
    for row in rows:
        row["geometry"] = row["geometry"].hex()
    out = Path(".cache/global-building-atlas") / (city + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"path": path, "bounds": regions[city], "rows": rows}, allow_nan=False
        )
    )
    print(city, len(rows))
