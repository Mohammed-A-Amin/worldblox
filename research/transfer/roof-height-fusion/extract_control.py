"""Stream only intersecting row groups from the LoD1 GeoParquet conversion."""

import json
import argparse
from pathlib import Path

import pyarrow.dataset as ds
from pyarrow import fs

HERE = Path(__file__).resolve().parent
regions={"park-slope":[-73.985,40.668,-73.976,40.675],"oakland":[-122.264,37.820,-122.255,37.827]}
tiles={"park-slope":"w075_n45_w070_n40","oakland":"w125_n40_w120_n35"}
parser=argparse.ArgumentParser()
parser.add_argument("region",choices=regions)
selected=parser.parse_args().region
for city, (w, s, e, n) in regions.items():
    if city!=selected: continue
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
