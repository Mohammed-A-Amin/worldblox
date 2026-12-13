from collections import defaultdict
from pathlib import Path
import json

root=Path("build/berkeley-campus-detail")
catalogue=json.loads((root/"campus-photo-catalogue-expanded.json").read_bytes())
reports=defaultdict(list)
coverage=defaultdict(list)
for filename, kind, folder in (
 ("download-receipt.json","campus_directory","photo-reference"),
 ("commons-download-receipt.json","commons","photo-reference"),
 ("receipt.json","accessibility","accessibility-photos"),
):
 source=json.loads((root/folder/filename).read_bytes())
 for row in source.get("records",source.get("photos",[])):
  if row["status"]!="downloaded":
   continue
  ids=([fid for record in row["matches"] for fid in record["features"]] if "matches" in row else row["features"])
  for item in ids:
   fid=item[0] if isinstance(item,list) else item
   if fid not in catalogue["buildings"]:
    continue
   link=row.get("source_page") or (row["matches"][0]["page"] if "matches" in row else row.get("url"))
   coverage[fid].append(dict(provider=kind, source=link, file=folder+"/"+row["file"]))
for i in range(32,40):
 review=root/"area-reviews"/str(i)/"review.json"
 if review.exists():
  record=json.loads(review.read_bytes())
  for fid in record.get("covered_ids", []):
   reports[fid].append(dict(path=str(review.relative_to(root)), status=record.get("status")))
result={}
for fid,record in catalogue["buildings"].items():
 result[fid]=dict(name=record["name"],parent=record["parent"],tile=record["tile"],
                  photos=coverage[fid],reviews=reports[fid],
                  named_lead=bool(record["official_visual_leads"] or record["candidate_files"]),
                  nearby_camera_count=len(record["kartaview_within_30m"]))
updated={
 "features":len(result),"distinct_building_parents":len({o["parent"] for o in result.values()}),
 "downloaded_visual_reference_features":sum(bool(o["photos"]) for o in result.values()),
 "downloaded_accessibility_ground_features":sum(any(p["provider"]=="accessibility" for p in o["photos"]) for o in result.values()),
 "no_reference_download_yet":sum(not o["photos"] for o in result.values()),
 "verification_note":"File presence and subject association are separate from metric wall calibration. Campus directory and Commons include oblique and dated shots. Accessibility crops may not show entire facades.",
 "buildings":result,
}
(root/"ground-photo-coverage.json").write_text(json.dumps(updated,indent=2,sort_keys=True)+"\n")
print({k:v for k,v in updated.items() if k!="buildings"})
