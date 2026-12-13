"""Refresh native terrain readback in batches while the original compiler is running."""
import time, json,sys
from pathlib import Path
from verify_district_terrain import run as grade_edges
city=Path('build/san-francisco-detailed');outfile=city/'terrain-seams.json';n=json.loads(outfile.read_bytes())['decoded_districts'] if outfile.exists() else 0
expected=len(json.loads((city/'selection.json').read_bytes())['districts'])
while n<expected:
 nready=len(list(city.glob('districts/*/district.json')))
 if nready-n>=36 or nready==expected:
  report=grade_edges(city,outfile);n=report['decoded_districts'];print(n,report['neighbor_pairs'],report['max_vertical_difference_m'],flush=True)
 else:time.sleep(15)
