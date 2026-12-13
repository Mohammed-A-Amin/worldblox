import json, re,sys,time
from pathlib import Path
root=Path("build/san-francisco-detailed"); output=root/'logs'
t0=time.monotonic();limit=int(sys.argv[1]) if len(sys.argv)>1 else 120
seen=set();snapshot=None
while time.monotonic()-t0 < limit:
 errors=[]
 for p in output.glob('*.log'):
  s=p.read_text(errors='replace')
  if "Traceback" in s: errors.append((p.stem,s[s.rfind("Traceback"):][-1400:]))
 if errors:
  for name,msg in errors:
   print(name,msg,flush=True)
  sys.exit(2)
 n=len(list((root/'districts').glob('*/district.json')))
 if n!=snapshot: print("completed",n,"of",390,flush=True);snapshot=n
 if n>=390:break
 time.sleep(4)
