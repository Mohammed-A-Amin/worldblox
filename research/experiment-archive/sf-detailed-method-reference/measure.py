"""Time the unchanged native city-profile command, with optional isolated output override."""
from pathlib import Path
import datetime, json, os, subprocess, sys, threading, time
root=Path.cwd(); output=Path(sys.argv[1]) if len(sys.argv)>1 else Path('build/sf-detailed-method-reference')
directory=output.resolve(); directory.mkdir(parents=True,exist_ok=True)
env={**os.environ,"PYTHONPATH":".:/private/tmp/worldblox-native-deps-IwptJI","PYTHONUNBUFFERED":"1"}
args=["/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python","research/berkeley/accuracy-pilot/rebuild_campus.py",str(output),"--city-profile","worldblox/data/cities/san-francisco-north-beach.json","--streetscape"]
started=time.time();begin=time.monotonic()
p=subprocess.Popen(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
print(f"Runner PID {p.pid}",flush=True)
samples=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  ps=subprocess.run(["ps","-p",str(p.pid),"-o","rss=,%cpu="],capture_output=True,text=True)
  if ps.returncode==0 and ps.stdout.strip():
   rss,cpu=ps.stdout.split();samples.append(dict(elapsed=round(time.monotonic()-begin,1),rss_kb=int(rss),cpu=float(cpu)))
  stop.wait(1)
t=threading.Thread(target=sample,daemon=True);t.start()
with (directory/'compiler.log').open('w') as f:
 for line in p.stdout:
  text=f"[{time.monotonic()-begin:9.2f}s] {line}"
  f.write(text);f.flush();print(text,end='',flush=True)
ret=p.wait();stop.set();t.join()
elapsed=time.monotonic()-begin
report=dict(argv=args,started_utc=datetime.datetime.fromtimestamp(started,datetime.timezone.utc).isoformat(),exit_code=ret,elapsed_s=round(elapsed,3),rss_peak_kib=max((r['rss_kb'] for r in samples),default=0),samples=samples)
(directory/'benchmark-time.json').write_text(json.dumps(report,indent=2))
sys.exit(ret)
