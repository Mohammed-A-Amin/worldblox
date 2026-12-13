set -eu
review=build/berkeley-campus-detail
place_dir=$review/complete
for attempt in {1..100}; do
  test ! -f "$place_dir/Generation evidence.json" || break
  sleep 4
done
test -f "$place_dir/Generation evidence.json"
export PYTHONPATH=.:research/berkeley/accuracy-pilot:/private/tmp/worldblox-native-deps-IwptJI
export OPENBLAS_NUM_THREADS=1
py=/private/tmp/worldblox-rohit-test-env-ublrKx/bin/python
"$py" research/berkeley/accuracy-pilot/audit_native_campus.py "$place_dir" "$review/final-audit.json" > "$review/final-audit.log" 2>&1 &
audit_pid=$!
"$py" "$review/export_matched_views.py" "$place_dir" "$review/views-after" > "$review/views-after.log" 2>&1
/Applications/Blender.app/Contents/MacOS/Blender -b -t 2 -P "$review/render_views.py" -- "$review/views-after" > "$review/renderer-after.log" 2>&1
wait "$audit_pid"
