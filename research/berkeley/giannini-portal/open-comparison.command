#!/bin/zsh
# Open the packed local scene in a dedicated Roblox Studio process.
set -eu
study_dir="${0:A:h}"
project_dir="${study_dir:h:h:h}"
preview_dir="$project_dir/build/giannini-portal/studio-comparison"
place="$preview_dir/Giannini Hall - Portal and stereo.rbxlx"
studio="/Applications/RobloxStudio.app/Contents/MacOS/RobloxStudio"
if [[ ! -r "$place" ]]; then
    print -u2 'Create the local place first using pack_comparison.py as described in README.md.'
    exit 1
fi
if [[ -r "$place.lock" ]]; then
    IFS= read -r owner_pid < "$place.lock"
    if [[ "$owner_pid" == <-> ]] && kill -0 "$owner_pid" 2>/dev/null; then
        print 'Already open in Studio. Choose “Giannini Hall - Portal and stereo” in the Window menu.'
        exit 0
    fi
fi
nohup "$studio" --task RunScript --localPlaceFile "$place" \
    --runScriptFile "$study_dir/show_comparison.luau" > "$preview_dir/studio-launch.log" 2>&1 </dev/null &!
