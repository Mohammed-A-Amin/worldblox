#!/bin/zsh
set -eu
directory=$(cd -P -- "$(dirname -- "$0")" && pwd)
studio=${ROBLOX_STUDIO_BIN:-/Applications/RobloxStudio.app/Contents/MacOS/RobloxStudio}
place="$directory/South Hall - Worldblox.rbxlx"
builder="$directory/preview_south_hall.luau"
[[ -x "$studio" && -r "$place" && -r "$builder" ]] || {
  echo "Keep this launcher, South Hall - Worldblox.rbxlx and preview_south_hall.luau together. Roblox Studio must be installed."
  exit 1
}
logs=$(mktemp -d "${TMPDIR:-/tmp}/worldblox-south-hall.XXXXXX")
nohup "$studio" --task RunScript --localPlaceFile "$place" --runScriptFile "$builder" --outputFile "$logs/preview.log" </dev/null >"$logs/engine.log" 2>&1 &
echo "Opening the South Hall preview in a separate Studio window."
