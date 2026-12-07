"""Open the generated local place and build its textured scene in Edit mode."""

import json
from pathlib import Path
import signal
import subprocess
import time

APP = Path("/Applications/RobloxStudio.app")
DIRECTORY = Path(__file__).resolve().parent
BUILD = """local data=game:GetService("ReplicatedStorage").WorldbloxPreview
local root=workspace:FindFirstChild("Worldblox Preview")
if root and root:GetAttribute("Ready") then return "ready" end
if data:GetAttribute("EditBuildStatus")~="building" then
    data:SetAttribute("EditBuildStatus","building")
    task.defer(function()
        local ok, message=pcall(function() return require(data.Build).build() end)
        data:SetAttribute("EditBuildStatus",if ok then "ready" else tostring(message))
    end)
end
return "building"
"""
STATUS = """return game:GetService("ReplicatedStorage").WorldbloxPreview:GetAttribute("EditBuildStatus")"""


class Studio:
    def __init__(self, bridge):
        self.bridge = bridge
        self.ident = 0

    def send(self, method, params, ident=None):
        message = dict(jsonrpc="2.0", method=method, params=params)
        if ident is not None:
            message["id"] = ident
        self.bridge.stdin.write(json.dumps(message) + "\n")
        self.bridge.stdin.flush()

    def request(self, method, params):
        self.ident += 1
        self.send(method, params, self.ident)
        for line in self.bridge.stdout:
            response = json.loads(line)
            if response.get("id") != self.ident:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]
        raise RuntimeError("Studio MCP disconnected")

    def call(self, name, **args):
        result = self.request("tools/call", dict(name=name, arguments=args))
        if result.get("isError"):
            raise RuntimeError(result["content"][0]["text"])
        return result["content"]

    def initialize(self):
        self.request("initialize", dict(protocolVersion="2024-11-05", capabilities={},
                                        clientInfo=dict(name="worldblox-preview", version="1")))
        self.send("notifications/initialized", {})

    def find(self, expected, name):
        instances = json.loads(self.call("list_roblox_studios")[0]["text"])["studios"]
        for instance in instances:
            if instance.get("file") != name or instance.get("mode") != "Edit":
                continue
            code = '''local p=game:GetService("ReplicatedStorage"):FindFirstChild("WorldbloxPreview")
local http=game:GetService("HttpService")
return p and http:JSONEncode(http:JSONDecode(p.manifest.Value).sources) or "[]"'''
            parts = self.call("execute_luau", studio_id=instance["id"],
                              datamodel_type="Edit", code=code)
            try:
                actual = json.loads(parts[0]["text"])
            except (KeyError, TypeError, ValueError):
                continue
            if actual == expected:
                return instance["id"]
        return None


def main():
    report = json.loads((DIRECTORY / "conversion.json").read_text())
    place = DIRECTORY / report["place"]
    signal.alarm(600)
    with subprocess.Popen([APP / "Contents/MacOS/StudioMCP"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as bridge:
        try:
            studio = Studio(bridge)
            studio.initialize()
            subprocess.run(["open", "-a", APP, place], check=True)
            for _ in range(90):
                studio_id = studio.find(report["sources"], place.name)
                if studio_id is not None:
                    result = studio.call("execute_luau", studio_id=studio_id,
                                         datamodel_type="Edit", code=BUILD)
                    state = result[0]["text"].strip('"')
                    if state == "building":
                        print("Building the local preview in Studio", flush=True)
                    for _ in range(240):
                        if state == "ready":
                            print("Worldblox preview ready")
                            return
                        if state != "building":
                            raise RuntimeError(state)
                        time.sleep(2)
                        state = studio.call("execute_luau", studio_id=studio_id,
                                            datamodel_type="Edit", code=STATUS)[0]["text"].strip('"')
                    raise RuntimeError("Studio did not finish building the preview")
                time.sleep(1)
        finally:
            bridge.terminate()
    raise RuntimeError("Studio did not connect. Open the local place and press Play.")


if __name__ == "__main__":
    main()
