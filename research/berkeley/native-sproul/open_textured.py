#!/usr/bin/env python3
"""Open the packed local place and restore its session-scoped mesh assets in Edit mode."""
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time


def main(place):
    place=place.resolve(strict=True)
    app=Path('/Applications/RobloxStudio.app')
    signal.alarm(120)
    with subprocess.Popen([app/'Contents/MacOS/StudioMCP'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as studio:
        ids=itertools.count(1)
        def send(message):
            studio.stdin.write(json.dumps({'jsonrpc':'2.0',**message})+'\n')
            studio.stdin.flush()
        def request(method,params):
            ident=next(ids)
            send({'id':ident,'method':method,'params':params})
            for line in studio.stdout:
                response=json.loads(line)
                if response.get('id')==ident:
                    if 'error' in response:raise RuntimeError(response['error'])
                    return response['result']
            raise RuntimeError('Studio MCP disconnected')
        def call(name,**args):
            result=request('tools/call',{'name':name,'arguments':args})
            text=result['content'][0]['text']
            if result.get('isError'):raise RuntimeError(text)
            return text
        try:
            request('initialize',{'protocolVersion':'2024-11-05','capabilities':{},
                                  'clientInfo':{'name':'worldblox-local-preview','version':'1'}})
            send({'method':'notifications/initialized'})
            for attempt in range(80):
                instances=json.loads(call('list_roblox_studios'))['studios']
                target=next((s for s in instances if s.get('file')==place.name),None)
                if target:
                    if target.get('mode')!='Edit':
                        raise RuntimeError('Stop the running playtest to open the Edit preview.')
                    msg=call('execute_luau',studio_id=target['id'],datamodel_type='Edit',code="""
local w=game:GetService('ServerStorage'):FindFirstChild('Worldblox')
assert(w and w:FindFirstChild('FacadeAssets'), 'Expected the packed Berkeley facade study')
require(w.MeshFacades).build()
assert(workspace['Berkeley Buildings']:FindFirstChild('FacadeRenderReady'))
return 'Berkeley facades ready'
""")
                    if 'Berkeley facades ready' != msg.strip('"'):raise RuntimeError(msg)
                    print(msg);return
                if attempt==4:
                    subprocess.run(['open','-a',app,place],check=True)
                time.sleep(1)
            raise RuntimeError('Studio did not connect to the local preview. Open the place and press Play.')
        finally:
            studio.terminate()


if __name__=='__main__':
    main(Path(sys.argv[1]))
