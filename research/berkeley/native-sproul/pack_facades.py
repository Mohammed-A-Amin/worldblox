"""Embed the UV facade kit and its textures in an existing native Sproul place."""
import argparse
import shutil
import shlex
import struct
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from worldblox.studio import put_bytes


def item(parent, cls, name):
    el=ET.SubElement(parent,'Item',{'class':cls})
    props=ET.SubElement(el,'Properties')
    ET.SubElement(props,'string',name='Name').text=name
    return el,props


def add_script(parent,cls,name,src):
    _,props=item(parent,cls,name)
    ET.SubElement(props,'ProtectedString',name='Source').text=src


def pack(source,assets,dest):
    root=ET.parse(source)
    kit=next(i for i in root.findall('.//Item[@class="ServerStorage"]/Item[@class="Folder"]')
             if i.findtext('Properties/string[@name="Name"]')=='Worldblox')
    directory,_=item(kit,'Folder','FacadeAssets')
    images,_=item(directory,'Folder','Images')
    meshes,_=item(directory,'Folder','Meshes')
    # Attributes are supplied by a small, readable manifest module.
    metadata={'images':{},'meshes':{}}
    for p in sorted(assets.glob('*.png')):
        with Image.open(p) as img:
            metadata['images'][p.stem]=dict(Width=img.width,Height=img.height)
            put_bytes(images,p.stem,img.convert('RGBA').tobytes())
    desc=json.loads((assets/'kit.json').read_text())
    for k,info in desc.items():
        d=(assets/(k+'.mesh')).read_bytes().split(b'\n',1)[1]
        header,stride,face_size,verts,faces=struct.unpack_from('<HBBII',d)
        assert (stride,face_size)==(36,12) and len(d)==header+verts*stride+faces*face_size
        metadata['meshes'][k]=dict(Vertices=verts,**dict(zip('XYZ',info['center'])))
        put_bytes(meshes,k,d[header:])
    add_script(directory,'ModuleScript','Metadata',"return game:GetService('HttpService'):JSONDecode([=["+json.dumps(metadata)+"]=])")
    add_script(kit,'ModuleScript','MeshFacades',(Path(__file__).with_name('MeshFacades.luau')).read_text())
    add_script(root.find('.//Item[@class="ServerScriptService"]'),'Script','RenderTexturedFacades',
               "require(game.ServerStorage.Worldblox.MeshFacades).build()")
    dest.parent.mkdir(parents=True,exist_ok=True)
    root.write(dest,encoding='utf-8',xml_declaration=True)
    shutil.copyfile(Path(__file__).with_name('open_textured.py'),dest.parent/'open_textured.py')
    launcher=dest.parent/'Open Textured Berkeley.command'
    launcher.write_text('#!/bin/zsh\nset -eu\ncd -P -- "$(dirname -- "$0")"\n'
                        + 'exec python3 open_textured.py '+shlex.quote(dest.name)+'\n')
    launcher.chmod(0o755)



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','assets','output'):p.add_argument(name,type=Path)
    args=p.parse_args()
    pack(args.source,args.assets,args.output)
