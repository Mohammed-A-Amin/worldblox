from pathlib import Path
from collections import Counter
import ifcopenshell, ifcopenshell.geom as g, ifcopenshell.util.element as e, ifcopenshell.util.shape as s, ifcopenshell.util.unit as u
f=ifcopenshell.open(str(next(Path('build/campus-3d-sources').glob('*.ifc')))); print(f.schema, u.calculate_unit_scale(f), flush=True)
for cls in ['IfcWindow','IfcDoor','IfcWall','IfcRoof','IfcSlab','IfcCurtainWall','IfcRailing','IfcColumn','IfcCovering','IfcMember','IfcPlate','IfcBuildingElementProxy','IfcBeam','IfcStair']:
    ps='Pset_'+cls[3:]+'Common'; products=f.by_type(cls); print(cls,len(products),Counter(e.get_pset(x,ps,'IsExternal') for x in products),flush=True)
settings=g.settings(); print(settings.setting_names()); settings.set('context-identifiers',['Body']); shape=g.create_shape(settings, f.by_type('IfcWindow')[0]); geo=shape.geometry; print(geo.id, shape.guid,s.get_shape_matrix(shape),len(geo.faces),[(m.name,m.diffuse,m.diffuse.r(),m.transparency) for m in geo.materials],set(geo.material_ids)); print('geo coordinate options',[(c.ContextIdentifier,c.ContextType) for c in f.by_type('IfcGeometricRepresentationContext')]);
