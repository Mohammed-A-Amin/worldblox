import json
from pathlib import Path
out=Path('research/berkeley/giannini-views/stair-check')
labels={}
def point(k,f,x0,y0,x,y):
 labels.setdefault(k,{})[str(f)]=[x0+x,y0+y]
for k,xys in {
'low_left_front':[(157,2255,1713,94,86),(188,1048,1565,90,89),(230,252,1004,85,84)],
'low_left_outer':[(157,1064,1775,76,109),(188,863,1431,64,79),(230,292,965,73,83)],
'low_right_front':[(157,2581,1261,88,84),(193,1688,1476,90,90),(230,1912,1312,88,88),(232,1504,1383,90,88)],
'low_right_outer':[(193,1719,1429,91,81),(230,2246,1233,94,80),(232,1897,1252,94,80),(238,2469,1548,110,82),(316,1390,1717,98,93)],
}.items():
 for row in xys:point(k,*row)
(out/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
