"""Isolate tip size by testing the original tip at the successful small-tip poses."""
import csv
import numpy as np
from study import ROOT, subject, evaluate, points
from device import components, triangles
from tip_option import smaller

def main():
    with open(ROOT/'screen.csv',newline='') as f:
        original=[row for row in csv.DictReader(f) if row['case'].endswith('_adjusted')]
    with open(ROOT/'small.csv',newline='') as f:
        option=list(csv.DictReader(f))[1:]
    g=components()
    jobs=[(i,row) for i,(base,row) in enumerate(zip(original,option),start=1)
          if base['screen']=='outside' and row['screen']=='within']
    results=[]
    for index in range(2):
        if index:
            g['Ear tip']=smaller()
            jobs=[(0,dict.fromkeys(['dx','dy','dz','rx','ry','rz'],0))]
        parts=[(k,*triangles(sh)) for k,sh in g.items()]
        offsets=np.cumsum([0]+[len(p) for _,p,f in parts])
        samples=points(parts)
        model=(np.vstack([p for _,p,f in parts]),np.vstack([f+j for (_,p,f),j in zip(parts,offsets)]))
        for i,row in jobs:
            label=f'IHA_{i:02d}_standard_in_small_pose' if i else 'small_in_nominal_pose'
            pose=np.array([float(row[k]) for k in ('dx','dy','dz','rx','ry','rz')])
            results.append(evaluate(*subject(i),samples,pose,label,model)[0])
    with open(ROOT/'comparison.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

if __name__=='__main__':
    main()
