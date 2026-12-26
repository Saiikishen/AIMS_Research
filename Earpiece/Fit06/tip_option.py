"""Compare a smaller, interchangeable tip with the standard tip on the same housing."""
from study import ROOT, ARCHIVE, points, subject, exact, settle, evaluate
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv, hashlib

def smaller():
    import device
    old=device.TIP_WIDTH,device.TIP_HEIGHT
    try:
        device.TIP_WIDTH,device.TIP_HEIGHT=9.4,11.5
        cuff=device.bud().Solids[0]
    finally:
        device.TIP_WIDTH,device.TIP_HEIGHT=old
    return cuff

def trial(job):
    i,clouds,model,initial=job
    v,f=subject(i)
    pose=settle(clouds,exact(v,f),initial)
    return evaluate(v,f,clouds,pose,'small_nominal' if i==0 else f'IHA_{i:02d}_small',model)[0]

def write_alternate(solids):
    import device
    from glb import write_glb
    path=ROOT/'EEG-06-small.step'
    device.Part.makeCompound(list(solids.values())).exportStep(str(path))
    checked=device.Part.read(str(path))
    assert len(checked.Solids)==9 and all(sh.isValid() and sh.isClosed() for sh in checked.Solids)
    parts=[(k,*device.triangles(s),*color) for (k,s),color in zip(solids.items(),device.COLORS)]
    write_glb(ROOT/'EEG-06-small.glb',parts)

def main():
    import device
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()=='e6d470c70a7273c06dfb12e779bc767f'
    solids=device.components()
    tip=smaller()
    tip.check(True)
    assert tip.isClosed() and tip.isValid()
    solids['Ear tip']=tip
    for name,sh in solids.items():
        if name!='Ear tip' and sh.BoundBox.intersect(tip.BoundBox):
            assert sh.common(tip).Volume<.001
    path=ROOT/'Small-tip.step'
    tip.exportStep(str(path))
    check=device.Part.read(str(path))
    assert len(check.Solids)==1 and check.Solids[0].isValid() and check.Solids[0].isClosed()
    write_alternate(solids)
    g=[(k,*device.triangles(s)) for k,s in solids.items()]
    print('Small tip XYZ',np.ptp(g[-1][1],axis=0),flush=True)
    offsets=np.cumsum([0]+[len(v) for k,v,f in g])
    cloud=points(g)
    model=(np.vstack([v for k,v,f in g]),np.vstack([f+j for (k,v,f),j in zip(g,offsets)]))
    with open(ROOT/'screen.csv',newline='') as fin:
        base=[r for r in csv.DictReader(fin) if not r['case'].endswith('_fixed')]
    assert len(base)==11
    poses=[np.array([float(row[k]) for k in ('dx','dy','dz','rx','ry','rz')]) for row in base]
    with ProcessPoolExecutor(max_workers=4) as workers:
        rows=list(workers.map(trial,[(i,cloud,model,p) for i,p in enumerate(poses)]))
    with open(ROOT/'small.csv','w',newline='') as fout:
        writer=csv.DictWriter(fout,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('Standard or small within on',sum('within' in (a['screen'],b['screen']) for a,b in zip(base[1:],rows[1:])), 'of 10')

if __name__=='__main__':
    main()
