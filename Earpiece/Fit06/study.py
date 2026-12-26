"""Reproduce the geometric screen. See README.md for data and limitations."""
from pathlib import Path
import numpy as np
import csv, hashlib, base64, os, itertools, tempfile, json
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from anatomy import ARCHIVE, oriented, crop, raster, exact
from glb import write_glb

ROOT=Path(__file__).resolve().parent
# Approximate traced extrema on 0.5 mm sagittal relief images, in local mm.
# These are manually read projections, not explicit landmarks supplied with IHA.
# Case 06 measures about 30 mm in X and spans Z = -27 to +37 mm.
NOMINAL=np.array([31.48/30,1.,61.69/64])
CONTACTS=('EEG pad','PPG window','Ear tip','Rear arm')
ACTIVE=CONTACTS[:3]
HARD=('Pod','Front joint','Bridge','Rear joint','Rear arm','Tip neck')


def sensors():
    from device import SCALP_FACE, OPTIC_FACE, CROWN
    return np.array([[-12.5,SCALP_FACE,CROWN],[12.4,OPTIC_FACE,1.]])


def subject(index):
    v,f=oriented(index or 6)
    if not index:
        v*=NOMINAL
    return v,f


def cloud(v,f,rng):
    tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    count=max(800,int(area.sum()*3.5))
    t=tri[rng.choice(len(tri),count,p=area/area.sum())]
    extra=np.einsum('ij,ijk->ik',rng.dirichlet([1,1,1],count),t)
    return np.vstack((v,extra))


def points(geos):
    rng=np.random.default_rng(6105)
    return {name:cloud(v,f,rng) for name,v,f,*_ in geos}


def apply(pose,p):
    return p@Rotation.from_rotvec(np.radians(pose[3:])).as_matrix().T+pose[:3]


def estimate(v,f,clouds):
    # 0.5 mm voxel guide for pose search only. Refine contact on actual triangles.
    step=.5
    lo=(-52,-32,-31)
    a=raster(v,f,lo,(31,15,56),step)
    sign=1-2*a.astype(np.float32)
    # Distance to boundary voxels with half voxel correction, smoothed at 0.3 mm.
    border=ndi.binary_dilation(a)!=ndi.binary_erosion(a)
    field=ndi.gaussian_filter(sign*(ndi.distance_transform_edt(~border)+.5)*step,.6)
    rng=np.random.default_rng(121)
    pts=[]
    index={}
    for name,p in clouds.items():
        sub=p[rng.choice(len(p),min(660,len(p)),replace=False)]
        index[name]=slice(len(pts),len(pts)+len(sub))
        pts.extend(sub)
    pts=np.array(pts)
    def residual(pose):
        test=apply(pose,pts)
        d=ndi.map_coordinates(field,((test-lo)/step).T,order=1,mode='nearest',output=np.float64)
        fit=[]
        for key,sl in index.items():
            x=d[sl]
            # Penalise negative clearance strongly. Also prefer adjacent contacts.
            fit.append(3.5*min(x.min()-.23,0.))
            fit.append(np.mean(np.partition(x,6)[:6].clip(max=0))*2)
            if key in CONTACTS:
                fit.append(1.7*(x.min()-.15))
        return np.r_[fit,pose/np.array([3,3,3,7,7,7])]
    b=np.array([3.,3.,3.,7.,7.,7.])
    def jac(p):
        return np.stack([(residual(p+e)-residual(p-e))/(2*e[i])
                         for i,e in enumerate(np.diag([.08,.08,.08,.25,.25,.25]))],axis=1)
    res=least_squares(residual,np.zeros(6),jac=jac,bounds=(-b,b),max_nfev=28)
    return res.x


def refine(clouds, q, initial):
    # A bounded local search for simultaneous proximity to the sensor faces.
    # Re-evaluate surface gradients for the nearest samples at each step.
    rng=np.random.default_rng(224)
    cs=sensors()
    p=[cs]
    limits=np.array([3.,3.,3.,7.,7.,7.])
    boxes=np.array([.45,.35,.4,1.,1.,.9])
    for name,arr in clouds.items():
        p.append(arr[rng.choice(len(arr),min(490,len(arr)),replace=False)])
    pts=np.vstack(p)
    cuts=np.cumsum([len(e) for e in p])
    best=np.inf
    pose=initial.copy()
    for step in range(11):
        x=apply(pose,pts)
        dist=q(x)
        use=[0,1]
        for a,b in zip(cuts,cuts[1:]):
            use.extend(a+np.argpartition(dist[a:b],6)[:6])
        pts0=pts[use]
        x0=x[use]
        d0=dist[use]
        grad=np.array([(q(x0+e)-q(x0-e))/.04 for e in np.eye(3)*.02]).T
        def loss(delta):
            d=d0+np.sum(grad*(apply(pose+delta,pts0)-x0),1)
            m=d[2:].reshape(-1,6).min(axis=1)
            return np.r_[np.minimum(m-.105,0)*7, (d[:2]-.13)*1.5,
                         (m[[5,6,8]]-.10)*1.6, .45*(m[4]-.23),
                         .13*(pose+delta)/limits, .18*delta/boxes]
        score=np.linalg.norm(loss(np.zeros(6)))
        if score<best:
            best=score
            chosen=pose.copy()
        mx=boxes*(.5 if step>=5 else 1.)
        opt=least_squares(loss,np.zeros(6),bounds=(np.maximum(-mx,-limits-pose),np.minimum(mx,limits-pose)),max_nfev=25)
        pose+=opt.x
    return chosen


def settle(clouds,q,pose):
    # Find a locally feasible pose. Constrain nearest points on all parts,
    # with upper gap bounds on the two sensor centres and nearest tip.
    # Use the whole dense cloud to choose active points, then recheck
    # the final pose on every point and on all triangles in evaluate().
    data=list(clouds.values())
    d=q(apply(pose,np.vstack(data)))
    pieces=np.split(d,np.cumsum([len(p) for p in data])[:-1])
    keep=[]
    for points,dist in zip(data,pieces):
        keep.append(points[np.argsort(dist)[:min(300,len(points))]])
    pts=np.vstack([sensors(),*keep])
    cuts=np.cumsum([2]+[len(x) for x in keep])
    limit=np.array([3.,3.,3.,7.,7.,7.])
    scale=np.array([.48,.45,.5,1.2,1.2,1.15])
    start=pose.copy()
    best=np.inf
    for step in range(12):
        xyz=apply(pose,pts)
        gaps=q(xyz)
        ids=[0,1]
        for a,b in zip(cuts,cuts[1:]):
            ids.extend(a+np.argpartition(gaps[a:b],8)[:8])
        base=xyz[ids]
        dist=gaps[ids]
        gradient=np.stack([(q(base+e)-q(base-e))/.02 for e in np.eye(3)*.01],axis=1)
        def residual(offset):
            g=dist+np.sum((apply(pose+offset,pts[ids])-base)*gradient,axis=1)
            near=g[2:].reshape(-1,8).min(axis=1)
            target=np.r_[g[:2],near[-1]]
            return np.r_[10*np.minimum(near-.045,0),5*np.maximum(target-.45,0),
                         .25*(target-.15),.025*(pose+offset-start)/scale,.12*offset/scale]
        score=np.linalg.norm(residual(np.zeros(6)))
        if score<best:
            chosen=pose.copy()
            best=score
        stepmax=scale*(.45 if step>4 else 1.)
        res=least_squares(residual,np.zeros(6),bounds=(np.maximum(-stepmax,-limit-pose),
                              np.minimum(stepmax,limit-pose)),max_nfev=30)
        if np.linalg.norm(res.x)<.0005:
            break
        pose=pose+res.x
    return chosen


def crossings(v,f,model,pose):
    from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    from anatomy import poly
    m=vtkCollisionDetectionFilter()
    m.SetInputData(0,poly(*crop(v,f,[-70,-65,-55],[65,38,80])))
    m.SetInputData(1,poly(apply(pose,model[0]),model[1]))
    m.SetMatrix(0,vtkMatrix4x4())
    m.SetMatrix(1,vtkMatrix4x4())
    m.SetCollisionModeToAllContacts()
    m.Update()
    return int(m.GetNumberOfContacts())


def display_crop(v,f):
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkClipPolyData
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from anatomy import poly
    data=poly(*crop(v,f,[-55,-65,-45],[39,37,65]))
    for axis,side,lim in [(0,1,-48),(0,-1,31),(2,1,-35),(2,-1,55),(1,-1,25)]:
        plane=vtkPlane()
        plane.SetNormal(*(np.eye(3)[axis]*side))
        plane.SetOrigin(*(np.eye(3)[axis]*lim))
        clip=vtkClipPolyData()
        clip.SetInputData(data)
        clip.SetClipFunction(plane)
        clip.Update()
        data=clip.GetOutput()
    p=vtk_to_numpy(data.GetPoints().GetData()).copy()
    f=vtk_to_numpy(data.GetPolys().GetConnectivityArray()).reshape(-1,3).copy()
    return p,f


def evaluate(v,f,clouds,pose,label,model):
    q=exact(v,f)
    names=list(clouds)
    p=apply(pose,np.vstack(list(clouds.values())))
    # One batch per scan. Each component is checked independently.
    d=q(p)
    summary={'case':label,'points':len(p)}
    detail=[]
    start=0
    for name in names:
        count=len(clouds[name])
        part=d[start:start+count]
        pt=p[start+part.argmin()]
        detail.append([label,name,count,round(part.min(),4),*(np.round(pt,3)),int(np.sum(part<-.1))])
        summary[name]=round(part.min(),4)
        start+=count
    summary['hard_min']=min(summary[n] for n in HARD)
    centers=q(apply(pose,sensors()))
    summary['EEG_center'],summary['PPG_center']=np.round(centers,4)
    summary['crossings']=crossings(v,f,model,pose)
    summary['screen']=('within' if not summary['crossings'] and
        d.min()>=0 and
        all(0<=val<=.5 for val in [*centers,part.min()]) else 'outside')
    for t,x in zip(('dx','dy','dz','rx','ry','rz'),pose):
        summary[t]=round(x,4)
    print(label,summary['screen'],[summary[k] for k in ('hard_min',)+ACTIVE],flush=True)
    return summary,detail


def run_subject(args):
    case,clouds,model=args
    v,f=subject(case)
    base=evaluate(v,f,clouds,np.zeros(6),'nominal' if case==0 else f'IHA_{case:02d}_fixed',model)
    if not case:
        return [base]
    pose=estimate(v,f,clouds)
    q=exact(v,f)
    pose=settle(clouds,q,refine(clouds,q,pose))
    result=evaluate(v,f,clouds,pose,f'IHA_{case:02d}_adjusted',model)
    return [base,result]


def export_device(case):
    from device import components,triangles,COLORS,Part
    objects=components()
    geos=[]
    for (name,sh),style in zip(objects.items(),COLORS):
        sh.check(True)
        assert sh.isValid() and sh.isClosed() and sh.Volume>0
        v,f=triangles(sh)
        geos.append((name,v,f,*style))
    for (n,sh),(m,other) in itertools.combinations(objects.items(),2):
        if sh.BoundBox.intersect(other.BoundBox):
            assert sh.common(other).Volume<.001, (n,m)
    file=ROOT/'EEG-06.step'
    Part.makeCompound(list(objects.values())).exportStep(str(file))
    check=Part.read(str(file))
    assert len(check.Solids)==len(objects) and all(s.isValid() and s.isClosed() for s in check.Solids)
    write_glb(ROOT/'EEG-06.glb',geos)
    cloud=points(geos)
    model=np.vstack(list(cloud.values()))
    print('envelope',np.ptp(model,axis=0),'surface samples',len(model),flush=True)
    v,f=display_crop(*subject(case))
    with tempfile.TemporaryDirectory() as tmp:
        both=Path(tmp)/'both.glb'
        write_glb(both,geos+[('Anatomy',v,f,'bd8b72',.0,.64)])
        viewer=(ROOT/'viewer.html.in').read_text(encoding='utf-8')
        html=viewer.replace('__MODEL_BASE64__',base64.b64encode(both.read_bytes()).decode('ascii'))
        (ROOT/'Fit-viewer.html').write_text(html,encoding='utf-8')
    offsets=np.cumsum([0]+[len(g[1]) for g in geos])
    return cloud,(np.vstack([g[1] for g in geos]),np.vstack([g[2]+i for i,g in zip(offsets,geos)]))


def main():
    assert hashlib.md5(ARCHIVE.read_bytes()).hexdigest()=='e6d470c70a7273c06dfb12e779bc767f'
    clouds,model=export_device(0)
    with ProcessPoolExecutor(max_workers=4) as workers:
        results=list(workers.map(run_subject,[(i,clouds,model) for i in range(11)]))
    rows=[s for r in results for s,_ in r]
    with (ROOT/'screen.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (ROOT/'samples.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['case','part','samples','min_clearance_mm','x_mm','y_mm','z_mm','samples_below_minus_0.1_mm'])
        for r in results:
            for _,lines in r:
                writer.writerows(lines)


if __name__=='__main__':
    main()
