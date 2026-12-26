"""Revision 06. Parametric envelope of the EEG-05 right-ear wearable.
Run with FreeCAD Python 1.1 and its bundled NumPy and SciPy. All lengths mm.
X anterior, Y toward head, Z superior. This file uses no scan data.
"""
from pathlib import Path
import os, math
import numpy as np
import FreeCAD as App
import Part, MeshPart
from scipy.interpolate import make_interp_spline

V=App.Vector
N=40
ROOT=Path(__file__).parent.resolve()
# Inputs. The posterior arm bends toward the head as it descends.
CROWN=41.6
REAR_SWEEP=0.
REAR_INSET=-.26
FACE_DEPTH=-1.65
SCALP_FACE=-6.48
OPTIC_FACE=-.04
TIP_REACH=5.0
TIP_WIDTH=11.0
TIP_HEIGHT=13.85
GROOVE_WIDTH=8.6
GROOVE_HEIGHT=16.8
GROOVE_DEPTH=2.25
EEG_SIZE=(15.0,4.6)
PPG_SIZE=(5.6,7.2)
NAMES=['Pod','Front joint','Bridge','Rear joint','Rear arm','EEG pad','PPG window','Tip neck','Ear tip']
COLORS=[('f4eadc',.03,.39),('a39684',.1,.5),('fcf3e6',0,.48),('a39684',.1,.5),
        ('f4eadc',.03,.39),('bcbbb8',.64,.37),('292c32',.1,.18),('e2d5c4',0,.56),('efe4d3',0,.60)]


def skin(rings):
    a=np.array(rings)
    t=np.r_[0,np.cumsum(np.sqrt(np.mean(np.sum(np.diff(a,axis=0)**2,axis=2),axis=1)))]
    eye=np.eye(N)
    m=np.linalg.inv((4*eye+np.roll(eye,1,0)+np.roll(eye,-1,0))/6)
    fit=make_interp_spline(t,np.einsum('ij,kjl->kil',m,a),k=3)
    k,mult=np.unique(fit.t,return_counts=True)
    s=Part.BSplineSurface()
    s.buildFromPolesMultsKnots([[V(*p) for p in line] for line in fit.c.transpose(1,0,2)],
        [1]*(N+1),mult.tolist(),list(range(N+1)),k.tolist(),True,False,3,3)
    return s,t


def solid(s,t0,t1):
    patch=s.copy()
    patch.segment(0.,float(N),float(t0),float(t1))
    face=patch.toShape()
    caps=[Part.Face(Part.Wire([e])) for e in face.Edges if e.isClosed()]
    assert len(caps)==2
    for cap in caps:
        cap.reverse()
    body=Part.makeSolid(Part.makeShell([face]+caps))
    if body.Volume<0:
        body.reverse()
    return body


def frame():
    H=CROWN
    R=REAR_SWEEP
    J=REAR_INSET
    # Inner and outer X,Z of each successive oblong ring, Y of its centre,
    # section thickness in Y, forward slope dY/dX and cheek squareness.
    data=[
    (3.8,-12.1,5.0,-12.1,-12.,.7,.40,.08),
    (-.6,-11.4,9.5,-11.4,-11.8,5.5,.44,.21),
    (-4.6,-9.8,13.2,-9.8,-11.2,8.3,.45,.30),
    (-8.3,-7,16.5,-7,-10.6,10.6,.46,.34),
    (-10.5,-3.3,18.8,-3.3,-10.1,11.6,.46,.39),
    (-11.2,.9,19.7,.9,-9.85,11.8,.45,.39),
    (-10.4,5.1,19.4,5.1,-9.5,11.3,.42,.38),
    (-8.1,8.7,18.1,8.7,-9.2,10.6,.38,.35),
    (-4.2,11.6,16.2,11.6,-8.8,9.5,.32,.32),
    (1.0,14.0,14.8,14.,-8.35,8.5,.25,.26),
    (4.3,16.8,14.2,16.8,-7.9,7.65,.18,.19),
    (5.2,20,14.1,20,-7.45,7.05,.14,.14),
    (5.15,23.4,13.95,23.4,-7.35,6.68,.14,.12),
    (4.5,27,13.65,27.8,-7.55,6.35,.15,.14),
    (3.0,H-10.9,12.4,H-8.9,-7.9,6.05,.16,.18),
    (.7,H-7.5,9.7,H-3.5,-8.35,5.87,.16,.23),
    (-2.3,H-5.3,5.7,H+.9,-8.92,5.78,.14,.30),
    (-5.4,H-4.4,.6,H+3.5,-9.54,5.74,.105,.35),
    (-8.4,H-4.1,-5.7,H+4.2,-9.91,5.72,.08,.40),
    (-12.5,H-4.1,-12.5,H+4.25,-10.35,5.7,.073,.40),
    (-16.7,H-4,-19.2,H+4.15,-10.77,5.62,.07,.40),
    (-20.6,H-4.8,-25.8,H+2.35,-11.1,5.6,.06,.35),
    (-24.8,H-7.0,-31.2,H-1.4,-11.2,5.65,.06,.21),
    (-28.9,H-11.2,-35.1,H-7.3,-10.,5.7,.08,.12),
    (-31.65,25.3,-38.1,27.9,-7.65,5.85,.11,.14),
    (-32.8,20.9,-39.95,21.9,-6.61,6.10,.11,.17),
    (-32.9,16,-41.1,16,-5.94,6.42,.11,.21),
    (-32.0,10.3,-40.9,10.3,-5.16,6.82,.1,.23),
    (-30.15,4.,-39.55,4.,-3.68,7.28,.065,.28),
    (-27.3,-2.6,-36.9,-2.6,-1.19,7.65,.04,.28),
    (-24.,-9.1,-33.4,-9.1,1.27,7.50,.03,.25),
    (-22.1,-13.3,-30.4,-13.3,2.90,6.70,.04,.20),
    (-22.25,-16.2,-28.2,-16.2,3.51,4.87,.045,.17),
    (-23.2,-17.6,-26.1,-17.6,3.8,2.30,.045,.11),
    (-24.1,-17.95,-24.85,-17.95,3.86,.62,.045,.05)]
    rings=[]
    theta=np.arange(N)*2*np.pi/N
    c,s=np.cos(theta),np.sin(theta)
    for i,(x,z,X,Z,y,d,tilt,k) in enumerate(data):
        tc=c*(1+.62*k*s*s)
        u=(x+X)/2+(X-x)/2*tc
        w=(z+Z)/2+(Z-z)/2*tc
        v=y+d/2*s*(1+k*c*c)+tilt*(u-(x+X)/2)
        v+=FACE_DEPTH*np.clip((15-i)/4,0,1)
        u-=R*np.clip((i-22)/4,0,1)
        v+=J*np.clip((i-25)/6,0,1)
        rings.append(np.c_[u,v,w])
    # Trim two 0.16 mm bands from a common continuous skin.
    _,t=skin(rings)
    arc=make_interp_spline(t,rings,k=3)
    pieces=[]
    breaks=[0]
    for i,ring in enumerate(rings):
        if i in (11,25):
            for shift in (-.08,.08):
                p=arc(t[i]+shift)
                mid=p.mean(0)
                n=np.linalg.svd(p-mid,full_matrices=False)[2][-1]
                pieces.append(p-np.outer((p-mid)@n,n))
                breaks.append(len(pieces)-1)
        else:
            pieces.append(ring)
    breaks.append(len(pieces)-1)
    s,t=skin(pieces)
    return [solid(s,t[i],t[j]) for i,j in zip(breaks,breaks[1:])]


def rounded(x,y,z,width,ht,depth,angle,pitch):
    # The front face of each contact is at y, with the body extending outward.
    obj=Part.makeBox(width,depth,ht,V(-width/2,-depth,-ht/2))
    edges=[e for e in obj.Edges if e.BoundBox.YLength>depth-.01]
    obj=obj.makeFillet(min(ht,width)*.43,edges)
    obj=obj.makeFillet(.20,[e for e in obj.Edges if e.BoundBox.YMin>-.001])
    obj.rotate(V(),V(1,0,0),pitch)
    obj.rotate(V(),V(0,0,1),angle)
    obj.translate(V(x,y,z))
    return obj


def bud():
    # Soft, tapered skirt sitting in the concha. The narrow end is vented.
    a=np.arange(N)*2*np.pi/N
    def ring(y,rx,rz):
        return np.c_[-6.40+.19*y+rx*np.cos(a),np.full(N,y),.35+rz*np.sin(a)]
    stations=[(-4.6,2.65,2.65),(-3.4,2.65,2.7),(-2.5,2.9,3.1),(-1.96,3.6,4.1),
              (-1.4,TIP_WIDTH*.466,TIP_HEIGHT*.46),(-.72,TIP_WIDTH*.5,TIP_HEIGHT*.5),
              (.35,TIP_WIDTH*.49,TIP_HEIGHT*.49),(TIP_REACH*.54,TIP_WIDTH*.412,TIP_HEIGHT*.412),
              (TIP_REACH*.84,3.55,4.18),(TIP_REACH*.98,2.79,3.15),(TIP_REACH,2.30,2.54)]
    surf,t=skin([ring(*s) for s in stations])
    cuff=solid(surf,t[0],t[-1])
    vent=Part.makeCylinder(1.45,15,V(-6.4-6*.19,-6,.35),V(.19,1,0))
    return cuff.cut(vent)


def components():
    pod,seam,bridge,joint,arm=frame()
    # Tragus relief formed by a round-ended hollow cut across the medial surface.
    a=np.arange(N)*2*np.pi/N
    profile=[]
    for elev in np.linspace(-1.54,1.54,15):
        xx=GROOVE_WIDTH/2*np.cos(elev)*np.cos(a)
        yy=(GROOVE_DEPTH+1)*np.cos(elev)*np.sin(a)+.45*xx
        zz=np.full(N,.5+GROOVE_HEIGHT/2*np.sin(elev))
        profile.append(np.c_[xx+2,yy-4.08+FACE_DEPTH,zz])
    surf,t=skin(profile)
    recess=solid(surf,t[0],t[-1])
    pod=pod.cut(recess)
    pad=rounded(-12.5,SCALP_FACE,CROWN,*EEG_SIZE,4.0,3.15,3.4).cut(bridge)
    opt=rounded(12.4,OPTIC_FACE,1,*PPG_SIZE,6.2,-3.,4.2).cut(pod)
    neck=Part.makeCylinder(2.65,13.4,V(-7.274,-18,.35),V(0,1,0))
    neck=neck.cut(pod)
    if len(neck.Solids)>1:
        neck=max(neck.Solids,key=lambda x:x.CenterOfMass.y)
    group=[pod,seam,bridge,joint,arm,pad,opt,neck,bud()]
    out={}
    for name,sh in zip(NAMES,group):
        if len(sh.Solids)!=1 or not sh.isValid() or sh.Volume<=0:
            raise ValueError(f'{name} is invalid, {len(sh.Solids)} solids, V={sh.Volume}')
        out[name]=sh.Solids[0]
    return out


def triangles(sh):
    mesh=MeshPart.meshFromShape(Shape=sh,LinearDeflection=.029,AngularDeflection=.18,Relative=False)
    if not mesh.isSolid():
        raise RuntimeError('Open mesh')
    points,faces=mesh.Topology
    p=np.array([tuple(pt) for pt in points])
    f=np.array(faces)
    return p,f


if __name__=='__main__':
    for key,sh in components().items():
        v,f=triangles(sh)
        print(key,round(sh.Volume,2),len(f),v.min(0).round(2),v.max(0).round(2))
