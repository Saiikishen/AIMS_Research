"""EEG 08. Four-electrode bilateral open-ear wearable, mm. FreeCAD 1.1 Python.
X is forward, Y is left, Z is up. Head midline at Y=0.
Both local ear frames use +Y inward. The left side is reflected after building.
"""
import sys, os, math, base64
from pathlib import Path
import numpy as np
import FreeCAD
import Part, MeshPart
from scipy.interpolate import make_interp_spline
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'Fit06'
sys.path.insert(0,str(SOURCE))
from glb import write_glb
V=FreeCAD.Vector

# Geometric inputs. Saddle length can be changed with its centre fixed.
HALF_SPAN=75.22647094726562
SADDLE_LENGTH=20.0
SADDLE_HEIGHT=8.6
SADDLE_DEPTH=6.4
SADDLE_X=-12.5
SADDLE_Z=41.6
LAND_Y=-8.6
ELECTRODE=(15.0,4.6)
REAR_ELECTRODE=(11.6,4.6)
# Centres and rotations fitted to the two silhouette edges along each mount.
REAR_X,REAR_Z,REAR_ROLL=-37.62,28.35,-65.6
REAR_FACE={'Right':(-3.285,-6.55,3.72),'Left':(-2.831,-9.31,-.15)}
OPTIC_X,OPTIC_Z,OPTIC_ROLL=14.33,1.08,-9.6
WINDOW=(5.6,7.2)
BAND_BACK=-116.0
BAND_HEIGHT=5.5
BAND_DEPTH=4.25
# Local sensor planes for reference case 06. (surface Y, yaw about Z, pitch about X)
ADJUST={
 'Right':(0.,(-6.54,3.40,3.75),(-.125,-3.97,3.88)),
 'Left':(1.91,(-6.79,1.88,-1.77),(1.822,-2.66,2.86))
}
MAT={
 'coral':('ec553b',.02,.51), 'slate':('414658',.04,.48),
 'soft':('343742',.0,.61), 'seat':('252935',.05,.42),
 'switch':('636e85',.28,.34), 'glass':('14222e',.22,.15),
 'contact':('c7ccc9',.72,.27)
}

def section(center, u, v, corner=.91, bow=.0):
    """Eight cubic arcs or lines around an oblong section, u and v are half axes."""
    c=np.array(center,dtype=float)
    u=np.asarray(u,dtype=float)
    v=np.asarray(v,dtype=float)
    r=corner
    k=.5522847498307936
    a=1.-r
    p=[]
    for i in range(4):
        # From the end of a flat into the next quadrant, then across the flat.
        p.append([c+u+a*v,c+u+(a+k*r)*v,c+(a+k*r)*u+v,c+a*u+v])
        p.append([c+a*u+v,c+a*u/3+(1.+bow)*v,c-a*u/3+(1.+bow)*v,c-a*u+v])
        u,v=v,-u
    return np.asarray(p)

def profile(ring):
    edges=[]
    for a in ring:
        if np.linalg.norm(np.cross(a[3]-a[0],a[1]-a[0]))<1e-7:
            edges.append(Part.makeLine(V(*a[0]),V(*a[-1])))
        else:
            curve=Part.BezierCurve()
            curve.setPoles([V(*p) for p in a])
            edges.append(curve.toShape())
    return Part.Wire(edges)

def loft(rings,split=(),start=None,end=None):
    """Longitudinal splines across the same eight profile intervals.
    Adjacent housings share the exact profile and tangents at each join.
    """
    arr=np.array(rings)
    t=np.r_[0,np.cumsum(np.sqrt(np.mean(np.sum(np.diff(arr,axis=0)**2,axis=-1),axis=(1,2))))]
    def tangent(direction):
        if direction is None:return [(2,np.zeros_like(arr[0]))]
        return [(1,np.broadcast_to(direction,arr[0].shape))]
    bc=(tangent(start),tangent(end))
    fit=make_interp_spline(t,arr,k=3,bc_type=bc)
    knots,mult=np.unique(fit.t,return_counts=True)
    surfaces=[]
    for j in range(8):
        s=Part.BSplineSurface()
        s.buildFromPolesMultsKnots([[V(*p) for p in row] for row in fit.c[:,j].transpose(1,0,2)],
          [4,4],mult.tolist(),[0.,1.],knots.tolist(),False,False,3,3)
        surfaces.append(s)
    result=[]
    limits=[0,*split,len(arr)-1]
    for a,b in zip(limits,limits[1:]):
        faces=[]
        for original in surfaces:
            s=original.copy()
            s.segment(0.,1.,float(t[a]),float(t[b]))
            faces.append(s.toShape())
        front=Part.Face(profile(arr[a]))
        back=Part.Face(profile(arr[b]))
        front.reverse()
        shell=Part.makeShell(faces+[front,back])
        if not shell.isClosed():
            raise ValueError('Profile surfaces failed to close')
        shape=Part.makeSolid(shell)
        if shape.Volume<0:shape.reverse()
        if not shape.isValid():raise ValueError(('Invalid loft',a,b))
        result.append(shape)
    return result

def saddle_end(x):
    return section((x,LAND_Y-SADDLE_DEPTH/2,SADDLE_Z),(0,0,SADDLE_HEIGHT/2),
                   (0,SADDLE_DEPTH/2,0),.25)
START=SADDLE_X+SADDLE_LENGTH/2
FINISH=SADDLE_X-SADDLE_LENGTH/2

def front_shell(offset):
    # Inner and outer X,Z of sections from tip to temple and over the helix.
    # The pad is offset to clear the canal and flares gently into the arm.
    data=[
    (12.4,-12.25,19.4,-12.25,-9.1,4.9,.78),
    (9.0,-11.90,22.7,-11.90,-9.1,8.4,.68),
    (7.5,-10.85,24.2,-10.85,-9.1,11.5,.59),
    (6.6,-8.9,25.0,-8.9,-9.1,13.1,.51),
    (6.0,-6.5,25.25,-6.5,-9.1,13.65,.47),
    (4.9,-.3,24.1,-.3,-9.1,13.7,.47),
    (3.9,5.9,23.2,5.9,-9.1,13.7,.47),
    (3.8,9.6,22.65,9.6,-9.1,13.3,.51),
    (4.35,12.1,21.9,12.1,-9.15,12.35,.58),
    (5.7,14.1,20.6,14.1,-9.25,10.25,.69),
    (7.05,16.4,18.1,16.4,-9.5,8.05,.82),
    (7.25,19.2,15.9,19.2,-9.65,6.45,.94),
    (6.65,24.,14.5,24.,-9.8,5.85,.96),
    (5.8,28.4,13.4,29.9,-10.05,5.77,.95),
    (4.6,31.8,11.4,35.75,-10.45,5.92,.90),
    (2.8,34.55,8.45,40.3,-10.95,6.15,.83),
    (1.0,36.28,5.0,43.45,-11.45,6.31,.68),
    (-.55,37.04,1.4,45.29,-11.75,6.39,.43)]
    rings=[]
    for i,(x,z,X,Z,y,d,k) in enumerate(data):
        y+=offset*np.clip((14-i)/5,0,1)
        rings.append(section(((x+X)/2,y,(z+Z)/2),((X-x)/2,0,(Z-z)/2),(0,d/2,0),k))
    rings.append(saddle_end(START))
    return loft(rings,end=[-1.,0.,0.])[0]

def rear_shell():
    rings=[saddle_end(FINISH)]
    # Lower and upper flank endpoints plus the local section depth.
    data=[
    (-24.9,37.13,-27.05,45.23,-11.65,6.3,.42),
    (-27.15,36.16,-31.75,43.72,-11.3,6.04,.74),
    (-29.34,34.08,-35.95,40.1,-10.74,5.86,.89),
    (-31.35,30.7,-39.45,35.08,-10.15,5.97,.93),
    (-32.9,26.66,-42.25,30.7,-9.76,6.53,.9),
    (-33.76,22.35,-45.,26.4,-9.32,7.88,.79),
    (-34.43,18.2,-48.5,22.6,-8.92,8.46,.68),
    (-35.16,14.32,-51.1,20.4,-8.55,8.45,.64),
    (-36.17,11.12,-53.35,19.56,-8.30,8.36,.6),
    (-37.5,8.94,-55.55,19.32,-8.01,8.28,.59),
    (-39.6,7.40,-58.4,19.39,-7.66,8.12,.57),
    (-42.85,6.43,-61.9,19.55,-7.21,7.96,.57),
    (-47.85,6.12,-64.8,19.69,-6.63,7.84,.57),
    (-55.45,6.22,-68.25,19.93,-5.65,7.68,.57),
    (-64.0,6.57,-71.85,20.01,-4.36,7.49,.58),
    (-69.7,6.9,-74.7,20.06,-3.01,7.28,.59),
    (-73.83,7.35,-77.1,19.97,-1.73,7.04,.62),
    (-76.4,8.03,-79.08,19.73,-.48,6.78,.68),
    (-78.16,8.98,-80.70,19.42,1.0,6.39,.75),
    (-79.92,10.21,-82.64,19.0,2.5,5.96,.82),
    (-81.95,11.16,-84.48,18.51,4.0,5.41,.87),
    (-84.3,11.77,-86.1,18.03,5.53,4.87,.92)]
    for x,z,X,Z,y,d,k in data:
        rings.append(section(((x+X)/2,y,(z+Z)/2),((X-x)/2,0,(Z-z)/2),(0,d/2,0),k))
    rings.append(band_start())
    return loft(rings,split=(15,),end=np.array([-.835,.55,-.03]))

def band_start():
    return section((-87.25,7.48,14.65),(0,0,BAND_HEIGHT/2),(.55*BAND_DEPTH/2,.835*BAND_DEPTH/2,0.),.958)

def neckband():
    # Continuous symmetric band. The ends follow the taper of the two rear housings.
    r=[band_start()]
    r[0][:,:,1]-=HALF_SPAN
    for x,y,z,a in [(-91.8,-64.57,14.26,39),(-97.8,-59.,13.7,47),(-104.5,-50.8,13.1,56),
                    (-110.05,-40.1,12.58,67),(BAND_BACK+2.5,-28.,12.15,75),
                    (BAND_BACK+.57,-14.,11.8,85),(BAND_BACK,0,11.68,90)]:
        s,c=np.sin(np.radians(a)),np.cos(np.radians(a))
        r.append(section((x,y,z),(0,0,BAND_HEIGHT/2),(s*BAND_DEPTH/2,c*BAND_DEPTH/2,0.),.958))
    r+= [ring*np.array([1,-1,1]) for ring in r[-2::-1]]
    return loft(r,start=[-.835,.55,-.03],end=[.835,.55,.03])[0]

def check_shape(sh):
    return sh.isValid() and sh.isClosed() and sh.Volume>0

def tile(w,h,d,rounding,fillet=.16):
    body=Part.makeBox(w,d,h,V(-w/2,-d,-h/2))
    body=body.makeFillet(rounding,[e for e in body.Edges if e.BoundBox.YLength>d*.99])
    if fillet:
        body=body.makeFillet(fillet,[e for e in body.Edges if e.BoundBox.YMin>-.001])
    return body

def placed(sh,x,y,z,angle=0.,pitch=0.,roll=0.,drop=0.):
    if drop: sh.translate(V(0,-drop,0))
    if roll: sh.rotate(V(),V(0,1,0),roll)
    if pitch: sh.rotate(V(),V(1,0,0),pitch)
    if angle: sh.rotate(V(),V(0,0,1),angle)
    sh.translate(V(x,y,z))
    return sh

def unit(sh,tag):
    if len(sh.Solids)!=1 or not check_shape(sh.Solids[0]):
        raise ValueError((tag,'bad solid',len(sh.Solids),sh.Volume))
    return sh.Solids[0]

def saddle(contact):
    # True straight extrusion. A 0.52 mm deep pocket backs the electrode carrier.
    # Preserve the exact extruded section as NURBS for the STEP kernel.
    blank=Part.Face(profile(saddle_end(START))).extrude(V(-SADDLE_LENGTH,0,0)).toNurbs()
    recessed=placed(tile(17.8,5.95,1.02,2.76,.2),SADDLE_X,LAND_Y+.5,SADDLE_Z)
    plate=placed(tile(*ELECTRODE,3.7,1.98,.16),SADDLE_X,contact[0],SADDLE_Z,*contact[1:])
    base=blank.cut(recessed)
    clip=Part.makeBox(36,12,16,V(SADDLE_X-18,LAND_Y+.5,SADDLE_Z-8))
    return base,recessed,plate.common(clip)

def front_parts(offset,optic):
    front=front_shell(offset)
    # The optical glass follows a tilted skin-facing plane. Seal and window share a face.
    pos=(OPTIC_X,optic[0],OPTIC_Z,*optic[1:],OPTIC_ROLL)
    seal=placed(tile(12.4,17.2,6.,5.15,.44),*pos,drop=1.28)
    glass=placed(tile(*WINDOW,1.28,1.9,.19),*pos)
    # Simple external control cap on a contrasting elastomer surround.
    keypos=(14.5,-16.83+offset,1.55,180.,0.,9.)
    trim=placed(tile(6.48,13.4,5.0,3.18,.22),*keypos,drop=.59)
    button=placed(tile(5.28,12.17,.59,2.59,.31),*keypos)
    return front,seal.cut(front),glass,trim.cut(front),button

def posterior(rear,side):
    # Recess the stem in the sloped arm. The exposed cushion follows the
    # contact plane, while the mounting pocket remains fully backed by the arm.
    y,yaw,pitch=REAR_FACE[side]
    pose=(REAR_X,y,REAR_Z,yaw,pitch,REAR_ROLL)
    electrode=placed(tile(*REAR_ELECTRODE,.85,2.12,.16),*pose)
    carrier=placed(tile(13.35,5.9,6.28,2.83,.20),*pose,drop=.85)
    return rear.cut(carrier),carrier,electrode

def parts():
    rear,boot=rear_shell()
    result={}
    for side,(offset,eeg,optic) in ADJUST.items():
        front,seal,glass,bezel,key=front_parts(offset,optic)
        housing,carrier,metal=saddle(eeg)
        shell,carrier2,metal2=posterior(rear,side)
        elements=[
            ('front arm',front,'coral'),('temple cushion',seal,'soft'),
            ('PPG window',glass,'glass'),('control surround',bezel,'seat'),
            ('control cap',key,'switch'),('flat saddle',housing,'coral'),
            ('EEG carrier 1',carrier,'soft'),('EEG electrode 1',metal,'contact'),
            ('EEG carrier 2',carrier2,'soft'),('EEG electrode 2',metal2,'contact'),
            ('rear housing',shell,'coral'),('band transition',boot,'slate')]
        for suffix,shape,material in elements:
            name=side+' '+suffix
            sh=unit(shape.copy(),name)
            sh.translate(V(0,-HALF_SPAN,0))
            if side=='Left': sh=sh.mirror(V(),V(0,1,0))
            result[name]=(unit(sh,name),material)
    result['Band continuous return']=(unit(neckband(),'band'),'slate')
    return result

def triangulate(shape):
    mesh=MeshPart.meshFromShape(Shape=shape,LinearDeflection=.025,
                                 AngularDeflection=.18,Relative=False)
    if not mesh.isSolid(): raise ValueError('Mesh is open')
    pts,f=mesh.Topology
    v=np.array([tuple(p) for p in pts])
    f=np.array(f)
    if np.einsum('ij,ij->',np.cross(v[f[:,0]],v[f[:,1]]),v[f[:,2]])<0:
        f=f[:,::-1].copy()
    return v,f

def viewer(glb,out):
    template=ROOT/'viewer.html.in'
    if template.is_file():
        text=template.read_text(encoding='utf-8')
        assert text.count('__MODEL_BASE64__')==1
        (out/'EEG-08.html').write_text(text.replace('__MODEL_BASE64__',
             base64.b64encode(glb.read_bytes()).decode('ascii')),encoding='utf-8')

def export(out=ROOT,preview=False):
    shapes=parts()
    meshes=[]
    for name,(sh,m) in shapes.items():
        if not preview: sh.check(True)
        v,f=triangulate(sh)
        meshes.append((name,v,f,*MAT[m]))
    glb=out/'EEG-08.glb'
    write_glb(glb,meshes)
    viewer(glb,out)
    print('XYZ mm',np.ptp(np.vstack([g[1] for g in meshes]),axis=0),'parts',len(shapes),flush=True)
    if not preview:
        path=out/'EEG-08.step'
        Part.makeCompound([s for s,m in shapes.values()]).exportStep(str(path))
        check=Part.read(str(path))
        assert len(check.Solids)==len(shapes) and all(check_shape(s) for s in check.Solids)
        print('Verified STEP',len(shapes),'closed solids')
    return meshes

if __name__=='__main__':
    export(preview='--preview' in sys.argv)
