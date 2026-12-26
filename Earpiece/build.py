"""Right earpiece, concept 01.  Run using FreeCAD's Python next to sculta.exe on PATH."""
from pathlib import Path
import base64
import math
import os
import subprocess
import sys

import FreeCAD as App
import Part
import MeshPart
import numpy as np
from scipy.interpolate import make_interp_spline

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
V = App.Vector
# Approximate image scale and local origin. Lengths in the CAD and Sculta files are mm.
MM_PER_PIXEL = 0.22
ORIGIN = (664, 666)
REAR_OFFSET = 17.0    # depth of the centre of the posterior pod behind the face
DIAL_RADIUS = 6.58
CABLE_RADIUS = 1.43
N = 32                # control stations per closed cross-section


def point(x, y, depth):
    return np.array(((x - ORIGIN[0])*MM_PER_PIXEL, depth,
                     (ORIGIN[1] - y)*MM_PER_PIXEL))


def station(a, b, depth, thickness, fullness=0):
    """An oblong section. a and b describe the inner & outer edges in photo space."""
    a, b = point(*a, depth), point(*b, depth)
    t = np.arange(N)[:, None] * (2*math.pi/N)
    c, s = np.cos(t), np.sin(t)
    # A short nearly flat land on each face fades to a softer, round hook.
    return ((a + b)/2 + (b - a)/2*c*(1 + .62*fullness*s*s)
            + np.array([0, thickness/2, 0])*s*(1 + fullness*c*c))


def skin(rings):
    """Interpolate a periodic cubic B-spline skin through each profile."""
    xyz = np.stack(rings)
    ds = np.sqrt(np.mean(np.sum(np.diff(xyz, axis=0)**2, axis=2), axis=1))
    ts = np.r_[0, np.cumsum(ds)]
    # The interpolation kernel for a uniform periodic cubic is [1,4,1]/6.
    eye = np.eye(N)
    poles = np.linalg.inv((4*eye + np.roll(eye, 1, 0) + np.roll(eye, -1, 0))/6)
    rows = np.einsum("ij,kjl->kil", poles, xyz)
    fit = make_interp_spline(ts, rows, k=3)
    knots, mult = np.unique(fit.t, return_counts=True)
    surf = Part.BSplineSurface()
    surf.buildFromPolesMultsKnots(
        [[V(*p) for p in row] for row in fit.c.transpose(1,0,2)],
        [1]*(N+1), mult.tolist(), list(range(N+1)), knots.tolist(), True, False, 3, 3)
    return surf, ts


def solid_section(surface, start, stop):
    """Trim the master skin. A matching pair of closed isocurves caps each solid."""
    patch = surface.copy()
    patch.segment(0., float(N), float(start), float(stop))
    face = patch.toShape()
    ends = [Part.Face(Part.Wire([edge])) for edge in face.Edges if edge.isClosed()]
    assert len(ends) == 2, len(ends)
    for cap in ends:
        cap.reverse()
    shape = Part.makeSolid(Part.makeShell([face] + ends))
    if shape.Volume < 0:
        shape.reverse()
    return shape


def main_skin():
    rear = REAR_OFFSET
    # The first coordinate pair traces the inside of the hook from the bottom of
    # the control pod, over the helix, to the rear boot. The second traces the outside.
    # The last three columns give centre depth, full thickness and cheek fullness.
    sections = [
        ((658,710), (663,710), 6.25,  .72, .10),
        ((646,708), (674,708), 6.25, 5.85, .17),
        ((634,703), (685,703), 6.25, 9.0,  .28),
        ((623,694), (695,694), 6.25, 11.7, .39),
        ((615,683), (701,683), 6.25, 12.4, .46),
        ((611,669), (707,669), 6.25, 12.5, .46),
        ((612,654), (712,654), 6.25, 12.5, .46),
        ((617,639), (717,637), 6.30, 12.15,.42),
        ((627,626), (720,625), 6.43, 11.45,.34),
        ((641,616), (723,614), 6.54, 10.5, .28),
        ((659,609), (725.3,606), 6.62, 9.65, .24),
        ((677,601), (726.7,600), 6.70, 8.96, .18),
        ((687,593), (727.3,596), 6.85, 8.60, .16),
        ((691,581), (727.6,589), 7.10, 8.28, .12),   # mould split
        ((691,568), (726,573), 7.50, 7.55, .10),
        ((686,557), (721,553), 8.15, 6.95, .08),
        ((674,545), (708,536), 9.10, 6.35, .08),
        ((655,534), (684,521), 10.5, 5.76, .04),
        ((634,526), (657,514), 12.0, 5.22, .04),
        ((614,528), (626,515), 13.3, 4.80, .04),
        ((594,535), (597,522), 14.4, 4.68, .04),
        ((576,548), (573,534), rear-1.6, 4.8, .06),
        ((561,566), (548,554), rear-.9, 5.12,.08),
        ((553,589), (534,578), rear-.4, 5.85,.12),
        ((551,614), (523,604), rear, 7.00,.16),    # mould split
        ((552,635), (518,625), rear+.2, 8.24,.22),
        ((555,655), (517,648), rear+.3, 9.06,.26),
        ((560,676), (519,672), rear+.35,9.40,.28),
        ((566,696), (524,695), rear+.35,9.16,.26),
        ((571,709), (530,715), rear+.25,8.48,.24),
        ((574,717), (536,725), rear+.12,7.68,.24),
        ((576,723), (544,731), rear,7.12,.20),    # strain relief
    ]
    return [station(*s) for s in sections]


def check(name, body):
    if not body.isValid() or len(body.Solids) != 1 or body.Volume <= 0:
        print(name, body.isValid(), len(body.Solids), body.Volume, flush=True)
        body.check(True)
        raise ValueError("Expected a single valid solid for " + name)
    print("%-18s %8.2f mm^3" % (name,body.Volume), flush=True)
    return body


def mouldings(rings):
    # Cut two narrow bands from the same continuous surface. Project each seam
    # section to a plane so neighbouring solids have identical planar end caps.
    _, t = skin(rings)
    guide = make_interp_spline(t, np.stack(rings), k=3)
    positions = [0]
    shapes = []
    for i, ring in enumerate(rings):
        if i in (13, 24):
            for delta in (-.09, .09):
                coords = guide(t[i]+delta)
                centre = coords.mean(0)
                normal = np.linalg.svd(coords - centre, full_matrices=False)[2][-1]
                positions.append(len(shapes))
                shapes.append(coords - np.outer((coords-centre) @ normal, normal))
        else:
            shapes.append(ring)
    positions.append(len(shapes)-1)
    surf, ts = skin(shapes)
    return [solid_section(surf, ts[i], ts[j]) for i, j in zip(positions, positions[1:])]


def boot_skin(ring):
    r = REAR_OFFSET
    # Flexible right-angle cable exit, paired edges from the same photo.
    sections = [
        ((580,733), (546,738), r+.2, 7.75, .16),
        ((584,746), (547,745), r+.4, 8.00, .11),
        ((583,757), (546,751), r+.65, 7.68, .10),
        ((577,768), (544,755), r+.85, 7.16, .10),
        ((566,777), (541,757), r+1.1, 6.54, .08),
        ((551,781), (536,758), r+1.35, 5.90, .06),
        ((538,782), (531,759), r+1.6, 5.28, .04),
        ((534,781), (529,760), r+1.66, 4.85, .04),
    ]
    rows = [ring] + [station(*s) for s in sections]
    surf, ts = skin(rows)
    return solid_section(surf,0,ts[-1]), rows[-1]


def cable(points, radius, start_vector=None, end_vector=None):
    # Parallel-transport circular, normal cross sections along the guide.
    points = np.array(points)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    spline = make_interp_spline(knots, points, k=3)
    rows = []
    side = np.array([0., 1., 0.])
    for j, t in enumerate(np.linspace(0,knots[-1],27)):
        tangent = spline(t, 1)
        if j == 0 and start_vector is not None:
            tangent = start_vector
        if j == 26 and end_vector is not None:
            tangent = end_vector
        axis = tangent / np.linalg.norm(tangent)
        side = side - (side @ axis)*axis
        side /= np.linalg.norm(side)
        theta = np.arange(N)[:, None]*2*math.pi/N
        rows.append(spline(t)+radius*(np.cos(theta)*side+np.sin(theta)*np.cross(axis,side)))
    surface, ts = skin(rows)
    return solid_section(surface,0,ts[-1])


def arc_slot(radius, width, start, stop):
    # Rounded, concentric inset following the button, angles in degrees.
    def xy(a, dr, tangent=0):
        t = math.radians(a)
        return V((radius+dr)*math.cos(t)-tangent*math.sin(t), -2,
                 (radius+dr)*math.sin(t)+tangent*math.cos(t))
    w, m = width/2, (start+stop)/2
    outer = Part.Arc(xy(start,w), xy(m,w), xy(stop,w))
    end = Part.Arc(xy(stop,w), xy(stop,0,w), xy(stop,-w))
    inner = Part.Arc(xy(stop,-w), xy(m,-w), xy(start,-w))
    begin = Part.Arc(xy(start,-w), xy(start,0,-w), xy(start,w))
    loop = Part.Wire([a.toShape() for a in (outer,end,inner,begin)])
    return Part.Face(loop).extrude(V(0,4,0))


def turn(profile, rx, rz, base):
    # The Sculta revolve command below takes the same radius/height data.
    outline = [V(x,0,z) for x,z in profile]
    section = Part.Face(Part.makePolygon(outline + [outline[0]]))
    part = section.revolve(V(),V(0,0,1),360)
    part.rotate(V(),V(1,0,0),rx)
    part.rotate(V(),V(0,0,1),rz)
    part.translate(V(*base))
    return part


MATERIALS = {
    'Porcelain': ((.955,.918,.862), .02,.34),
    'Soft_hook': ((.982,.947,.897), 0,.54),
    'Joint': ((.645,.589,.514), .08,.52),
    'Elastomer': ((.905,.859,.796), 0,.6),
    'Shadow': ((.20,.173,.148), .22,.4),
    'Champagne': ((.818,.756,.637), .79,.32),
    'Indicator': ((.255,.307,.367), .23,.23),
    'Taupe': ((.626,.561,.475), .21,.47),
}
shapes = {}
source = ['# Over-ear earpiece / right side. Dimensions in millimetres.',
          '# Rebuild with sculta eval --scene --strict --out Earpiece.glb Earpiece.sculta',
          '# Run from this directory. The curved shells live in parts/.',
          'units("mm")', 'smooth(55)', '']


def values(xs):
    return '(' + ','.join(f'{x:.7g}' for x in xs) + ')'


def add(name, shape, material, group, model=None):
    shapes[name] = check(name, shape)
    if model is None:
        file = Path('parts') / (name + '.stl')
        mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=.023,
                                      AngularDeflection=.16, Relative=False)
        if not mesh.isSolid():
            raise ValueError('Open mesh on '+name)
        mesh.write(str(file))
        model = f'load("{file.as_posix()}")'
    color, metal, rough = MATERIALS[material]
    source.extend([f'{name} = {model}',
                   f'  | mat("{material}", color={values(color)}, metallic={metal}, roughness={rough})',
                   f'  | group("{group}")',''])


def lathe(name, profile, rx, rz, position, material, group):
    shape = turn(profile,rx,rz,position)
    # Explicit closures keep the profile data identical for both kernels.
    lathe_data = ','.join(values(p) for p in profile + [profile[0]])
    model = (f'revolve([{lathe_data}], segs=96)\n'
             f'  | rot({rx},0,{rz}) | move{values(position)}')
    add(name,shape,material,group,model)


def build():
    Path('parts').mkdir(exist_ok=True)
    rings = main_skin()
    front, seam1, bridge, seam2, rear = mouldings(rings)
    # Actual blind recess for the circular control, with a dark annular gasket.
    r = DIAL_RADIUS
    front = front.cut(Part.makeCylinder(r+.36,6.40,V(0,-4,0),V(0,1,0)))
    for name, color, radius, width, start, end in [
          ('Status_light','Indicator',r+2.42,1.35,169,201),
          ('Upper_inlay','Taupe',r+2.54,1.03,44,65)]:
        tool = arc_slot(radius, width, start, end)
        # Preserve the local curvature on each inset, 0.12 mm below the shell.
        inset = front.common(tool)
        inset.translate(V(0,.12,0))
        front = front.cut(tool)
        inset = inset.common(tool)
        add(name, inset, color,'Control')
    add('Face_housing', front, 'Porcelain','Housing')
    add('Front_seam',seam1,'Joint','Hook')
    add('Ear_hook',bridge,'Soft_hook','Hook')
    add('Rear_seam',seam2,'Joint','Hook')
    add('Rear_housing',rear,'Porcelain','Housing')
    boot, end = boot_skin(rings[-1])
    add('Cable_boot',boot,'Soft_hook','Tail')

    lathe('Bezel', [(r+.045,-2.40),(r+.353,-2.40),(r+.353,-.87),
           (r+.32,-.61),(r+.28,-.26),(r+.23,-.14),(r+.14,-.12),(r+.045,-.16)],
           90,0,(0,0,0),'Shadow','Control')
    lathe('Button', [(0,-2.40),(r,-2.40),(r,-.18),(r-.02,-.015),(r-.09,.14),
          (r-.21,.26),(r-.39,.33),(r-.73,.376),(r*.70,.447),(r*.48,.504),
          (r*.25,.54),(0,.55)],90,0,(0,0,0),'Champagne','Control')

    # The end fitting and return loop are inferred from the visible neck cable.
    base = point(436,798,REAR_OFFSET+7)
    rx, rz = 108, -63
    dx, dz = math.radians(rx), math.radians(rz)
    axis = np.array((math.sin(dx)*math.sin(dz),-math.sin(dx)*math.cos(dz),math.cos(dx)))
    path = [end.mean(0),point(515,774,REAR_OFFSET+2.5),point(484,780,REAR_OFFSET+4.55),
            point(454,790,REAR_OFFSET+6.72),base-axis*1.65,base]
    lead = cable(path,CABLE_RADIUS,np.array([-21.,0,-5.]),axis)
    add('Lead',lead,'Elastomer','Tail')
    lathe('End_fitting',[(0,0),(3.6,0),(4.18,.16),(4.67,.53),(4.96,1.09),
          (5.04,1.72),(5.04,6.3),(4.99,6.86),(4.77,7.38),(4.37,7.75),
          (3.92,7.92),(0,7.92)],rx,rz,base,'Porcelain','Tail')
    loop = cable([point(x,y,REAR_OFFSET+d) for x,y,d in [
        (410,810,5.9),(398,818,5.8),(390,826,6.3),(386,837,6.92),(390,844,7.12),
        (401,844,7.06),(412,840,6.53),(418,830,5.24),(419,819,4.6)]],.64)
    loop = loop.cut(shapes['End_fitting'])
    add('Return_loop',loop,'Elastomer','Tail')
    Path('Earpiece.sculta').write_text('\n'.join(source),encoding='ascii')
    Part.makeCompound(list(shapes.values())).exportStep('Earpiece.step')
    subprocess.run(['sculta','eval','--strict','--scene','--out','Earpiece.glb',
                    '--render','profile.png','--view','front','--size','840',
                    'Earpiece.sculta'],check=True)


if __name__ == "__main__":
    build()
