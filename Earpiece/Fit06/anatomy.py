"""IHA v1 right-ear coordinates and distance measurements, all lengths in mm.
Roden & Blau (2020/2021), https://doi.org/10.5281/zenodo.5528766
The input meshes and adapted ear data are CC BY-NC-SA 4.0.
"""
import numpy as np
import os, zipfile, hashlib
from pathlib import Path
from scipy.spatial import cKDTree

LOCAL_ARCHIVE=Path(__file__).resolve().parent/'fit-data'/'IHA_database_v1.zip'
ARCHIVE=Path(os.environ.get('EAR_ARCHIVE',LOCAL_ARCHIVE))
TMP=Path(os.environ.get('FIT_TMP',ARCHIVE.parent))

def read(i):
    name=f'IHA_database_{i:02d}.ply'
    with zipfile.ZipFile(ARCHIVE) as src:
        blob=src.read('IHA_database_v1/'+name)
    hdr,raw=blob.split(b'end_header\n',1)
    n=int(hdr.split(b'element vertex ')[1].split()[0])
    pts=np.frombuffer(raw,dtype='<f4',count=n*3).reshape(-1,3).astype(float)
    faces=np.frombuffer(raw,dtype=[('size','u1'),('f','<3i')],offset=n*12)
    assert np.all(faces['size']==3)
    return pts,faces['f'].copy()

def crop(v,f,lo,hi):
    mask=((v>=lo)&(v<=hi)).all(1)
    faces=f[mask[f].any(1)]
    ids,indices=np.unique(faces.ravel(),return_inverse=True)
    return v[ids],indices.reshape(-1,3).astype(np.int32)

def section(v,f,dim,value):
    tri=v[f]
    m=tri[:,:,dim]>value
    tri=tri[m.any(1)&~m.all(1)]
    a=tri.reshape(-1,3)
    b=np.roll(tri,1,axis=1).reshape(-1,3)
    keep=(a[:,dim]>value)!=(b[:,dim]>value)
    a,b=a[keep],b[keep]
    p=a+(b-a)*((value-a[:,dim])/(b[:,dim]-a[:,dim]))[:,None]
    return p.reshape(-1,2,3)

def poly(v,f):
    from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pv=vtkPoints()
    pv.SetData(numpy_to_vtk(v,deep=True))
    c=vtkCellArray()
    c.SetData(3,numpy_to_vtkIdTypeArray(f.ravel().astype(np.int64),deep=True))
    a=vtkPolyData()
    a.SetPoints(pv)
    a.SetPolys(c)
    return a


def oriented(i):
    v,f=read(i)
    if np.einsum('ij,ij->',np.cross(v[f[:,0]],v[f[:,1]]),v[f[:,2]])<0:
        f=f[:,::-1].copy()
    skin=np.median(v[(np.abs(v[:,0]-14)<3)&(np.abs(v[:,2])<4)&(v[:,1]<-30),1])
    v[:,1]-=skin
    return v,f


def raster(v,f,lo=(-54,-39,-43),hi=(40,22,57),pitch=.4):
    from vtkmodules.vtkImagingStencil import vtkPolyDataToImageStencil, vtkImageStencilToImage
    from vtkmodules.util.numpy_support import vtk_to_numpy
    n=np.rint((np.array(hi)-lo)/pitch).astype(int)
    ext=(0,n[0],0,n[1],0,n[2])
    r=vtkPolyDataToImageStencil()
    r.SetInputData(poly(v,f))
    r.SetOutputSpacing(pitch,pitch,pitch)
    r.SetOutputOrigin(*lo)
    r.SetOutputWholeExtent(*ext)
    fi=vtkImageStencilToImage()
    fi.SetInputConnection(r.GetOutputPort())
    fi.SetInsideValue(1)
    fi.SetOutsideValue(0)
    fi.SetOutputScalarTypeToUnsignedChar()
    fi.Update()
    return vtk_to_numpy(fi.GetOutput().GetPointData().GetScalars()).reshape(*(n[::-1]+1)).T.copy()


def exact(v,f):
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    # Clip away the opposite side of the head, keeping generous margins.
    d=vtkImplicitPolyDataDistance()
    d.SetInput(poly(*crop(v,f,[-70,-65,-55],[65,38,80])))
    assert d.EvaluateFunction([18,-28,0])>0
    assert d.EvaluateFunction([18,12,0])<0
    def query(p):
        out=vtkDoubleArray()
        out.SetNumberOfTuples(len(p))
        d.EvaluateFunction(numpy_to_vtk(np.ascontiguousarray(p,dtype=np.float64),deep=True),out)
        return vtk_to_numpy(out).copy()
    return query
