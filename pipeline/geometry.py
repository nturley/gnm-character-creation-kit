# shared geometry: the fitted head, cameras, colour conversion and the triangle rasteriser
import numpy as np,cv2,ctypes as ct
import os,json,sys
CFG=json.load(open(os.environ['KIT_CHARACTER'],encoding='utf-8'))
_l=ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'_native','ras.so'));_f=np.ctypeslib.ndpointer(np.float32,flags='C');_u=np.ctypeslib.ndpointer(np.uint8,flags='C')
def ras(xy,at,W,H,zi=-1,want=True):
  """xy (T,3,2) at (T,3,K)"""
  xy=np.ascontiguousarray(xy,np.float32);at=np.ascontiguousarray(at,np.float32);K=at.shape[2];o=np.zeros((H,W,K),np.float32) if want else None;z=np.full((H,W),1e9,np.float32);m=np.zeros((H,W),np.uint8)
  _l.ras(len(xy),xy.ctypes.data_as(ct.c_void_p),at.ctypes.data_as(ct.c_void_p),K,zi,W,H,o.ctypes.data_as(ct.c_void_p) if want else None,z.ctypes.data_as(ct.c_void_p),m.ctypes.data_as(ct.c_void_p));return o,z,m
STAGE=os.environ.get('KIT_SHAPE','final')   # 'refined' = before the eyelids are moved
D=np.load('shape_v3.npz' if STAGE=='final' else 'shape_v2.npz');nm=list(D['names']);VN=list(D['vgn']);G=D['vg'];G=G if G.shape[0]==len(VN) else G.T;g=lambda k:G[VN.index(k)]>.5
Q=D['quads'];T=np.vstack([Q[:,[0,1,2]],Q[:,[0,2,3]]]);UV=np.load('quv.npy');UT=np.vstack([UV[:,[0,1,2]],UV[:,[0,2,3]]])
C=np.load('canon.npy')+np.load('d3.npy')+(np.load('dl.npy') if STAGE=='final' else 0);N=len(C);mask=g('hockey_mask')
from scipy.spatial import cKDTree
mir=cKDTree(C).query(C*[-1,1,1])[1]
def normals(X):
  f=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]);o=np.zeros_like(X)
  for k in range(3):np.add.at(o,T[:,k],f)
  return o/np.maximum(np.linalg.norm(o,axis=1,keepdims=True),1e-12)
NC=normals(C)
if (NC[g('nose_region')][:,2]).mean()<0:NC=-NC
def view(v):
  i=nm.index(v);X=D['one'][i];P=X[:,:2]/X[:,2:]*D['F'][i]+[864,1152];a,b=C[mask],X[mask];U,S,Vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));e=np.sign(np.linalg.det(U@Vt));R=(U@np.diag([1,1,e])@Vt).T
  n=NC@R.T;cos=-(n*X).sum(1)/np.linalg.norm(X,axis=1);return X,P,R,cos
lin=lambda s:np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
srgb=lambda l:np.where(l<=.0031308,l*12.92,1.055*np.maximum(l,1e-9)**(1/2.4)-.055)
