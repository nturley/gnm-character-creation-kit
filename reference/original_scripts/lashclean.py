
from cm import *
Z=4096;im=cv2.imread('skin_noeyes.png');uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;W=np.zeros((Z,Z),np.float32);wide=W.copy();dm=np.full((Z,Z),99,np.float32);pos=np.load('uvpos.npy').astype(np.float32)
for sd in(1,-1):
  th=np.nonzero((g('eyelid_thickness')|g('eyelid_shrinkwrap'))&(C[:,0]*sd>0))[0];d=cKDTree(C[th]).query(C)[0]*1000;t=T[(d[T]<16).all(1)&g('skin')[T].all(1)];u=uv[(d[T]<16).all(1)&g('skin')[T].all(1)]
  o,_,m=ras(u,d[t][...,None],Z,Z);W=np.maximum(W,np.where(m>0,np.clip((5.0-o[...,0])/1.3,0,1),0));wide=np.maximum(wide,np.where(m>0,np.clip((15-o[...,0])/6,0,1),0));dm=np.minimum(dm,np.where(m>0,o[...,0],99))
c=cv2.morphologyEx(im,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(23,23)));c=cv2.GaussianBlur(c,(0,0),3.5);hp=im.astype(np.float32)-cv2.GaussianBlur(im,(0,0),3);W=cv2.GaussianBlur(W,(0,0),8)[...,None]*.92
o=im*(1-W)+W*(c.astype(np.float32)*.93+np.clip(hp,-6,6));
pos=np.load('uvpos.npy').astype(np.float32);l=lin(o.clip(0,255)[...,::-1]/255.).astype(np.float32);Y=l@np.array([.25,.65,.1],np.float32);ref=lin(np.array([198,146,116])/255.);ref=ref/(ref@[.25,.65,.1]);wide=cv2.GaussianBlur(wide,(0,0),14)[...,None]
chrom=l/np.maximum(Y,1e-3)[...,None];warm=ref*np.array([1.05,.985,.95]);l=(chrom*(1-.6*wide)+warm*.6*wide)*(Y*(1+.10*wide[...,0]))[...,None]
cyy=C[g('eyelid_shrinkwrap'),1].mean();outer=np.clip((np.abs(pos[...,0])-.020)/.022,0,1);up=pos[...,1]>cyy+.0005*0-.001
band=np.exp(-(dm/np.where(up,1.15,.8))**2)*np.where(up,.74+.18*outer,.10*outer);band=cv2.GaussianBlur(band.astype(np.float32),(0,0),2.5);l*=(1-band[...,None]*np.array([.955,.945,.93],np.float32))
rim=np.exp(-(dm/1.0)**2)*(~up);rim=cv2.GaussianBlur(rim.astype(np.float32),(0,0),3)[...,None]*.75;l=l*(1-rim)+rim*np.array([.52,.25,.20],np.float32)
o=srgb(l.clip(0,1))[...,::-1]*255
cv2.imwrite('skin_color.png',o.clip(0,255).astype(np.uint8));ys,xs=np.nonzero(W[...,0]>.3);b=(ys.min()-60,ys.max()+60,xs.min()-60,xs.max()+60);cv2.imwrite('t2.jpg',np.vstack([im[b[0]:b[1],b[2]:b[3]],o[b[0]:b[1],b[2]:b[3]].astype(np.uint8)]))
