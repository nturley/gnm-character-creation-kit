from cm import *
from scipy.optimize import nnls
M=220;k=np.arange(M)+.5;ph=np.arccos(1-2*k/M);th=np.pi*(1+5**.5)*k;W=np.c_[np.cos(th)*np.sin(ph),np.cos(ph),np.sin(th)*np.sin(ph)]   # canonical directions
Tv=np.zeros((N,M),np.float32);S=700;R0=.24;c0=C.mean(0)
for j,w in enumerate(W):
  a=np.cross(w,[0,1,0] if abs(w[1])<.9 else [1,0,0]);a/=np.linalg.norm(a);b=np.cross(w,a);P=C-c0;xy=np.c_[P@a,P@b]/(2*R0)*S+S/2;z=-(P@w)
  _,zb,_=ras(xy[T],z[T][...,None],S,S,0,False);zz=zb.copy()
  p=C+NC*.0012-c0;q=np.c_[p@a,p@b]/(2*R0)*S+S/2;zi=-(p@w);ix=np.clip(q.astype(int),0,S-1);vis=zi<zz[ix[:,1],ix[:,0]]+.0012
  Tv[:,j]=vis*np.maximum(NC@w,0)
# shoulders beyond the mesh block light from below: darken directions from under
Tv*=np.where(W[:,1]<-.35,.35,1);Tv*=4/M;np.savez('transfer.npz',T=Tv,W=W)
bad=g('upper_lip')|g('lower_lip')|g('eyes')|g('eye_sockets')|g('mouth_sock')|g('eyelid_shrinkwrap')|~g('skin_exterior')
br=g('left_brow_region')|g('right_brow_region')
out={}
for v in('front','side'):
  X,P,R,cos=view(v);im=cv2.imread(f'fr/{v}.png')[...,::-1];l=lin(im/255.).astype(np.float32);b=cv2.GaussianBlur(l,(0,0),5);_,zb,_=ras(P[T],X[T][...,2:],1728,2304,0,False)
  xi=np.clip(np.round(P).astype(int),0,[1727,2303]);vis=(X[:,2]<zb[xi[:,1],xi[:,0]]+.002)&(cos>.3);h=np.load(f'mask_{v}.npz');okm=cv2.erode(((h['hide']==0)&(h['sk']>0)).astype(np.uint8),np.ones((25,25)))
  use=vis&~bad&~br&(okm[xi[:,1],xi[:,0]]>0);use&=(C[:,1]>.15);rgb=b[xi[:,1],xi[:,0]];y=rgb@[.2,.7,.1];w=cos.clip(0,1)*use
  A=Tv.astype(float);reg=.35*np.sqrt(w.sum()/M);L0=np.eye(M)-1/M
  ww=w.copy()
  for it in range(12):
    s=np.sqrt(ww)[:,None];x,_=nnls(np.vstack([A[use]*s[use],reg*np.eye(M)*.12,reg*.05*L0]),np.r_[(y[use]*s[use,0]),np.zeros(2*M)]);e=(y-A@x)/np.maximum(A@x,1e-4);ww=w*np.where(e>.0,1/(1+(e/.10)**2),1/(1+(e/.22)**2))
  sh=A@x;print(v,use.sum(),'resid %',np.percentile(np.abs(e[use]),[50,90]).round(3),'shade range',np.percentile(sh[use],[5,50,95]).round(3),'main dir (canon)',(W*x[:,None]).sum(0)/x.sum());out[v]=x
np.savez('light.npz',**out)
o=[]
for v in out:
  X,P,R,cos=view(v);sh=Tv@out[v];s,zb,m=ras(P[T],np.dstack([X[T][...,2:],sh[T][...,None]]),1728,2304,0);im=cv2.imread(f'fr/{v}.png');l=lin(im/255.);a=(l/np.maximum(s[...,1:],.03)*.25)*m[...,None];o+=[im,(srgb(s[...,1:]*np.ones(3)*1.)*255).clip(0,255).astype(np.uint8),(srgb(a.clip(0,1))*255).astype(np.uint8)]
cv2.imwrite('t.jpg',cv2.resize(np.hstack([k[300:1500,250:1450] for k in o]),None,fx=.27,fy=.27,interpolation=3))
