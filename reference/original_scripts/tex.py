from cm import *
from scipy.interpolate import RBFInterpolator
from sets_ import SETS
Z=4096;TT=np.load('transfer.npz')['T'];LX=np.load('light.npz');LM=np.load('lmi.npy')
def prep(v):
  X,P,R,cos=view(v);bgr=cv2.imread(f'fr/{v}.png');l=lin(bgr[...,::-1]/255.).astype(np.float32)
  # line features up: smooth warp from 3D landmark positions to where they are in the photo
  s_,zb,_=ras(P[T],X[T][...,2:],1728,2304,0,False);i=np.clip(np.round(P[LM]).astype(int),0,[1727,2303]);pts=D['pts'][nm.index(v)];r=pts-P[LM]
  ok=(X[LM,2]<zb[i[:,1],i[:,0]]+.002)&(cos[LM]>.25)&g('skin_exterior')[LM]&(np.linalg.norm(r,axis=1)<16)
  u,ui=np.unique(np.round(P[LM[ok]]),axis=0,return_index=True);src=P[LM[ok]][ui];dr=r[ok][ui]
  f=RBFInterpolator(src,dr,kernel='thin_plate_spline',smoothing=3e3,neighbors=60);wp=f(P);fade=np.clip((cKDTree(src).query(P)[0]-40)/80,0,1)[:,None];wp*=1-fade;print(v,'aligned on',len(src),'median shift px',np.median(np.linalg.norm(dr,axis=1)).round(1))
  # specular: white light added on top of skin colour
  k=l[...,2]/np.maximum(l[...,0],1e-3);h=np.load(f'mask_{v}.npz');sk=(h['sk']>0)&(h['hide']==0);kk=np.where(sk,k,.33).astype(np.float32);sm=cv2.resize(kk,None,fx=.125,fy=.125,interpolation=3);sm=cv2.erode(cv2.GaussianBlur(sm,(0,0),1.2),np.ones((9,9)));sm=cv2.resize(cv2.GaussianBlur(sm,(0,0),6),(1728,2304))+.012
  sp=np.clip((l[...,2]-sm*l[...,0])/(1-sm),0,None);sp=np.minimum(sp,.45*l[...,2])*sk;sp=cv2.GaussianBlur(sp.astype(np.float32),(0,0),1.2);d=l-.8*sp[...,None]
  sh=np.maximum(TT@LX[v],0);sh=(sh+.035)**.9;sh/=np.median(sh[(cos>.5)&g('hockey_mask')])
  # hair, brows excluded area for skin (brows stay)
  hair=h['hide'].copy();eye=np.zeros_like(hair)
  for e in('left_eye','right_eye'):
    q=pts[(np.abs(pts-P[g(e)].mean(0))<[70,45]).all(1)]
    if len(q)>3 and not(v=='side' and e=='right_eye'):cv2.fillConvexPoly(eye,cv2.convexHull(q.astype(np.int32)),1)
  haironly=(hair>0)&(cv2.dilate(eye,np.ones((15,15)))==0)
  good=((h['sk']>0)&~haironly).astype(np.float32);good=cv2.erode(good,cv2.getStructuringElement(2,(21,21)));good=cv2.GaussianBlur(good,(0,0),6)
  return X,P+wp,P,cos,zb,d.astype(np.float32),sh,good
A={v:prep(v) for v in('front','side')}
uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;skT=g('skin')[T].all(1)
def bake(v,m):
  X,Pw,P,cos,zb,d,sh,good=A[v];ix=mir if m else np.arange(N);at=np.c_[Pw,P,X[:,2],cos,sh][ix].astype(np.float32)
  o,_,ms=ras(uv[skT],at[T[skT]],Z,Z);mx,my=o[...,0]-.5,o[...,1]-.5
  px=cv2.remap(d,mx,my,cv2.INTER_LANCZOS4 if 0 else cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);z=cv2.remap(np.minimum(zb,9).astype(np.float32),o[...,2]-.5,o[...,3]-.5,cv2.INTER_NEAREST);gd=cv2.remap(good,mx,my,1)
  vis=cv2.erode((o[...,4]<z+.0025).astype(np.float32),np.ones((7,7)));vis=cv2.GaussianBlur(vis,(0,0),4)
  w=np.clip((o[...,5]-.22)/.6,0,1)**2*vis**2*gd*ms;return px/np.maximum(o[...,6:],.12),w,ms
r=[bake('front',0),bake('side',0),bake('side',1)];ms=r[0][2]
c_,_,_=ras(uv[skT],np.c_[C,NC][T[skT]],Z,Z);x_,y_,z_=c_[...,0],c_[...,1],c_[...,2];np.save('uvpos.npy',c_.astype(np.float16))
wf,wl,wr=[k[1] for k in r]
# her left = +x (image right). keep each side's data on its own half
np.save('w3.npy',0)
half=np.clip(.5+x_/.012,0,1);wl*=half;wr*=1-half
fr=np.clip((NC[:,2]),0,1);wf=wf*1.0;wl*=.55;wr*=.55
W3=np.stack([wf,wl,wr]);np.save('w3.npy',W3.astype(np.float16));cov=W3.max(0);sharp=W3**3;sharp/=np.maximum(sharp.sum(0),1e-9)
np.savez('bake.npz',cov=cov.astype(np.float16),sharp=sharp.astype(np.float16),ms=ms)
for i,k in enumerate(r):np.save(f'bk{i}.npy',k[0].astype(np.float16))
v=[np.hstack([cv2.resize((srgb((k[0]*.9).clip(0,1))*(k[1][...,None]>.02)*255).astype(np.uint8)[...,::-1],(620,620),interpolation=3) for k in r]),cv2.resize((sharp.transpose(1,2,0)*255*(cov[...,None]>.01)).astype(np.uint8),(620,620))]
cv2.imwrite('t.jpg',np.hstack(v))
