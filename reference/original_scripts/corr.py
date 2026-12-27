# image-driven correction: compare render with your image, push the difference back into the maps
import sys
from hgrow import *
mode=sys.argv[1];Z=4096
sk=g('skin')[T].all(1);uv=UT*1024;uv[...,1]=(1-UT[...,1])*1024;o,_,m=ras(uv[sk],np.concatenate([C[T[sk]],nN[T[sk]]],-1),1024,1024);P3=o.reshape(-1,6);ok=m.ravel()>0
H=np.load('hmask.npz');A=np.zeros((1024*1024,3),np.float32);Wt=np.zeros(1024*1024,np.float32)
def lf(a,w,s):return cv2.GaussianBlur(a*w[...,None],(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),1e-3)[...,None]
for v in('front','side'):
  R,t,X,P,co=rigid(v);c=cv2.imread(f'col_{sys.argv[2]}_{v}.png',-1);c=cv2.resize(c,(1728,2304),interpolation=cv2.INTER_CUBIC);h=np.load(f'mask_{v}.npz');w=((h['sk']>0)&(h['hide']==0)&(c[...,3]>250)).astype(np.uint8)
  w[HM[v]>0]=0
  if v=='front':w[cv2.dilate((cv2.imread('browreg.png',0)>10).astype(np.uint8),np.ones((9,9)))>0]=0
  w=cv2.erode(w,np.ones((13,13))).astype(np.float32);r=lin(c[...,2::-1]/255.).astype(np.float32)
  if mode=='shine':a=np.repeat(np.load(f'sp_{v}.npy').astype(np.float32)[...,None],3,2);s=9
  else:a=lin(cv2.imread(f'fr/{v}.png')[...,::-1]/255.).astype(np.float32);s=11
  x,y=lf(a,w,s),lf(r,w,s);cv=np.clip(cv2.GaussianBlur(w,(0,0),s)*1.4-.3,0,1)
  if mode=='shine':q=np.dstack([x[...,0],y[...,0],cv])
  else:
    q=np.log(np.maximum(x,.003)/np.maximum(y,.003))
  f=np.dstack([q,cv]).astype(np.float32)
  for mr in((0,1) if v=='side' else (0,)):
    p=P3[ok,:3]*([-1,1,1] if mr else [1,1,1]);n=P3[ok,3:]*([-1,1,1] if mr else [1,1,1]);cp=p@R.T+t;cs=-((n@R.T)*cp).sum(1)/np.linalg.norm(cp,axis=1);uvp=proj(v,p);val=look(f,uvp);_,zb,_=ras(P[T],X[T][...,2:],1728,2304,0,False);vis=cp[:,2]<look(zb,uvp)+.003
    ww=np.clip((cs-.35)/.4,0,1)**2*vis*val[:,-1]
    if v=='side':ww*=sm(.028,.05,p[:,0])*.8
    A[ok]+=val[:,:3]*ww[:,None];Wt[ok]+=ww
A=(A/np.maximum(Wt,1e-4)[:,None]).reshape(1024,1024,3);Wm=np.clip(Wt*2.5,0,1).reshape(1024,1024);Wm=cv2.GaussianBlur(Wm,(0,0),4)
up=lambda a:cv2.resize(a.astype(np.float32),(Z,Z),interpolation=1)
if mode=='shine':
  need=np.clip(A[...,0]-A[...,1],0,None);have=np.maximum(A[...,1],.004);cw=cv2.GaussianBlur((need/have*.55*Wm).astype(np.float32),(0,0),3);cw=np.clip(cw,0,1);print('extra shine where needed: median',np.median(cw[Wm>.5]).round(3),'p90',np.percentile(cw[Wm>.5],90).round(3))
  cv2.imwrite('coat.png',(up(cw)*255).astype(np.uint8))
else:
  k=float(sys.argv[3]);D_=A-np.median(A[Wm>.6],0)*0;gl=np.median(A[Wm>.6],0);print('overall exposure/colour gap',np.exp(gl).round(3));D_=np.clip(A-gl.mean(),-.45,.6);D_=cv2.GaussianBlur(D_*Wm[...,None],(0,0),3);im=lin(cv2.imread('skin_color.png')[...,::-1]/255.).astype(np.float32)
  for j in range(3):im[...,j]*=np.exp(k*up(D_[...,j]))
  cv2.imwrite('skin_color.png',(srgb(im.clip(0,1))*255+.5).astype(np.uint8)[...,::-1]);print('correction p10/p90',np.exp(np.percentile(k*D_[Wm>.6],[10,90])).round(2))
