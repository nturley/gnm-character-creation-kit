from cm import *
Z=4096;B=np.load('bake.npz');ms=B['ms']>0;pos=np.load('uvpos.npy').astype(np.float32);ax=np.abs(pos[...,0])
I=[np.load(f'bk{i}.npy').astype(np.float32) for i in range(3)]
import runpy
W0=np.load('w3.npy').astype(np.float32)
def pp(im,w):  # push-pull fill
  w=np.where(w>.35,w,0).astype(np.float32);im=im*w[...,None];P=[(im,w)]
  while min(P[-1][1].shape)>4:
    a,b=P[-1];a=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);b=cv2.resize(b,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);P.append((a,b))
  o=P[-1][0]/np.maximum(P[-1][1],1e-6)[...,None]
  for a,b in P[-2::-1]:
    u=cv2.resize(o,(b.shape[1],b.shape[0]),interpolation=1);b1=np.minimum(b*1.0,1)[...,None];o=a/np.maximum(b,1e-6)[...,None]*b1+u*(1-b1)
  return o
sm=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1))
face=(pos[...,1]>C[g('chin_region')][:,1].min()-.004)
# stray hairs: thin dark lines on side views near hairline and neck
for i in range(3):
  L=(srgb(np.clip(I[i],0,1))@np.array([.3,.6,.1],np.float32)*255).clip(0,255).astype(np.uint8);bh=cv2.morphologyEx(L,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(2,(25,25)))
  nearh=(((pos[...,1]>.315)&(ax>.03))|((pos[...,2]<.03)&(pos[...,1]>.15))) if i else ((pos[...,1]>.355)|((ax>.055)&(pos[...,1]>.31)))
  nob=~((np.abs(pos[...,1]-C[g('left_brow_region')][:,1].mean())<.014)&(ax<.056))
  ear=np.zeros((Z,Z),np.uint8);em=g('ears')[T].all(1);uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;_,_,ear=ras(uv[em],np.zeros((em.sum(),3,1)),Z,Z)
  st=((bh>(17 if i else 30))&nearh&nob&(ear==0)).astype(np.uint8);st=cv2.dilate(cv2.morphologyEx(st,cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((19,19)));W0[i]*=1-cv2.GaussianBlur(st.astype(np.float32),(0,0),2)
wf=W0[0]*np.where(face,1+7*sm(.052,.030,ax),1.5);wl,wr=[W0[k]*np.where(face,sm(.016,.040,ax),1) for k in(1,2)]
W=[wf,wl,wr]
# match tone of the side views to the front where both see the same skin (low frequency only)
down=lambda a:cv2.resize(a,(512,512),interpolation=cv2.INTER_AREA)
for i in(1,2):
  o=np.sqrt(W0[0].clip(0,1)*W0[i].clip(0,1))*(W0[0]>.05)*(W0[i]>.05);r=np.log(np.clip(I[0],.02,2)/np.clip(I[i],.02,2));ow=down(o);rr=down(r*o[...,None])/np.maximum(ow,1e-4)[...,None]
  rr=pp(np.clip(rr,-.5,.5),(ow>.03).astype(np.float32));rr=cv2.GaussianBlur(rr,(0,0),14);I[i]=I[i]*np.exp(cv2.resize(rr,(Z,Z),interpolation=1));print('side tone shift',np.exp(rr).reshape(-1,3).mean(0).round(3))
tot=sum(W);cov=np.clip(tot/.03,0,1)*ms;S=[(w**2) for w in W];ss=np.maximum(sum(S),1e-9);S=[s/ss for s in S]
# multiband blend
F=[pp(I[i],(W[i]>.015).astype(np.float32)*np.clip(W[i]/.05,0,1)) for i in range(3)];out=0
def lap(a,n=7):
  g_=[a];
  for _ in range(n):g_.append(cv2.pyrDown(g_[-1]))
  return [g_[k]-cv2.pyrUp(g_[k+1],dstsize=g_[k].shape[1::-1]) for k in range(n)]+[g_[n]]
def gau(a,n=7):
  g_=[a]
  for _ in range(n):g_.append(cv2.pyrDown(g_[-1]))
  return g_
Lp=None
for f,s in zip(F,S):
  a=[x*y[...,None] for x,y in zip(lap(f),gau(s))];Lp=a if Lp is None else [p+q for p,q in zip(Lp,a)]
o=Lp[-1]
for k in range(6,-1,-1):o=cv2.pyrUp(o,dstsize=Lp[k].shape[1::-1])+Lp[k]
o=pp(np.clip(o,.004,1.5),cov.astype(np.float32))
# skin grain in filled areas, taken from the cheek
fill=1-cv2.GaussianBlur(cov.astype(np.float32),(0,0),6)
# even out leftover broad light and dark, keep local colour (freckles, lips, cheek redness)
lum=o@np.array([.25,.65,.1],np.float32);lips=np.zeros((Z,Z),np.uint8)
uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z
for k in('upper_lip','lower_lip'):lips|=ras(uv[g(k)[T].all(1)],np.zeros((g(k)[T].all(1).sum(),3,1)),Z,Z)[2]
by=C[g('left_brow_region')][:,1];brow=(pos[...,1]>by.min())&(pos[...,1]<by.max())&(ax>.008)&(ax<.056)
use=(ms&(cv2.dilate(lips,np.ones((31,31)))==0)&~brow).astype(np.float32)*(.02+cov)
ul=down(use);lo=cv2.GaussianBlur(down(np.log(np.maximum(lum,.01))*use),(0,0),16)/np.maximum(cv2.GaussianBlur(ul,(0,0),16),1e-4);med=np.median(np.log(lum[(cov>.9)&face&(use>.5)]));gain=np.exp(-.72*np.clip(lo-med,-.7,.5));gain=np.where(cv2.GaussianBlur(ul,(0,0),16)>1e-3,gain,1);o*=cv2.resize(gain.astype(np.float32),(Z,Z),interpolation=1)[...,None]
# broad colour cast (red bounce in shadows) pulled half-way to the face average away from cheeks/lips
ch=np.log(np.maximum(o,.004)/np.maximum(o@np.array([.25,.65,.1],np.float32),.004)[...,None]);cl=cv2.GaussianBlur(down(ch*use[...,None]),(0,0),22)/np.maximum(cv2.GaussianBlur(ul,(0,0),22),1e-4)[...,None];cm_=np.median(ch[(cov>.9)&face&(use>.5)],0);co=np.clip(-.28*(cl-cm_),-.35,.35);o*=np.exp(cv2.resize(co.astype(np.float32),(Z,Z),interpolation=1))
np.savez('m1.npz',o=o.astype(np.float16),cov=cov.astype(np.float16),use=use.astype(np.float16),lips=lips)
