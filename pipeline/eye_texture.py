# eye colour map, polar around the gaze axis: radius = angle from pupil centre / 90 deg
import numpy as np,cv2
from geometry import *
IR0=CFG.get('eyes',{})
rng=np.random.default_rng(11);S=2048;yy,xx=(np.mgrid[:S,:S]+.5)/S*2-1;yy=-yy;r=np.hypot(xx,yy)*90;a=np.arctan2(yy,xx)
e='left_eye';c0=C[g(e)&g('sclera_exteriors')];s=np.linalg.lstsq(np.c_[2*c0,np.ones(len(c0))],(c0**2).sum(1),rcond=None)[0][:3];ax=C[g(e)&g('pupils')].mean(0)-s;ax/=np.linalg.norm(ax)
an=lambda m:np.degrees(np.arccos(np.clip(((C[m]-s)@ax)/np.linalg.norm(C[m]-s,axis=1),-1,1)));RI=an(g(e)&g('irises')).max();RP=an(g(e)&g('pupils')).max();RI*=1.10;RP=IR0.get('pupil_degrees',7.8);print(RI,RP)
sm=lambda a_,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a_)/(b-a_),0,1))
def noise1(n,sig):
  z=rng.normal(size=n);f=np.fft.rfft(z);k=np.arange(len(f));f*=np.exp(-(k*sig)**2/2);q=np.fft.irfft(f,n);return q/q.std()
na=4096;ia=((a+np.pi)/(2*np.pi)*na).astype(int)%na;t=(r-RP)/(RI-RP)
fib=sum(w*noise1(na,sg)[(ia+(k*r*8).astype(int))%na] for w,sg,k in((.5,.006,.3),(.35,.012,-.4),(.4,.03,.2)))
col=sm(.0,.12,t)*(1-sm(.28,.42,t+.035*noise1(na,.05)[ia]))     # collarette
IR=CFG.get('eyes',{});base=np.array(IR.get('iris_base',[.026,.0125,.008]));warm=np.array(IR.get('iris_inner',[.038,.017,.0095]));outer=np.array(IR.get('iris_outer',[.030,.021,.018]))
iris=(base[None,None]*(1-col[...,None])+warm*col[...,None])*(1-sm(.5,.95,t)[...,None])+outer*sm(.5,.95,t)[...,None];iris*=np.exp(.18*fib)[...,None]
iris*=(1-.55*sm(.80,1.0,t))[...,None];iris*=sm(-.02,.07,t)[...,None];iris=np.where((t<-.0)[...,None],.0015,iris)
# whites: warm grey, pinker toward the corners, faint branching veins
scl=np.ones((S,S,3))*np.array([.53,.475,.44]);co=sm(34,66,r)[...,None];scl=scl*(1-co)+co*np.array([.46,.27,.22]);blot=cv2.GaussianBlur(rng.normal(size=(S,S)),(0,0),40);scl*=np.exp(.03*blot/blot.std())[...,None]
V=np.zeros((S,S),np.float32)
def vein(p,d,w,n):
  for _ in range(n):
    d+=rng.normal()*.23;q=p+np.array([np.cos(d),np.sin(d)])*9
    if np.hypot(*(q-S/2))/S*180<RI+5:return
    cv2.line(V,tuple(int(z*8) for z in p),tuple(int(z*8) for z in q),float(w),max(1,int(round(w*3))),cv2.LINE_AA,3);p=q;w*=.985
    if rng.random()<.05 and w>.25:vein(p.copy(),d+rng.choice([-.6,.6]),w*.65,n//2)
for k in range(46):
  th=rng.choice([0,np.pi])+rng.normal()*.55;p=S/2+np.array([np.cos(th),np.sin(th)])*S/2*rng.uniform(.65,.98);vein(p,th+np.pi+rng.normal()*.3,rng.uniform(.3,.9),int(rng.uniform(18,55)))
V=cv2.GaussianBlur(V,(0,0),1.6);scl*=np.exp(-V[...,None]*np.array([.12,.75,.8]))
k=sm(RI-2.2,RI+1.6,r)[...,None];o=iris*(1-k)+scl*k;o*=(1-.18*np.exp(-((r-RI-1)/2.2)**2))[...,None]
cv2.imwrite('eye_color.png',(srgb(o.clip(0,1))*255+.5).astype(np.uint8)[...,::-1]);np.save('eyeang.npy',np.array([RI,RP]))
