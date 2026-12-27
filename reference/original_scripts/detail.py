
# put the real marks, blotches, freckles and fine lines from the images back on the skin
import sys
from cm import *
ka,kc,kh=[float(z) for z in sys.argv[1:4]];Z=4096
im=lin(cv2.imread('skin_smooth.png')[...,::-1]/255.).astype(np.float32);M=np.load('m1.npz');raw=np.maximum(M['o'].astype(np.float32),.004);cov=M['cov'].astype(np.float32);wY=np.array([.25,.65,.1],np.float32);pos=np.load('uvpos.npy').astype(np.float32)
H=np.load('hmask.npz');up=lambda a:cv2.resize(a.astype(np.float32),(Z,Z),interpolation=1)
uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;st=g('skin')[T].all(1);lid=np.nonzero(g('eyelid_thickness')|g('eyelid_shrinkwrap'))[0];d=cKDTree(C[lid]).query(C)[0]*1000;dl=up(ras(uv[st]/4,d[T[st]][...,None],1024,1024)[0][...,0]);ear=up(cv2.dilate(ras(uv[g('ears')[T].any(1)]/4,np.zeros((g('ears')[T].any(1).sum(),3,1)),1024,1024)[2],np.ones((9,9))))
low=pos[...,1]<C[lid,1].mean();W=np.clip((cov-.45)/.3,0,1)*(1-np.clip(up(H['brow'])*2,0,1))*np.clip(1-up(H['scalp'])/.035,0,1)*(1-ear)*(1-np.clip((np.abs(pos[...,0])-.040)/.008,0,1)*np.clip((pos[...,1]-C[g('left_brow_region'),1].max()+.004)/.006,0,1))*np.clip((dl-np.where(low,3.0,6.0))/2,0,1);W=cv2.GaussianBlur(W.astype(np.float32),(0,0),7)
fw=np.load('w3.npy',mmap_mode='r')[0].astype(np.float32);fr=np.maximum(np.load('bk0.npy').astype(np.float32),.004);mx=cv2.GaussianBlur(((fw>.18)&(np.abs(pos[...,0])<.040)&(pos[...,1]>C[g('left_brow_region'),1].min())).astype(np.float32),(0,0),14)
lwk=up(cv2.GaussianBlur(cv2.dilate(ras(uv[(g('upper_lip')|g('lower_lip'))[T].all(1)]/4,np.zeros(((g('upper_lip')|g('lower_lip'))[T].all(1).sum(),3,1)),1024,1024)[2],np.ones((9,9))).astype(np.float32),(0,0),4))
LY=np.log(raw@wY);LF=np.log(fr@wY);bb=lambda a:cv2.resize(cv2.GaussianBlur(cv2.resize(a,(1024,1024),interpolation=3),(0,0),10),(Z,Z),interpolation=1);LY=LY*(1-mx)+mx*(LF-bb(LF)+bb(LY));cov=np.maximum(cov,mx);del fr,LF
W=np.clip((cov-.45)/.3,0,1)*(1-np.clip(up(H['brow'])*2,0,1))*np.clip(1-up(H['scalp'])/.035,0,1)*(1-ear)*(1-np.clip((np.abs(pos[...,0])-.040)/.008,0,1)*np.clip((pos[...,1]-C[g('left_brow_region'),1].max()+.004)/.006,0,1))*np.clip((dl-np.where(low,3.0,6.0))/2,0,1);W=cv2.GaussianBlur(W.astype(np.float32),(0,0),7)
c=np.log(raw)-LY[...,None]
G=lambda a,s:cv2.GaussianBlur(a,(0,0),s)
b1=LY-G(LY,7);b2=G(LY,3)-cv2.resize(G(cv2.resize(LY,(1024,1024),interpolation=3),12),(Z,Z),interpolation=1)
det=np.clip(b1,-.35,.22)*.75+np.clip(b2,-.35,.18)*.55;yb=C[g('left_brow_region')|g('right_brow_region')][:,1].mean();fo=G(np.clip((pos[...,1]-yb)/.008,0,1).astype(np.float32),12);mo=np.exp(-((pos[...,1]-C[g('lower_lip')|g('upper_lip')][:,1].mean())/.022)**2)*np.exp(-(pos[...,0]/.036)**2);bo=1+.25*fo;im*=np.exp(ka*det*W*bo)[...,None];kc=kc*(1-.8*mo)
for k in range(3):
  q=cv2.resize(c[...,k],(1024,1024),interpolation=3);q=G(q,1.2)-G(q,40);im[...,k]*=np.exp(kc*np.clip(up(q),(-.05,-.10,-.16)[k],(.14,.05,.05)[k])*W)
Yi=np.maximum(im@wY,.002);ci=im/Yi[...,None];sel=(W>.6);md=np.median(ci[sel][::50],0);lo=np.dstack([cv2.resize(cv2.GaussianBlur(cv2.resize(ci[...,k],(1024,1024),interpolation=3),(0,0),7),(Z,Z),interpolation=1) for k in range(3)]);pale=np.clip((md[0]-lo[...,0])/.10,0,1)*(1-lwk)*np.clip(W*1.3,0,1);im+=(pale*.8)[...,None]*Yi[...,None]*(md-lo)
cv2.imwrite('skin_color.png',(srgb(im.clip(0,1))*255+.5).astype(np.uint8)[...,::-1])
h=G(LY,1.0)-G(LY,8);h=np.tanh(h/.2)*.2;h=np.where(h>0,.8*h,h)*W*(1+1.0*fo)
lp=cv2.imread('meso_lips.png',-1).astype(np.float32)/65535 if __import__('os').path.exists('meso_lips.png') else cv2.imread('meso.png',-1).astype(np.float32)/65535
cv2.imwrite('meso_lips.png',(lp*65535).astype(np.uint16));lw=up(cv2.GaussianBlur(cv2.dilate(ras(uv[(g('upper_lip')|g('lower_lip'))[T].all(1)]/4,np.zeros(((g('upper_lip')|g('lower_lip'))[T].all(1).sum(),3,1)),1024,1024)[2],np.ones((5,5))).astype(np.float32),(0,0),3))
out=lw*(lp-.5)+(1-lw)*h*kh;cv2.imwrite('meso.png',(np.clip(.5+out,0,1)*65535).astype(np.uint16))
