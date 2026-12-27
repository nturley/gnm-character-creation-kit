from cm import *
Z=4096;B=np.load('bake.npz');ms=B['ms']>0;pos=np.load('uvpos.npy').astype(np.float32);ax=np.abs(pos[...,0])
sm=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1))
face=(pos[...,1]>C[g('chin_region')][:,1].min()-.004)
def pp(im,w):  # push-pull fill
  w=np.where(w>.35,w,0).astype(np.float32);im=im*w[...,None];P=[(im,w)]
  while min(P[-1][1].shape)>4:
    a,b=P[-1];a=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);b=cv2.resize(b,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);P.append((a,b))
  o=P[-1][0]/np.maximum(P[-1][1],1e-6)[...,None]
  for a,b in P[-2::-1]:
    u=cv2.resize(o,(b.shape[1],b.shape[0]),interpolation=1);b1=np.minimum(b*1.0,1)[...,None];o=a/np.maximum(b,1e-6)[...,None]*b1+u*(1-b1)
  return o
M=np.load('m1.npz');o=M['o'].astype(np.float32);cov=M['cov'].astype(np.float32);use=M['use'].astype(np.float32);lips=M['lips'];uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;del B
wY=np.array([.25,.65,.1],np.float32)
em=g('ears')[T].all(1);ear=cv2.GaussianBlur(cv2.dilate(ras(uv[em],np.zeros((em.sum(),3,1)),Z,Z)[2],np.ones((25,25))).astype(np.float32),(0,0),14)
Y=np.maximum(o@wY,.004);c=np.log(np.maximum(o,.003)/Y[...,None]);LY=np.log(Y)
base=np.median(LY[(cov>.9)&face&(use>.5)]);cb=np.median(c[(cov>.9)&face&(use>.5)],0)
# ears: keep a hint of their colour variation, drop the baked light
LY=LY*(1-ear)+ear*(base-.04+.22*(cv2.GaussianBlur(LY,(0,0),1.5)-base).clip(-1,.5));c=c*(1-ear[...,None])+ear[...,None]*(cb+np.array([.07,-.05,-.05],np.float32)+.2*(c-cb).clip(-.5,.5))
# neck and jaw underside: remove remaining mid-size shading
nk=(1-sm(-.002,.02,pos[...,1]-C[g('chin_region')][:,1].min()+np.where(ax>.03,-(ax-.03)*.75,0)))*ms;nk=cv2.GaussianBlur(nk.astype(np.float32),(0,0),25)
f=lambda a,sg:cv2.resize(cv2.GaussianBlur(cv2.resize(a,(1024,1024),interpolation=3),(0,0),sg),(Z,Z),interpolation=1)
msf=ms.astype(np.float32);n1=np.maximum(f(msf,9),.02);lo=f(LY*msf,9)/n1;LY-=nk*.85*(lo-base).clip(-.8,.8);cl=np.dstack([f(c[...,k]*msf,9)/n1 for k in range(3)]);c-=nk[...,None]*.75*(cl-cb)
# colour noise from shine removal: smooth hue over a few pixels and limit how far it can stray from skin (not lips)
lp=cv2.GaussianBlur(cv2.dilate(lips,np.ones((25,25))).astype(np.float32),(0,0),8)[...,None];cs=cv2.GaussianBlur(c,(0,0),7);dv=.55*c+.45*cs-cb;del cs;lim=np.array([.15,.20,.34],np.float32);dv=lim*np.tanh(dv/lim);c=(cb+dv)*(1-lp)+c*lp
# grain for filled areas, borrowed from her own cheek
yy,xx=np.nonzero((cov>.95)&(np.abs(pos[...,0]-.045)<.012)&(np.abs(pos[...,1]-C[g('nose_region')][:,1].min())<.012));cy,cx=int(np.median(yy)),int(np.median(xx));hp=LY[cy-190:cy+190,cx-150:cx+150];hp=hp-cv2.GaussianBlur(hp,(0,0),14);F_=np.abs(np.fft.fft2(hp*np.outer(np.hanning(hp.shape[0]),np.hanning(hp.shape[1]))*2));t_=np.real(np.fft.ifft2(F_*np.exp(1j*np.angle(np.fft.fft2(np.random.default_rng(3).normal(size=hp.shape))))));t_=np.tile((t_*min(hp.std(),.05)/t_.std()).astype(np.float32),(Z//t_.shape[0]+1,Z//t_.shape[1]+1))[:Z,:Z];print('grain std',hp.std())
LOY=f(LY*msf,12)/np.maximum(f(msf,12),.02)
yb=C[g('left_brow_region')][:,1];el=C[g('left_eye')];nz=C[g('nose_region')];lpv=C[g('upper_lip')|g('lower_lip')]
P1=pos[...,1];keep=((P1>yb.min()-.004)&(P1<yb.max()+.006)&(ax<.0535))|((P1>el[:,1].min()-.012)&(P1<el[:,1].max()+.012)&(ax<.056))|((ax<np.abs(nz[:,0]).max()+.004)&(P1>nz[:,1].min()-.004)&(P1<nz[:,1].max()))|((ax<np.abs(lpv[:,0]).max()+.006)&(P1>lpv[:,1].min()-.006)&(P1<lpv[:,1].max()+.006))
tmpl=((ax>.050)&(P1>el[:,1].min()-.018)&(pos[...,2]>-.01))|(P1>yb.max()+.022)
dk=((LY-LOY<np.where(tmpl,-.075,np.where(P1>C[g('chin_region')][:,1].min()+.02,-.20,-.15)))&~keep&ms);HR=((P1>yb.max()+.012)|((ax>.0535)&(P1>el[:,1].max())))&~keep&(ear<.05);LS=cv2.GaussianBlur(LY,(0,0),9);dk|=HR&(LS<base-.13)&ms;dk=dk.astype(np.uint8);dk=cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((3,3)));dk=cv2.dilate(dk,cv2.getStructuringElement(2,(27,27)))
dk=np.maximum(dk,cv2.dilate(dk*tmpl.astype(np.uint8),cv2.getStructuringElement(2,(31,31))))
rim=np.where(tmpl,cv2.erode((cov>.5).astype(np.uint8),np.ones((121,121))),cv2.erode((cov>.5).astype(np.uint8),np.ones((41,41))));dk|=((rim==0)&(cov>.5)&~keep).astype(np.uint8)
ww=((dk==0)&ms&(cov>.5)).astype(np.float32);fi=pp(np.dstack([LY,c]),ww);wa=cv2.GaussianBlur(((dk>0)|(cov<=.5)).astype(np.float32),(0,0),7);wa=np.where(keep,0,wa*(1-.7*ear)).astype(np.float32);wa=cv2.GaussianBlur(wa,(0,0),5);LY=LY*(1-wa)+wa*(cv2.GaussianBlur(fi[...,0],(0,0),12)+t_);c=c*(1-wa[...,None])+wa[...,None]*cv2.GaussianBlur(fi[...,1:],(0,0),12);del fi
sc_=sm(yb.max()+.030,yb.max()+.060,P1+np.clip(ax-.045,0,.05)*.8)*(1-ear)*ms;lw=f(LY*msf,24)/np.maximum(f(msf,24),.02);LY-=sc_*(lw-(base-.06))
nk2=sm(.0,-.03,pos[...,2])*sm(.16,.2,P1)*(1-ear)*ms;LY-=nk2*(lw-(base-.06))
dl=LY-f(LY*msf,5)/np.maximum(f(msf,5),.02);LY-=(.70*np.maximum(dl,0)*(1-ear)).astype(np.float32)*(1-lp[...,0])
ds=cv2.GaussianBlur(LY,(0,0),2.2)-cv2.GaussianBlur(LY,(0,0),14);fr=np.minimum(ds+.012,0)*(1-ear)*(P1<el[:,1].min()-.004)*(P1>lpv[:,1].max()-.002)*(ax<.075)*(pos[...,2]>.03)*(1-lp[...,0])*(~((ax<.022)&(P1<nz[:,1].min()+.014)));LY+=(.55*np.maximum(fr,-.16)).astype(np.float32);fc=np.maximum(fr,-.16)[...,None];c+=(fc*np.array([-.35,.35,.9],np.float32)).astype(np.float32)
tw=(sm(.024,.042,ax)*sm(yb.max()+.004,yb.max()+.018,P1)*(1-ear)*ms).astype(np.float32);l9=f(LY*msf,10)/np.maximum(f(msf,10),.02);LY-=tw*.9*(l9-base);c9=np.dstack([f(c[...,k]*msf,10)/np.maximum(f(msf,10),.02) for k in range(3)]);c-=tw[...,None]*.85*(c9-cb);del c9,l9
nt=(g('nose_region')[T].all(1));nn=cv2.GaussianBlur(cv2.dilate(ras(uv[nt],np.zeros((nt.sum(),3,1)),Z,Z)[2],np.ones((9,9))).astype(np.float32),(0,0),10)*(NC[:,2].max()>0);cw=np.dstack([f(c[...,k]*msf,7)/np.maximum(f(msf,7),.02) for k in range(3)]);c=c*(1-.75*nn[...,None])+.75*nn[...,None]*cw
lat=(sm(.044,.060,ax)*(1-ear)*ms).astype(np.float32);c9=np.dstack([f(c[...,k]*msf,9)/np.maximum(f(msf,9),.02) for k in range(3)]);tc=cb+np.array([.02,-.015,-.02],np.float32);c-=lat[...,None]*.85*(c9-tc);l9=f(LY*msf,9)/np.maximum(f(msf,9),.02);LY-=lat*.6*(l9-base);del c9,l9
fl=0*np.clip(cv2.GaussianBlur((cov>.5).astype(np.float32),(0,0),8),0,1);LY+=fl*t_*(1-ear)
o=np.exp(LY)[...,None]*np.exp(c);o/=np.maximum(o@wY,1e-4)[...,None]/np.exp(LY)[...,None]
o[...,2]*=.945;o[...,1]*=.985;m=np.median(o[(cov>.9)&face&(use>.5)],0);print('median albedo',m);o*=.30/(m@[.25,.65,.1])
o=pp(o,ms.astype(np.float32))  # bleed past seams
np.save('albedo.npy',o.astype(np.float16));cv2.imwrite('skin_color.png',(srgb(o.clip(0,1))*255+.5).astype(np.uint8)[...,::-1])
cv2.imwrite('t.jpg',cv2.resize(cv2.imread('skin_color.png'),(1400,1400),interpolation=3))
