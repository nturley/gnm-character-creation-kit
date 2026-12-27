from geometry import *
Z=4096;rng=np.random.default_rng(5)
# fine skin relief + pores: seamless tile, 69 mm wide (1024 px), repeats 8x
n=1024;S=69.;yy,xx=np.mgrid[:n,:n];q=np.c_[xx.ravel(),yy.ravel()]*S/n
def pts(sp):
  k=int(S/sp);a=np.stack(np.meshgrid(np.arange(k),np.arange(k)),-1).reshape(-1,2)+.5+rng.uniform(-.42,.42,(k*k,2));return (a*S/k)%S
d=cKDTree(pts(.62),boxsize=S).query(q,k=2)[0];fur=-np.exp(-((d[:,1]-d[:,0])/.13)**2)
P2=pts(1.15);r_=rng.uniform(.09,.19,len(P2));dp=rng.uniform(.45,1,len(P2));dd,j=cKDTree(P2,boxsize=S).query(q);po=-dp[j]*np.exp(-(dd/r_[j])**2)
f16=lambda a:(np.clip(a,0,1)*65535+.5).astype(np.uint16)
im=np.zeros((n,n,3));im[...,2]=(1+fur).reshape(n,n);im[...,1]=(1+po).reshape(n,n);cv2.imwrite('micro.png',f16(im))
# folds, lines and texture seen in her own images
M=np.load('m1.npz');o=M['o'].astype(np.float32);L=np.log(np.maximum(o@np.array([.25,.65,.1],np.float32),.01));del o
h=cv2.GaussianBlur(L,(0,0),1.1)-cv2.GaussianBlur(L,(0,0),9);cv=cv2.GaussianBlur((M['cov']>.6).astype(np.float32),(0,0),10)
uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z;rg=lambda k,s=30:cv2.GaussianBlur(cv2.resize(ras(uv[g(k)[T].any(1)]/4,np.zeros((g(k)[T].any(1).sum(),3,1)),1024,1024)[2].astype(np.float32),(Z,Z),interpolation=1),(0,0),s)
pos=np.load('uvpos.npy').astype(np.float32);ax=np.abs(pos[...,0]);y=pos[...,1];z=pos[...,2]
br=C[g('left_brow_region')][:,1];hair=cv2.GaussianBlur((((y>br.min()-.004)&(y<br.max()+.004)&(ax<.056))|((ax>.05)&(y>.3))|((z<.03)&(y>.15))).astype(np.float32),(0,0),12)
ear=rg('ears',14);sm0=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1));top=1-sm0(br.max()+.020,br.max()+.034,y+np.clip(ax-.02,0,1)*.5);hh=np.tanh(h/.14)*.14*cv*(1-hair)*(1-ear)*top;hh*=np.where(hh>0,.6,1);cv2.imwrite('meso_lips.png',f16(.5+hh*2.5))
# regional maps: R roughness, G shine level, B pore depth
nose,lips,chin,fore=rg('nose_region',35),np.maximum(rg('upper_lip',9),rg('lower_lip',9)),rg('chin_region',45),rg('forehead_region',60)
sm=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1))
mid=np.exp(-(ax/.030)**2);cheek=np.maximum(rg('left_cheek_region',60),rg('right_cheek_region',60));neck=1-sm(.15,.19,y)
R=.52-.15*nose-.10*fore*(.4+.6*mid)-.05*chin-.03*cheek*np.exp(-((ax-.035)/.02)**2);R=R*(1-lips)+.36*lips;R+=.08*neck+.05*ear
G=.50+.34*nose+.20*fore*mid+.16*cheek*np.exp(-((ax-.032)/.018)**2)+.10*chin-.12*neck-.15*ear;G=G*(1-lips)+.6*lips
Bp=.45+.55*nose+.35*cheek*np.exp(-((ax-.03)/.018)**2)+.15*fore+.2*chin;Bp=np.clip(Bp,0,1)*(1-lips)*(1-.75*neck)*(1-.7*ear)
el=C[g('left_eye')];el=np.exp(-((y-el[:,1].mean())/.012)**2)*np.exp(-((ax-np.abs(el[:,0]).mean())/.022)**2);Bp*=1-.8*el;R+=.04*el
TA=np.load('transfer.npz')['T'].sum(1);TA/=np.percentile(TA,90);st=g('skin')[T].all(1);ao,_,am=ras(uv[st]/4,TA[T[st]][...,None],1024,1024);ao=np.where(am>0,ao[...,0],1).astype(np.float32);ao=cv2.resize(ao,(Z,Z),interpolation=1);cav=sm(.12,.42,ao).astype(np.float32);cav=cv2.GaussianBlur(cav,(0,0),6);G=G*(.05+.95*cav);R=R+.25*(1-cav);Bp=Bp*cav
q=cv2.resize(np.dstack([Bp,G,R]).astype(np.float32),(2048,2048),interpolation=3);cv2.imwrite('region.png',(np.clip(q,0,1)*255+.5).astype(np.uint8));nd=(rg('nose_region',10)>-1)&(y>C[g('nose_region')][:,1].min()-.004)&(y<C[g('nose_region')][:,1].min()+.022)&(ax<.02)&(ao<.30);nd=cv2.GaussianBlur(nd.astype(np.float32),(0,0),5);np.save('nos.npy',nd.astype(np.float16));print('ok',nd.sum())
# nostrils: the deepest-shadowed spot inside the nose on each side, seen from the front
X,P,R,co=view('front');sk_=g('skin')[T].all(1);o_,_,m_=ras(P[T[sk_]],np.concatenate([X[T[sk_]][...,2:],X[T[sk_]],TA[T[sk_]][...,None]],-1),1728,2304,0);nb=P[g('nose_region')];t_=X[mask].mean(0)-C[mask].mean(0)@R.T;q=[]
cx_=(nb[:,0].min()+nb[:,0].max())/2;yb_=nb[:,1].max();hw=np.ptp(nb[:,0])/2;tt_=np.where(m_>0,o_[...,4],9);tt_=cv2.GaussianBlur(tt_.astype(np.float32),(0,0),3)
for s_ in(-1,1):
  x0,x1=sorted((int(cx_+s_*.12*hw),int(cx_+s_*.75*hw)));y0,y1=int(yb_-60),int(yb_+4);w_=tt_[y0:y1,x0:x1];yy,xx=np.unravel_index(w_.argmin(),w_.shape);print('nostril px',x0+xx,y0+yy);q.append((o_[y0+yy,x0+xx,1:4]-t_)@R)
np.save('plug.npy',np.array(q))
