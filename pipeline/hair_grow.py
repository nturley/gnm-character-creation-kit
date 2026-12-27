from hair_measure import *
rng=np.random.default_rng(21);c0=np.load('hc.npy');HM=np.load('hairmask.npz')
sm=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1))
def proj(v,p):
  R,t,X,P,co=rigid(v);q=p@R.T+t;return q[:,:2]/q[:,2:]*D['F'][nm.index(v)][0]+[864,1152]
def look(m,q):i=np.clip(np.round(q).astype(int),0,[1727,2303]);return m[i[:,1],i[:,0]]
ex=g('skin_exterior');ear=g('ears');nN=NC
# ---- radius of the skull in every direction (ears removed)
Hh,Ww=256,512;ST=T[(ex&~ear&(C[:,1]>.185))[T].all(1)]
def sph(d):return np.stack([(np.arctan2(d[...,0],d[...,2])/(2*np.pi)+.5)*Ww,(np.arccos(np.clip(d[...,1],-1,1))/np.pi)*Hh],-1)
dv=C-c0;rv=np.linalg.norm(dv,axis=1);uv_=sph(dv/rv[:,None]);tr=uv_[ST];ok=np.ptp(tr[...,0],axis=1)<Ww/2
o,_,m=ras(tr[ok],rv[ST][ok][...,None],Ww,Hh);w=(m>0).astype(np.float32);rad=o[...,0]
for _ in range(60):
  if (w>0).all():break
  a=cv2.GaussianBlur(np.hstack([rad*w]*3),(0,0),3)[:,Ww:2*Ww];b=cv2.GaussianBlur(np.hstack([w]*3),(0,0),3)[:,Ww:2*Ww];f=(w==0)&(b>1e-3);rad[f]=(a/np.maximum(b,1e-6))[f];w[f]=1
rad=cv2.GaussianBlur(np.hstack([rad]*3),(0,0),1.5)[:,Ww:2*Ww]
def rho(d):
  from scipy.ndimage import map_coordinates
  q=sph(d).reshape(-1,2)-.5;pd=np.pad(rad,((1,1),(1,1)),mode='wrap');pd[0]=pd[1];pd[-1]=pd[-2];return map_coordinates(pd,[q[:,1]+1,q[:,0]+1],order=1,mode='nearest').reshape(d.shape[:-1])
# ---- hair thickness from the silhouettes
_tm=json.load(open('hair_thickness_measured.json'))
def _auto_front():   # average the two sides of the measured outline
  m={int(k):v for k,v in _tm['front'].items()};return [(-10,5.)]+[(a,float(np.clip((m[a]+m[180-a])/2,3,40))) for a in(0,15,30,45,60,75,90)]
def _auto_side():
  m={int(k):v for k,v in _tm['side'].items()};b=float(np.clip(m[45],4,40));return [(-65,3.),(-50,b*.45),(-35,b*.65),(-18,b*.8),(0,b*.9),(15,b*.97)]+[(a,float(np.clip(m[a],1,40))) for a in(30,45,60,75,90,105,120,135,150,165)]
TF=[tuple(z) for z in HC.get('thickness_front_mm') or _auto_front()];TS=[tuple(z) for z in HC.get('thickness_side_mm') or _auto_side()]
S=[((s*np.cos(np.radians(a)),np.sin(np.radians(a)),0),t) for s in(1,-1) for a,t in TF]+[((0,np.sin(np.radians(a)),-np.cos(np.radians(a))),t) for a,t in TS]
Sd=np.array([s[0] for s in S]);Sd/=np.linalg.norm(Sd,axis=1,keepdims=True);Sh=np.array([s[1] for s in S])/1000
def thick(d):
  f=d.reshape(-1,3).astype(np.float32);o=[]
  for z in np.array_split(f,20):k=np.exp(14*(z@Sd.T.astype(np.float32)-1));o.append((k@Sh)/np.maximum(k.sum(-1),1e-9))
  return np.concatenate(o).reshape(d.shape[:-1])
# ---- where scalp hair grows
hs=cv2.morphologyEx(HM['side'],cv2.MORPH_CLOSE,np.ones((61,61),np.uint8)).astype(np.float32);hf=HM['front'].astype(np.float32)
def _dens(v,m):
  L=cv2.GaussianBlur(cv2.cvtColor(cv2.imread(f'fr/{v}.png'),cv2.COLOR_BGR2LAB)[...,0].astype(np.float32),(0,0),5);near=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(2,(131,131)));d=np.clip((128-L)/62,0,1)*near;d=np.maximum(d,cv2.erode(m,np.ones((25,25))));return cv2.GaussianBlur(d.astype(np.float32),(0,0),7)
bs,bf=_dens('side',hs),_dens('front',hf)
_rn=cv2.GaussianBlur(np.random.default_rng(9).normal(size=(2304,1728)).astype(np.float32),(0,0),9);_rn/=_rn.std()
eM=C[ear];ez=(eM[:,2].min(),eM[:,2].max());etop=eM[:,1].max()
def scalp(p,n):
  if STYLE=='bald':return np.zeros(len(p))
  a=np.c_[np.abs(p[:,0]),p[:,1:]];s=look(bs,proj('side',a));f=look(bf,proj('front',p));wf=sm(.45,.75,n[:,2]);h=s*(1-wf)+f*wf
  back=sm(ez[0]+.002,ez[0]-.012,p[:,2])*sm(.196,.214,p[:,1]+.0025*look(_rn,proj('side',a)));h=np.maximum(h,back)*sm(.189,.207,p[:,1]+.002*look(_rn,proj('side',a)));h=np.where((p[:,1]>.395),1,h);lowf=(np.abs(p[:,0])<.057)&(p[:,2]>.075)&(p[:,1]<C[g('left_brow_region'),1].max()+.012);ybt=C[g('left_brow_region'),1].max();tuft=(n[:,2]>.0)*(p[:,2]>ez[1]-.002)*sm(ybt+.024,ybt-.002,p[:,1]);hard=look(cv2.GaussianBlur(cv2.dilate(hs,np.ones((9,9))),(0,0),5),proj('side',a));h=h*(1-tuft)+tuft*np.minimum(h,hard*(n[:,2]<.62));return h*(~lowf)
if __name__=='__main__':
  tt=T[(ex&~ear)[T].all(1)];A=np.linalg.norm(np.cross(C[tt[:,1]]-C[tt[:,0]],C[tt[:,2]]-C[tt[:,0]]),axis=1);cz=C[tt].mean(1);A=A*(cz[:,1]>.175)
  def sample(n,A=A,tt=tt):
    i=rng.choice(len(A),n,p=A/A.sum());b=rng.dirichlet([1,1,1],n);return (C[tt[i]]*b[...,None]).sum(1),(nN[tt[i]]*b[...,None]).sum(1)
  p,n=sample(150000);h=scalp(p,n);k=rng.random(len(p))<(np.clip((h-.10)/.75,0,1)**.85)*.66;p,n,h=p[k],n[k],h[k];print('scalp strands',len(p))
  sets=[]
  if STYLE=='bun':
    # bun: solve its 3D place from the side image
    bx=np.array(HC.get('bun_px') or json.load(open('bun_px.json')),float);from scipy.optimize import least_squares
    sB=least_squares(lambda q:(proj('side',np.array([[0,q[0],q[1]]]))-bx)[0],[c0[1],-.12],x_scale=.01).x;B=np.array([0,sB[0],sB[1]]);print('bun centre',B)
    ta=(B-c0);ta/=np.linalg.norm(ta);tg=c0+ta*(rho(ta[None])[0]+.012);print('entry',tg,'bun gap',np.linalg.norm(B-tg)*1000)
    NP=30;d0=(p-c0);d0/=np.linalg.norm(d0,axis=1,keepdims=True);e1=np.array([0,1.,0]);e1-=ta*(e1@ta);e1/=np.linalg.norm(e1);e2=np.cross(ta,e1)
    om=np.arccos(np.clip(d0@ta,-1,1));per=d0-ta*(d0@ta)[:,None];per/=np.maximum(np.linalg.norm(per,axis=1,keepdims=True),1e-6);thE=np.arctan2(per@e2,per@e1)
    s=np.linspace(0,1,NP)[None]**1.15;end=.19*(1-.35*rng.random(len(p)))   # stop on a ring around the bun entry
    ang=om[:,None]*(1-s)+np.minimum(end,om)[:,None]*s
    # slight waviness and grouping into combed locks
    nl=4096;g1=lambda sg,sd:(lambda z:z/z.std())(np.real(np.fft.ifft(np.fft.fft(np.random.default_rng(sd).normal(size=nl))*np.exp(-(np.minimum(np.arange(nl),nl-np.arange(nl))*sg)**2/2))))
    ti=((thE+np.pi)/(2*np.pi)*nl).astype(int)%nl;lk1,lk2,lk3=g1(.012,1)[ti],g1(.03,2)[ti],g1(.09,3)[ti]
    dth=(.022*np.sin(ti*2*np.pi/nl*61+2*lk3)[:,None]*s*(1-.5*s)+.020*lk3[:,None]*np.sin(np.pi*s)+.010*lk2[:,None]*np.sin(2*np.pi*s+lk1[:,None])+rng.normal(size=(len(p),1))*.007*np.sin(np.pi*s)+rng.normal(size=(len(p),1))*.012*s)
    nlk=230;lid_=np.floor((thE+np.pi)/(2*np.pi)*nlk+.55*np.sin(om*9+1.6*np.sin(thE*5+.7))).astype(int)%nlk;rl=np.random.default_rng(31);cen=(np.arange(nlk)+.5)/nlk*2*np.pi-np.pi+rl.normal(size=nlk)*.004;dd_=(cen[lid_]-thE+np.pi)%(2*np.pi)-np.pi;dd_=np.clip(dd_,-.05,.05);gath=rl.uniform(.35,.8,nlk)[lid_];lwv=(rl.normal(size=nlk)*.020)[lid_];lph=(rl.uniform(0,6.28,nlk))[lid_]
    dth=dth*.7+(dd_*gath)[:,None]*np.clip(s*3,0,1)+lwv[:,None]*np.sin(np.pi*s)*np.cos(3*s+lph[:,None]);lift_l=(rl.normal(size=nlk).clip(-1.6,1.0)*.045)[lid_]-.10*np.abs(dd_*gath)/.0137
    dth=dth+(rng.normal(size=len(p))*.045*np.exp(-(thE/.07)**2))[:,None]*np.sin(np.pi*s);th=thE[:,None]+dth;u=np.cos(th)[...,None]*e1+np.sin(th)[...,None]*e2;dr=np.cos(ang)[...,None]*ta+np.sin(ang)[...,None]*u
    sag=.30*sm(.10,.75,np.abs(d0[:,0]))*sm(-.45,.25,d0[:,2])*sm(etop-.012,etop+.045,p[:,1]);dr=dr-(sag[:,None]*np.sin(np.pi*s**.72)*(1-.35*s))[...,None]*np.array([0,1,0]);dr/=np.linalg.norm(dr,axis=-1,keepdims=True)
    # go over the ear, not through it
    pos=c0+dr*rho(dr)[...,None];zz,yy=pos[...,2],pos[...,1];side_=np.abs(pos[...,0])>.05;need=np.where(side_&(zz>ez[0]-.004)&(zz<ez[1]+.004),etop-.004+.0*zz-yy-.45*np.abs(zz-(ez[0]+ez[1])/2),0).clip(0,.06);lift=need.max(1)*(p[:,2]>ez[0]+.004);print('lifted over ear',(lift>.001).sum())
    im_=need.argmax(1);sc=np.take_along_axis(np.broadcast_to(s,need.shape),im_[:,None],1).clip(.12,.8);bump=np.where(s<sc,np.sin(np.pi/2*np.clip(s/sc,0,1)),np.cos(np.pi/2*np.clip((s-sc)/(1-sc),0,1)));dr=dr+(lift[:,None]*bump/.09)[...,None]*np.array([0,1,0]);dr/=np.linalg.norm(dr,axis=-1,keepdims=True)
    arc=np.concatenate([np.zeros((len(p),1)),np.cumsum(np.linalg.norm(np.diff(c0+dr*rho(dr)[...,None],axis=1),axis=-1),1)],1)
    dep=1-.55*rng.random(len(p))**2.2;hh=thick(dr)*(.12+.88*dep[:,None])*(1-np.exp(-arc/.016))*(1+.012*np.clip(lk1,-2,1.2)[:,None]+.018*np.clip(lk2,-2,1.2)[:,None]+.022*lk3[:,None]+lift_l[:,None]*np.clip(s*4,0,1));fly=rng.random(len(p))<.007;hh+=(fly[:,None]*rng.uniform(.001,.0045,(len(p),1))*np.sin(np.pi*s)*(1+.4*np.sin(7*s+lk2[:,None]*3)))
    PS=c0+dr*(rho(dr)+hh+.0002)[...,None];PS[:,0]=p-n*.0006
    sets=[('scalp',PS,.000043*rng.uniform(.75,1.15,len(p)))]
    # ---- bun: coiled rope of strands
    nb=11000;axv=-ta*-1;ax_=ta;K=44;a0=rng.uniform(0,2*np.pi,nb);r_=np.sqrt(rng.uniform(.25,1,nb));turn=rng.uniform(.75,1.25,nb)*2*np.pi;f=np.linspace(0,1,K)[None];ph0=rng.uniform(0,2*np.pi,nb)
    nr=6;rp=rng.integers(0,nr,nb);bl=rng.integers(0,2,nb);tk=rng.uniform(0,2*np.pi,nb);rk=np.sqrt(rng.random(nb));f_=f;ph=ph0[:,None]+turn[:,None]*f
    rc=rp/nr*2*np.pi;wob=np.random.default_rng(5).normal(size=(nr,3));tw=1.0*ph+rc[:,None]+.35*np.sin(2*ph+wob[rp,0][:,None]);cx=.0095*np.cos(tw);cy_=.0130*np.sin(tw);own=(.0078+.0012*wob[rp,1])[:,None]*rk[:,None];tl=tk[:,None]+1.3*ph
    Rm=.0215+.0022*np.sin(ph+wob[rp,2][:,None]);e_r=np.cos(ph)[...,None]*e1+np.sin(ph)[...,None]*e2;BP=B+e_r*(Rm+cx+own*np.cos(tl))[...,None]*np.array([1,1.08,1])+ax_*(cy_+own*np.sin(tl))[...,None]
    wl=rng.random(nb)<.03;BP=BP+((wl[:,None]*rng.uniform(.001,.008,(nb,1))*np.sin(np.pi*f)**2))[...,None]*(e_r+ax_*.3);sets.append(('bun',BP,.000043*rng.uniform(.75,1.15,nb)))
    # connection from head surface into the bun
    nc=5000;q0=rng.uniform(0,2*np.pi,nc);k_=np.linspace(0,1,12)[None];rr=.026*np.sqrt(rng.uniform(.3,1,nc))[:,None]*(1-.42*np.sin(np.pi*k_*.8));cc=c0+ta*(rho(ta[None])[0]+.004);LL=np.linalg.norm(B-cc);qq=q0[:,None]+.9*k_;CP=cc+(ta*LL*.9)*k_[...,None]+(np.cos(qq)*rr)[...,None]*e1+(np.sin(qq)*rr)[...,None]*e2;sets.append(('neck of bun',CP,.000043*np.ones(nc)))
    # ---- baby hairs along the hairline, loose hairs at the nape
    p2,n2=sample(400000);h2=scalp(p2,n2);k=(h2>.03)&(h2<.55)&(p2[:,2]>ez[1]-.03)&(rng.random(len(p2))<.07);p2,n2=p2[k],n2[k];print('baby hairs',len(p2));M=12;tau=np.linspace(0,1,M)[None,:,None];d=(tg-p2);d-=n2*(d*n2).sum(1)[:,None];d/=np.linalg.norm(d,axis=1,keepdims=True);b=np.cross(n2,d);Lb=rng.uniform(.008,.026,(len(p2),1,1));cv=rng.normal(size=(len(p2),1,1))*.22;d2=d+np.array([0,-.35,0])*sm(.02,.05,np.abs(p2[:,0:1]))+b*rng.normal(size=(len(p2),1))*.16
    Q2=p2[:,None]+Lb*(d2[:,None]*tau+b[:,None]*cv*tau**2);dd=Q2-c0;rd=np.linalg.norm(dd,axis=-1,keepdims=True);Q2=c0+dd/rd*(np.maximum(rho(dd/rd)[...,None],0)+.0003+rng.uniform(.0003,.0022,(len(p2),1,1))*np.sin(np.pi*tau*.8));Q2[:,0]=p2-n2*.0004;sets.append(('baby',Q2,.000024*np.ones(len(p2))))
    p3,n3=sample(200000);k=np.nonzero((p3[:,2]<ez[0]-.012)&(p3[:,1]<.215)&(p3[:,1]>.186)&(np.abs(p3[:,0])<.048))[0];k=rng.choice(k,min(len(k),30),replace=False);p3,n3=p3[k],n3[k];M=26;tau=np.linspace(0,1,M)[None,:,None];Ln=rng.uniform(.012,.036,(len(k),1,1));bk=np.array([0,0,-1.]);b=np.cross(n3,[0,1,0]);w1=rng.uniform(2.5,7,(len(k),1,1));sg=rng.choice([-1,1],(len(k),1,1))
    Q3=p3[:,None]+n3[:,None]*(.004*np.sin(np.pi/2*np.clip(tau*3,0,1)))+Ln*(np.array([0,-.75,0])*tau+(n3[:,None]*.35+bk*.35)*(tau+.20*np.sin(w1*tau)/w1*3*tau)+b[:,None]*sg*.32*(1-np.cos(w1*tau))/2+np.array([0,1,0])*.16*np.sin(w1*tau)*tau);sets.append(('nape',Q3,.000030*np.ones(len(k))));print('nape',len(k))
  if STYLE=='short':
    # cropped hair: every strand rises from the scalp, leans the way it is combed, and stays inside the measured outline
    rs=np.random.default_rng(77);d0=p-c0;d0/=np.linalg.norm(d0,axis=1,keepdims=True);top=sm(.35,.80,d0[:,1]);N_=len(p);K=12
    Lh=(HC.get('length_sides_mm',7.)*(1-top)+HC.get('length_top_mm',28.)*top)/1000*rs.uniform(.72,1.,N_)
    comb={'back':(0,.15,-1.),'forward':(0,-.1,1.),'left':(1.,0,-.25),'right':(-1.,0,-.25)}[HC.get('comb','back')]
    v=np.array(comb)*top[:,None]+np.array([0,-.85,-.5])*(1-top[:,None])
    ncl=1400;ci=rs.choice(N_,ncl,replace=False);cl=cKDTree(p[ci]).query(p)[1];v=v+(rs.normal(size=(ncl,3))*.22)[cl]+rs.normal(size=(N_,3))*.10
    v-=n*(v*n).sum(1)[:,None];v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
    s_=np.linspace(0,1,K)[None];a0=(.95+.25*top+rs.normal(size=N_)*.12)[:,None];an=a0*(1-s_)**1.3+.10;stp=(Lh/(K-1))[:,None]
    along=np.cumsum(np.cos(an)*stp,1)-np.cos(an[:,:1])*stp;rise=np.cumsum(np.sin(an)*stp,1)-np.sin(an[:,:1])*stp
    PS=p[:,None]+v[:,None]*along[...,None]+n[:,None]*rise[...,None]
    PS+=((PS[ci][cl]-p[ci][cl][:,None])-(PS-p[:,None]))*(.38*s_**1.5)[...,None]*(np.minimum(Lh,Lh[ci][cl])/np.maximum(Lh,Lh[ci][cl]))[:,None,None]   # tips gather into small locks
    dd=PS-c0;rd=np.linalg.norm(dd,axis=-1);dr=dd/rd[...,None];cap=np.maximum(thick(dr),.0025)*rs.uniform(.75,1.05,N_)[:,None];hh=np.maximum(rd-rho(dr),.0003);PS=c0+dr*(rho(dr)+cap*np.tanh(hh/cap))[...,None];PS[:,0]=p-n*.0005
    print('short strands',N_,'longest mm',round(float(Lh.max()*1000),1));sets=[('scalp',PS,.000040*rs.uniform(.75,1.15,N_))]
  # ---- brows, traced from the image
  im=cv2.imread('fr/front.png');Lg=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),.8);gx,gy=cv2.Sobel(Lg,5,1,0),cv2.Sobel(Lg,5,0,1);J=[cv2.GaussianBlur(k,(0,0),3.2) for k in(gx*gx,gx*gy,gy*gy)];th_=.5*np.arctan2(2*J[1],J[0]-J[2])+np.pi/2;fx,fy=np.cos(th_),np.sin(th_)
  X,P,R,co=view('front');sk=ex[T].all(1);so,zb,ms=ras(P[T[sk]],np.dstack([np.concatenate([X[T[sk]][...,2:],C[T[sk]],nN[T[sk]]],-1)]),1728,2304,0)
  bgd=cv2.morphologyEx(Lg,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(61,61)));bgd=cv2.GaussianBlur(bgd,(0,0),12);dk=np.clip((bgd-Lg)/70,0,1);dk=cv2.GaussianBlur(dk,(0,0),1.5);reg=np.zeros_like(dk);by=P[g('left_brow_region')|g('right_brow_region')];y0,y1=int(by[:,1].min()-26),int(CFG.get('eyes',{}).get('brow_bottom_px') or P[g('eyelid_thickness'),1].min()-28);print('brow rows',y0,y1);BRv=[]
  for sd in(1,-1):
    q=P[g('left_brow_region' if sd>0 else 'right_brow_region')];x0,x1=int(q[:,0].min()-(14 if sd>0 else 42)),int(q[:,0].max()+(42 if sd>0 else 14));w=np.zeros_like(dk);w[y0:y1,x0:x1]=dk[y0:y1,x0:x1];n_,l,st,_=cv2.connectedComponentsWithStats((w>.10).astype(np.uint8));dq=np.ones_like(dk);qq=np.round(q).astype(int);dq[qq[:,1],qq[:,0]]=0;dq=cv2.distanceTransform((dq>0).astype(np.uint8),2,5);yy_=np.arange(2304)[:,None];xb=np.arange(1728);oq=np.argsort(q[:,0]);qx=q[oq,0];qy=q[oq,1];lowe=np.array([qy[np.abs(qx-z)<14].max() if (np.abs(qx-z)<14).any() else (qy[-6:].max() if z>qx[-1] else qy[:6].max()) for z in xb]);w*=(dq<30)&(yy_>q[:,1].min()-8)&(yy_<lowe[None]+1);w=np.where(w>.22,w,0);w*=cv2.dilate((l==1+st[1:,4].argmax()).astype(np.uint8),np.ones((9,9)));reg=np.maximum(reg,w);ys,xs=np.nonzero(w>.13);pr=w[ys,xs]**1.25;i=rng.choice(len(ys),620,p=pr/pr.sum());pt=np.c_[xs[i],ys[i]]+rng.uniform(-.5,.5,(620,2));path=[pt.copy()];Lp=rng.uniform(20,36,620);inner=1-np.clip((pt[:,0]-864)*sd-20,0,60)/60;Lp*=1-.25*inner
    d=None
    for j in range(9):
      v=np.c_[look(fx,pt),look(fy,pt)]
      if d is None:
        sg=np.where(v[:,0]*sd>.12,1,np.where(v[:,0]*sd<-.12,-1,np.where(v[:,1]<0,1,-1)));v=v*sg[:,None];d=v+rng.normal(size=v.shape)*.12
      else:v=v*np.sign((v*d).sum(1))[:,None];d=.6*d+.4*v
      d/=np.linalg.norm(d,axis=1,keepdims=True);pt=pt+d*(Lp/9)[:,None];path.append(pt.copy())
    pa=np.stack(path,1);A_=look(so,pa.reshape(-1,2)).reshape(620,10,-1);tau=np.linspace(0,1,10)[None,:,None];ok_=(A_[...,0]>.1).all(1)&(A_[...,3]>.08).all(1);ii=np.nonzero(ok_)[0];ii=np.resize(ii,620);A_=A_[ii];BRv.append(A_[...,1:4]+A_[...,4:7]*(-.0003+.0011*np.sin(np.pi*tau*.62)*rng.uniform(.5,1.2,(620,1,1))))
  sets.append(('brow',np.concatenate(BRv),.000034*rng.uniform(.75,1.15,1240)));n_,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate((reg>.05).astype(np.uint8),np.ones((7,7))));big=1+np.argsort(-st[1:,4])[:2];reg*=np.isin(l,big);cv2.imwrite('browreg.png',(reg*255).astype(np.uint8))
  # ---- fine facial fuzz
  A3=np.linalg.norm(np.cross(C[tt[:,1]]-C[tt[:,0]],C[tt[:,2]]-C[tt[:,0]]),axis=1)*(cz[:,1]>.17)*(cz[:,2]>.0);p4,n4=sample(60000,A3);bad=cKDTree(C[g('upper_lip')|g('lower_lip')|g('eyelid_thickness')|g('eye_sockets')|g('mouth_sock')]).query(p4)[0]<.0035;k=(scalp(p4,n4)<.05)&~bad&(rng.random(len(p4))<.38);p4,n4=p4[k],n4[k];lat=sm(.03,.06,np.abs(p4[:,0]));d=np.array([0,-1.,-.25])+np.sign(p4[:,0:1])*np.array([.55,0,0]);d=d-n4*(d*n4).sum(1)[:,None];d/=np.linalg.norm(d,axis=1,keepdims=True);d+=rng.normal(size=d.shape)*.22;Lf=(rng.uniform(.0009,.0019,len(p4))*(1+.9*lat))[:,None,None];tau=np.linspace(0,1,5)[None,:,None];Q4=p4[:,None]+Lf*(d[:,None]*tau+n4[:,None]*.55*np.sin(np.pi*tau*.55))-n4[:,None]*.0001;sets.append(('fuzz',Q4,.0000085*np.ones(len(p4))));print('fuzz',len(p4))
  np.savez_compressed('hair.npz',**{k.replace(' ','_')+'_p':v.astype(np.float32) for k,v,_ in sets},**{k.replace(' ','_')+'_r':r.astype(np.float32) for k,_,r in sets})
