from cm import *
X,P,R,cos=view('front')
tr={1:dict(o=(900,745),s=5,up=[(330,300),(385,247),(440,207),(500,186),(560,179),(620,179),(680,186),(730,201),(780,229),(830,269),(868,304)],lo=[(868,332),(840,346),(800,362),(750,380),(700,392),(650,399),(600,402),(550,400),(500,391),(450,381),(400,373),(350,368)]),
   -1:dict(o=(590,700),s=4,up=[(262,408),(310,366),(350,346),(400,334),(450,330),(500,331),(550,339),(590,352),(640,387),(680,430)],lo=[(258,460),(275,468),(320,487),(370,500),(420,509),(470,512),(520,506),(570,497),(620,490),(660,488)])}
Cn=C.copy();ey={}
for sd,e in((1,'left_eye'),(-1,'right_eye')):
  c0=C[g(e)&g('sclera_exteriors')];s=np.linalg.lstsq(np.c_[2*c0,np.ones(len(c0))],(c0**2).sum(1),rcond=None)[0];ce=s[:3];ey[e]=ce
  ax=C[g(e)&g('pupils')].mean(0)-ce;ax/=np.linalg.norm(ax);xe=C[g(e)&g('eye_exteriors')]-ce;re=np.linalg.norm(xe,axis=1);te=np.arccos(np.clip(xe@ax/re,-1,1));o=np.argsort(te);prof=lambda t:np.interp(t,te[o],re[o])
  t=tr[sd];f=lambda q:np.array(q,float)/t['s']+t['o'];up,lo=f(t['up']),f(t['lo'])
  sh=np.nonzero(g('eyelid_shrinkwrap')&(C[:,0]*sd>0))[0];th=np.nonzero(g('eyelid_thickness')&(C[:,0]*sd>0))[0];cy=P[sh,1].mean()
  src=[];dd=[]
  def add(ids,cur):
    cur=cur[np.argsort(cur[:,0])]
    for i in ids:
      if cur[0,0]<=P[i,0]<=cur[-1,0]:src.append(P[i]);dd.append([0,np.interp(P[i,0],cur[:,0],cur[:,1])-P[i,1]])
  add(th[P[th,1]<cy-3],up);add(sh[P[sh,1]>cy+3],lo);src,dd=np.array(src),np.array(dd);print(e,'lid shift px upper',dd[src[:,1]<cy][:,1].round(1),'lower',dd[src[:,1]>cy][:,1].round(1))
  rel=C-ce;r=np.linalg.norm(rel,axis=1);nr=(g('skin')&(r<.034)&(rel@ax>.002))
  D2=((P[:,None]-src[None])**2).sum(-1);w=np.exp(-D2/(2*9.**2))+1e-12;disp=(w[...,None]*dd[None]).sum(1)/w.sum(1)[:,None];dm=np.sqrt(D2.min(1));fall=np.clip(1-dm/48,0,1);fall=fall*fall*(3-2*fall);disp*=(fall*nr)[:,None]
  z=X[:,2];mv=np.c_[disp*z[:,None]/D['F'][0][0],np.zeros(N)]@R
  gap=r-prof(np.arccos(np.clip(rel@ax/r,-1,1)));n=rel+mv;rn=np.linalg.norm(n,axis=1);r2=prof(np.arccos(np.clip(n@ax/rn,-1,1)))+gap;clo=np.clip(1-(gap-.002)/.006,0,1)*nr;tgt=n*(r2/rn)[:,None];Cn=np.where(nr[:,None],ce+n*(1-clo[:,None])+tgt*clo[:,None],Cn)
  # aim the eye a few degrees up, as in the image
  an=np.radians(4.);m=g(e);q=Cn[m]-ce;ca,sa=np.cos(an),np.sin(an);Rx=np.array([[1,0,0],[0,ca,sa],[0,-sa,ca]]);Cn[m]=ce+q@Rx.T
d=Cn-C;print('max lid move mm',np.linalg.norm(d[~g('eyes')],axis=1).max()*1000);np.save('dl.npy',d)
Z=dict(np.load('shape_v2_bak.npz'));o=Z['one'].copy()
for i,v in enumerate(nm):
  _,_,Rv,_=view(v);o[i]+=d@Rv.T
Z['one']=o;np.savez('shape_v3.npz',**Z)
P2=o[0][:,:2]/o[0][:,2:]*D['F'][0]+[864,1152];im=cv2.imread('fr/front.png');out=[]
for x0,y0 in((900,745),(600,745)):
  a=cv2.resize(im[y0:y0+110,x0:x0+230],None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC)
  for k,c in(('eyelid_shrinkwrap',(0,255,0)),('eyelid_thickness',(0,255,255)),('irises',(255,120,0))):
    for i in np.nonzero(g(k))[0]:
      p=((P2[i]-[x0,y0])*5).astype(int)
      if (p>=0).all() and p[0]<1150 and p[1]<550:cv2.circle(a,tuple(int(z) for z in p),3,c,-1)
  out.append(a)
cv2.imwrite('t.jpg',np.hstack(out))
