from geometry import *
X,P,R,cos=view('front')
E=CFG.get('eyes',{});tr={1:E.get('image_right'),-1:E.get('image_left')}   # traced lid edges, full-image pixels
if not all(tr.values()):print('NOTE: no eyelid trace in character.json - lids stay where GNM put them. Run: kit.py eyegrid')
Cn=C.copy();ey={}
for sd,e in((1,'left_eye'),(-1,'right_eye')):
  c0=C[g(e)&g('sclera_exteriors')];s=np.linalg.lstsq(np.c_[2*c0,np.ones(len(c0))],(c0**2).sum(1),rcond=None)[0];ce=s[:3];ey[e]=ce
  ax=C[g(e)&g('pupils')].mean(0)-ce;ax/=np.linalg.norm(ax);xe=C[g(e)&g('eye_exteriors')]-ce;re=np.linalg.norm(xe,axis=1);te=np.arccos(np.clip(xe@ax/re,-1,1));o=np.argsort(te);prof=lambda t:np.interp(t,te[o],re[o])
  t=tr[sd];up,lo=(np.array(t['upper'],float),np.array(t['lower'],float)) if t else (None,None)
  sh=np.nonzero(g('eyelid_shrinkwrap')&(C[:,0]*sd>0))[0];th=np.nonzero(g('eyelid_thickness')&(C[:,0]*sd>0))[0];cy=P[sh,1].mean()
  src=[];dd=[]
  def add(ids,cur):
    cur=cur[np.argsort(cur[:,0])]
    for i in ids:
      if cur[0,0]<=P[i,0]<=cur[-1,0]:src.append(P[i]);dd.append([0,np.interp(P[i,0],cur[:,0],cur[:,1])-P[i,1]])
  if t:add(th[P[th,1]<cy-3],up);add(sh[P[sh,1]>cy+3],lo)
  else:src=[P[i] for i in sh];dd=[[0,0]]*len(sh)
  src,dd=np.array(src),np.array(dd);print(e,'lid shift px upper',dd[src[:,1]<cy][:,1].round(1),'lower',dd[src[:,1]>cy][:,1].round(1))
  rel=C-ce;r=np.linalg.norm(rel,axis=1);nr=(g('skin')&(r<.034)&(rel@ax>.002))
  D2=((P[:,None]-src[None])**2).sum(-1);w=np.exp(-D2/(2*9.**2))+1e-12;disp=(w[...,None]*dd[None]).sum(1)/w.sum(1)[:,None];dm=np.sqrt(D2.min(1));fall=np.clip(1-dm/48,0,1);fall=fall*fall*(3-2*fall);disp*=(fall*nr)[:,None]
  z=X[:,2];mv=np.c_[disp*z[:,None]/D['F'][0][0],np.zeros(N)]@R
  gap=r-prof(np.arccos(np.clip(rel@ax/r,-1,1)));n=rel+mv;rn=np.linalg.norm(n,axis=1);r2=prof(np.arccos(np.clip(n@ax/rn,-1,1)))+gap;clo=np.clip(1-(gap-.002)/.006,0,1)*nr;tgt=n*(r2/rn)[:,None];Cn=np.where(nr[:,None],ce+n*(1-clo[:,None])+tgt*clo[:,None],Cn)
  # aim the eye a few degrees up, as in the image
  an=np.radians(E.get('gaze_up_degrees',0.));m=g(e);q=Cn[m]-ce;ca,sa=np.cos(an),np.sin(an);Rx=np.array([[1,0,0],[0,ca,sa],[0,-sa,ca]]);Cn[m]=ce+q@Rx.T
d=Cn-C;print('max lid move mm',np.linalg.norm(d[~g('eyes')],axis=1).max()*1000);np.save('dl.npy',d)
Z=dict(np.load('shape_v2.npz'));o=Z['one'].copy()
for i,v in enumerate(nm):
  _,_,Rv,_=view(v);o[i]+=d@Rv.T
Z['one']=o;np.savez('shape_v3.npz',**Z)
