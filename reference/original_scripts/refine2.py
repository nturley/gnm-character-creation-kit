# smooth surface offsets on the one shared head, driven by the outlines in your images; eyes/nose/forehead held
import numpy as np,cv2,scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
D=np.load('all.npz');n=list(D['names']);VN=list(D['vgn']);G=D['vg'];G=G if G.shape[0]==len(VN) else G.T;g=lambda k:G[VN.index(k)]>.5
C0=np.load('canon.npy');T=D['tri'];Q=D['quads'];N=len(C0);ext=g('skin_exterior');mask=g('hockey_mask')
RT={}
for v in('front','side','v120'):
  X=D['one'][n.index(v)];a,b=C0[mask],X[mask];ca,cb=a.mean(0),b.mean(0);U,S,Vt=np.linalg.svd((a-ca).T@(b-cb));d=np.sign(np.linalg.det(U@Vt));R=(U@np.diag([1,1,d])@Vt).T;RT[v]=(R,X,D['F'][n.index(v)][0]);print(v,'rigid resid mm',np.abs((a-ca)@R.T+cb-b).max()*1000)
def normals(X):
  f=np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]);o=np.zeros_like(X)
  for k in range(3):np.add.at(o,T[:,k],f)
  return o/np.maximum(np.linalg.norm(o,axis=1,keepdims=True),1e-12)
E_=np.vstack([Q[:,[0,1]],Q[:,[1,2]],Q[:,[2,3]],Q[:,[3,0]]]);A=sp.coo_matrix((np.ones(len(E_)),(E_[:,0],E_[:,1])),(N,N)).tocsr();A=((A+A.T)>0).astype(float)
L=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A-sp.eye(N);B=L.T@L
nb=np.nonzero(ext)[0];mir=np.arange(N);_,j=cKDTree(C0*[1,1,1]).query(C0*[-1,1,1]);mir=j
# weights holding things still
hold=np.full(N,.0004)
y,z=C0[:,1],C0[:,2];nose=C0[g('nose_region')];
hold[g('eyes')|g('left_eye')|g('right_eye')]=50;hold[y>C0[g('eyelid_shrinkwrap')][:,1].min()-.004]=2;hold[g('ears')]=2;hold[~ext]=.0004
for k in('upper_lip','lower_lip'):
  pass
tl=[k for k in VN if 'teeth' in k or k in('tongue','gums')];
for k in tl:hold[g(k)]=50
import sys
AL=float(sys.argv[1]);OUT=sys.argv[2]
# jaw edge: exaggerate what is already there (surface minus a smoothed copy) in a band from beside the chin to below the ear
n0=normals(C0);S_=(L+sp.eye(N));Sm=C0.copy()
for _ in range(24):Sm=S_@Sm
eary=C0[g('ears'),1].min();chy=C0[g('chin_region'),1].min();smooth=lambda a,b,t:(lambda q:q*q*(3-2*q))(np.clip((t-a)/(b-a),0,1))
W_=smooth(.25,-.1,n0[:,1])*smooth(.012,.028,np.abs(C0[:,0]))*smooth(eary+.012,eary-.006,C0[:,1])*smooth(chy-.03,chy-.012,C0[:,1])*smooth(-.002,.034,C0[:,2])*smooth(C0[g('lower_lip'),1].min()+.004,C0[g('lower_lip'),1].min()-.010,C0[:,1]-np.clip((np.abs(C0[:,0])-.038)/.03,0,1)*.045)*ext
for _ in range(6):W_=S_@W_
U0=AL*W_[:,None]*(C0-Sm);U0=(U0+U0[mir]*[-1,1,1])/2;C00=C0;C0=C0+U0;print('jaw edge max mm',np.linalg.norm(U0,axis=1).max()*1000,'verts',(W_>.3).sum())
LM=np.load('lmi.npy');lmk=np.nonzero(ext[LM]&(C0[LM,1]<C0[g('lower_lip'),1].min()-.004)&(C0[LM,1]>chy-.012)&(np.abs(C0[LM,0])<.05))[0]
d=np.zeros((N,3))
for it in range(8):
  rows,cols,vals,rhs,w=[],[],[],[],[];r=0
  Nc=normals(C0+d)
  for v,wv in(('side',1.),('front',.6),('v120',.35)):
    R,X,f=RT[v];Y=X+(d+U0)@R.T;P=Y[:,:2]/Y[:,2:]*f+[864,1152];nv=Nc@R.T;vd=Y/np.linalg.norm(Y,axis=1,keepdims=True);graz=np.abs((nv*vd).sum(1))
    if v=='v120' and it==0:pass
    m=np.zeros((2304,1728),np.uint8);tr=T[ext[T].all(1)]
    for t in np.round(P[tr]*16).astype(np.int32):cv2.fillConvexPoly(m,t,255,cv2.LINE_8,4)
    ct=max(cv2.findContours(m,0,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)
    tg=np.load(f'edge_{v}.npz')['cs'].astype(float);chin=P[g('chin_region'),1].max();lob=P[g('ears'),1].max()
    nbse=P[g('nose_region'),1].max()
    if v=='side':tg=tg[(tg[:,0]<P[g('chin_region'),0].max()+330)&(tg[:,1]>nbse-60)&(tg[:,1]<chin+110)]
    elif v=='front':tg=tg[(tg[:,1]>lob+30)&(tg[:,1]<chin-10)]
    else:tg=tg[(tg[:,1]>nbse)&(tg[:,1]<chin+12)&(tg[:,0]<P[g('chin_region'),0].mean()+60)]
    cg=cv2.GaussianBlur(tg.astype(np.float32).reshape(-1,1,2),(1,0+15),4).reshape(-1,2) if len(tg)>20 else tg
    dd,k=cKDTree(ct).query(cg);sil=np.nonzero(ext&(graz<.45))[0];kd=cKDTree(P[sil])
    ok=dd<30;src=ct[k][ok];disp=(cg-ct[k])[ok];_,vi=kd.query(src);vi=sil[vi];n2=nv[vi,:2];n2/=np.maximum(np.linalg.norm(n2,axis=1,keepdims=True),1e-9)
    s=(disp*n2).sum(1)*Y[vi,2]/f   # metres along outline normal
    cur=(d[vi]*(np.c_[n2,np.zeros(len(vi))]@R)).sum(1);dirc=np.c_[n2,np.zeros(len(vi))]@R
    if v=='side':dirc[:,0]=0
    if v=='side':
      xs=C0[:,0];cand=np.nonzero(ext&(np.abs(xs)<.017)&(np.abs(xs)>.004)&(C0[:,1]<C0[g('lower_lip'),1].min()-.006)&(C0[:,1]>chy-.02)&(C0[:,2]>C0[g('chin_region'),2].min()-.02))[0]
      mid=vi[np.abs(xs[vi])<.004]
      if len(mid):
        md=d+0;tgt=np.zeros((N,3));cnt=np.zeros(N);cs_=cur+s
        for q_,vv in enumerate(vi):tgt[vv]+=dirc[q_]*cs_[q_];cnt[vv]+=1
        um=np.unique(mid);tgt[um]/=cnt[um][:,None];dk,kk=cKDTree(C0[um][:,1:]).query(C0[cand][:,1:]);good=dk<.006;wt=.5
        for a in(1,2):
          ids=cand[good];fall=1-.35*(np.abs(xs[ids])/.017)**2;rows+=list(range(r,r+len(ids)));cols+=list(ids*3+a);vals+=[1.]*len(ids);rhs+=list(tgt[um][kk[good]][:,a]*fall);w+=[.5]*len(ids);r+=len(ids)
    if v!='side':
      pl=D['pts'][n.index(v)][lmk];e=pl-P[LM[lmk]];gd=np.linalg.norm(e,axis=1)<25;ids=LM[lmk][gd];e=e[gd]*Y[ids,2:3]/f
      if it in(0,7):print('   chin landmarks',v,len(ids),'mm',np.linalg.norm(e,axis=1).mean()*1000,'mean',e.mean(0)*1000)
      for a in(0,1):
        dr=R[a];cu=d[ids]@dr
        for b_ in range(3):rows+=list(range(r,r+len(ids)));cols+=list(ids*3+b_);vals+=[dr[b_]]*len(ids)
        rhs+=list(cu+e[:,a]);w+=[.12]*len(ids);r+=len(ids)
    for mm in((0,1) if v=='side' else (0,)):
      ids=vi if mm==0 else mir[vi]
      for a in range(3):rows+=list(range(r,r+len(ids)));cols+=list(ids*3+a);vals+=list(dirc[:,a]*(1 if a or not mm else -1))
      rhs+=list(cur+s);w+=[wv]*len(ids);r+=len(ids)
    if it in(0,7):print(it,v,'mm mean abs',np.abs(s).mean()*1000,'max',np.abs(s).max()*1000,len(s))
  # keep lip borders where the front image already agrees (x,y only)
  bd=np.nonzero(g('upper_lip')|g('lower_lip'))[0]
  for a in(0,1):rows+=list(range(r,r+len(bd)));cols+=list(bd*3+a);vals+=[1.]*len(bd);rhs+=[0.]*len(bd);w+=[.15]*len(bd);r+=len(bd)
  Am=sp.csr_matrix((vals,(rows,cols)),(r,3*N));W=sp.diags(w)
  H=3.0*sp.kron(B,sp.eye(3))+sp.diags(np.repeat(hold,3))+Am.T@W@Am*.35
  d=spsolve(H.tocsc(),Am.T@(np.array(w)*np.array(rhs))*.35).reshape(-1,3)
  d=(d+d[mir]*[-1,1,1])/2
np.save(OUT,d+U0);print('max move mm',np.linalg.norm(d+U0,axis=1).max()*1000)
for k in('upper_lip','lower_lip','chin_region','nose_region','ears','left_cheek_region'):print(k,(d[g(k)].mean(0)*1000).round(2))
