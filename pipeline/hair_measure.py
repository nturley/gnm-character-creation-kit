from geometry import *
def rigid(v):
  X,P,R,co=view(v);a,b=C[mask],X[mask];return R,b.mean(0)-a.mean(0)@R.T,X,P,co
if __name__=='__main__':
  c0=np.array([0,C[g('ears'),1].mean()+.035,C[g('ears'),2].mean()+.012]);print('centre',c0)
  hair={};o=[];ROWS={}
  for v in('front','side','mid'):
    R,t,X,P,co=rigid(v);im=cv2.imread(f'fr/{v}.png');L=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);bg=np.median(L[:200],axis=(0,1));fg=((np.abs(L[...,0]-bg[0])>16)|(np.hypot(L[...,1]-bg[1],L[...,2]-bg[2])>7)).astype(np.uint8);fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((9,9)));n,l,st,_=cv2.connectedComponentsWithStats(fg);fg=(l==1+st[1:,4].argmax()).astype(np.uint8)
    dk=((L[...,0]<88)&(np.hypot(L[...,1]-128,L[...,2]-128)<17)&(fg>0)).astype(np.uint8);dk[int(P[g('chin_region'),1].max()-60):]=0;dk=cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((7,7)));n,l,st,_=cv2.connectedComponentsWithStats(dk);h=(l==1+st[1:,4].argmax()).astype(np.uint8);h=cv2.morphologyEx(h,cv2.MORPH_CLOSE,np.ones((15,15)))
    hair[v]=h;hair[v+'_fg']=fg
    ex=g('skin_exterior')&~g('ears');m=np.zeros((2304,1728),np.uint8)
    for q in np.round(P[T[ex[T].all(1)]]*16).astype(np.int32):cv2.fillConvexPoly(m,q,1,8,4)
    pc=(c0@R.T+t);pp=pc[:2]/pc[2]*D['F'][nm.index(v)][0]+[864,1152];k=D['F'][nm.index(v)][0]/pc[2]/1000;print(v,'centre px',pp.round(),'px/mm',k.round(2));row=[]
    for a in range(0,360,15):
      u=np.array([np.cos(np.radians(a)),-np.sin(np.radians(a))]);rr=np.arange(20,900);q=(pp+rr[:,None]*u).astype(int);ok=(q>=0).all(1)&(q[:,0]<1728)&(q[:,1]<2304);q=q[ok];rr_=rr[ok];A=rr_[m[q[:,1],q[:,0]]>0].max() if (m[q[:,1],q[:,0]]>0).any() else 0;B=rr_[fg[q[:,1],q[:,0]]>0].max();row.append((a,round((B-A)/k,1),round(A/k)))
    ROWS[v]=row;print('  angle, hair thickness mm, skull radius mm',[r for r in row if 0<=r[0]<=195])
  json.dump({'front':{int(a):float(t) for a,t,_ in ROWS['front']},'side':{int(a):float(t) for a,t,_ in ROWS['side']}},open('hair_thickness_measured.json','w'))
  # bun: hair that stands well clear of the skull at the back of the side view
  R,t,X,P,co=rigid('side');hs_=(hair['side']>0)&(hair['side_fg']>0);ys,xs=np.nonzero(hs_);k=D['F'][nm.index('side')][0]/X[:,2].mean()/1000;pb=P[g('skin_exterior')&~g('ears')];edge=np.array([pb[np.abs(pb[:,1]-y)<6,0].max() if (np.abs(pb[:,1]-y)<6).any() else 1e9 for y in range(2304)]);far=xs>edge[ys]+17*k
  if far.sum()>4000:
    bx,by=float((xs[far].min()+xs[far].max())/2),float((np.percentile(ys[far],2)+np.percentile(ys[far],98))/2);json.dump([bx,by],open('bun_px.json','w'));print('bun found at',round(bx),round(by))
  else:print('no bun found in the side view')
  np.savez_compressed('hairmask.npz',**hair);np.save('hc.npy',c0)
