from cm import *
def rigid(v):
  X,P,R,co=view(v);a,b=C[mask],X[mask];return R,b.mean(0)-a.mean(0)@R.T,X,P,co
if __name__=='__main__':
  c0=np.array([0,C[g('ears'),1].mean()+.035,C[g('ears'),2].mean()+.012]);print('centre',c0)
  hair={};o=[]
  for v in('front','side','v120'):
    R,t,X,P,co=rigid(v);im=cv2.imread(f'fr/{v}.png');L=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);bg=np.median(L[:200],axis=(0,1));fg=((np.abs(L[...,0]-bg[0])>16)|(np.hypot(L[...,1]-bg[1],L[...,2]-bg[2])>7)).astype(np.uint8);fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((9,9)));n,l,st,_=cv2.connectedComponentsWithStats(fg);fg=(l==1+st[1:,4].argmax()).astype(np.uint8)
    dk=((L[...,0]<88)&(np.hypot(L[...,1]-128,L[...,2]-128)<17)&(fg>0)).astype(np.uint8);dk[int(P[g('chin_region'),1].max()-60):]=0;dk=cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((7,7)));n,l,st,_=cv2.connectedComponentsWithStats(dk);h=(l==1+st[1:,4].argmax()).astype(np.uint8);h=cv2.morphologyEx(h,cv2.MORPH_CLOSE,np.ones((15,15)))
    hair[v]=h;hair[v+'_fg']=fg
    ex=g('skin_exterior')&~g('ears');m=np.zeros((2304,1728),np.uint8)
    for q in np.round(P[T[ex[T].all(1)]]*16).astype(np.int32):cv2.fillConvexPoly(m,q,1,8,4)
    pc=(c0@R.T+t);pp=pc[:2]/pc[2]*D['F'][nm.index(v)][0]+[864,1152];k=D['F'][nm.index(v)][0]/pc[2]/1000;print(v,'centre px',pp.round(),'px/mm',k.round(2));row=[]
    for a in range(0,360,15):
      u=np.array([np.cos(np.radians(a)),-np.sin(np.radians(a))]);rr=np.arange(20,900);q=(pp+rr[:,None]*u).astype(int);ok=(q>=0).all(1)&(q[:,0]<1728)&(q[:,1]<2304);q=q[ok];rr_=rr[ok];A=rr_[m[q[:,1],q[:,0]]>0].max() if (m[q[:,1],q[:,0]]>0).any() else 0;B=rr_[fg[q[:,1],q[:,0]]>0].max();row.append((a,round((B-A)/k,1),round(A/k)))
    print('  angle, hair thickness mm, skull radius mm',[r for r in row if 0<=r[0]<=195])
    w=im.copy();w[h>0]=(w[h>0]*.5+np.array([0,90,0])).astype(np.uint8);cn=cv2.findContours(m,0,2)[0];cv2.drawContours(w,cn,-1,(0,0,255),4);o.append(cv2.resize(w,None,fx=.3,fy=.3,interpolation=3)[:480])
  np.savez_compressed('hairmask.npz',**hair);np.save('hc.npy',c0);cv2.imwrite('t.jpg',np.hstack(o))
