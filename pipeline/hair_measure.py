from geometry import *
from hair_fade import add_faded_sides
HC=CFG.get('hair',{});STYLE=HC.get('style','bun')
if STYLE not in('bun','short','bald'):sys.exit(f"hair.style must be bun, short or bald, not {STYLE!r}")
def rigid(v):
  X,P,R,co=view(v);a,b=C[mask],X[mask];return R,b.mean(0)-a.mean(0)@R.T,X,P,co
if __name__=='__main__':
  c0=np.array([0,C[g('ears'),1].mean()+.035,C[g('ears'),2].mean()+.012]);print('centre',c0)
  hair={};o=[];ROWS={}
  if STYLE=='bald':
    z=np.zeros((2304,1728),np.uint8);np.savez_compressed('hairmask.npz',**{v+e:z for v in('front','side','mid') for e in('','_fg')});np.save('hc.npy',c0)
    json.dump({v:{a:0. for a in range(0,360,15)} for v in('front','side')},open('hair_thickness_measured.json','w'));print('bald: no hair to measure');sys.exit()
  for v in('front','side','mid'):
    R,t,X,P,co=rigid(v);im=cv2.imread(f'fr/{v}.png');L=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);bg=np.median(L[:200],axis=(0,1));fg=((np.abs(L[...,0]-bg[0])>16)|(np.hypot(L[...,1]-bg[1],L[...,2]-bg[2])>7)).astype(np.uint8);fg=cv2.morphologyEx(fg,cv2.MORPH_OPEN,np.ones((9,9)));n,l,st,_=cv2.connectedComponentsWithStats(fg);fg=(l==1+st[1:,4].argmax()).astype(np.uint8)
    dk=((L[...,0]<88)&(np.hypot(L[...,1]-128,L[...,2]-128)<17)&(fg>0)).astype(np.uint8);dk[int(P[g('chin_region'),1].max()-60):]=0;dk=cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((7,7)));n,l,st,_=cv2.connectedComponentsWithStats(dk);h=(l==1+st[1:,4].argmax()).astype(np.uint8);h=cv2.morphologyEx(h,cv2.MORPH_CLOSE,np.ones((15,15)))
    if STYLE=='short':h=cv2.morphologyEx(add_faded_sides(h,L,(fg>0)&(np.hypot(L[...,1]-bg[1],L[...,2]-bg[2])>11),fg,P[g('ears'),1].max()),cv2.MORPH_CLOSE,np.ones((25,25)))
    hair[v]=h;hair[v+'_fg']=fg
    ex=g('skin_exterior')&~g('ears');m=np.zeros((2304,1728),np.uint8)
    for q in np.round(P[T[ex[T].all(1)]]*16).astype(np.int32):cv2.fillConvexPoly(m,q,1,8,4)
    pc=(c0@R.T+t);pp=pc[:2]/pc[2]*D['F'][nm.index(v)][0]+[864,1152];k=D['F'][nm.index(v)][0]/pc[2]/1000;print(v,'centre px',pp.round(),'px/mm',k.round(2));row=[]
    for a in range(0,360,15):
      u=np.array([np.cos(np.radians(a)),-np.sin(np.radians(a))]);rr=np.arange(20,900);q=(pp+rr[:,None]*u).astype(int);ok=(q>=0).all(1)&(q[:,0]<1728)&(q[:,1]<2304);q=q[ok];rr_=rr[ok];A=rr_[m[q[:,1],q[:,0]]>0].max() if (m[q[:,1],q[:,0]]>0).any() else 0;B=rr_[fg[q[:,1],q[:,0]]>0].max();row.append((a,round((B-A)/k,1),round(A/k)))
    ROWS[v]=row;print('  angle, hair thickness mm, skull radius mm',[r for r in row if 0<=r[0]<=195])
  json.dump({'front':{int(a):float(t) for a,t,_ in ROWS['front']},'side':{int(a):float(t) for a,t,_ in ROWS['side']}},open('hair_thickness_measured.json','w'))
  if STYLE=='bun':
    # bun: the biggest solid lump of hair standing well clear of the skull in the side view
    R,t,X,P,co=rigid('side');k=D['F'][nm.index('side')][0]/X[:,2].mean()/1000;ex=g('skin_exterior')&~g('ears');skull=np.zeros((2304,1728),np.uint8)
    for q in np.round(P[T[ex[T].all(1)]]*16).astype(np.int32):cv2.fillConvexPoly(skull,q,1,8,4)
    away=cv2.distanceTransform(1-skull,cv2.DIST_L2,5)/k   # mm to the nearest skin, in any direction
    lump=((hair['side']>0)&(hair['side_fg']>0)&(away>19)).astype(np.uint8);lump=cv2.morphologyEx(lump,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(41,41)))   # opening drops loose strands
    n,l,st,cen=cv2.connectedComponentsWithStats(lump);i=1+st[1:,4].argmax() if n>1 else 0
    if i and st[i,4]/k**2>150:
      x,y,w,h=st[i,:4];bx,by=float(x+w/2),float(y+h/2);out=away[int(by),int(bx)];print('bun found at',round(bx),round(by),'size mm',round(w/k),'x',round(h/k),'centre is',round(float(out)),'mm outside the skull')
      if not 20<out<75 or not 15<h/k<110:sys.exit('That is not a believable bun. Set hair.bun_px in character.json to its centre in fr/side.png.')
      json.dump([bx,by],open('bun_px.json','w'))
    else:
      print('no bun found in the side view')
      if not CFG.get('hair',{}).get('bun_px'):sys.exit('This pipeline needs a bun. Set hair.bun_px in character.json to its centre in fr/side.png.')
  np.savez_compressed('hairmask.npz',**hair);np.save('hc.npy',c0)
