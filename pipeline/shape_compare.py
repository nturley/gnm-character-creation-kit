import cv2,numpy as np,sys
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial import cKDTree
from hair_fade import add_faded_sides
tag,s,out=sys.argv[1:4];views=['front','mid','side'];lab=['Front','Three-quarter','Side'];SHOW_EYES='--show-eyes' in sys.argv
STYLE=__import__('json').load(open(__import__('os').environ['KIT_CHARACTER'],encoding='utf-8')).get('hair',{}).get('style','bun');BALD=STYLE=='bald'
D=np.load(f'{s}.npz');nm=list(D['names']);VN=list(D['vgn']);G=D['vg'];G=G if G.shape[0]==len(VN) else G.T
def proj(i,X):return X[:,:2]/X[:,2:]*D['F'][i]+[864,1152]
def skinmask(im,lips):
  L=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);bg=np.median(L[:300].reshape(-1,3),0)
  c=np.hypot(L[...,1]-bg[1],L[...,2]-bg[2]);c=cv2.GaussianBlur(c,(0,0),1.5);m=(c>11)&(L[...,0]>62)
  # skin in deep shade (under the jaw) is dark but still strongly tinted for its brightness; hair and dark clothes are not
  Lb=cv2.GaussianBlur(L[...,0],(0,0),1.5);m=m|((c>7.5)&(Lb>22)&(c>.18*Lb))
  # shaving shadow is nearly as grey as the background, so be more sensitive around the mouth and chin
  x0,y0,x1,y1=*(lips.min(0)-[45,120]).astype(int),*(lips.max(0)+[45,190]).astype(int);b=np.zeros_like(m);b[max(y0,0):y1,max(x0,0):x1]=1;m=(m|(b&(c>4.5))).astype(np.uint8)
  n,l,st,_=cv2.connectedComponentsWithStats(m);m=(l==1+st[1:,4].argmax()).astype(np.uint8)
  return cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),L
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',34) if __import__('os').path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') else ImageFont.load_default(34)
cols=[]
for v,lb in zip(views,lab):
  i=nm.index(v);im=cv2.imread(f'fr/{v}.png');X=D['one'][i];P=proj(i,X);sk,L=skinmask(im,P[(G[VN.index('upper_lip')]>.5)|(G[VN.index('lower_lip')]>.5)])
  c=cv2.resize(cv2.imread(f'clay_{tag}_{v}.png',-1),(1728,2304),interpolation=cv2.INTER_CUBIC);al=c[...,3]
  chin=P[G[VN.index('chin_region')]>.5,1].max();bot=int(chin+230);px=D['F'][i,0]/X[:,2].mean()/1000
  # hair = dark, neutral area; hidden in both. eyes+brows hidden from the photo's own position
  cn=max(cv2.findContours(sk,0,cv2.CHAIN_APPROX_NONE)[0],key=len);sk=cv2.drawContours(np.zeros_like(sk),[cn],-1,1,-1)
  bgL=np.median(L[:200,:,0]);fg=((bgL-L[...,0]>28)|(np.hypot(L[...,1]-np.median(L[:200,:,1]),L[...,2]-np.median(L[:200,:,2]))>9)).astype(np.uint8)
  hc=((L[...,0]<92)&(np.hypot(L[...,1]-128,L[...,2]-128)<16)&(np.arange(2304)[:,None]<chin+60)&(L[...,0]<bgL-28)).astype(np.uint8)
  hc=cv2.morphologyEx(hc,cv2.MORPH_OPEN,np.ones((15,15),np.uint8));n,l,st,_=cv2.connectedComponentsWithStats(hc);hair=(l==1+st[1:,4].argmax()).astype(np.uint8) if n>1 and not BALD else np.zeros_like(hc)
  
  if STYLE=='short':hair=add_faded_sides(hair,L,sk,fg,P[G[VN.index('ears')]>.5,1].max())
  hair=cv2.morphologyEx(hair,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(101,101)));hair=cv2.dilate(hair,cv2.getStructuringElement(2,(31,31)));hair=(cv2.GaussianBlur(hair.astype(np.float32),(0,0),14)>.42).astype(np.uint8)
  ytop=np.nonzero(hair if hair.any() else sk)[0].min();top=np.zeros_like(hair);top[:ytop+5]=1
  sk[(hair>0)]=0
  hide=(hair|top);hide_hair=hide.copy()
  for g in('left_eye','right_eye'):
    p=P[G[VN.index(g)]>.5];ct,(w,h),a=cv2.minAreaRect(p.astype(np.float32));vis=True
    a_=np.zeros_like(hide);q=P[(G[VN.index('eyelid_shrinkwrap')]>.5)&(X[:,0]>-9)] if 0 else p
    # only the eye opening: photo landmarks inside this eye's box
    lm=D['pts'][i];b=(np.abs(lm-ct)<[70,45]).all(1)
    if v=='side' and g=='right_eye':continue
    hu=cv2.convexHull(lm[b].astype(np.int32));cv2.fillPoly(a_,[hu],1);hide|=cv2.dilate(a_,np.ones((9,9),np.uint8))
  hide=cv2.dilate(hide,np.ones((3,3),np.uint8));gb=(158,158,158)
  n,l,st,_=cv2.connectedComponentsWithStats(1-hide)
  for j in range(1,n):
    if st[j,4]<15000:hide[l==j]=1
  A=cv2.cvtColor(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR);aa=(cv2.GaussianBlur(sk*255,(0,0),1)/255.)[...,None]
  A=A*aa+np.array(gb)*(1-aa);al1=al[...,None]/255.;B=c[...,:3]*al1+np.array(gb)*(1-al1)
  h=cv2.GaussianBlur((hide_hair if SHOW_EYES else hide).astype(np.float32),(0,0),1.5)[...,None]
  # outline measured where photo skin meets background
  cs=cn[:,0];cr=max(cv2.findContours((al>127).astype(np.uint8),0,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0]
  near=cv2.dilate(hide,np.ones((25,25),np.uint8));ok=(near[cs[:,1],cs[:,0]]==0)&(cs[:,1]<chin+130)&(cs[:,1]>ytop+40);
  k=np.nonzero(ok)[0];pc=np.split(k,np.nonzero(np.diff(k)>3)[0]+1);cs=np.concatenate([cs[p] for p in pc if len(p)>190])
  if v=='mid':cs=cs[(cs[:,1]>P[G[VN.index('left_eye')]>.5,1].max()+45)]
  d,_=cKDTree(cr).query(cs);sg=np.where(al[cs[:,1],cs[:,0]]>127,1,-1)*d/px
  print(v,'px/mm',px.round(2),'outline |err| mean',np.abs(sg).mean().round(2),'p95',np.percentile(np.abs(sg),95).round(2),'mm; + = model too big')
  ys=P[:,1];mth=P[G[VN.index('lower_lip_region')]>.5,1].max();nb=P[G[VN.index('nose_region')]>.5,1].max()
  for a_,b_,t in((0,nb,'above nose base'),(nb,mth,'lips'),(mth,chin-5,'chin/jaw side'),(chin-5,chin+130,'under chin/neck')):
    for sd,k in(('L',cs[:,0]<P[:,0].mean()),('R',cs[:,0]>=P[:,0].mean())):
      m=(cs[:,1]>=a_)&(cs[:,1]<b_)&k
      if m.sum()>25:print('   ',t,sd,'signed',sg[m].mean().round(2),'worst',sg[m][np.abs(sg[m]).argmax()].round(2))
  np.savez(f'edge_{v}.npz',cs=cs)
  if v=='side':
    f=cs[:,0]<P[G[VN.index('chin_region')]>.5,0].max()+60;fc,fs=cs[f],sg[f];r=lambda g:P[G[VN.index(g)]>.5,1]
    ed=[('forehead',ytop,r('nose_region').min()),('nose',r('nose_region').min(),nb),('upper lip',nb,r('upper_lip').max()-4),('lower lip',r('upper_lip').max()-4,r('lower_lip').max()),('chin front',r('lower_lip').max(),chin-45),('chin underside',chin-45,chin+20)]
    for t,a_,b_ in ed:
      m=(fc[:,1]>=a_)&(fc[:,1]<b_);print('   PROFILE',t,m.sum(),'signed',fs[m].mean().round(2),'|.|',np.abs(fs[m]).mean().round(2),'max',np.abs(fs[m]).max().round(2))
    print('   PROFILE all',np.abs(fs[fc[:,1]<chin+20]).mean().round(2))
  C=B.copy();mm=np.zeros_like(hide);
  A=A*(1-h)+np.array(gb)*h;B=B*(1-h)+np.array(gb)*h;C=B.copy().astype(np.uint8).copy()
  for x,y in cs:cv2.circle(C,(int(x),int(y)),3,(70,210,40),-1,cv2.LINE_AA)
  xc=int(P[G[VN.index('hockey_mask')]>.5,0].mean());xc=int((P[:,0].min()+P[:,0].max())/2) if v!='side' else int(P[G[VN.index('chin_region')]>.5,0].min())+330
  x0=max(0,min(1728-1000,xc-500));y0=int(chin-900)
  # end the view just under the chin in both
  cr3=[z[y0:bot,x0:x0+1000].clip(0,255).astype(np.uint8) for z in(A,B,C)]
  cr3=[z[:1100] for z in cr3];cols.append(cr3)
  np.savez(f'mask_{v}.npz',hide=hide,sk=sk)
W=np.full((10,1000,3),28,np.uint8);S=[np.vstack([a,W,b,W,c_]) for a,b,c_ in cols];g=np.full((S[0].shape[0],10,3),28,np.uint8)
I=Image.fromarray(np.hstack([S[0],g,S[1],g,S[2]])[...,::-1]);d=ImageDraw.Draw(I);h_=cols[0][0].shape[0]+10
for r,t in enumerate(('Your image','3D head','3D head + your outline (green)')):
  for k,lb in enumerate(lab):d.text((k*1010+24,r*h_+22),t+(' · '+lb),font=F,fill='white',stroke_width=3,stroke_fill=(40,40,40))
I=I.resize((I.width*2//3,I.height*2//3),Image.LANCZOS);I.save(out,quality=92);print(I.size)
