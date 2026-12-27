import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from geometry import lin,srgb
rng=np.random.default_rng(2);F=ImageFont.load_default(42);cols=[]
def bgof(a):
  b=a.astype(np.float32);h,w=b.shape[:2];s=cv2.resize(b,(60,56),interpolation=3);yy,xx=np.mgrid[:56,:60];m=(np.abs(xx-30)>25)|(yy<3);m&=(yy<34);A=np.c_[np.ones(m.sum()),xx[m]/60,yy[m]/56];o=np.dstack([(np.linalg.lstsq(A,s[...,k][m],rcond=None)[0]@np.stack([np.ones(56*60),xx.ravel()/60,yy.ravel()/56])).reshape(56,60) for k in range(3)]);return cv2.resize(o.astype(np.float32),(w,h),interpolation=2)
def fin(v,a):
  c=cv2.imread(f'col_final_{v}.png',-1).astype(np.float32);bg=cv2.resize(bgof(a),c.shape[1::-1]);al=c[...,3:]/255;r=c[...,:3]*al+bg*(1-al)
  l=lin(r.clip(0,255)/255.);gl=cv2.GaussianBlur(np.clip(l-.55,0,1).astype(np.float32),(0,0),14);l=l+gl*.10;s=srgb(l.clip(0,1));s=s+.045*np.sin((s-.42)*np.pi*1.25)*np.clip(1-np.abs(s-.42)*1.2,0,1)
  g=cv2.GaussianBlur(rng.normal(size=s.shape[:2]).astype(np.float32),(0,0),.7);g/=g.std();s=s+(g*.0085*(1.15-s.mean(-1)))[...,None];return (s*255).clip(0,255).astype(np.uint8)
for v,lb in(('front','Front'),('mid','Three-quarter'),('side','Side')):
  a=cv2.imread(f'fr/{v}.png')[150:1560,150:1650];f=fin(v,cv2.imread('fr/front.png')[150:1560,150:1650] if v=='mid' else a);h,w=f.shape[:2]
  x0,x1,y1={'front':(.17,.76,.86),'mid':(.12,.80,.93),'side':(.05,.98,.93)}[v]
  if v!='side':
    p=f[:int(h*y1),int(w*x0):int(w*x1)];cv2.imwrite({'front':'../out/portrait_front.png','mid':'../out/portrait_three_quarter.png'}[v],p)
  r=cv2.resize(f,(1500,1410),interpolation=cv2.INTER_CUBIC);x=60 if v=='front' else(100 if v=='mid' else 150);s=slice(x,x+1340);cols.append((a[:1250,s],r[:1250,s],lb))
g=np.full((2512,12,3),28,np.uint8);S=[np.vstack([a,np.full((12,1340,3),28,np.uint8),b]) for a,b,_ in cols];I=Image.fromarray(np.hstack([S[0],g,S[1],g,S[2]])[...,::-1]);d=ImageDraw.Draw(I)
for r,t in enumerate(('Your image','3D head')):
  for k in range(3):d.text((k*1352+26,r*1262+24),t+' · '+cols[k][2],font=F,fill='white',stroke_width=3,stroke_fill=(40,40,40))
I.resize((I.width//2,I.height//2),Image.LANCZOS).save('../out/final_comparison.jpg',quality=94)
