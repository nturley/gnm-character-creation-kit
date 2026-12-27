
# texture strength in matching patches: image vs render (band-pass contrast at 3 sizes)
import sys
from cm import *
v='front';c=cv2.imread(f'col_{sys.argv[1]}_{v}.png',-1);x0,y0,x1,y1=[int(z) for z in sys.argv[2].split(',')];a=cv2.imread(f'fr/{v}.png')[y0:y1,x0:x1];c=cv2.resize(c[...,:3],a.shape[1::-1],interpolation=cv2.INTER_AREA)
f=lambda k:np.log(lin(cv2.cvtColor(k,6)/255.)+.01).astype(np.float32);A,B=f(a),f(c)
for n,(x,y,w,h) in [(k_,v_) for k_,v_ in dict(forehead=(800,500,170,90),cheekL=(620,900,110,130),cheekR=(1000,880,110,130),nose=(835,900,60,70),chin=(830,1240,110,70)).items() if v_[0]>=x0 and v_[1]>=y0 and v_[0]+v_[2]<=x1 and v_[1]+v_[3]<=y1]:
  s=[]
  for lo,hi in((.6,1.6),(1.6,4),(4,10)):
    r=[]
    for k in(A,B):
      b=(cv2.GaussianBlur(k,(0,0),lo)-cv2.GaussianBlur(k,(0,0),hi))[y-y0:y-y0+h,x-x0:x-x0+w];r.append(b.std())
    s.append(f'{r[0]*100:.1f}/{r[1]*100:.1f}')
  print(n.ljust(9),'image/render contrast % fine, medium, coarse:',*s)
