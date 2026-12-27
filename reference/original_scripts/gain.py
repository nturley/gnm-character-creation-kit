import cv2,numpy as np,sys
from cm import lin
for v in('front','side'):
  c=cv2.imread(f'col_{sys.argv[1]}_{v}.png',-1);S=c.shape[1::-1];a=cv2.resize(cv2.imread(f'fr/{v}.png'),S,interpolation=3);h=np.load(f'mask_{v}.npz');m=cv2.resize(((h['sk']>0)&(h['hide']==0)).astype(np.uint8),S,interpolation=0);m[int(S[1]*.56):]=0;m=cv2.erode(m,np.ones((5,5)))*(c[...,3]>250)>0
  p,q=lin(a[m][:,::-1]/255.),lin(c[m][:,2::-1]/255.);print(v,'photo/render',(np.median(p,0)/np.median(q,0)).round(3))
  q=q*(np.median(p@[.25,.65,.1])/np.median(q@[.25,.65,.1]));y=[k@np.array([.25,.65,.1]) for k in(p,q)];print('   shadow p10 photo/render',np.percentile(y[0],10).round(3),np.percentile(y[1],10).round(3),' log contrast',np.log(y[0]).std().round(3),np.log(y[1]).std().round(3))
  A,B=[cv2.cvtColor(k,cv2.COLOR_BGR2LAB).astype(float)[m]*[100/255,1,1] for k in(a,c[...,:3])];print('   dE after same exposure',np.linalg.norm((A-np.median(A,0))-(B-np.median(B,0)),axis=1).mean().round(2),'median Lab',np.median(A,0).round(1),np.median(B,0).round(1))
