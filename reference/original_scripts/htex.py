from hgrow import *
Z=4096;im=lin(cv2.imread('skin_eyes.png')[...,::-1]/255.).astype(np.float32);pos=np.load('uvpos.npy').astype(np.float32);sk=g('skin')[T].all(1);uv=UT*Z;uv[...,1]=(1-UT[...,1])*Z
# texel positions on the current shape, quarter size
o,_,m=ras(uv[sk]/4,np.concatenate([C[T[sk]],nN[T[sk]]],-1),1024,1024);P3=o.reshape(-1,6);ok=m.ravel()>0
pr=np.zeros((1024*1024,2));pr[ok]=proj('front',P3[ok,:3]);br=cv2.dilate((cv2.imread('browreg.png',0)>14).astype(np.uint8),cv2.getStructuringElement(2,(19,19))).astype(np.float32);bm=np.zeros(1024*1024,np.float32);f=ok&(P3[:,5]>.05)&(P3[:,2]>.06);bm[f]=look(br,pr[f]);bm=cv2.dilate(bm.reshape(1024,1024),np.ones((5,5)))
sc=np.zeros(1024*1024,np.float32);sc[ok]=scalp(P3[ok,:3],P3[ok,3:]);en=ras(uv[g('ears')[T].any(1)]/4,np.zeros((g('ears')[T].any(1).sum(),3,1)),1024,1024)[2];sc=sc.reshape(1024,1024)*(en==0);sc=cv2.GaussianBlur(sc,(0,0),6)*(en==0)
up=lambda a:cv2.resize(a.astype(np.float32),(Z,Z),interpolation=1)
def pp(im,w):
  im=im*w[...,None];L=[(im,w)]
  while min(L[-1][1].shape)>4:L.append(tuple(cv2.resize(k,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for k in L[-1]))
  o=L[-1][0]/np.maximum(L[-1][1],1e-6)[...,None]
  for a,b in L[-2::-1]:u=cv2.resize(o,(b.shape[1],b.shape[0]),interpolation=1);b1=b[...,None];o=a/np.maximum(b,1e-6)[...,None]*b1+u*(1-b1)
  return o
B_=up(bm);yb=C[g('left_brow_region')|g('right_brow_region')][:,1];ax=np.abs(pos[...,0]);ms=cv2.resize(m,(Z,Z),interpolation=0)>0
# old hairline smudges at the temples and gray patches on the forehead sides
tm=((pos[...,1]>yb.max()+.003)&((ax>.006)|(pos[...,1]>yb.max()+.034))|((ax>.052)&(pos[...,1]>.298)&(pos[...,2]>.0)))&ms&(cv2.dilate(en,np.ones((9,9)))[::1].repeat(4,0).repeat(4,1)==0)
Y=np.maximum(im@np.array([.25,.65,.1],np.float32),.002);LY=np.log(Y);w=((B_<.02)&ms&~tm).astype(np.float32);fi=pp(im,w);fi=cv2.GaussianBlur(fi,(0,0),14)
mdc=np.median(im[w>0][::97],0);tmw=np.clip(cv2.GaussianBlur(tm.astype(np.float32),(0,0),40),0,1)[...,None]*.75;fi=fi*(1-tmw)+tmw*mdc
gr=LY-cv2.GaussianBlur(LY,(0,0),5);cy,cx=[int(np.median(k)) for k in np.nonzero((np.abs(pos[...,0]-.045)<.01)&(np.abs(pos[...,1]-C[g('nose_region')][:,1].min())<.01))];hp=gr[cy-160:cy+160,cx-130:cx+130];hp=np.block([[hp,hp[:,::-1]],[hp[::-1],hp[::-1,::-1]]]);hp=np.tile(hp,(Z//hp.shape[0]+1,Z//hp.shape[1]+1))[:Z,:Z]
a=np.clip(cv2.GaussianBlur(np.maximum(cv2.dilate(B_,np.ones((13,13))),0),(0,0),7),0,1);b=cv2.GaussianBlur(tm.astype(np.float32),(0,0),26)*.85;a=np.maximum(a,b)[...,None];o=im*(1-a)+a*fi*np.exp(np.clip(hp,-.15,.15))[...,None]
brs=up(cv2.GaussianBlur(np.where(ok,0,0).reshape(1024,1024).astype(np.float32),(0,0),1));soft=cv2.GaussianBlur(np.zeros(1024*1024,np.float32).reshape(1024,1024),(0,0),1)
rg=cv2.GaussianBlur(cv2.imread('browreg.png',0).astype(np.float32)/255,(0,0),5);t=np.zeros(1024*1024,np.float32);t[f]=look(rg,pr[f]);t=up(cv2.GaussianBlur(t.reshape(1024,1024),(0,0),1.5))[...,None];o*=1-t*np.array([.42,.46,.48],np.float32)
s_=up(sc)[...,None];s_=np.clip((s_-.30)/.65,0,1)**1.5*.95;o=o*(1-s_)+s_*np.array([.014,.009,.007],np.float32)
cv2.imwrite('skin_color.png',(srgb(o.clip(0,1))*255+.5).astype(np.uint8)[...,::-1]);cv2.imwrite('t.jpg',cv2.resize(cv2.imread('skin_color.png'),(900,900),interpolation=3))

np.savez_compressed('hmask.npz',brow=cv2.resize(np.maximum(cv2.dilate(B_,np.ones((9,9))),0),(1024,1024)).astype(np.float16),scalp=cv2.resize(up(sc),(1024,1024)).astype(np.float16));cv2.imwrite('skin_smooth.png',(srgb(o.clip(0,1))*255+.5).astype(np.uint8)[...,::-1])
