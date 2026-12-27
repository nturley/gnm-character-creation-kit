# small colour fixes on top of the approved skin map: darker nostrils, front-face yellow cast
from geometry import *
gg=CFG.get('skin',{}).get('tone_front_rgb',[1,1,1])+CFG.get('skin',{}).get('tone_side_rgb',[1,1,1])
im=lin(cv2.imread('skin_stage1.png')[...,::-1]/255.).astype(np.float32);nd=np.load('nos.npy').astype(np.float32)[...,None];im=im*(1-nd)+nd*im*np.array([.30,.16,.13],np.float32)
pos=np.load('uvpos.npy').astype(np.float32);ax=np.abs(pos[...,0]);w=1/(1+np.exp((ax-.050)/.006))*(pos[...,2]>.06)*(pos[...,1]>.15);w=cv2.GaussianBlur(w.astype(np.float32),(0,0),40)[...,None]
im*=1+w*(np.array(gg[:3],np.float32)-1)+(1-w)*(np.array(gg[3:],np.float32)-1);cv2.imwrite('skin_stage2.png',(srgb(im.clip(0,1))*255+.5).astype(np.uint8)[...,::-1])
