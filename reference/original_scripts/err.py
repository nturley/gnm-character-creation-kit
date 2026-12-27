import pickle,numpy as np
from fitlib import gnm_np
import gnm.prediction.fitter.forward as fw
from gnm.shape import gnm_jax
J=gnm_jax.GNM.from_gnm(gnm_np)
def verts(q):
  I=np.asarray(q.gnm.identity.value).reshape(-1,253)[0];E=np.asarray(q.gnm.expression.value).reshape(-1,383);R=np.asarray(q.gnm.rotations.value).reshape(-1,4,3);T=np.asarray(q.gnm.translation.value).reshape(-1,3)
  neu=np.asarray(gnm_np(identity=I,expression=E[0]*0,rotations=np.zeros((4,3)),translation=np.zeros(3)))
  return I,E,R,T,neu,np.stack([np.asarray(gnm_np(identity=I,expression=e,rotations=r,translation=t)) for e,r,t in zip(E,R,T)])
from gnm.prediction.fitter import forward as fw
def reproj(o,q):
  f=fw.landmark_fitting_forward(q,o,gnm_jnp=J);d=np.linalg.norm(np.asarray(f.landmarks_2d)-np.asarray(o.points),axis=-1)[0,:,0];w=np.asarray(o.weights)[0,:,0];m=np.asarray(o.landmark_mask)[0,:,0]
  return [(np.average(a[k],weights=b[k]),np.median(a[k]),np.percentile(a[k],95)) for a,b,k in zip(d,w,m)]
