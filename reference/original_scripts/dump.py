from err import *;import sys
from sets_ import SETS
s=sys.argv[1];o,q=pickle.load(open(f'{s}_fit.pkl','rb'));I,E,R,T,neu,V=verts(q);n=SETS[s]
Em=E.mean(0)
one=np.stack([np.asarray(gnm_np(identity=I,expression=Em,rotations=r,translation=t)) for r,t in zip(R,T)])
from gnm.shape import gnm_numpy
np.savez(f'{s}.npz',names=n,I=I,E=E,Em=Em,R=R,T=T,neu=neu,one=one,own=V,F=np.asarray(q.camera.focal_length.value).reshape(-1,2),tri=np.asarray(gnm_np.triangles),quads=np.asarray(gnm_np.quads),vg=np.asarray(gnm_np.vertex_groups),vgn=[str(x) for x in gnm_np.vertex_group_names],pts=np.asarray(o.points)[0,:,0],w=np.asarray(o.weights)[0,:,0])
print(one[0].min(0),one[0].max(0),'cam pos',np.asarray(q.camera.extrinsics.position.value if hasattr(q.camera,'extrinsics') else 0).reshape(-1,3)[:2] if hasattr(q.camera,'extrinsics') else [k for k in dir(q.camera) if k[0]!='_'])
