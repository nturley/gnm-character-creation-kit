# executed inside the renderer after eyes.py
NOHAIR='NOHAIR' in __import__('os').environ
H_=np.load('hair.npz') if not NOHAIR else None
HC=CFG.get('hair',{})
if 'HMAT' not in globals():
  IOR_=1.47
  def hm(n,mel,red,ro,rr,rand):
    m_=bpy.data.materials.new(n);m_.use_nodes=True;nt_=m_.node_tree;nt_.nodes.clear();h=nt_.nodes.new('ShaderNodeBsdfHairPrincipled');o_=nt_.nodes.new('ShaderNodeOutputMaterial');h.parametrization='MELANIN'
    for k,v_ in(('Melanin',mel),('Melanin Redness',red),('Roughness',ro),('Radial Roughness',rr),('Random Color',rand),('Random Roughness',.25),('Coat',0.),('IOR',IOR_)):
      if k in h.inputs:h.inputs[k].default_value=v_
    nt_.links.new(h.outputs[0],o_.inputs[0]);return m_
  HMAT=dict(scalp=hm('Hair',HC.get('melanin',.95),HC.get('redness',.62),.15,.25,.15),brow=hm('Brow hair',.93,.5,.35,.45,.2),fuzz=hm('Facial fuzz',.22,.7,.4,.5,.3))
  HMAT.update(bun=HMAT['scalp'],neck_of_bun=HMAT['scalp'],baby=HMAT['scalp'],nape=HMAT['scalp'])
Cm=C[mask];Xm=X[mask];tR=Xm.mean(0)-Cm.mean(0)@R.T
for k in () if NOHAIR else ('scalp','bun','neck_of_bun','baby','nape','brow','fuzz'):
  if k+'_p' not in H_.files:continue   # each hair style has its own set of strands
  q_=H_[k+'_p'];r_=H_[k+'_r'];n_,m_n=q_.shape[:2];pv=(q_.reshape(-1,3)@R.T+tR)*[1,-1,-1]
  cu=bpy.data.hair_curves.new(k);cu.add_curves([m_n]*n_);cu.position_data.foreach_set('vector',pv.astype(np.float32).ravel());tp=np.linspace(0,1,m_n);tp=np.where(tp<.7,1,1-(tp-.7)/.3*.75) if k in('scalp','baby','nape','fuzz','brow') else np.ones(m_n)
  ra=cu.attributes.get('radius') or cu.attributes.new('radius','FLOAT','POINT');ra.data.foreach_set('value',(r_[:,None]*tp[None]).astype(np.float32).ravel());cu.materials.append(HMAT[k]);ho=bpy.data.objects.new({'scalp':'Hair','bun':'Bun','neck_of_bun':'Bun base','baby':'Baby hairs','nape':'Nape hairs','brow':'Brows','fuzz':'Facial fuzz'}[k],cu);sc.collection.objects.link(ho);extra.append(ho)
sc.cycles_curves.shape='RIBBONS';sc.cycles_curves.subdivisions=2

if 'PLUG' not in globals():PLUG=mat('Nostril shadow',(.045,.016,.012))
for k_,q_ in enumerate(np.load('plug.npy')):
  q_=q_+np.array([0,.0010,-.0006]);c_=(q_@R.T+tR)*[1,-1,-1];bm=bmesh.new();bmesh.ops.create_uvsphere(bm,u_segments=20,v_segments=12,radius=.0015);m_=bpy.data.meshes.new('Nostril');bm.to_mesh(m_);bm.free();m_.materials.append(PLUG);o_=bpy.data.objects.new('Nostril shadow',m_);o_.location=c_;sc.collection.objects.link(o_);extra.append(o_)
