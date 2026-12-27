# executed inside the renderer after the head object `ob` exists. View-space vertices: XB (blender axes)
import bmesh,mathutils,os
LC=CFG.get('light',{})
XB=X*[1,-1,-1];rng=np.random.default_rng(4);RB=np.diag([1,-1,-1.])@R
def mk(n,v_,f_,mt,sub=0):
  m_=bpy.data.meshes.new(n);m_.from_pydata(np.asarray(v_).tolist(),[],[list(map(int,q)) for q in f_]);m_.polygons.foreach_set('use_smooth',[True]*len(f_));m_.materials.append(mt);o_=bpy.data.objects.new(n,m_);sc.collection.objects.link(o_)
  if sub:s_=o_.modifiers.new('s','SUBSURF');s_.levels=s_.render_levels=sub
  extra.append(o_);return o_
def pick(m_):
  q=Q[m_[Q].all(1)];u,inv=np.unique(q,return_inverse=True);return u,inv.reshape(q.shape)
def clearmat(n,ior,gloss_only=False,ro=0.,tint=1.):
  m_=bpy.data.materials.new(n);m_.use_nodes=True;nt_=m_.node_tree;nt_.nodes.clear();A=nt_.nodes.new;L_=nt_.links.new
  out=A('ShaderNodeOutputMaterial');mx=A('ShaderNodeMixShader');lp=A('ShaderNodeLightPath');tr_=A('ShaderNodeBsdfTransparent');gl=A('ShaderNodeBsdfGlass');gl.inputs['IOR'].default_value=ior;gl.inputs['Roughness'].default_value=ro
  ad=A('ShaderNodeMath');ad.operation='MAXIMUM';L_(lp.outputs['Is Shadow Ray'],ad.inputs[0]);L_(lp.outputs['Is Diffuse Ray'],ad.inputs[1]);L_(ad.outputs[0],mx.inputs[0])
  if gloss_only:
    f=A('ShaderNodeFresnel');f.inputs[0].default_value=ior;g2=A('ShaderNodeBsdfGlossy');g2.inputs['Roughness'].default_value=ro;g2.inputs['Color'].default_value=(tint,tint,tint,1);m2=A('ShaderNodeMixShader');L_(f.outputs[0],m2.inputs[0]);t2=A('ShaderNodeBsdfTransparent');L_(t2.outputs[0],m2.inputs[1]);L_(g2.outputs[0],m2.inputs[2]);src=m2
    nz=A('ShaderNodeTexNoise');nz.inputs['Scale'].default_value=900;bp=A('ShaderNodeBump');bp.inputs['Strength'].default_value=.35;bp.inputs['Distance'].default_value=.00006;L_(nz.outputs[0],bp.inputs['Height']);L_(bp.outputs[0],g2.inputs['Normal']);L_(bp.outputs[0],f.inputs['Normal'])
  else:
    rf=A('ShaderNodeBsdfRefraction');rf.inputs['IOR'].default_value=ior;rf.inputs['Roughness'].default_value=0;f=A('ShaderNodeFresnel');f.inputs[0].default_value=ior;g2=A('ShaderNodeBsdfGlossy');g2.inputs['Roughness'].default_value=.012;g2.inputs['Color'].default_value=(.30,.30,.30,1);src=A('ShaderNodeMixShader');L_(f.outputs[0],src.inputs[0]);L_(rf.outputs[0],src.inputs[1]);L_(g2.outputs[0],src.inputs[2])
  L_(src.outputs[0],mx.inputs[1]);L_(tr_.outputs[0],mx.inputs[2]);L_(mx.outputs[0],out.inputs[0]);return m_
if 'EYM' not in globals():
  EYM=mat('Eye color',(.5,.5,.5),os.path.abspath('eye_color.png'));b=EYM.node_tree.nodes['Principled BSDF'];b.inputs['Subsurface Weight'].default_value=.0
  CORN=clearmat('Cornea',1.376);FILM=clearmat('Wet surface',1.376,True,.09,.16);TEAR=clearmat('Tear line',1.336,True,.02)
  LSH=bpy.data.materials.new('Lashes');LSH.use_nodes=True;b=LSH.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(.008,.005,.004,1);b.inputs['Roughness'].default_value=.6;b.inputs['Specular IOR Level'].default_value=.12
extra=[]
# take the plain eyeballs out of the head mesh
bm=bmesh.new();bm.from_mesh(me);bm.verts.ensure_lookup_table();em=g('eyes');bmesh.ops.delete(bm,geom=[bm.verts[i] for i in np.nonzero(em)[0]],context='VERTS');bm.to_mesh(me);bm.free()
recv=bpy.data.collections.new('Eye reflections '+v);LR=[]
def resample(p,n):
  p=np.asarray(p);s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];from scipy.interpolate import splprep,splev
  tck,_=splprep(p.T,s=len(p)*(1e-4)**2,k=3);return np.array(splev(np.linspace(0,1,n),tck)).T
def tube(path,rad,sides=5):
  path=np.asarray(path);t_=np.gradient(path,axis=0);t_/=np.linalg.norm(t_,axis=1,keepdims=True);a_=np.cross(t_,[0.13,.2,1.]);a_/=np.linalg.norm(a_,axis=1,keepdims=True);b_=np.cross(t_,a_);th_=np.arange(sides)/sides*2*np.pi
  vv=(path[:,None]+rad[:,None,None]*(np.cos(th_)[None,:,None]*a_[:,None]+np.sin(th_)[None,:,None]*b_[:,None])).reshape(-1,3);n=len(path)
  return vv,[(i*sides+j,i*sides+(j+1)%sides,(i+1)*sides+(j+1)%sides,(i+1)*sides+j) for i in range(n-1) for j in range(sides)]
upB=RB@np.array([0,1,0]);
for sd,e in((1,'left_eye'),(-1,'right_eye')):
  ex=g(e)&g('eye_exteriors');inn=g(e)&g('eye_interiors');q0=XB[g(e)&g('sclera_exteriors')];ce=np.linalg.lstsq(np.c_[2*q0,np.ones(len(q0))],(q0**2).sum(1),rcond=None)[0][:3];ax=XB[g(e)&g('pupils')].mean(0)-ce;ax/=np.linalg.norm(ax);ux=np.cross(upB,ax);ux/=np.linalg.norm(ux);uy=np.cross(ax,ux)
  u,f=pick(inn);o_=mk('Eyeball '+e,XB[u],f,EYM,2);d=XB[u]-ce;ang=np.degrees(np.arccos(np.clip(d@ax/np.linalg.norm(d,axis=1),-1,1)));ph=np.arctan2(d@uy,d@ux);uvp=np.c_[.5+.5*np.minimum(ang/90,.99)*np.cos(ph),.5+.5*np.minimum(ang/90,.99)*np.sin(ph)];l_=o_.data.uv_layers.new(name='UVMap');l_.data.foreach_set('uv',uvp[f].reshape(-1).astype(np.float32))
  u,f=pick(ex);d=XB[u]-ce;ang=np.degrees(np.arccos(np.clip(d@ax/np.linalg.norm(d,axis=1),-1,1)));o_=mk('Cornea and wet film '+e,XB[u],f,FILM,2);o_.data.materials.append(CORN);o_.data.polygons.foreach_set('material_index',(ang[f].mean(1)<EA[0]+3.5).astype(np.int32));recv.objects.link(o_)
  # lid edges
  sh=np.nonzero(g('eyelid_shrinkwrap')&(C[:,0]*sd>0))[0];th=np.nonzero(g('eyelid_thickness')&(C[:,0]*sd>0))[0];lx=lambda i:(XB[i]-ce)@ux;ly=lambda i:(XB[i]-ce)@uy;my=np.median(ly(sh));srt=lambda i:i[np.argsort(lx(i))]
  xe=XB[ex]-ce;re_=np.linalg.norm(xe,axis=1);te=np.arccos(np.clip(xe@ax/re_,-1,1));oo=np.argsort(te);prof=lambda t:np.interp(t,te[oo],re_[oo])
  onball=lambda p,h:ce+(p-ce)/np.linalg.norm(p-ce,axis=-1,keepdims=True)*(prof(np.arccos(np.clip((p-ce)@ax/np.linalg.norm(p-ce,axis=-1),-1,1)))+h)[...,None]
  lo=srt(sh[(ly(sh)<ly(sh).min()+.0042)]);LO=resample(XB[lo],60);w_=np.sin(np.linspace(0.02,np.pi-.02,60))**.5;tv,tf=tube(onball(LO+uy*.00012,.00006),.00019*w_+.00003,8);t_=mk('Tear line '+e,tv,tf,TEAR,1);recv.objects.link(t_)
  # lashes
  tu=srt(th[ly(th)>my+.0008]);tl=srt(th[ly(th)<my-.0012]);LV=[];LF=[];nv_=0
  for ids,n_,L0,upd in((tu,160,.0066,1),(tl,84,.0046,-1)):
    B_=resample(XB[ids],400);
    for k_ in range(n_):
      s_=(k_+rng.uniform(.1,.9))/n_
      if upd<0:s_=.04+.92*s_
      p0=B_[min(399,int(s_*399))]+ax*rng.uniform(-.0002,.0004)+uy*upd*rng.uniform(-.0001,.0003);outw=(s_ if sd>0 else 1-s_)      # 0 nose side, 1 temple side
      Lh=L0*(.55+.55*np.sin(np.pi*np.clip(.12+.68*outw,0,1)))*rng.uniform(.75,1.1)
      if k_%4==0:cl=rng.normal()*.16;cp=(k_+1.5)/n_
      pull=(cp-s_)*n_*.10*(1 if sd>0 else 1)
      fan=((outw-.40)*1.5+cl)*sd+pull+rng.normal()*.05;m0=ax*1.0+uy*upd*(-.30 if upd>0 else .30)+ux*fan*.8;m0/=np.linalg.norm(m0);c_=uy*upd*(1.28 if upd>0 else .75)+ux*fan*.3
      tt=np.linspace(0,1,10)[:,None];pth=p0+Lh*(m0*tt*(1-.22*tt)+c_*.5*tt**2);vv,ff=tube(pth,.000068*rng.uniform(.8,1.2)*(1-np.linspace(0,1,10)**1.5*.92)*(1 if upd>0 else .70),4);LV.append(vv);LF+=[tuple(z+nv_ for z in q) for q in ff];nv_+=len(vv)
  mk('Lashes '+e,np.vstack(LV),LF,LSH)
  LR.append((ce,ax))
# the window/softbox that shows in her eyes (seen only by the eye surfaces, so skin light is unchanged)
if True:
  c_=np.mean([z[0] for z in LR],0);az,el_=np.radians(LC.get('window_side_degrees',37)),np.radians(LC.get('window_up_degrees',9));Rc=RB  # fixed to her head, like the real light
  dloc=np.array([np.sin(az)*np.cos(el_),np.sin(el_),np.cos(az)*np.cos(el_)]);dw=Rc@dloc if v!='front' else dloc
  for i_ in range(2):
    for j_ in range(1):
      l=bpy.data.lights.new('Window',"AREA");l.shape='RECTANGLE';l.size,l.size_y=.235,.44;l.energy=PAR.get('win',52.);l.color=(.86,.94,1);lo_=bpy.data.objects.new('Window',l);sc.collection.objects.link(lo_);z_=mathutils.Vector(dw).to_track_quat('Z','Y');lo_.rotation_euler=z_.to_euler();rt=np.array(z_.to_matrix());lo_.location=c_+dw*1.1+rt[:,0]*(.262*(i_-.5));lo_.visible_diffuse=False;lo_.visible_camera=False;lo_.light_linking.receiver_collection=recv;extra.append(lo_)

if PAR.get('sheen',0)>0:
  l=bpy.data.lights.new('Skin glint','AREA');l.shape='RECTANGLE';l.size,l.size_y=.50,.62;l.energy=PAR['sheen'];l.color=(1,.97,.93);lo_=bpy.data.objects.new('Skin glint',l);sc.collection.objects.link(lo_);az2,el2=np.radians(LC.get('glint_side_degrees',30)),np.radians(LC.get('glint_up_degrees',24));d2=np.array([np.sin(az2)*np.cos(el2),np.sin(el2),np.cos(az2)*np.cos(el2)]);d2=RB@d2 if v!='front' else d2
  lo_.rotation_euler=mathutils.Vector(d2).to_track_quat('Z','Y').to_euler();lo_.location=c_+d2*1.1;lo_.visible_diffuse=False;lo_.visible_camera=False;lo_.visible_transmission=False;hc_=bpy.data.collections.new('Skin glint on '+v);hc_.objects.link(ob);lo_.light_linking.receiver_collection=hc_;extra.append(lo_)
