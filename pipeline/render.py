# matched-camera render; light = the light estimated from your own image
import bpy,numpy as np,sys,cv2,os,json
HERE=os.path.dirname(os.path.abspath(__file__));SKIN=os.environ.get('KIT_SKIN','skin_color.png')
PRE=__import__('os').environ.get('SC','.75');tag,views,spp=sys.argv[1],sys.argv[2].split(','),int(sys.argv[3])
from geometry import *
from render_device import use_gpu
L=np.load('light.npz');Wd=np.load('transfer.npz')['W'];flip=np.diag([1,-1,-1.])
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.samples=spp;use_gpu(sc);sc.cycles.use_denoising=True;sc.render.film_transparent=True;sc.render.resolution_x,sc.render.resolution_y=int(1728*float(PRE)),int(2304*float(PRE));sc.view_settings.view_transform='Standard';sc.cycles.max_bounces=8;sc.cycles.transparent_max_bounces=16;sc.cycles.caustics_reflective=False
cd=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cd);sc.collection.objects.link(co);sc.camera=co;cd.sensor_fit='HORIZONTAL';cd.sensor_width=36
def mat(n,col,img=None):
  m=bpy.data.materials.new(n);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*col,1);b.inputs['Specular IOR Level'].default_value=0;b.inputs['Roughness'].default_value=1
  if img:t=m.node_tree.nodes.new('ShaderNodeTexImage');t.image=bpy.data.images.load(img);m.node_tree.links.new(t.outputs[0],b.inputs['Base Color'])
  return m
def skinmat(mode):
  m=mat('Skin color, shine and pores',(0,0,0),None if mode=='spec' else os.path.abspath(SKIN));nt=m.node_tree;N_=nt.nodes;b=N_['Principled BSDF'];lk=nt.links.new
  def im(f,sc=1):
    t=N_.new('ShaderNodeTexImage');t.image=bpy.data.images.load(os.path.abspath(f));t.image.colorspace_settings.name='Non-Color';t.label=f
    if sc!=1:
      u=N_.new('ShaderNodeUVMap');p=N_.new('ShaderNodeMapping');p.inputs['Scale'].default_value=(sc,sc,sc);lk(u.outputs[0],p.inputs[0]);lk(p.outputs[0],t.inputs[0])
    return t
  def mth(op,a,c,d=None):
    n_=N_.new('ShaderNodeMath');n_.operation=op
    for k,v_ in enumerate((a,c,d)):
      if v_ is None:continue
      if isinstance(v_,(int,float)):n_.inputs[k].default_value=v_
      else:lk(v_,n_.inputs[k])
    return n_.outputs[0]
  rg=N_.new('ShaderNodeSeparateColor');lk(im('region.png').outputs[0],rg.inputs[0]);mi=N_.new('ShaderNodeSeparateColor');lk(im('micro.png',8).outputs[0],mi.inputs[0]);me_=im(os.environ.get('KIT_MESO','meso.png')).outputs[0]
  # height in millimetres
  h=mth('MULTIPLY',mi.outputs[0],PAR['fur']);h=mth('MULTIPLY_ADD',mth('MULTIPLY',mi.outputs[1],rg.outputs[2]),PAR['pore'],h);h=mth('MULTIPLY_ADD',me_,PAR['meso'],h)
  bp=N_.new('ShaderNodeBump');bp.label='Pore depth';bp.inputs['Distance'].default_value=.001;bp.inputs['Strength'].default_value=1;lk(h,bp.inputs['Height']);lk(bp.outputs[0],b.inputs['Normal'])
  lk(mth('MULTIPLY',rg.outputs[1],PAR.get('coat',.6)),b.inputs['Coat Weight']);b.inputs['Coat Roughness'].default_value=PAR.get('cr',.25);b.inputs['Coat IOR'].default_value=1.45;lk(bp.outputs[0],b.inputs['Coat Normal'])
  lk(mth('ADD',rg.outputs[0],PAR['dr']),b.inputs['Roughness']);lk(mth('MULTIPLY',rg.outputs[1],PAR['spec']),b.inputs['Specular IOR Level']);b.inputs['IOR'].default_value=1.4
  if PAR.get('sss',0)>0 and mode!='spec':
    b.subsurface_method='RANDOM_WALK_SKIN';b.inputs['Subsurface Weight'].default_value=1;b.inputs['Subsurface Radius'].default_value=(1,.35,.2);b.inputs['Subsurface Scale'].default_value=PAR['sss'];b.inputs['Subsurface IOR'].default_value=1.4;b.inputs['Subsurface Anisotropy'].default_value=.8
  return m
import json
PAR=dict(fur=.012,pore=.05,meso=.22,dr=0.,spec=1.);PAR.update(dict(dr=-.12,spec=1.,meso=.1,pore=.034,fur=.009,sss=.004,amb=.035,coat=.6,sheen=6));PAR.update(CFG.get('material',{}));PAR.update(json.loads(sys.argv[5]) if len(sys.argv)>5 else {})
if os.environ.get('KIT_MESO'):PAR['meso']=.1   # only skin_detail's meso.png uses the wider range
MODE=sys.argv[6] if len(sys.argv)>6 else ''
MS=skinmat(MODE) if 1 else mat('skin',(.4,.25,.2),os.path.abspath(SKIN));ME=mat('other',(.35,.33,.32))
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;nt=w.node_tree;nt.nodes['Background'].inputs[1].default_value=float(sys.argv[4]) if len(sys.argv)>4 else 1;et=nt.nodes.new('ShaderNodeTexEnvironment');nt.links.new(et.outputs[0],nt.nodes['Background'].inputs[0])
sk=g('skin')[Q].all(1)
for v in views:
  X,P,R,cos=view(v);x=L[v if v in L else 'front'];d=(Wd@R.T)@flip   # directions in blender camera world
  if 'BACK' in __import__('os').environ:
    bd=np.array([.55,.10,-.83]);bd/=np.linalg.norm(bd);x=np.where(Wd@bd>.93,9.0,0.)
  hh,ww=128,256;th=(np.arange(ww)+.5)/ww*2*np.pi-np.pi;el=np.pi/2-(np.arange(hh)+.5)/hh*np.pi
  # equirect: u -> atan2(y,x)
  E_=np.zeros((hh,ww),np.float32);dirs=np.stack([np.cos(el)[:,None]*np.cos(-th)[None],np.cos(el)[:,None]*np.sin(-th)[None],np.repeat(np.sin(el)[:,None],ww,1)],-1)
  kp=34.;K_=np.exp(kp*(dirs@d.T-1));E_=(K_@(x+PAR.get('amb',.06)))*(kp/(2*np.pi))*4*np.pi/len(x)
  im=bpy.data.images.new('env'+v,ww,hh,float_buffer=True,is_data=True);im.pixels.foreach_set(np.dstack([E_[::-1]]*3+[np.ones_like(E_)]).astype(np.float32).ravel());im.pack();et.image=im
  me=bpy.data.meshes.new('h');me.from_pydata((X*[1,-1,-1]).tolist(),[],Q.tolist());me.polygons.foreach_set('use_smooth',[True]*len(Q));me.materials.append(MS);me.materials.append(ME);me.polygons.foreach_set('material_index',np.where(sk,0,1).astype(np.int32));uvl=me.uv_layers.new(name='UVMap');uvl.data.foreach_set('uv',UV.reshape(-1).astype(np.float32));ob=bpy.data.objects.new('h',me);sc.collection.objects.link(ob);s=ob.modifiers.new('s','SUBSURF');s.levels=s.render_levels=1
  
  EA=np.load('eyeang.npy');exec(open(os.path.join(HERE,'scene_eyes.py'),encoding='utf-8').read(),globals());exec(open(os.path.join(HERE,'scene_hair.py'),encoding='utf-8').read(),globals())
  cd.dof.use_dof=True;cd.dof.focus_distance=float(X[g('irises'),2].min() if v!='side' else X[g('irises')&g('left_eye'),2].mean());cd.dof.aperture_fstop=CFG.get('camera',{}).get('f_stop',6.3);cd.dof.aperture_blades=7
  if 'CROP' in __import__('os').environ:
    a_=[float(z) for z in __import__('os').environ['CROP'].split(',')];sc.render.use_border=True;sc.render.use_crop_to_border=True;sc.render.border_min_x,sc.render.border_max_x,sc.render.border_min_y,sc.render.border_max_y=a_[0]/1728,a_[2]/1728,1-a_[3]/2304,1-a_[1]/2304
  cd.lens=36*D['F'][nm.index(v)][0]/1728;sc.render.filepath=os.path.abspath(f'col_{tag}_{v}.png');
  if v=='front' and tag=='blend':
    ob.name='Head';co.name='Front camera';bpy.ops.file.pack_all();sc.render.filepath='//render.png';bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join('..','out','character.blend')),compress=True);continue
  bpy.ops.render.render(write_still=True);bpy.data.objects.remove(ob);[bpy.data.objects.remove(z) for z in extra]
