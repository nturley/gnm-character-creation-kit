import bpy,numpy as np,sys,os
from render_device import use_gpu
s,which,views,tag=sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4]
D=np.load(f'{s}.npz');nm=list(D['names']);G=D['vg'];G=G if G.shape[0]==len(D['vgn']) else G.T
skin=G[list(D['vgn']).index('skin')]>.5
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
sc.render.engine='CYCLES';sc.cycles.samples=48;use_gpu(sc);sc.cycles.use_denoising=True;sc.render.film_transparent=True;sc.render.resolution_x,sc.render.resolution_y=864,1152;sc.view_settings.view_transform='Standard'
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(1,1,1,1);w.node_tree.nodes['Background'].inputs[1].default_value=.16
m=bpy.data.materials.new('clay');m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(.42,.42,.42,1);b.inputs['Roughness'].default_value=.55
cd=bpy.data.cameras.new('c');co=bpy.data.objects.new('c',cd);sc.collection.objects.link(co);sc.camera=co;cd.sensor_fit='HORIZONTAL';cd.sensor_width=36
flip=np.array([1,-1,-1.])
V0=D[which][0]*flip
for n,loc,e,sz in(('key',(.6,.55,.7),9,.6),('fill',(-.9,.1,.8),1.6,1.0)):
  l=bpy.data.lights.new(n,'AREA');l.energy=e;l.size=sz;ob=bpy.data.objects.new(n,l);sc.collection.objects.link(ob)
  c=V0.mean(0);p=c+np.array(loc);ob.location=p;import mathutils;ob.rotation_euler=(mathutils.Vector(c-p)).to_track_quat('-Z','Y').to_euler()
Q=D['quads'];me=None
for v in views:
  i=nm.index(v);X=D[which][i]*flip
  me=bpy.data.meshes.new('h');me.from_pydata(X.tolist(),[],Q.tolist());me.polygons.foreach_set('use_smooth',[True]*len(Q));me.materials.append(m);ob=bpy.data.objects.new('h',me);sc.collection.objects.link(ob)
  sd=ob.modifiers.new('s','SUBSURF');sd.levels=sd.render_levels=1
  cd.lens=36*D['F'][i,0]/1728
  sc.render.filepath=os.path.abspath(f'clay_{tag}_{v}.png');bpy.ops.render.render(write_still=True);bpy.data.objects.remove(ob)
