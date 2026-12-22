"""Render the book of the landing page: a standing hardcover, Blender Cycles, transparent background (ours).

    BLENDER_PY render_book.py FOLDER SAMPLES

FOLDER holds cover.png (2400 x 3610), the screenshot of cover.html. That page needs arm.png, the README picture
assets/readme/so100_apple.jpg in the format of the cover, with the arm in the center and a little more light:
    BLENDER_PY tools/hero_render_blender.py --out FOLDER/arm.png --width 2020 --height 1290 --samples 200 \
        --look-at -0.005 -0.27 0.118 --lens 66 --exposure 0.15
It also needs the fonts Barlow and Barlow Condensed (SIL Open Font License 1.1). The script writes FOLDER/book.png.
"""
import bpy, math, sys
from mathutils import Vector
D=sys.argv[1]; W,H,T=1.2,1.7,0.19
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
def mat(n,img=None,rgb=(.8,.8,.8),rough=.55):
    m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value=rough; b.inputs["Specular IOR Level"].default_value=.05
    if img:
        t=m.node_tree.nodes.new("ShaderNodeTexImage"); t.image=bpy.data.images.load(img); m.node_tree.links.new(t.outputs[0],b.inputs["Base Color"])
    else: b.inputs["Base Color"].default_value=(*rgb,1)
    return m
def box(n,lo,hi,m,bev=.006):
    me=bpy.data.meshes.new(n); x0,y0,z0=lo; x1,y1,z1=hi
    v=[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    me.from_pydata(v,[],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]); o=bpy.data.objects.new(n,me); sc.collection.objects.link(o); me.materials.append(m)
    if bev: q=o.modifiers.new("b","BEVEL"); q.width=bev; q.segments=4
    return o
def plane(n,pts,m):
    me=bpy.data.meshes.new(n); me.from_pydata(pts,[],[(0,1,2,3)]); u=me.uv_layers.new()
    for i,c in enumerate([(0,0),(1,0),(1,1),(0,1)]): u.data[i].uv=c
    o=bpy.data.objects.new(n,me); sc.collection.objects.link(o); me.materials.append(m)
ink=mat("ink",rgb=(.0070,.0070,.0080),rough=.62); paper=mat("paper",rgb=(.83,.78,.66),rough=.9)
c=.022; e=.0008; HINGE=.062
box("front",(HINGE,-T/2,0),(W,-T/2+c,H),ink); box("groove",(.03,-T/2+.009,.004),(HINGE+.01,-T/2+c,H-.004),ink,0); box("back",(0,T/2-c,0),(W,T/2,H),ink); box("spine",(0,-T/2,0),(.048,T/2,H),ink,.012); box("pages",(c,-T/2+c,.025),(W-.03,T/2-c,H-.025),paper,0)
i=.012
plane("cover",[(HINGE+i,-T/2-e,i),(W-i,-T/2-e,i),(W-i,-T/2-e,H-i),(HINGE+i,-T/2-e,H-i)],mat("cover",D+"/cover.png"))
bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.is_shadow_catcher=True
def light(loc,size,p,at=(W/2,0,H/2)):
    l=bpy.data.lights.new("a","AREA"); l.size=size; l.energy=p; o=bpy.data.objects.new("a",l); o.location=loc; o.rotation_euler=(Vector(at)-Vector(loc)).to_track_quat("-Z","Y").to_euler(); sc.collection.objects.link(o)
light((1.9,-3.9,3.6),2.6,165); light((-3.8,-1.2,2.6),1.6,60)
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(1,.98,.94,1); w.node_tree.nodes["Background"].inputs[1].default_value=.42
cam=bpy.data.cameras.new("c"); cam.lens=96; o=bpy.data.objects.new("c",cam); o.location=(-1.55,-4.7,1.12); o.rotation_euler=(Vector((.57,0,.84))-o.location).to_track_quat("-Z","Y").to_euler(); sc.collection.objects.link(o); sc.camera=o
r=sc.render; r.engine="CYCLES"; sc.cycles.samples=int(sys.argv[2]); sc.cycles.use_denoising=True; r.film_transparent=True; r.resolution_x=1800; r.resolution_y=1920; r.threads_mode="FIXED"; r.threads=32
sc.view_settings.view_transform="Standard"; r.image_settings.file_format="PNG"; r.image_settings.color_mode="RGBA"; r.filepath=D+"/book.png"; bpy.ops.render.render(write_still=True)
