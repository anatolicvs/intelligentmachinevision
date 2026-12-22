"""Render the book of the landing page: a standing hardcover, Blender Cycles, transparent background (ours).

    python render_book.py FOLDER SAMPLES

FOLDER holds cover.png (1200 x 1700) and spine.png (1700 x 190): screenshots of cover.html and spine.html, which
need the fonts Archivo Black and Space Grotesk (SIL Open Font License 1.1) and arm.jpg, a crop of
assets/readme/so100_apple.jpg. The script writes FOLDER/book.png.
"""
import bpy, math, sys
from mathutils import Vector
D=sys.argv[1]; W,H,T=1.2,1.7,0.19
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
def mat(n,img=None,rgb=(.8,.8,.8),rough=.55):
    m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value=rough; b.inputs["Specular IOR Level"].default_value=.12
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
ink=mat("ink",rgb=(.0086,.0065,.0044),rough=.5); paper=mat("paper",rgb=(.83,.78,.66),rough=.9)
c=.022; e=.0015
box("front",(0,-T/2,0),(W,-T/2+c,H),ink); box("back",(0,T/2-c,0),(W,T/2,H),ink); box("spine",(0,-T/2,0),(c,T/2,H),ink); box("pages",(c,-T/2+c,.025),(W-.03,T/2-c,H-.025),paper,0)
i=.012
plane("cover",[(i,-T/2-e,i),(W-i,-T/2-e,i),(W-i,-T/2-e,H-i),(i,-T/2-e,H-i)],mat("cover",D+"/cover.png"))
# spine text reads from top to bottom: u runs down, v runs towards the front cover's side
plane("sp",[(-e,T/2-i,H-i),(-e,T/2-i,i),(-e,-T/2+i,i),(-e,-T/2+i,H-i)],mat("spine",D+"/spine.png"))
bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.is_shadow_catcher=True
def light(loc,size,p,at=(W/2,0,H/2)):
    l=bpy.data.lights.new("a","AREA"); l.size=size; l.energy=p; o=bpy.data.objects.new("a",l); o.location=loc; o.rotation_euler=(Vector(at)-Vector(loc)).to_track_quat("-Z","Y").to_euler(); sc.collection.objects.link(o)
light((2.6,-3.4,4.2),2.2,210); light((-3.4,-2.2,2.2),2.5,70)
w=bpy.data.worlds.new("w"); sc.world=w; w.use_nodes=True; w.node_tree.nodes["Background"].inputs[0].default_value=(1,.98,.94,1); w.node_tree.nodes["Background"].inputs[1].default_value=.55
cam=bpy.data.cameras.new("c"); cam.lens=88; o=bpy.data.objects.new("c",cam); o.location=(-1.55,-4.7,1.12); o.rotation_euler=(Vector((.56,0,.83))-o.location).to_track_quat("-Z","Y").to_euler(); sc.collection.objects.link(o); sc.camera=o
r=sc.render; r.engine="CYCLES"; sc.cycles.samples=int(sys.argv[2]); sc.cycles.use_denoising=True; r.film_transparent=True; r.resolution_x=1200; r.resolution_y=1280; r.threads_mode="FIXED"; r.threads=8
sc.view_settings.view_transform="Standard"; r.image_settings.file_format="PNG"; r.image_settings.color_mode="RGBA"; r.filepath=D+"/book.png"; bpy.ops.render.render(write_still=True)
