"""Blender workflow: Scripting tab -> open this file -> edit PATH -> Run. Imports a DepthStudio reconstruction (PLY point cloud / GLB mesh),
converts from the camera convention (x right, y down, z forward) to Blender's (z up, -y forward), and animates a camera along trajectory.json if present.
Units are metres (scene unit scale 1.0)."""
import bpy, json, math, os
from mathutils import Matrix
PATH = "/path/to/outputs/reconstruction_dir"   # directory containing tsdf_mesh.glb / fused_points.ply / trajectory.json
CAM2BL = Matrix([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])  # camera(x,y-down,z-fwd) -> Blender(x, y-fwd... ) world: X'=X, Y'=Z, Z'=-Y
bpy.context.scene.unit_settings.system = "METRIC"; bpy.context.scene.unit_settings.scale_length = 1.0
glb = os.path.join(PATH, "tsdf_mesh.glb")
if os.path.exists(glb):
    bpy.ops.import_scene.gltf(filepath=glb)       # glTF importer already applies +Y-up -> Blender Z-up; mesh was exported y-up
else:
    bpy.ops.wm.ply_import(filepath=os.path.join(PATH, "fused_points.ply")); ob = bpy.context.selected_objects[0]; ob.matrix_world = CAM2BL
tr = os.path.join(PATH, "trajectory.json")
if os.path.exists(tr):
    t = json.load(open(tr)); cam = bpy.data.objects.new("DepthStudioCam", bpy.data.cameras.new("DepthStudioCam")); bpy.context.collection.objects.link(cam)
    for i, P in enumerate(t["poses_world_from_camera"]):
        M = CAM2BL @ Matrix(P) @ CAM2BL.inverted() @ Matrix.Rotation(math.pi / 2, 4, "X")   # camera looks along -Z in Blender
        cam.matrix_world = M; cam.keyframe_insert("location", frame=i * 5 + 1); cam.keyframe_insert("rotation_euler", frame=i * 5 + 1)
