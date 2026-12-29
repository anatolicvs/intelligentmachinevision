"""The smoke-test scene of stretch item S2 (ours): a cube above a ground box, a dome light and one camera.

Only OpenUSD (pxr) and the standard library. The same code runs in the Python of the Isaac Sim image and in any
Python with usd-core, so the tests check the scene outside Isaac Sim (tests/test_s2_isaac_sim_image.py).

Units: meters, kilograms, seconds. The stage is Z-up. The ground top face is the plane z = 0.
The camera looks at the point where the cube rests, so the resting cube is at the center of the image.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

PATHS = {
    "world": "/World",
    "physics_scene": "/World/PhysicsScene",
    "ground": "/World/Ground",
    "cube": "/World/Cube",
    "light": "/World/DomeLight",
    "camera": "/World/Camera",
    "cube_material": "/World/Looks/CubeRed",
    "ground_material": "/World/Looks/GroundGrey",
}


@dataclass(frozen=True)
class Spec:
    """Scene parameters. Focal length and apertures in millimeters, as in UsdGeom.Camera."""

    cube_edge: float = 0.1
    start_height: float = 1.0                       # height of the cube center at t = 0
    cube_mass: float = 1.0
    ground_edges: tuple[float, float, float] = (4.0, 4.0, 0.1)
    gravity: float = 9.81
    camera_eye: tuple[float, float, float] = (0.6, -0.6, 0.35)
    focal_length: float = 18.0
    horizontal_aperture: float = 20.955             # the UsdGeom.Camera default
    width: int = 640
    height: int = 480
    dome_intensity: float = 2000.0
    dome_color: tuple[float, float, float] = (0.75, 0.75, 0.75)
    cube_color: tuple[float, float, float] = (0.8, 0.05, 0.05)
    ground_color: tuple[float, float, float] = (0.5, 0.5, 0.5)
    ground_probe: tuple[float, float, float] = (0.3, -0.3, 0.0)   # a ground point between camera and cube

    @property
    def rest_height(self) -> float:
        """Height of the cube center when the cube rests on the ground."""
        return self.cube_edge / 2

    @property
    def target(self) -> tuple[float, float, float]:
        """The camera aim point: the cube center at rest."""
        return (0.0, 0.0, self.rest_height)

    @property
    def vertical_aperture(self) -> float:
        """Vertical aperture for square pixels at width x height."""
        return self.horizontal_aperture * self.height / self.width

    def as_dict(self) -> dict:
        return asdict(self)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> Gf.Matrix4d:
    """Camera-to-world matrix of a USD camera at `eye` that looks at `target`.

    A USD camera looks along its local -Z axis, and its local +Y axis points up in the image.
    Gf matrices act on row vectors, so the rows are the images of the local X, Y and Z axes and the position.
    """
    e, t, u = Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)
    forward = (t - e).GetNormalized()
    right = Gf.Cross(forward, u).GetNormalized()
    image_up = Gf.Cross(right, forward)
    back = -forward
    return Gf.Matrix4d(right[0], right[1], right[2], 0.0,
                       image_up[0], image_up[1], image_up[2], 0.0,
                       back[0], back[1], back[2], 0.0,
                       e[0], e[1], e[2], 1.0)


def pixel(point, cam_to_world: Gf.Matrix4d, spec: Spec) -> tuple[float, float]:
    """Pinhole projection of a world point to (column, row) pixel coordinates; row 0 is the top row."""
    p = cam_to_world.GetInverse().Transform(Gf.Vec3d(*point))
    depth = -p[2]
    if depth <= 0.0:
        raise ValueError(f"point {tuple(point)} is behind the camera")
    f_px = spec.width * spec.focal_length / spec.horizontal_aperture
    return (spec.width / 2 + f_px * p[0] / depth, spec.height / 2 - f_px * p[1] / depth)


def free_fall_height(t: float, spec: Spec) -> float:
    """Closed form of the cube center height before the first contact: z0 - g t^2 / 2."""
    return spec.start_height - 0.5 * spec.gravity * t * t


def contact_time(spec: Spec) -> float:
    """Time when the cube bottom face reaches z = 0 in free fall."""
    return math.sqrt(2.0 * (spec.start_height - spec.rest_height) / spec.gravity)


def _material(stage: Usd.Stage, path: str, color) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _box(stage: Usd.Stage, path: str, center, edges, color, material) -> Usd.Prim:
    """A unit UsdGeom.Cube, scaled to `edges` and moved to `center`, with a collider and a material."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*edges))   # double: the ground top is exactly 0
    prim = cube.GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def build(stage: Usd.Stage, spec: Spec | None = None) -> dict:
    """Author the scene on `stage` (an empty stage) and return PATHS."""
    spec = spec or Spec()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, PATHS["world"]).GetPrim()
    stage.SetDefaultPrim(world)

    scene = UsdPhysics.Scene.Define(stage, PATHS["physics_scene"])
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(spec.gravity)

    red = _material(stage, PATHS["cube_material"], spec.cube_color)
    grey = _material(stage, PATHS["ground_material"], spec.ground_color)

    gz = spec.ground_edges[2]
    _box(stage, PATHS["ground"], (0.0, 0.0, -gz / 2), spec.ground_edges, spec.ground_color, grey)
    cube = _box(stage, PATHS["cube"], (0.0, 0.0, spec.start_height), (spec.cube_edge,) * 3, spec.cube_color, red)
    UsdPhysics.RigidBodyAPI.Apply(cube)
    UsdPhysics.MassAPI.Apply(cube).CreateMassAttr(spec.cube_mass)

    dome = UsdLux.DomeLight.Define(stage, PATHS["light"])
    dome.CreateIntensityAttr(spec.dome_intensity)
    dome.CreateColorAttr(Gf.Vec3f(*spec.dome_color))

    camera = UsdGeom.Camera.Define(stage, PATHS["camera"])
    camera.CreateFocalLengthAttr(spec.focal_length)
    camera.CreateHorizontalApertureAttr(spec.horizontal_aperture)
    camera.CreateVerticalApertureAttr(spec.vertical_aperture)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    camera.AddTransformOp().Set(look_at(spec.camera_eye, spec.target))
    return dict(PATHS)
