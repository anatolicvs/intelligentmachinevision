"""Export with truth assets, settle check, and the no-shortcut audit."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
        dispatch.run(b, p)
    return b


def test_truth_scene_settles(scene):
    rep = json.loads((scene.stage_dir("export") / "sim_report.json").read_text())
    names = {r["body"] for r in rep["bodies"]}
    assert names == {"tea_tin", "mug", "box", "block"}
    assert rep["all_stable"], rep["bodies"]


def test_exported_masses_and_positions_match_truth(scene):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"))
    truth = {o["name"]: o for o in json.loads((scene.root / "truth" / "truth.json").read_text())["objects"]}
    for name in ("tea_tin", "mug", "box", "block"):
        b = m.body(name)
        assert np.isclose(m.body_mass[b.id], truth[name]["mass_kg"], rtol=1e-6)
        assert np.allclose(m.body_pos[b.id], truth[name]["position"], atol=1e-6)
    # Cylinder about its axis: I = m r^2 / 2 (mesh with 48 sides: within 1 %).
    r, mass = truth["tea_tin"]["size"][0], truth["tea_tin"]["mass_kg"]
    assert np.isclose(min(m.body_inertia[m.body("tea_tin").id]), mass * r**2 / 2, rtol=0.015)


def test_urdf_layout_lists_every_body(scene):
    lay = json.loads((scene.stage_dir("export") / "simulation_urdf" / "scene_layout.json").read_text())
    ids = {o["id"]: o for o in lay["objects"]}
    assert set(ids) == {"tea_tin", "mug", "box", "block", "table"}
    assert ids["table"]["static"] and not ids["mug"]["static"]
    for o in ids.values():
        assert (scene.stage_dir("export") / "simulation_urdf" / o["urdf"]).exists()


def test_audit_passes_clean_scene_and_catches_shortcuts(scene):
    import mujoco
    xml_path = scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"
    objs = ["tea_tin", "mug", "box", "block"]
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    assert A.audit_model(m, objs).ok
    xml = xml_path.read_text()
    weld = xml.replace("</worldbody>", '<body name="hand" mocap="true" pos="0 0 1"/></worldbody>'
                       '<equality><weld body1="hand" body2="tea_tin"/></equality>')
    sticky = xml.replace('name="mug_c00" type="mesh" mesh="mug_c00" class="collision" friction="0.9',
                         'name="mug_c00" type="mesh" mesh="mug_c00" class="collision" friction="200')
    for bad, word in ((weld, "weld"), (sticky, "friction")):
        p = xml_path.with_name("bad.xml")
        p.write_text(bad)
        rep = A.audit_model(mujoco.MjModel.from_xml_path(str(p)), objs)
        p.unlink()
        assert any(word in v.lower() for v in rep.violations), rep.violations


def test_guarded_sim_refuses_teleport_and_forces(scene):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"))
    d = mujoco.MjData(m)
    sim = A.GuardedSim(m, d, ["tea_tin"])
    sim.step(np.zeros(m.nu))
    d.qpos[m.jnt_qposadr[m.joint("tea_tin_free").id] + 2] += 0.1  # teleport up
    with pytest.raises(A.ShortcutError, match="outside step"):
        sim.step(np.zeros(m.nu))
    d2 = mujoco.MjData(m)
    sim2 = A.GuardedSim(m, d2, ["tea_tin"])
    d2.xfrc_applied[m.body("tea_tin").id, 2] = 5.0
    with pytest.raises(A.ShortcutError, match="external force"):
        sim2.step(np.zeros(m.nu))


AUDIT_GAP = pytest.mark.xfail(strict=True, reason="core/audit.py does not check these shortcuts yet: tendons, sites, mocap, flex, qfrc_applied and model edits after the audit (open work item)")


def _inject(xml: str, *, in_tin: str = "", world: str = "", after: str = "") -> str:
    """Add XML inside the tea_tin body, at the end of the worldbody, and after the worldbody."""
    if in_tin:
        i = xml.index('<body name="tea_tin"')
        j = xml.index(">", i) + 1
        xml = xml[:j] + in_tin + xml[j:]
    return xml.replace("</worldbody>", world + "</worldbody>" + after, 1)


LEASH_TENDON = '<tendon><spatial name="leash" stiffness="{k}"><site site="anchor"/><site site="tin_s"/></spatial></tendon>'
SHORTCUTS = {
    # name: (in tea_tin, in worldbody, after worldbody, word in the violation)
    "tendon equality": ('<site name="tin_s"/>', '<site name="anchor" pos="0 0 1.2"/>',
                        LEASH_TENDON.format(k=0) + '<equality><tendon tendon1="leash"/></equality>', "tendon"),
    "spring tendon": ('<site name="tin_s"/>', '<site name="anchor" pos="0 0 1.2"/>', LEASH_TENDON.format(k=500), "tendon"),
    "tendon actuator": ('<site name="tin_s"/>', '<site name="anchor" pos="0 0 1.2"/>',
                        LEASH_TENDON.format(k=0) + '<actuator><motor name="pull" tendon="leash"/></actuator>', "tendon"),
    "site actuator": ('<site name="tin_s"/>', "", '<actuator><motor name="lift" site="tin_s" gear="0 0 1 0 0 0"/></actuator>',
                      "site"),
    "mocap pusher": ("", '<body name="pusher" mocap="true" pos="0.4 0 1"><geom type="box" size=".02 .02 .02"/></body>', "",
                     "mocap"),
    "flex leash": ("", '<body name="hand" pos="0 0 1.2"/>',
                   '<deformable><flex name="rope" dim="1" body="hand tea_tin" vertex="0 0 0 0 0 0" element="0 1"/>'
                   '</deformable><equality><flex flex="rope"/></equality>', "flex"),
}


@AUDIT_GAP
@pytest.mark.parametrize("name", sorted(SHORTCUTS))
def test_audit_catches_tendon_site_mocap_and_flex_shortcuts(scene, name):
    import mujoco
    xml_path = scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"
    in_tin, world, after, word = SHORTCUTS[name]
    p = xml_path.with_name(f"bad_{name.replace(' ', '_')}.xml")
    p.write_text(_inject(xml_path.read_text(), in_tin=in_tin, world=world, after=after))
    try:
        m = mujoco.MjModel.from_xml_path(str(p))
    finally:
        p.unlink()
    rep = A.audit_model(m, ["tea_tin", "mug", "box", "block"])
    assert any(word in v.lower() for v in rep.violations), (name, rep.violations)


@AUDIT_GAP
def test_guarded_sim_refuses_generalized_force_on_an_object(scene):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"))
    d = mujoco.MjData(m)
    sim = A.GuardedSim(m, d, ["tea_tin"])
    sim.step(np.zeros(m.nu))
    d.qfrc_applied[m.jnt_dofadr[m.joint("tea_tin_free").id] + 2] = 5.0  # push up through the free joint
    with pytest.raises(A.ShortcutError, match="generalized force"):
        sim.step(np.zeros(m.nu))


@AUDIT_GAP
@pytest.mark.parametrize("edit", ["friction", "mass", "inertia", "gravcomp"])
def test_guarded_sim_refuses_model_edits_after_the_audit(scene, edit):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene.stage_dir("export") / "simulation_mujoco" / "scene.xml"))
    d = mujoco.MjData(m)
    sim = A.GuardedSim(m, d, ["tea_tin", "mug"])
    sim.step(np.zeros(m.nu))
    tin = m.body("tea_tin").id
    if edit == "friction":
        m.geom_friction[np.flatnonzero(m.geom_bodyid == tin), 0] = 200.0
    elif edit == "mass":
        m.body_mass[tin] *= 0.01
    elif edit == "inertia":
        m.body_inertia[tin] *= 100.0
    else:
        m.body_gravcomp[tin] = 1.0
    with pytest.raises(A.ShortcutError, match="model"):
        sim.step(np.zeros(m.nu))
