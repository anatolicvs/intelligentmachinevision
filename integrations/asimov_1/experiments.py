"""Experiments E1 to E8 of the Asimov 1 lesson. Each writes one file in results/.

Run from the repository root (pixi environment pora, about 3 minutes on one CPU core):

    python -m integrations.asimov_1.experiments            # all
    python -m integrations.asimov_1.experiments --only e3   # one

E1 model_audit   the upstream model against its README and its manual
E2 actuators     gain template, action scale, torque-speed curves, ankle motor map
E3 damping       effective inertia and damping ratio; MuJoCo step responses in the air and on the ground
E4 pd_delay      a PD joint that sees an old state: spectral radius against a step-by-step run
E5 standing      the ankle stiffness that holds the robot upright: formula against bisection
E6 kinematics    leg chain, inverse kinematics, holding torques of one-leg stance
E7 balance       capture point, LQR on the pendulum, push recovery of the full model
E8 gait          joint torques and speeds of a planned pendulum walk against the motor limits
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from . import actuators as A
from . import balance as B
from . import gait as G
from . import kinematics as K
from . import model as M

RESULTS = Path(__file__).resolve().parent / "results"
KP_UPSTREAM, KD_UPSTREAM = 65.0, 5.0  # manual, "Deep Dive: System Identification", table of leg parameters
STEP = 0.02  # rad, size of the step in E3 (small, so no limit and no torque clip acts)
PUSH_UPSTREAM = 0.5  # m/s, manual, "Simulation Training Environment": push magnitude


def _meta(args):
    return dict(upstream_commit=M.UPSTREAM_COMMIT, mujoco=mujoco.__version__, job=args.job, host=args.host)


def _write(name, data, args):
    RESULTS.mkdir(exist_ok=True)
    data = dict(meta=_meta(args), **data)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1, default=_np) + "\n")
    print(f"wrote results/{name}.json", flush=True)


def _np(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def _r(x, n=4):
    return float(round(float(x), n))


# --------------------------------------------------------------------------------------- E1
def e1_model_audit():
    m = M.load(25)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    m27 = M.load(27)
    low, high = M.model_height(m, d)
    geom = K.leg_geometry(m)
    urdf = M.urdf_joints(M.urdf_path(25))
    joints = []
    for row in M.joint_table(m):
        name = row["name"]
        fam = M.family(name)
        f = M.FAMILIES[fam]
        man = M.MANUAL_RANGES.get(name)
        rated = f["rated"]
        if "_ankle_pitch" in name:
            rated = M.ANKLE_ROWS["A"]["rated"]
        if "_ankle_roll" in name:
            rated = M.ANKLE_ROWS["B"]["rated"]
        arm_manual = M.ANKLE_ROWS["armature"] if "_ankle_" in name else f["armature"]
        joints.append(dict(
            name=name, family=fam, mjcf_range=[row["lower"], row["upper"]], manual_range=man,
            range_matches=bool(man and abs(man[0] - row["lower"]) < 0.02 and abs(man[1] - row["upper"]) < 0.02),
            mjcf_effort=row["effort"], rated=rated, effort_over_rated=_r(row["effort"] / rated, 3),
            mjcf_armature=row["armature"], manual_armature=arm_manual,
            armature_matches=bool(abs(row["armature"] - arm_manual) < 1e-6),
            urdf_velocity=urdf.get(name, {}).get("velocity")))
    neck27 = {n: float(m27.jnt_actfrcrange[m27.joint(n).id, 1]) for n in ("neck_yaw_joint", "neck_pitch_joint")}
    wrist = m.joint("left_wrist_yaw_joint").id
    feet = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("left_foot")]
    sole = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
    a4310 = M.FAMILIES["EC-A4310-P2-36"]
    return dict(
        spec=M.SPEC,
        mass_25dof=_r(m.body_mass.sum()), mass_27dof=_r(m27.body_mass.sum()),
        mass_urdf_25dof=_r(sum(M.urdf_masses(M.urdf_path(25)).values())),
        sizes_25dof=dict(nq=m.nq, nv=m.nv, nu=m.nu, njnt=m.njnt, nbody=m.nbody, neq=m.neq, timestep=m.opt.timestep),
        sizes_27dof=dict(nq=m27.nq, nv=m27.nv, nu=m27.nu, njnt=m27.njnt, nbody=m27.nbody, neq=m27.neq,
                         timestep=m27.opt.timestep),
        mesh_height=_r(high - low), mesh_low=_r(low), sole_z=_r(sole, 5), com=[_r(x) for x in d.subtree_com[1]],
        foot_sphere_radius=float(m.geom_size[feet[0]][0]), foot_box=G.foot_box(m),
        leg=dict(thigh=_r(geom.thigh), shank=_r(geom.shank), ankle_height=_r(geom.ankle_height), toe=_r(geom.toe),
                 heel=_r(geom.heel), hip_height=_r(geom.hip_height)),
        joints=joints, neck_effort_27dof=neck27,
        neck_effort_25dof={n: float(m.jnt_actfrcrange[m.joint(n).id, 1]) for n in neck27},
        wrist_axis_world=[_r(x, 3) for x in d.xaxis[wrist]], wrist_axis_manual=[0.766, 0.0, -0.64],
        ankle_ratio=dict(
            from_peak=dict(pitch=_r(M.ANKLE_ROWS["A"]["peak"] / (2 * a4310["peak"]), 3),
                           roll=_r(M.ANKLE_ROWS["B"]["peak"] / (2 * a4310["peak"]), 3)),
            from_rated=dict(pitch=_r(M.ANKLE_ROWS["A"]["rated"] / (2 * a4310["rated"]), 3),
                            roll=_r(M.ANKLE_ROWS["B"]["rated"] / (2 * a4310["rated"]), 3))))


# --------------------------------------------------------------------------------------- E2
def e2_actuators():
    fam = {}
    for name, f in M.FAMILIES.items():
        kp, kd = A.template_gains(f["armature"])
        w = np.linspace(0.0, f["velocity"] * (1 + f["rated"] / f["peak"]), 60)
        top, _ = A.torque_speed_limits(w, f["rated"], f["peak"], f["velocity"])
        fam[name] = dict(kp=_r(kp, 2), kd=_r(kd, 3), action_scale_030=_r(A.action_scale(f["rated"], kp), 4),
                         action_scale_025=_r(A.action_scale(f["rated"], kp, 0.25), 4),
                         corner_speed=_r(A.corner_speed(f["rated"], f["peak"], f["velocity"]), 3),
                         curve=dict(omega=w, top=top), **f)
    ankle_kp, ankle_kd = A.template_gains(M.ANKLE_ROWS["armature"])
    audit = e1_model_audit()["ankle_ratio"]
    a4310 = M.FAMILIES["EC-A4310-P2-36"]
    ankle = {}
    for label, k in audit.items():
        ankle[label] = dict(k=k, rated=K.joint_limits_from_motors(a4310["rated"], a4310["velocity"], k["pitch"], k["roll"]),
                            peak=K.joint_limits_from_motors(a4310["peak"], a4310["velocity"], k["pitch"], k["roll"]))
    up = A.torque_speed_limits(np.array([0.0, 6.0, 12.0]), 39.40, 120.0, 12.57)[0]
    return dict(families=fam, ankle_template=dict(kp=_r(ankle_kp, 2), kd=_r(ankle_kd, 3)), ankle_map=ankle,
                upstream_leg_example=dict(effort=39.40, saturation=120.0, velocity=12.57,
                                          top_at_0_6_12=[_r(x, 3) for x in up]))


# --------------------------------------------------------------------------------------- E3
def _step_run(m, joint, seconds):
    d = mujoco.MjData(m)
    idx = M.ctrl_index(m)[joint]
    q = M.qpos_index(m, joint)
    start = float(d.qpos[q])
    d.ctrl[:] = M.home_ctrl(m)
    d.ctrl[idx] = start + STEP
    ts, qs = [], []
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        ts.append(d.time)
        qs.append(d.qpos[q])
    return A.step_metrics(np.array(ts), np.array(qs), start + STEP, start), np.array(ts), np.array(qs) - start


def e3_damping():
    m = M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    kp_t, kd_t = B.template_gain_dicts(m)
    names = list(M.LEG_JOINTS[:6]) + ["waist_yaw_joint"]
    rows, traces = [], {}
    for name in names:
        row = dict(joint=name, armature=float(m.dof_armature[M.dof_index(m, name)]))
        for where, stance in (("swing", None), ("stance", "left")):
            if name == "waist_yaw_joint" and stance:
                continue
            inertia = A.effective_inertia(m, d, name, stance)
            zeta = A.damping_ratio(KP_UPSTREAM, KD_UPSTREAM, inertia)
            wn = A.natural_frequency(KP_UPSTREAM, inertia)
            pred = dict(inertia=_r(inertia), zeta=_r(zeta, 3), overshoot=_r(A.overshoot(zeta), 4),
                        peak_time=_r(math.pi / (wn * math.sqrt(1 - zeta ** 2)), 4) if zeta < 1 else None,
                        zeta_template=_r(A.damping_ratio(kp_t[name], kd_t[name], inertia), 3))
            if stance is None:
                sim = M.actuated(kp=KP_UPSTREAM, kd=KD_UPSTREAM, only=name, fixed_base=True, gravity=False)
            else:
                sim = M.actuated(kp=KP_UPSTREAM, kd=KD_UPSTREAM, only=name, weld_foot="left", contacts=False,
                                 gravity=False)
                sim.opt.timestep = 0.001  # the weld needs a step of at most half its time constant
            seconds = 1.5 * (pred["peak_time"] or 1.0) + 0.2
            meas, t, q = _step_run(sim, name, seconds)
            pred["measured"] = dict(overshoot=_r(meas["overshoot"], 4), peak_time=_r(meas["peak_time"], 4),
                                    timestep=sim.opt.timestep)
            row[where] = pred
            if name in ("left_hip_pitch_joint", "left_ankle_pitch_joint"):
                k = max(1, len(t) // 300)
                traces[f"{name}_{where}"] = dict(t=t[::k], q=(q / STEP)[::k])
        rows.append(row)
    return dict(kp=KP_UPSTREAM, kd=KD_UPSTREAM, step=STEP, pose="qpos0 of the MJCF, left foot flat", joints=rows,
                traces=traces)


# --------------------------------------------------------------------------------------- E4
def e4_pd_delay():
    m = M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    kp_t, kd_t = B.template_gain_dicts(m)
    cases = {
        "knee_swing_template": (A.effective_inertia(m, d, "left_knee_joint"), kp_t["left_knee_joint"],
                                kd_t["left_knee_joint"]),
        "knee_swing_upstream": (A.effective_inertia(m, d, "left_knee_joint"), KP_UPSTREAM, KD_UPSTREAM),
        "hip_pitch_swing_upstream": (A.effective_inertia(m, d, "left_hip_pitch_joint"), KP_UPSTREAM, KD_UPSTREAM),
    }
    dt, out = 0.005, {}
    for label, (inertia, kp, kd) in cases.items():
        rows = []
        for delay in range(0, 9):
            rho = A.spectral_radius(A.pd_delay_matrix(inertia, kp, kd, dt, delay))
            q = A.simulate_pd_delay(inertia, kp, kd, dt, delay, steps=1200)
            late, early = np.abs(q[-200:]).max(), np.abs(q[-400:-200]).max()
            rows.append(dict(delay=delay, rho=_r(rho, 5), rho_200=_r(rho ** 200, 5),
                             sim_ratio_200=_r(late / early, 5) if early > 0 else None,
                             stable_rho=bool(rho < 1), stable_sim=bool(late < early)))
        first = next((r["delay"] for r in rows if not r["stable_rho"]), None)
        out[label] = dict(inertia=_r(inertia), kp=_r(kp, 2), kd=_r(kd, 3),
                          zeta=_r(A.damping_ratio(kp, kd, inertia), 3), first_unstable_delay=first, rows=rows)
    return dict(dt=dt, cases=out)


# --------------------------------------------------------------------------------------- E5
STAND_CASES = {
    "uniform_kd5": dict(k_other=None, kd_rule=5.0),
    "ankles_only_others400_kd5": dict(k_other=400.0, kd_rule=5.0),
    "ankles_only_others4000_kd005kp": dict(k_other=4000.0, kd_rule="ratio:0.05"),
    "stiff_contact_dt1ms": dict(k_other=4000.0, kd_rule="ratio:0.05", contact_solref=0.004, timestep=0.001),
}


def e5_standing():
    kcrit, mass, h = B.critical_ankle_stiffness()
    upstream = B.stand(B.standing_model(KP_UPSTREAM, KD_UPSTREAM))
    kp_t, kd_t = B.template_gain_dicts()
    template = B.stand(B.standing_model(kp_t, kd_t))
    cases = {}
    for label, case in STAND_CASES.items():
        stands, falls = B.critical_stiffness(case)
        cases[label] = dict(case={k: v for k, v in case.items()}, stands_at=_r(stands, 2), falls_at=_r(falls, 2))
    ankle_kp = kp_t["left_ankle_pitch_joint"]
    return dict(formula=dict(kp_critical=_r(kcrit, 2), mass_above=_r(mass), height=_r(h)), cases=cases,
                upstream_gains=dict(kp=KP_UPSTREAM, kd=KD_UPSTREAM, stands=upstream[0],
                                    fall_time=upstream[1]["fall_time"]),
                template_gains=dict(ankle_kp=_r(ankle_kp, 2), stands=template[0], lowest=_r(template[1]["lowest"])))


# --------------------------------------------------------------------------------------- E6
def e6_kinematics():
    m = M.load()
    geom = K.leg_geometry(m)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    fk_err = []
    for _ in range(50):
        q = rng.uniform([-0.8, 0.1, -0.3], [0.4, 1.4, 0.3])
        d.qpos[:] = m.qpos0
        for n, v in zip(("hip_pitch", "knee", "ankle_pitch"), q):
            d.qpos[M.qpos_index(m, f"left_{n}_joint")] = v
        mujoco.mj_kinematics(m, d)
        hip = d.body("left_hip_pitch_link").xpos
        knee, ankle, _ = K.fk_sagittal(geom, *q)
        mk, ma = d.body("left_knee_link").xpos - hip, d.body("left_ankle_pitch_link").xpos - hip
        fk_err.append(max(abs(knee[0] - mk[0]), abs(knee[1] - mk[2]), abs(ankle[0] - ma[0]), abs(ankle[1] - ma[2])))
    ik_err = []
    for _ in range(50):
        dx, dz = rng.uniform(-0.15, 0.15), -rng.uniform(0.35, geom.thigh + geom.shank - 0.01)
        q = K.ik_sagittal(geom, dx, dz)
        _, ankle, foot = K.fk_sagittal(geom, *q)
        ik_err.append(max(abs(ankle[0] - dx), abs(ankle[1] - dz), abs(foot)))
    # one-leg stance in a crouch: the holding torques two ways
    d.qpos[:] = m.qpos0
    for side in M.SIDES:
        for n, v in zip(("hip_pitch", "knee", "ankle_pitch"), K.crouch(geom, 0.06, side)):
            d.qpos[M.qpos_index(m, f"{side}_{n}_joint")] = v
    K.place_on_foot(m, d, "left")
    tau, wrench = K.static_torques(m, d, ("left",))
    legs = list(M.LEG_JOINTS[:6])
    slope = K.energy_torques(m, d.qpos.copy(), "left", legs)
    single = {n: dict(jacobian=_r(tau[M.dof_index(m, n)], 3), energy=_r(slope[n], 3),
                      limit=float(m.jnt_actfrcrange[m.joint(n).id, 1])) for n in legs}
    tau2, _ = K.static_torques(m, d, ("left", "right"))
    double = {n: _r(tau2[M.dof_index(m, n)], 3) for n in legs}
    ratio = e1_model_audit()["ankle_ratio"]["from_peak"]
    t_pitch, t_roll = single["left_ankle_pitch_joint"]["jacobian"], single["left_ankle_roll_joint"]["jacobian"]
    motors = K.motor_torques(t_pitch, t_roll, ratio["pitch"], ratio["roll"])
    return dict(geometry=geom.__dict__, fk_max_error=_r(max(fk_err), 9), ik_max_error=_r(max(ik_err), 9),
                crouch=dict(drop=0.06, angles=[_r(x) for x in K.crouch(geom, 0.06)]),
                single_support=single, double_support=double, foot_wrench=[_r(x, 3) for x in wrench["left"]],
                ankle_motors_single_support=dict(k=ratio, A=_r(motors[0], 3), B=_r(motors[1], 3),
                                                 motor_peak=M.FAMILIES["EC-A4310-P2-36"]["peak"]),
                body_weight=_r(m.body_mass.sum() * M.G, 2))


# --------------------------------------------------------------------------------------- E7
def e7_balance():
    m = M.load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    box = B.support_box(m, d)
    com = np.array(box["com"])
    h = float(com[2])
    margins = dict(forward=box["x"][1] - com[0], backward=com[0] - box["x"][0], left=box["y"][1] - com[1])
    bound = {k: _r(B.max_push_speed(v, h), 4) for k, v in margins.items()}
    gain = B.lqr_gain(h)
    lqr = dict(forward=_r(B.lip_max_push(gain, h, -margins["backward"], margins["forward"], 1.0), 4),
               backward=_r(B.lip_max_push(gain, h, -margins["backward"], margins["forward"], -1.0), 4))
    kp_t, kd_t = B.template_gain_dicts(m)
    sm = B.standing_model(kp_t, kd_t)
    full = {k: _r(B.full_max_push(sm, u), 4) for k, u in
            (("forward", (1.0, 0.0)), ("backward", (-1.0, 0.0)), ("left", (0.0, 1.0)))}
    # a trace just above and just below the forward result, for the figure
    traces = {}
    for label, v in (("below", 0.9 * full["forward"]), ("above", 1.1 * full["forward"])):
        ok, info = B.stand(sm, push=(v, 0.0), record=True)
        tr = np.array(info["trace"])[::4]
        traces[label] = dict(push=_r(v, 4), stood=ok, t=tr[:, 0], pelvis_z=tr[:, 3], com_x=tr[:, 4] - com[0])
    return dict(com_height=_r(h), omega=_r(B.omega(h)), box=box, margins={k: _r(v) for k, v in margins.items()},
                capture_bound=bound, lqr_gain=[_r(x, 3) for x in gain], lqr_clipped=lqr,
full_model_template_pd=full,
                ankle_cop_limit_two_ankles_40nm=_r(B.ankle_cop_limit(40.0 * 2, m.body_mass.sum()), 4),
                upstream_push=PUSH_UPSTREAM, traces=traces)


# --------------------------------------------------------------------------------------- E8
WIDTH, COP = 0.217, 0.037  # m: foot origins 0.1085 m left and right of the pelvis (MJCF); mid-foot CoP


def _limits(m):
    urdf = M.urdf_joints(M.urdf_path(25))
    audit = {j["name"]: j for j in e1_model_audit()["joints"]}
    return {n: dict(effort=float(m.jnt_actfrcrange[m.joint(n).id, 1]), rated=audit[n]["rated"],
                    velocity=urdf[n]["velocity"]) for n in M.LEG_JOINTS}


def e8_gait():
    m = M.load()
    lim = _limits(m)
    legs = list(M.LEG_JOINTS[:6])
    runs = []
    plans = [(0.05, 0.5), (0.10, 0.5), (0.15, 0.5), (0.20, 0.5), (0.25, 0.5), (0.20, 0.4)]
    for step, period in plans:
        out = G.demand(G.Plan(step=step, period=period, height=0.62, width=WIDTH, cop=COP), m=m)
        row = {k: v for k, v in out.items() if k not in ("series", "joints")}
        if out["reachable"]:
            row["joints"] = {n: dict(torque=_r(j["torque"], 2), speed=_r(j["speed"], 3),
                                     torque_over_rated=_r(j["torque"] / lim[n]["rated"], 3),
                                     torque_over_limit=_r(j["torque"] / lim[n]["effort"], 3),
                                     speed_over_limit=_r(j["speed"] / lim[n]["velocity"], 3),
                                     stance_q=[_r(j["stance_q_min"], 3), _r(j["stance_q_max"], 3)],
                                     stance_in_range=j["stance_in_range"]) for n, j in out["joints"].items()
                             if n in legs}
            worst = max(legs, key=lambda n: row["joints"][n]["torque_over_rated"])
            row["first_over_rated"] = worst
        runs.append(row)
    heights = []
    for h in (0.60, 0.62, 0.64, 0.66):
        out = G.demand(G.Plan(step=0.10, period=0.5, height=h, width=WIDTH, cop=COP), m=m)
        a = out["joints"].get("left_ankle_pitch_joint")
        heights.append(dict(height=h, reachable=out["reachable"], residual=out["residual"],
                            ankle_pitch_stance=[_r(a["stance_q_min"], 3), _r(a["stance_q_max"], 3)] if a else None))
    one = G.demand(G.Plan(step=0.20, period=0.5, height=0.62, width=WIDTH, cop=COP), m=m)
    s = one["series"]
    k = [s["names"].index(n) for n in legs]
    series = dict(t=s["t"], stance=s["stance"], cop_x=s["cop"][:, 0], tau={n: s["tau"][:, i] for n, i in zip(legs, k)},
                  speed={n: s["speed"][:, i] for n, i in zip(legs, k)})
    return dict(height=0.62, width=WIDTH, cop=COP, limits={n: lim[n] for n in legs}, runs=runs, heights=heights,
                series_0p4=series)


EXPERIMENTS = dict(e1=("model_audit", e1_model_audit), e2=("actuators", e2_actuators), e3=("damping", e3_damping),
                   e4=("pd_delay", e4_pd_delay), e5=("standing", e5_standing), e6=("kinematics", e6_kinematics),
                   e7=("balance", e7_balance), e8=("gait", e8_gait))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", "local"))
    ap.add_argument("--host", default="local", help="name of the computer for the results file")
    args = ap.parse_args()
    for key in args.only:
        name, fn = EXPERIMENTS[key]
        t0 = time.time()
        data = fn()
        data["seconds"] = round(time.time() - t0, 1)
        _write(name, data, args)


if __name__ == "__main__":
    main()
