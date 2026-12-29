// The physics of the page: MuJoCo WebAssembly, the recorded motor commands and the success rule.
// The same file runs in the browser and in the Node test (parity.mjs).

export class Sim {
  constructor(mujoco, scene, modelBytes, layoutBytes) {
    this.mj = mujoco;
    this.scene = scene;
    this.rule = scene.rule;
    const vfs = new mujoco.MjVFS();
    vfs.addBuffer("physics.mjb", modelBytes);
    this.m = mujoco.MjModel.mj_loadModel("physics.mjb", vfs);
    vfs.delete();
    this.d = new mujoco.MjData(this.m);
    this.numbers = new Float64Array(layoutBytes.buffer, layoutBytes.byteOffset, layoutBytes.byteLength / 8);
    this.force6 = new mujoco.DoubleBuffer(6);
    this.robot = new Set(this.rule.robot);
  }

  reset(layoutIndex, friction) {
    const { mj, m, d, rule, scene } = this;
    const f = m.geom_friction;
    rule.pads.forEach((g, i) => { f[3 * g] = rule.pad_friction[i] * friction; });
    mj.mj_resetData(m, d);
    const layout = scene.layouts[layoutIndex];
    d.qpos.set(this.numbers.subarray(layout.qpos, layout.qpos + scene.nq));
    mj.mj_forward(m, d);
    this.layout = layout;
    this.knot = 0;
    this.startZ = d.xipos[3 * rule.target + 2];
    this.maxRise = 0;
    this.maxForce = 0;
  }

  get done() { return this.knot >= this.layout.samples - 1; }

  get time() { return this.knot * this.rule.every * this.rule.dt; }

  // One interval of 50 ms: the commands run in a straight line to the next sample. Only mj_step moves anything.
  advance() {
    const { mj, m, d, rule, scene } = this;
    const nu = scene.nu, a = this.layout.knots + this.knot * nu, b = a + nu, x = this.numbers;
    for (let i = 1; i <= rule.every; i++) {
      const s = i / rule.every, ctrl = d.ctrl;
      for (let u = 0; u < nu; u++) ctrl[u] = x[a + u] + (x[b + u] - x[a + u]) * s;
      mj.mj_step(m, d);
    }
    this.knot += 1;
    const force = this.contacts().force;
    this.rise = d.xipos[3 * rule.target + 2] - this.startZ;
    this.maxRise = Math.max(this.maxRise, this.rise);
    this.maxForce = Math.max(this.maxForce, force);
    return force;
  }

  // Bodies that touch the target, and the sum of the normal forces between the target and the robot.
  contacts() {
    const { mj, m, d, rule } = this;
    const touching = new Set(), list = d.contact, owner = m.geom_bodyid;
    let force = 0;
    for (let i = 0; i < d.ncon; i++) {
      const c = list.get(i), b1 = owner[c.geom1], b2 = owner[c.geom2];
      if (b1 === rule.target || b2 === rule.target) {
        const other = b1 === rule.target ? b2 : b1;
        touching.add(other);
        if (this.robot.has(other)) {
          mj.mj_contactForce(m, d, i, this.force6);
          force += Math.abs(this.force6.GetView()[0]);
        }
      }
      c.delete();
    }
    list.delete();
    return { touching, force };
  }

  centre(o) {
    const p = this.d.xpos, R = this.d.xmat, b = o.body, v = o.offset;
    return [0, 1, 2].map((r) => p[3 * b + r] + R[9 * b + 3 * r] * v[0] + R[9 * b + 3 * r + 1] * v[1] + R[9 * b + 3 * r + 2] * v[2]);
  }

  onTable(p) {
    const t = this.rule.table, x = p[0] - t.center[0], y = p[1] - t.center[1];
    return t.axes.every((a, i) => Math.abs(a[0] * x + a[1] * y) <= t.half[i]) && p[2] > t.z;
  }

  // The success rule of web_data.py (judge), with the reason of a failure in plain words.
  judge() {
    const { d, rule } = this, b = rule.target, { touching } = this.contacts();
    const no = (reason) => ({ success: false, reason });
    if (rule.kind === "lift") {
      const x = d.xipos, g = d.site_xpos, s = rule.grip_site;
      const rise = x[3 * b + 2] - this.startZ;
      const gap = Math.hypot(...[0, 1, 2].map((k) => x[3 * b + k] - g[3 * s + k]));
      if (rise < rule.lift_m) return no(this.maxForce < 1 ? "The arm cannot reach the tin in this layout." : this.maxRise > 0.03
        ? "The tin came up and then slipped out." : "The fingers closed, but the tin slid out.");
      if (gap > rule.hold_radius_m || touching.size === 0 || ![...touching].every((t) => rule.fingers.includes(t))) {
        return no("The tin slipped in the grip.");
      }
      return { success: true, reason: "" };
    }
    const c = this.centre(rule.object), R = d.xmat, u = rule.object.up, v = d.cvel;
    const up = R[9 * b + 6] * u[0] + R[9 * b + 7] * u[1] + R[9 * b + 8] * u[2];
    const speed = Math.hypot(v[6 * b + 3], v[6 * b + 4], v[6 * b + 5]);
    const inGoal = Math.hypot(c[0] - rule.goal.center[0], c[1] - rule.goal.center[1]) <= rule.goal.radius;
    const resting = speed < 0.02 && Math.abs(c[2] - rule.object.height / 2 - rule.table.z) < 0.01
      && Math.abs(up) > Math.cos(15 * Math.PI / 180);
    if (!inGoal && this.maxRise < 0.03) return no(this.maxForce < 1 ? "The fingers missed the tin." : "The fingers closed, but the tin slid out.");
    if (!rule.others.every((o) => this.onTable(this.centre(o)))) return no("Another object fell off the table.");
    if ([...touching].some((t) => this.robot.has(t))) return no("The gripper still touched the tin at the end.");
    if (!inGoal) return no("The tin ended outside the green disk.");
    if (!resting) return no("The tin did not come to rest upright.");
    return { success: true, reason: "" };
  }

  delete() {
    this.force6.delete();
    this.d.delete();
    this.m.delete();
  }
}

// 95 % Wilson range of the true success rate after k successes in n tries.
export function wilson(k, n, z = 1.96) {
  const p = k / n, den = 1 + z * z / n, mid = (p + z * z / (2 * n)) / den;
  const half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}
