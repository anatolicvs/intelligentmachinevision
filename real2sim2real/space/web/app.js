// The page: loads a scene, runs the physics of sim.js at up to twice real time and draws it with three.js.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import loadMujoco from "./vendor/mujoco.js";
import { Sim, wilson } from "./sim.js";

const $ = (id) => document.getElementById(id);
const SPEED = 2;           // simulated seconds per second
const TESTS = 10;

async function gunzip(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;   // a server may have unpacked it already
  const stream = new Response(bytes).body.pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// ---------------------------------------------------------------- picture
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
view.prepend(renderer.domElement);
const eye = new THREE.PerspectiveCamera(50, 4 / 3, 0.02, 30);
eye.up.set(0, 0, 1);
const orbit = new OrbitControls(eye, renderer.domElement);
orbit.maxDistance = 4;
orbit.minDistance = 0.3;

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h, false);
  eye.aspect = w / h;
  eye.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);

function buildPicture(info, packed, folder) {
  const world = new THREE.Scene();
  world.background = new THREE.Color(0x9aa0a8);
  world.add(new THREE.HemisphereLight(0xffffff, 0x8a8078, 2.0));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  const at = info.camera.target;
  sun.position.set(at[0] + 0.8, at[1] - 0.8, at[2] + 2.5);
  sun.target.position.set(...at);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -1.5, right: 1.5, top: 1.5, bottom: -1.5, near: 0.1, far: 6 });
  sun.shadow.bias = -0.0005;
  world.add(sun, sun.target);

  const geometries = {};
  for (const [id, k] of Object.entries(info.meshes)) {
    const g = new THREE.BufferGeometry(), at16 = (Type, [start, n]) => new Type(packed.buffer, packed.byteOffset + start, n);
    const raw = at16(Uint16Array, k.v), p = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) p[i] = k.lo[i % 3] + raw[i] / 65535 * k.span[i % 3];
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(at16(Int8Array, k.n), 3, true));
    if (k.t) g.setAttribute("uv", new THREE.BufferAttribute(at16(Float32Array, k.t), 2));
    g.setIndex(new THREE.BufferAttribute(at16(Uint32Array, k.i), 1));
    geometries[id] = g;
  }
  const textures = {}, bodies = new Map(), loader = new THREE.TextureLoader();
  for (const o of info.geoms) {
    let g;
    if (o.type === 7) g = geometries[o.mesh];
    else if (o.type === 6) g = new THREE.BoxGeometry(...o.size.map((s) => 2 * s));
    else if (o.type === 5) g = new THREE.CylinderGeometry(o.size[0], o.size[0], 2 * o.size[1], 48).rotateX(Math.PI / 2);
    else continue;
    const [r, gr, b, a] = o.rgba;
    const paint = new THREE.MeshStandardMaterial({ roughness: 0.65, transparent: a < 1, opacity: a, side: THREE.DoubleSide });
    paint.color.setRGB(r, gr, b, THREE.SRGBColorSpace);
    if (o.texture) {
      if (!textures[o.texture]) {
        const t = loader.load(`${folder}/${o.texture}`);
        t.colorSpace = THREE.SRGBColorSpace;
        t.flipY = false;                       // MuJoCo keeps the first row at v = 0
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        textures[o.texture] = t;
      }
      paint.map = textures[o.texture];
    }
    const mesh = new THREE.Mesh(g, paint);
    mesh.position.set(...o.pos);
    mesh.quaternion.set(o.quat[1], o.quat[2], o.quat[3], o.quat[0]);
    mesh.castShadow = o.body !== 0;
    mesh.receiveShadow = true;
    if (!bodies.has(o.body)) {
      bodies.set(o.body, new THREE.Group());
      world.add(bodies.get(o.body));
    }
    bodies.get(o.body).add(mesh);
  }
  return { world, bodies };
}

function pose() {
  const p = sim.d.xpos, q = sim.d.xquat;
  for (const [b, group] of picture.bodies) {
    group.position.set(p[3 * b], p[3 * b + 1], p[3 * b + 2]);
    group.quaternion.set(q[4 * b + 1], q[4 * b + 2], q[4 * b + 3], q[4 * b]);
  }
}

// ---------------------------------------------------------------- force curve
function drawChart(force, total) {
  const c = $("chart"), css = getComputedStyle(document.documentElement), ratio = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = 150, left = 38, bottom = 22, top = 8;
  c.width = w * ratio;
  c.height = h * ratio;
  const x = c.getContext("2d");
  x.scale(ratio, ratio);
  x.font = "12px system-ui, sans-serif";
  const max = Math.max(50, Math.ceil(Math.max(0, ...force.map((f) => f[1])) / 50) * 50);
  const px = (t) => left + (w - left - 10) * t / total, py = (f) => h - bottom - (h - bottom - top) * f / max;
  x.fillStyle = css.getPropertyValue("--soft");
  x.strokeStyle = css.getPropertyValue("--line");
  for (const f of [0, max / 2, max]) {
    x.beginPath(); x.moveTo(left, py(f)); x.lineTo(w - 10, py(f)); x.stroke();
    x.textAlign = "right"; x.fillText(String(f), left - 6, py(f) + 4);
  }
  x.textAlign = "center";
  for (let t = 0; t <= total; t += total > 10 ? 3 : 1) x.fillText(`${t} s`, Math.min(px(t), w - 14), h - 5);
  x.strokeStyle = css.getPropertyValue("--bar");
  x.lineWidth = 2;
  x.beginPath();
  force.forEach(([t, f], i) => (i ? x.lineTo(px(t), py(f)) : x.moveTo(px(t), py(f))));
  x.stroke();
}

// ---------------------------------------------------------------- runs
let mujoco, sim, picture, index = [], mode = "idle", force = [], began = 0;

function say(text, tone = "") {
  $("verdict").textContent = text;
  $("verdict").className = tone;
}

function startRun() {
  $("tests").hidden = true;
  sim.reset(Number($("layout").value), Number($("friction").value));
  force = [];
  began = performance.now();
  mode = "run";
  say("Running.");
}

function finishRun() {
  mode = "idle";
  const r = sim.judge(), peak = `The largest grip force was ${sim.maxForce.toFixed(0)} N.`;
  if (r.success) say(`Success. The tin rose ${(100 * sim.maxRise).toFixed(0)} cm, carried by finger friction alone. ${peak}`, "good");
  else say(`Failed. ${r.reason} ${peak}`, "bad");
}

async function testLayouts() {
  mode = "test";
  const n = Math.min(TESTS, sim.scene.layouts.length), friction = Number($("friction").value), me = sim;
  $("tests").hidden = false;
  $("testRows").replaceChildren();
  say(`Testing ${n} layouts at friction ${friction.toFixed(2)}.`);
  let wins = 0;
  for (let i = 0; i < n; i++) {
    $("testHead").textContent = `Layout ${i + 1} of ${n} is running`;
    me.reset(i, friction);
    while (!me.done) {
      const until = performance.now() + 25;
      while (!me.done && performance.now() < until) me.advance();
      await new Promise(requestAnimationFrame);
      if (sim !== me || mode !== "test") return;
    }
    const r = me.judge(), row = document.createElement("li"), word = document.createElement("b");
    wins += r.success;
    word.textContent = r.success ? "success" : "failed";
    word.className = r.success ? "good" : "bad";
    row.append(`Layout ${i + 1}: `, word, r.success ? "" : `. ${r.reason}`);
    $("testRows").append(row);
  }
  const [lo, hi] = wilson(wins, n);
  $("testHead").textContent = `${wins} of ${n} succeeded. 95 % range of the true rate: ${(100 * lo).toFixed(0)} to ${(100 * hi).toFixed(0)} %.`;
  say(`${wins} of ${n} layouts succeeded at friction ${friction.toFixed(2)}.`, wins ? "good" : "bad");
  mode = "idle";
}

function frame() {
  requestAnimationFrame(frame);
  if (!sim) return;
  if (mode === "run") {
    const due = (performance.now() - began) / 1000 * SPEED, stop = performance.now() + 40;
    while (!sim.done && sim.time < due && performance.now() < stop) force.push([sim.time, sim.advance()]);
    if (sim.time < due - 0.3) began = performance.now() - sim.time * 1000 / SPEED;   // slow device: do not race to catch up
    if (sim.done) finishRun();
    drawChart(force, (sim.layout.samples - 1) * 0.05);
  }
  $("clock").textContent = `${sim.time.toFixed(1)} s, up to ${SPEED}x speed`;
  pose();
  orbit.update();
  renderer.render(picture.world, eye);
}

async function openScene(i) {
  mode = "loading";
  $("run").disabled = $("test").disabled = true;
  $("loading").hidden = false;
  $("loading").style.display = "";
  $("loading").textContent = `Loading the scene (${index[i].mb} MB)`;
  const folder = index[i].folder;
  const [info, model, layouts, packed] = await Promise.all([fetch(`${folder}/scene.json`).then((r) => r.json()),
    gunzip(`${folder}/physics.mjb.gz`), gunzip(`${folder}/layouts.bin.gz`), gunzip(`${folder}/meshes.bin.gz`)]);
  if (Number(document.querySelector("#scenes input:checked").value) !== i) return;   // another scene was chosen meanwhile
  const old = sim;
  sim = null;
  old?.delete();
  picture?.world.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  picture = buildPicture(info, packed, folder);
  sim = new Sim(mujoco, info, model, layouts);
  eye.position.set(...info.camera.position);
  orbit.target.set(...info.camera.target);
  $("layout").max = info.layouts.length - 1;
  $("layout").value = 0;
  setFriction(info.friction);
  showValues();
  $("loading").style.display = "none";
  $("run").disabled = $("test").disabled = false;
  startRun();
}

function setFriction(f) {
  $("friction").value = f;
  showValues();
}

function showValues() {
  $("frictionValue").textContent = Number($("friction").value).toFixed(2);
  $("layoutValue").textContent = Number($("layout").value) + 1;
}

// ---------------------------------------------------------------- text sections
function bars(id, rows, first) {
  const table = document.createElement("table");
  table.className = "bars";
  table.innerHTML = `<thead><tr><th>${first}</th><th>Success rate</th><th>Episodes</th><th>95 % range</th></tr></thead>`;
  const body = table.createTBody();
  for (const r of rows) {
    const [lo, hi] = wilson(r.successes, r.episodes), tr = body.insertRow(), rate = 100 * r.successes / r.episodes;
    tr.innerHTML = `<td>${r.name}</td><td><div class="track" title="${rate.toFixed(1)} %"><i style="width:${rate}%"></i></div></td>
      <td>${r.successes} of ${r.episodes}</td><td>${(100 * lo).toFixed(0)} to ${(100 * hi).toFixed(0)} %</td>`;
  }
  $(id).append(table);
}

async function main() {
  const facts = await fetch("facts.json").then((r) => r.json());
  index = facts.scenes;
  $("facts").innerHTML = facts.headline.map((f) => `<div><b>${f.value}</b>${f.text}</div>`).join("");
  $("videoScene").innerHTML = facts.video_scene;
  $("links").innerHTML = facts.links;
  bars("experts", facts.experts, "Robot and task");
  bars("frictionTable", facts.friction, "Finger friction");
  bars("policies", facts.policies, "Robot and task");
  index.forEach((s, i) => {
    const label = document.createElement("label");
    label.innerHTML = `<input type="radio" name="scene" value="${i}" ${i ? "" : "checked"}><span></span>`;
    label.querySelector("span").textContent = s.name;
    label.querySelector("input").addEventListener("change", () => openScene(i).catch(fail));
    $("scenes").append(label);
  });
  $("friction").addEventListener("input", showValues);
  $("layout").addEventListener("input", showValues);
  $("own").addEventListener("click", () => setFriction(sim ? sim.scene.friction : 1));
  $("slippery").addEventListener("click", () => setFriction(0.02));
  $("controls").addEventListener("submit", (e) => { e.preventDefault(); if (sim) startRun(); });
  $("test").addEventListener("click", () => testLayouts().catch(fail));
  mujoco = await loadMujoco({ wasmBinary: await gunzip("vendor/mujoco.wasm.gz") });
  frame();
  await openScene(0);
}

function fail(error) {
  console.error(error);
  $("loading").style.display = "";
  $("loading").textContent = "The simulation could not start in this browser. The results below still work.";
}

main().catch(fail);
