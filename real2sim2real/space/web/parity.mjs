// Run every layout of a packed scene in MuJoCo WebAssembly and print the outcomes as JSON.
// node parity.mjs DIST SCENE FRICTION...
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const [dist, scene, ...frictions] = process.argv.slice(2), dir = resolve(dist);
const load = (await import(pathToFileURL(`${dir}/vendor/mujoco.js`))).default;
const { Sim } = await import(pathToFileURL(`${dir}/sim.js`));
const gz = (p) => { const b = gunzipSync(readFileSync(`${dir}/${p}`)); return new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const mujoco = await load({ wasmBinary: gz("vendor/mujoco.wasm.gz") });
const sim = new Sim(mujoco, JSON.parse(readFileSync(`${dir}/${scene}/scene.json`)), gz(`${scene}/physics.mjb.gz`), gz(`${scene}/layouts.bin.gz`));
const out = {}, start = performance.now();
let steps = 0;
for (const f of frictions) {
  out[f] = sim.scene.layouts.map((_, i) => {
    sim.reset(i, Number(f));
    while (!sim.done) { sim.advance(); steps += sim.rule.every; }
    return sim.judge().success;
  });
}
console.log(JSON.stringify({ outcomes: out, realtime: steps * sim.rule.dt / ((performance.now() - start) / 1000) }));
