// Runs a C++ lab: sends the text of the editor to the public Compiler Explorer service and draws the picture that comes back.
(function () {
  "use strict";
  const API = "https://godbolt.org/api/compiler/g132/compile";
  const root = document.querySelector("[data-lab]");
  if (!root) return;
  const editor = root.querySelector("textarea"), output = root.querySelector("output"), status = root.querySelector(".lab-status");
  const canvas = root.querySelector("canvas"), start = editor.defaultValue, controls = root.querySelector(".sliders");
  const LINE = /^(const (?:double|int|bool) (\w+) = )([^;]+)(;\s*\/\/ slider (\S+) (\S+) : (.+))$/gm;
  let header = null, request = null, timer = 0;

  function draw(line) {                                  // "@image width height data": brightness, then blue and red for 2 x 2 pixels
    const part = line.split(" "), w = +part[1], h = +part[2], raw = atob(part[3]);
    if (!(w > 0 && h > 0 && w * h <= 65536) || raw.length < w * h) throw new Error("no picture");
    const half = (w + 1) >> 1, n = w * h, m = half * ((h + 1) >> 1);
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d"), image = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x, c = (y >> 1) * half + (x >> 1), l = raw.charCodeAt(i);
      const blue = l + (raw.charCodeAt(n + c) - 128) / 0.564, red = l + (raw.charCodeAt(n + m + c) - 128) / 0.713;
      image.data.set([red, (l - 0.299 * red - 0.114 * blue) / 0.587, blue, 255], 4 * i);
    }
    ctx.putImageData(image, 0, 0);
    canvas.hidden = false;
    root.querySelector(".lab-picture img").hidden = true;
  }

  function text(lines) { return (lines || []).map((l) => l.text.replace(/\x1b\[[0-9;]*[mK]/g, "")); }
  function say(message, state) { status.textContent = message; status.dataset.state = state; }

  async function run() {
    clearTimeout(timer);
    if (request) request.abort();
    const mine = request = new AbortController(), began = performance.now();
    say("Compiling and running", "busy");
    try {
      if (!header) header = await (await fetch(root.dataset.header)).text();
      const answer = await fetch(API, { method: "POST", signal: mine.signal, referrerPolicy: "no-referrer", credentials: "omit",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ source: editor.value, compiler: "g132", lang: "c++", allowStoreCodeDebug: false,
          files: [{ filename: "canvas.h", contents: header }],
          options: { userArguments: "-O2 -std=c++17", executeParameters: { args: "", stdin: "" }, compilerOptions: { executorRequest: true }, filters: { execute: true } } }) });
      if (!answer.ok) throw new Error("The compiler service answered with code " + answer.status);
      const result = await answer.json(), lines = text(result.stdout), seconds = ((performance.now() - began) / 1000).toFixed(1);
      if (!result.didExecute) { output.textContent = text(result.buildResult && result.buildResult.stderr).join("\n"); say("The compiler found an error", "bad"); return; }
      const picture = lines.find((l) => l.startsWith("@image "));
      if (picture && !result.truncated) draw(picture);
      output.textContent = lines.filter((l) => !l.startsWith("@image ")).concat(text(result.stderr)).join("\n");
      if (result.timedOut) say("Stopped: the program ran too long", "bad");
      else if (result.code !== 0) say("The program ended with code " + result.code, "bad");
      else if (result.truncated) say("The output is too long: keep the picture at 160 x 96", "bad");
      else say("Done in " + seconds + " s", "good");
    } catch (error) {
      if (error.name === "AbortError") return;
      say("No answer from the compiler service. Try again, or open the lab in Colab.", "bad");
    } finally { if (request === mine) request = null; }
  }

  function sliders() {                                   // one control for each line "const ... // slider low high : text"
    controls.textContent = "";
    for (const m of editor.value.matchAll(LINE)) {
      const type = m[1].split(" ")[1], name = m[2], low = +m[5], high = +m[6], bool = type === "bool";
      const label = document.createElement("label"), input = document.createElement("input"), value = document.createElement("b"), note = document.createElement("span");
      const now = bool ? +(m[3].trim() === "true") : +m[3];
      input.type = bool ? "checkbox" : "range";
      if (bool) input.checked = !!now;
      else { input.min = low; input.max = high; input.step = type === "int" ? 1 : (high - low) / 200; input.value = now; }
      input.dataset.name = name;
      value.textContent = bool ? (now ? "on" : "off") : m[3];
      note.textContent = m[7];
      const title = document.createElement("code");
      title.textContent = name;
      label.append(title, value, input, note);
      controls.append(label);
      input.addEventListener("input", () => {
        const next = bool ? String(input.checked) : type === "int" ? input.value : String(+(+input.value).toFixed(3));
        value.textContent = bool ? (input.checked ? "on" : "off") : next;
        editor.value = editor.value.replace(LINE, (all, before, n, old, after) => (n === name ? before + next + after : all));
        clearTimeout(timer);
        timer = setTimeout(run, 500);
      });
    }
  }

  editor.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });
  editor.addEventListener("change", sliders);
  root.querySelector(".lab-run").addEventListener("click", run);
  root.querySelector(".lab-reset").addEventListener("click", () => { editor.value = start; sliders(); run(); });
  editor.value = start;
  sliders();
})();
