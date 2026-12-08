#!/usr/bin/env node
// Parse check for the math of the research notes.
//
// GitHub renders math with MathJax. The VS Code preview renders math with KaTeX.
// This script gives each expression to both parsers and reports each error.
//
// Input (stdin): JSON list of {id, tex, display}.
// Output (stdout): JSON {engines: {katex, mathjax}, results: [{id, katex, mathjax}]}.
//   A result value is null (the parse is good), a string (the error) or "skipped".
//
// The script finds the two libraries in this order:
//   1. each directory of the environment variable NOTES_NODE_PATH (separator ":"),
//   2. the usual `require` paths,
//   3. the node_modules directories that VS Code Server installs below $HOME.
'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');

function candidateDirs() {
  const dirs = [];
  for (const d of (process.env.NOTES_NODE_PATH || '').split(':')) if (d) dirs.push(d);
  const home = os.homedir();
  const serverBin = path.join(home, '.vscode-server', 'bin');
  const serverExt = path.join(home, '.vscode-server', 'extensions');
  for (const [root, sub] of [[serverBin, 'node_modules'], [serverExt, 'node_modules']]) {
    let names = [];
    try { names = fs.readdirSync(root); } catch (e) { names = []; }
    for (const n of names.sort().reverse()) dirs.push(path.join(root, n, sub));
  }
  return dirs;
}

function findModule(name, probe) {
  try { return { mod: require(name), where: 'require path' }; } catch (e) { /* next */ }
  for (const d of candidateDirs()) {
    const p = path.join(d, name);
    if (!fs.existsSync(path.join(p, probe))) continue;
    try { return { mod: require(p), where: p, dir: p }; } catch (e) { /* next */ }
  }
  return null;
}

function loadKatex() {
  const found = findModule('katex', 'package.json');
  if (!found) return null;
  const katex = found.mod.default || found.mod;
  return { name: 'katex ' + katex.version, check: (tex, display) => {
    katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: 'error' });
  } };
}

function loadMathjax() {
  let base = null;
  try { base = path.dirname(require.resolve('mathjax-full/package.json')); } catch (e) { base = null; }
  if (!base) {
    for (const d of candidateDirs()) {
      const p = path.join(d, 'mathjax-full');
      if (fs.existsSync(path.join(p, 'js', 'mathjax.js'))) { base = p; break; }
    }
  }
  if (!base) return null;
  const req = (rel) => require(path.join(base, 'js', rel));
  const { mathjax } = req('mathjax.js');
  const { TeX } = req('input/tex.js');
  const { SVG } = req('output/svg.js');
  const { liteAdaptor } = req('adaptors/liteAdaptor.js');
  const { RegisterHTMLHandler } = req('handlers/html.js');
  // The TeX extensions that GitHub enables (community test of github.com, 2022-2023): no bbox, html,
  // require or autoload, so \bbox, \class, \style and \require fail here as they fail on GitHub.
  // noundefined is left out on purpose: an unknown macro must stay an error in this check.
  const PACKAGES = [
    ['base', 'base/BaseConfiguration.js'], ['ams', 'ams/AmsConfiguration.js'],
    ['newcommand', 'newcommand/NewcommandConfiguration.js'], ['amscd', 'amscd/AmsCdConfiguration.js'],
    ['boldsymbol', 'boldsymbol/BoldsymbolConfiguration.js'], ['braket', 'braket/BraketConfiguration.js'],
    ['bussproofs', 'bussproofs/BussproofsConfiguration.js'], ['cancel', 'cancel/CancelConfiguration.js'],
    ['cases', 'cases/CasesConfiguration.js'], ['centernot', 'centernot/CenternotConfiguration.js'],
    ['color', 'color/ColorConfiguration.js'], ['empheq', 'empheq/EmpheqConfiguration.js'],
    ['enclose', 'enclose/EncloseConfiguration.js'], ['gensymb', 'gensymb/GensymbConfiguration.js'],
    ['mathtools', 'mathtools/MathtoolsConfiguration.js'], ['mhchem', 'mhchem/MhchemConfiguration.js'],
    ['textcomp', 'textcomp/TextcompConfiguration.js'], ['textmacros', 'textmacros/TextMacrosConfiguration.js'],
    ['unicode', 'unicode/UnicodeConfiguration.js'], ['upgreek', 'upgreek/UpgreekConfiguration.js'],
    ['verb', 'verb/VerbConfiguration.js'],
  ];
  const packages = [];
  for (const [name, file] of PACKAGES) {
    try { req('input/tex/' + file); packages.push(name); } catch (e) { /* older MathJax: skip this one */ }
  }
  const adaptor = liteAdaptor();
  RegisterHTMLHandler(adaptor);
  const tex = new TeX({
    packages,
    formatError: (jax, err) => { throw err; },
  });
  const svg = new SVG({ fontCache: 'none' });
  const doc = mathjax.document('', { InputJax: tex, OutputJax: svg });
  const version = JSON.parse(fs.readFileSync(path.join(base, 'package.json'), 'utf8')).version;
  return { name: 'mathjax ' + version, check: (src, display) => { doc.convert(src, { display }); } };
}

function main() {
  const items = JSON.parse(fs.readFileSync(0, 'utf8'));
  let katex = null;
  let mj = null;
  try { katex = loadKatex(); } catch (e) { katex = null; }
  try { mj = loadMathjax(); } catch (e) { mj = null; }
  const run = (engine, item) => {
    if (!engine) return 'skipped';
    try { engine.check(item.tex, !!item.display); return null; } catch (e) {
      return String((e && e.message) || e).replace(/\s+/g, ' ').slice(0, 300);
    }
  };
  const results = items.map((item) => ({ id: item.id, katex: run(katex, item), mathjax: run(mj, item) }));
  process.stdout.write(JSON.stringify({
    engines: { katex: katex ? katex.name : null, mathjax: mj ? mj.name : null },
    results,
  }));
}

main();
