const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const vm = require('node:vm');
const { test } = require('node:test');
const file = path.join(__dirname, '../app/static/viewer/viewer.js');
const source = fs.readFileSync(file, 'utf8').match(/let loadRevision = 0;[\s\S]+?(?=function resize\()/)[0];

test('model changes discard stale loads, dispose old objects and allow retry', async () => {
  const pending = [];
  const disposed = [];
  const ctx = vm.createContext({
    window: { __depthroom: { loaded: false } },
    root: null, pointsGroup: null, sources: [], state: {}, loadedSrc: null,
    msg: {}, console: { error() {} }, next: {},
    parseHash() { return ctx.next; },
    applyAppearance() {}, setPreset() {}, setShot() {},
    load(src) { return new Promise((resolve, reject) => pending.push({ src, resolve, reject })); },
    adopt(o) { ctx.root = o; },
  });
  const fake = name => ({
    traverse(fn) { fn({ geometry: { dispose() { disposed.push(name); } } }); },
    removeFromParent() {},
  });
  vm.runInContext(source, ctx);
  const sync = src => { ctx.next = { src }; return vm.runInContext('sync()', ctx); };
  const a = sync('A');
  const b = sync('B');
  pending[1].resolve(fake('B'));
  await b;
  pending[0].resolve(fake('A'));
  await a;
  assert.equal(ctx.loadedSrc, 'B');
  assert.deepEqual(disposed, ['A']);
  const bad = sync('C');
  pending[2].reject(new Error('offline'));
  await bad;
  assert.equal(ctx.window.__depthroom.loaded, false);
  assert.equal(ctx.loadedSrc, 'B');
  assert.match(ctx.msg.textContent, /retry/);
  const retry = sync('C');
  pending[3].resolve(fake('C'));
  await retry;
  assert.equal(ctx.loadedSrc, 'C');
  assert.equal(ctx.window.__depthroom.loaded, true);
  assert.deepEqual(disposed, ['A', 'B']);
});