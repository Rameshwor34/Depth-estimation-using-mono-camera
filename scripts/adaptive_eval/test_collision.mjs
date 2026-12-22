import assert from 'node:assert/strict';
import { basename, dirname } from 'node:path';
import { readFileSync } from 'node:fs';
import { BufferGeometry, BufferAttribute, Mesh, Vector3 } from '../../backend/app/static/viewer/vendor/three.module.min.js';
import { buildCollider, constrainMove } from '../../backend/app/static/viewer/collision.js';

const V = (x = 0, y = 0, z = 0) => new Vector3(x, y, z);
const mesh = new Mesh(new BufferGeometry());
mesh.geometry.setAttribute('position', new BufferAttribute(new Float32Array([1,-2,-2, 1,2,-2, 1,0,2]), 3));
mesh.scale.x = -1;
const stop = buildCollider([{ mesh }]);
const prev = V(), eye = V(-5), target = V(-5, 0, 1);
constrainMove(stop, prev, eye, target);
assert.ok(Math.abs(eye.x + .98) < 1e-6);
assert.ok(prev.equals(eye) && target.x === eye.x && target.z === 1);
assert.equal(stop(prev, V()), 1);
assert.equal(stop(prev, V(-2)), 0);
assert.equal(stop(prev, V(prev.x, .1)), 1);
assert.equal(stop(V(), V(2)), 1);
assert.equal(stop(V(-2), V()), .49);
assert.equal(buildCollider([{ mesh, layer: 'inpainted' }])(V(), V(-2)), 1);
assert.ok(stop(V(0,0,2.01), V(-2,0,2.01)) < .5);
assert.equal(stop(V(0,0,2.03), V(-2,0,2.03)), 1);

// Optional real DepthRoom GLB. Mirror X exactly as the viewer does.
const files = process.argv.slice(2);
const csv = files[0] === '--csv';
if (csv) {
  files.shift();
  assert.ok(files.length, 'Supply at least one DepthRoom GLB');
  console.log('scene,mode,axis,stop_distance');
}
for (const file of files) {
  const b = readFileSync(file);
  const end = 20 + b.readUInt32LE(12);
  const doc = JSON.parse(b.subarray(20, end).toString());
  function attr(id, Type, size) {
    const a = doc.accessors[id], view = doc.bufferViews[a.bufferView];
    const offset = b.byteOffset + end + 8 + (view.byteOffset || 0) + (a.byteOffset || 0);
    return new BufferAttribute(new Type(b.buffer, offset, a.count * size), size);
  }
  const sources = doc.nodes.flatMap(node => doc.meshes[node.mesh].primitives.map(p => {
    const geo = new BufferGeometry();
    geo.setAttribute('position', attr(p.attributes.POSITION, Float32Array, 3));
    geo.setIndex(attr(p.indices, Uint32Array, 1));
    const mesh = new Mesh(geo);
    mesh.scale.x = -1;
    return { mesh, layer: node.extras.layer };
  }));
  const start = performance.now();
  const collide = buildCollider(sources);
  const built = performance.now();
  const stops = [V(-1), V(1), V(0,-1), V(0,1), V(0,0,-1), V(0,0,1)].map(dir => {
    const d = 10 * collide(V(), dir.clone().multiplyScalar(10));
    assert.ok(d > 0 && d <= 10);
    return d;
  });
  if (file.includes('scene_03420')) {
    assert.ok(stops[0] > .18 && stops[0] < .24133);
    assert.ok(collide(V(), V(-.25)) < 1);
    assert.ok(collide(V(), V(-.5)) < 1);
  }
  if (csv) {
    const axes = ['+X', '-X', '-Y', '+Y', '-Z', '+Z'];
    stops.forEach((d, i) => console.log([basename(dirname(file)), basename(file).split('_')[0], axes[i], d].join(',')));
    continue;
  }
  const t = performance.now();
  for (let i = 0; i < 100; ++i) collide(V(), V(.002, .003, .004));
  console.log({file, buildMs: built - start, meanSmallMoveMs: (performance.now()-t)/100, stops});
}
