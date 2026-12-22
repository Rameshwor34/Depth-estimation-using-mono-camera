import { Box3, Triangle, Vector3 } from './vendor/three.module.min.js';

// Static world-space triangles. Consecutive export faces are usually neighbours.
// Reject whole batches outside the swept camera box before testing individual faces.
export function buildCollider(sources) {
  const batches = [];
  const stride = 3 * 128;
  for (const { mesh, layer } of sources) {
    if (layer === 'inpainted') continue;
    mesh.updateWorldMatrix(true, false);
    const { index, attributes: { position } } = mesh.geometry;
    const xyz = new Float32Array(position.count * 3);
    const v = new Vector3();
    for (let i = 0; i < position.count; ++i) {
      v.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld).toArray(xyz, i * 3);
    }
    const ids = index?.array;
    const count = ids ? ids.length : position.count;
    for (let start = 0; start < count; start += stride) {
      const end = Math.min(count, start + stride);
      const box = new Box3();
      for (let i = start; i < end; ++i) box.expandByPoint(v.fromArray(xyz, 3 * (ids ? ids[i] : i)));
      batches.push({ box, start, end, xyz, ids });
    }
  }
  const sweep = new Box3(), tri = new Triangle(), dir = new Vector3();
  const point = new Vector3(), normal = new Vector3();
  return (origin, desired, radius = 0.02) => {
    dir.subVectors(desired, origin);
    const length = dir.length();
    if (length < 1e-9) return 1;
    dir.divideScalar(length);
    sweep.makeEmpty().expandByPoint(origin).expandByPoint(desired).expandByScalar(radius);
    let limit = length;
    for (const { box, start, end, xyz, ids } of batches) {
      if (!box.intersectsBox(sweep)) continue;
      for (let i = start; i + 2 < end; i += 3) {
        tri.a.fromArray(xyz, 3 * (ids ? ids[i] : i));
        tri.b.fromArray(xyz, 3 * (ids ? ids[i + 1] : i + 1));
        tri.c.fromArray(xyz, 3 * (ids ? ids[i + 2] : i + 2));
        // Advance to the supporting plane of the radius-expanded triangle.
        // A separating plane also permits retreat and tangential motion at contact.
        let t = 0;
        for (let step = 0; t < limit; ++step) {
          point.copy(origin).addScaledVector(dir, t);
          tri.closestPointToPoint(point, normal);
          normal.sub(point);
          const distance = normal.length();
          const approach = normal.dot(dir);
          if (approach <= 1e-12) break;
          if (distance <= radius + 1e-7 || step === 16) {
            limit = t;
            break;
          }
          t += (distance - radius) * distance / approach;
        }
        if (limit === 0) return 0;
      }
    }
    return limit / length;
  };
}

// Translate the orbit target with the correction to preserve the viewing direction.
export function constrainMove(collider, previous, eye, target) {
  const fraction = collider(previous, eye);
  if (fraction < 1) {
    const correction = previous.clone().sub(eye).multiplyScalar(1 - fraction);
    eye.add(correction);
    target.add(correction);
  }
  previous.copy(eye);
  return fraction;
}
