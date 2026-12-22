// DepthRoom textured-surface viewer (three.js r171, vendored).
// All state comes from the URL hash, written by the existing Streamlit widgets:
//   #src=<url>&fmt=glb|ply&mode=Surface|Points&color=RGB|Depth|Height
//   &preset=<camera preset name>&hide=<y threshold or empty>&shot=<fixed camera id>
import { buildCollider, constrainMove } from './collision.js';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const canvas = document.getElementById('c');
const msg = document.getElementById('msg');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.localClippingEnabled = true;
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.zoomToCursor = true;
controls.screenSpacePanning = true;
const maxAniso = renderer.capabilities.getMaxAnisotropy();

// --- GPU report (console only, never in the page) ---
const gl = renderer.getContext();
const dbg = gl.getExtension('WEBGL_debug_renderer_info');
const gpu = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
console.info(`[DepthRoom] WebGL renderer: ${gpu}; max anisotropy ${maxAniso}; max texture ${gl.getParameter(gl.MAX_TEXTURE_SIZE)}`);
if (/intel/i.test(gpu) && !/nvidia|geforce|rtx/i.test(gpu)) {
  console.warn('[DepthRoom] Chrome is rendering on the Intel iGPU. Set Windows Graphics settings > Chrome > High performance (NVIDIA) for full speed.');
}

const D = (p) => [-p[0], p[1], p[2]];   // data coordinates -> three.js coordinates
const clip = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e9);  // keeps y < constant
const ramp = [new THREE.Color('#263e8a'), new THREE.Color('#22a6a1'), new THREE.Color('#f4d35e')];
let root = null, bounds = null, state = {}, loadedSrc = null, pointsGroup = null;
let collider = null, insideView = false;
const lastEye = new THREE.Vector3();
const sources = [];   // {mesh, map}

function parseHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return Object.fromEntries(p.entries());
}

function scalarMaterial(kind, map) {
  // colour by Depth (distance from capture centre) or Height (world y), same ramp as before
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide, clippingPlanes: [clip], clipping: true,
    uniforms: { lo: { value: 0 }, hi: { value: 1 }, c0: { value: ramp[0] }, c1: { value: ramp[1] }, c2: { value: ramp[2] }, kind: { value: kind === 'Depth' ? 0 : 1 } },
    vertexShader: `#include <clipping_planes_pars_vertex>
      varying vec3 vW; void main(){ vec4 w = modelMatrix*vec4(position,1.0); vW = w.xyz;
      vec4 mvPosition = viewMatrix*w; gl_Position = projectionMatrix*mvPosition;
      #include <clipping_planes_vertex>
      }`,
    fragmentShader: `#include <clipping_planes_pars_fragment>
      uniform float lo, hi; uniform vec3 c0, c1, c2; uniform int kind; varying vec3 vW;
      void main(){
      #include <clipping_planes_fragment>
        float s = kind==0 ? length(vW) : vW.y; float t = clamp((s-lo)/max(hi-lo,1e-6),0.,1.);
        vec3 c = t<0.5 ? mix(c0,c1,t*2.) : mix(c1,c2,t*2.-1.); gl_FragColor = vec4(c,1.);
      #include <colorspace_fragment>
      }`,
  });
}

function texturedPointsMaterial(map, vertexColors) {
  return new THREE.ShaderMaterial({
    clippingPlanes: [clip], clipping: true, transparent: false,
    uniforms: { map: { value: map }, size: { value: 2.0 * renderer.getPixelRatio() }, useMap: { value: map ? 1 : 0 } },
    vertexShader: `#include <clipping_planes_pars_vertex>
      attribute vec3 color; varying vec2 vUv; varying vec3 vC; uniform float size;
      void main(){ vUv = uv; vC = color; vec4 mvPosition = modelViewMatrix*vec4(position,1.); gl_Position = projectionMatrix*mvPosition;
      gl_PointSize = size;
      #include <clipping_planes_vertex>
      }`,
    fragmentShader: `#include <clipping_planes_pars_fragment>
      uniform sampler2D map; uniform int useMap; varying vec2 vUv; varying vec3 vC;
      void main(){
      #include <clipping_planes_fragment>
      gl_FragColor = useMap==1 ? texture2D(map, vUv) : vec4(vC,1.); }`,
  });
}

function applyAppearance() {
  const color = state.color || 'RGB';
  const mode = state.mode || 'Surface';
  const hide = state.hide === 'auto' && bounds ? bounds.ceiling : parseFloat(state.hide);
  clip.constant = Number.isFinite(hide) ? hide : 1e9;
  if (pointsGroup) {
    pointsGroup.visible = mode === 'Points';
    const size = parseFloat(state.size) || 2;
    pointsGroup.children.forEach(p => { p.material.uniforms.size.value = size * renderer.getPixelRatio(); });
  }
  for (const s of sources) {
    s.mesh.visible = mode !== 'Points';
    if (color === 'RGB') {
      s.mesh.material = s.rgbMaterial;
    } else {
      const m = s.scalar[color] || (s.scalar[color] = scalarMaterial(color, s.map));
      const range = color === 'Depth' ? [bounds.rMin, bounds.rMax] : [bounds.min.y, bounds.max.y];
      m.uniforms.lo.value = range[0]; m.uniforms.hi.value = range[1];
      s.mesh.material = m;
    }
    s.rgbMaterial.clippingPlanes = [clip];
  }
}

// camera presets mirror the existing dropdown (frontend CAMERA_PRESETS)
function setPreset(name) {
  const c = bounds.center, R = bounds.radius;
  const at = (eye, target, up = [0, 1, 0], fov = 50) => {
    eye = D(eye); target = D(target); up = D(up);
    camera.position.set(...eye); camera.up.set(...up); camera.fov = fov; controls.target.set(...target); camera.lookAt(...target);
  };
  const inside = (dir) => at([0, 0, 0], dir, [0, 1, 0], 75);
  const k = 1.15 * R;
  const presets = {
    'Free rotate': () => at([c.x + 1.6 / 2.6 * k, c.y + 1.1 / 2.6 * k, c.z + 1.6 / 2.6 * k], [c.x, c.y, c.z]),
    'Inside · look front (+Z)': () => inside([0, 0, 1e-3]),
    'Inside · look back (−Z)': () => inside([0, 0, -1e-3]),
    'Inside · look right (+X)': () => inside([1e-3, 0, 0]),
    'Inside · look left (−X)': () => inside([-1e-3, 0, 0]),
    'Dollhouse (top-down)': () => at([c.x, c.y + 2.2 * R, c.z + 1e-3], [c.x, c.y, c.z], [0, 0, -1]),
    'Front (+Z)': () => at([c.x, c.y + 0.1 * R, c.z + 1.9 * R], [c.x, c.y, c.z]),
    'Back (−Z)': () => at([c.x, c.y + 0.1 * R, c.z - 1.9 * R], [c.x, c.y, c.z]),
    'Right (+X)': () => at([c.x + 1.9 * R, c.y + 0.1 * R, c.z], [c.x, c.y, c.z]),
    'Left (−X)': () => at([c.x - 1.9 * R, c.y + 0.1 * R, c.z], [c.x, c.y, c.z]),
    'Top (+Y)': () => at([c.x, c.y + 2.2 * R, c.z + 1e-3], [c.x, c.y, c.z], [0, 0, -1]),
  };
  insideView = Boolean(presets[name]) && name.startsWith('Inside');
  (presets[name] || presets['Free rotate'])();
  lastEye.copy(camera.position);
  camera.updateProjectionMatrix();
  controls.update();
}

// fixed evaluation cameras (identical for before/after renders)
const raycaster = new THREE.Raycaster();
function surfaceAlong(dir) {
  raycaster.set(new THREE.Vector3(0, 0, 0), new THREE.Vector3(...D(dir)).normalize());
  const hits = raycaster.intersectObjects(sources.map(s => s.mesh), false);
  const p = hits.length ? hits[0].point.clone() : new THREE.Vector3(...D(dir)).normalize().multiplyScalar(bounds.radius * 0.5);
  p.x = -p.x; return p;
}
function lonlatDir(lonDeg, latDeg) {
  const lo = lonDeg * Math.PI / 180, la = latDeg * Math.PI / 180;
  return [Math.cos(la) * Math.sin(lo), Math.sin(la), Math.cos(la) * Math.cos(lo)];
}
function setShot(id) {
  insideView = false;
  const c = bounds.center, R = bounds.radius;
  const at = (eye, target, up = [0, 1, 0], fov = 60) => {
    eye = D(eye); target = D(target); up = D(up);
    camera.position.set(...eye); camera.up.set(...up); camera.fov = fov;
    const dir = new THREE.Vector3(...target).sub(new THREE.Vector3(...eye));
    const d = dir.length();
    controls.target.copy(new THREE.Vector3(...eye).add(dir.normalize().multiplyScalar(Math.max(d, 1e-3))));
    camera.lookAt(controls.target); camera.updateProjectionMatrix(); controls.update();
  };
  const zoom = (lon, lat) => { const p = surfaceAlong(lonlatDir(lon, lat)); const e = p.clone().multiplyScalar(0.55); at(e.toArray(), p.toArray(), [0, 1, 0], 40); };
  const shots = {
    centre_front_down45: () => at([0, 0, 0], [0, -0.7071, 0.7071], [0, 1, 0], 90),
    top_down: () => at([c.x, c.y + 2.4 * R, c.z + 1e-3], [c.x, c.y, c.z], [0, 0, -1], 50),
    oblique_a: () => at([c.x + 1.25 * R, c.y + 1.0 * R, c.z + 1.25 * R], [c.x, c.y - 0.2 * R, c.z], [0, 1, 0], 50),
    oblique_b: () => at([c.x - 1.25 * R, c.y + 1.0 * R, c.z - 1.25 * R], [c.x, c.y - 0.2 * R, c.z], [0, 1, 0], 50),
    zoom_floor_a: () => zoom(20, -30),
    zoom_floor_b: () => zoom(160, -40),
    zoom_low_c: () => zoom(-80, -15),
    detail_a: () => at([0, 0, 0], lonlatDir(25, -20), [0, 1, 0], 20),
    detail_b: () => at([0, 0, 0], lonlatDir(150, -30), [0, 1, 0], 20),
    detail_c: () => at([0, 0, 0], lonlatDir(-70, 5), [0, 1, 0], 20),
    // capture-centre cube directions for reprojection fidelity (FOV 90, square viewport)
    cube_front: () => at([0, 0, 0], [0, 0, 1], [0, 1, 0], 90),
    cube_right: () => at([0, 0, 0], [1, 0, 0], [0, 1, 0], 90),
    cube_back: () => at([0, 0, 0], [0, 0, -1], [0, 1, 0], 90),
    cube_left: () => at([0, 0, 0], [-1, 0, 0], [0, 1, 0], 90),
    cube_up: () => at([0, 0, 0], [0, 1, 0], [0, 0, -1], 90),
    cube_down: () => at([0, 0, 0], [0, -1, 0], [0, 0, 1], 90),
  };
  (shots[id] || shots.centre_front_down45)();
}

function fitBounds() {
  const box = new THREE.Box3().setFromObject(root);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  let rMin = Infinity, rMax = 0; const ys = [];
  root.traverse(o => { if (o.isMesh) { const p = o.geometry.attributes.position; for (let i = 0; i < p.count; i += 97) { const r = Math.hypot(p.getX(i), p.getY(i), p.getZ(i)); rMin = Math.min(rMin, r); rMax = Math.max(rMax, r); ys.push(p.getY(i)); } } });
  ys.sort((a, b) => a - b);
  const y99 = ys.length ? ys[Math.floor(0.99 * (ys.length - 1))] : box.max.y;
  const centre = sphere.center.clone(); centre.x = -centre.x;   // data coordinates
  bounds = { min: box.min, max: box.max, center: centre, radius: sphere.radius, rMin, rMax, ceiling: y99 - 0.25 };
  controls.maxDistance = bounds.radius * 8;
}

// Trilinear mip selection errs towards blur (a 2x-minified 8K texture rendered ~0.5 px softer
// than an area-filtered reference). A -0.75 LOD bias restores that detail; 16x anisotropic
// filtering keeps it from aliasing (sweep: 0 / -0.25 / -0.5 / -0.75 / -1.0 -> 29.8 / - / 31.8 / 32.2 / 31.7 dB
// on church_meeting_room; -1.0 starts to alias). Override with #lodbias=<value> in the viewer URL.
const LOD_BIAS = (() => { const v = parseFloat(new URLSearchParams(location.hash.slice(1)).get('lodbias')); return Number.isFinite(v) ? v : -0.75; })();
function sharpenMip(material) {
  if (!LOD_BIAS) return;
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>',
      `#ifdef USE_MAP\n\tvec4 sampledDiffuseColor = texture( map, vMapUv, ${LOD_BIAS.toFixed(3)} );\n\tdiffuseColor *= sampledDiffuseColor;\n#endif`);
  };
  material.customProgramCacheKey = () => `lodbias${LOD_BIAS}`;
  material.needsUpdate = true;
}

function adopt(object) {
  // DepthRoom's world is left-handed (+X right, +Y up, +Z forward); three.js is right-handed.
  // Mirror X once here so the scene is not shown mirrored; cameras take data coordinates (see D()).
  root = object; root.scale.x = -1; scene.add(root);
  root.traverse(o => {
    if (!o.isMesh) return;
    const map = o.material.map || null;
    if (map) { map.anisotropy = maxAniso; map.colorSpace = THREE.SRGBColorSpace; map.minFilter = THREE.LinearMipmapLinearFilter; map.generateMipmaps = true; map.needsUpdate = true; sharpenMip(o.material); }
    o.material.side = THREE.DoubleSide;
    sources.push({ mesh: o, map, rgbMaterial: o.material, scalar: {}, layer: (o.parent && o.parent.userData && o.parent.userData.layer) || o.userData.layer });
  });
  pointsGroup = new THREE.Group();
  for (const s of sources) {
    const pts = new THREE.Points(s.mesh.geometry, texturedPointsMaterial(s.map, !s.map));
    pts.matrixAutoUpdate = false; s.mesh.updateWorldMatrix(true, false); pts.matrix.copy(s.mesh.matrixWorld);
    pointsGroup.add(pts);
  }
  pointsGroup.visible = false; scene.add(pointsGroup);
  fitBounds();
}

async function load(src, fmt) {
  msg.textContent = 'Loading surface…';
  if (fmt === 'ply') {
    const geom = await new PLYLoader().loadAsync(src);
    const mat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    if (geom.attributes.color) geom.attributes.color.colorSpace = THREE.SRGBColorSpace;
    const g = new THREE.Group(); g.add(new THREE.Mesh(geom, mat)); return g;
  } else {
    const gltf = await new GLTFLoader().loadAsync(src);
    return gltf.scene;
  }
}

let loadRevision = 0;

function disposeObjects(...objects) {
  const geometries = new Set(), materials = new Set(), textures = new Set();
  const addMaterial = (m) => {
    if (!m || materials.has(m)) return;
    materials.add(m);
    for (const v of Object.values(m)) if (v?.isTexture) textures.add(v);
    for (const u of Object.values(m.uniforms || {})) if (u.value?.isTexture) textures.add(u.value);
  };
  for (const object of objects) {
    object?.traverse(o => {
      if (o.geometry) geometries.add(o.geometry);
      for (const m of [].concat(o.material || [])) addMaterial(m);
    });
    object?.removeFromParent();
  }
  for (const s of objects.includes(root) ? sources : []) {
    addMaterial(s.rgbMaterial);
    for (const m of Object.values(s.scalar)) addMaterial(m);
  }
  for (const g of geometries) g.dispose();
  for (const m of materials) m.dispose();
  for (const t of textures) t.dispose();
}

async function sync() {
  const revision = ++loadRevision;
  const next = parseHash();
  const srcChanged = next.src && next.src !== loadedSrc;
  const presetChanged = next.preset !== state.preset || next.shot !== state.shot;
  state = next;
  if (srcChanged) {
    msg.textContent = 'Loading surface.';
    window.__depthroom.loaded = false;
    let object;
    try {
      object = await load(next.src, next.fmt || 'glb');
    } catch (error) {
      if (revision === loadRevision) {
        msg.textContent = 'Could not load the surface. Change the view or reload to retry.';
        console.error('[DepthRoom]', error);
      }
      return;
    }
    if (revision !== loadRevision) {
      disposeObjects(object);
      return;
    }
    if (root) disposeObjects(root, pointsGroup);
    collider = null;
    sources.length = 0;
    adopt(object);
    loadedSrc = next.src;
    msg.textContent = '';
    window.__depthroom.loaded = true;
  } else if (root) {
    msg.textContent = '';
    window.__depthroom.loaded = true;
  }
  if (!root) return;
  applyAppearance();
  if (srcChanged || presetChanged) { if (state.shot) setShot(state.shot); else setPreset(state.preset || 'Free rotate'); }
}

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
    renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix();
  }
}

// FPS probe for evaluation scripts
const frameTimes = [];
window.__depthroom = { gpu, loaded: false, fps: () => { if (frameTimes.length < 2) return 0; return 1000 * (frameTimes.length - 1) / (frameTimes[frameTimes.length - 1] - frameTimes[0]); }, info: () => renderer.info.render, setShot: (s) => { location.hash = location.hash.replace(/&?shot=[^&]*/, '') + '&shot=' + s; } };

function frame(t) {
  resize();
  if (bounds) {   // dynamic near/far so close zoom never clips
    const d = camera.position.distanceTo(controls.target);
    camera.near = Math.max(1e-3, Math.min(0.05, d * 0.01));
    camera.far = Math.max(bounds.radius * 20, d * 4);
    camera.updateProjectionMatrix();
  }
  controls.update();
  if (insideView && root && lastEye.distanceToSquared(camera.position) > 1e-16) {
    collider ??= buildCollider(sources);
    constrainMove(collider, lastEye, camera.position, controls.target);
  }
  renderer.render(scene, camera);
  frameTimes.push(t); if (frameTimes.length > 120) frameTimes.shift();
  requestAnimationFrame(frame);
}

document.getElementById('b-reset').onclick = () => state.shot ? setShot(state.shot) : setPreset(state.preset || 'Free rotate');
document.getElementById('b-full').onclick = () => document.documentElement.requestFullscreen?.();
document.getElementById('b-shot').onclick = () => { const a = document.createElement('a'); a.download = 'depthroom.png'; a.href = renderer.domElement.toDataURL('image/png'); a.click(); };
window.addEventListener('hashchange', () => sync().catch(showLoadError));
function showLoadError(e) { window.__depthroom.loaded = false; msg.textContent = 'Could not load the surface.'; console.error('[DepthRoom]', e); }
sync().catch(showLoadError);
requestAnimationFrame(frame);
