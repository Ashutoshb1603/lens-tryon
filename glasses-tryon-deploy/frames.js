/* Lens materials, and the generic temple arms used for an uploaded product image. Units are millimetres: x to the wearer's left (image right), y up,
   z forward. The origin is the middle of the bridge on the lens centre line, at the front surface. */
import * as THREE from "./vendor/three.module.min.js";

export const WRAP_R = 175;                       // face-form curve of the frame front
export const wrapZ = x => -(x * x) / (2 * WRAP_R);
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const lerp = (a, b, t) => a + (b - a) * t;
const sgn = Math.sign, abs = Math.abs;

/* tint: light let through (linear), top and bottom of the lens; refl: strength and colour of reflections */
export const LENSES = {
  clear:     { name: "Clear",          top: [0.955, 0.97, 0.965], bot: [0.955, 0.97, 0.965], refl: 0.8, rc: [0.72, 1.0, 0.86] },
  blue:      { name: "Blue-light",     top: [0.95, 0.93, 0.84],   bot: [0.95, 0.93, 0.84],   refl: 1.0,  rc: [0.55, 0.62, 1.0] },
  grey:      { name: "Grey",           top: [0.045, 0.048, 0.054], bot: [0.07, 0.074, 0.08], refl: 1.0,  rc: [1, 1, 1] },
  green:     { name: "Green (G-15)",   top: [0.05, 0.08, 0.052],  bot: [0.075, 0.115, 0.078],  refl: 1.0,  rc: [1, 1, 0.95] },
  brown:     { name: "Brown",          top: [0.12, 0.065, 0.03],  bot: [0.16, 0.09, 0.045],   refl: 1.0,  rc: [1, 0.95, 0.9] },
  greyGrad:  { name: "Grey gradient",  top: [0.045, 0.048, 0.054], bot: [0.32, 0.33, 0.35],   refl: 0.9,  rc: [1, 1, 1] },
  brownGrad: { name: "Brown gradient", top: [0.11, 0.06, 0.028],   bot: [0.45, 0.33, 0.22],   refl: 0.9,  rc: [1, 0.95, 0.9] },
  rose:      { name: "Rose",           top: [0.62, 0.36, 0.42],   bot: [0.80, 0.62, 0.66],   refl: 1.2,  rc: [1, 0.9, 0.95] },
};

function rrect(w, h, r, n = 4) {
  r = Math.max(0.01, Math.min(r, w / 2, h / 2)); const pts = [], e = 0.08;   // extra points just off each corner keep the flats flat
  [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]].forEach(([sx, sy, q]) => {
    const cx = sx * (w / 2 - r), cy = sy * (h / 2 - r), a0 = q * Math.PI / 2, a1 = a0 + Math.PI / 2;
    pts.push([cx + r * Math.cos(a0) + e * Math.sin(a0), cy + r * Math.sin(a0) - e * Math.cos(a0)]);
    for (let j = 0; j < n; j++) { const a = a0 + j / (n - 1) * Math.PI / 2; pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); }
    pts.push([cx + r * Math.cos(a1) - e * Math.sin(a1), cy + r * Math.sin(a1) + e * Math.cos(a1)]);
  });
  return pts;
}
/* Skin a list of cross-sections (arrays of Vector3 of equal length). ts: position along the part, kept as attribute aT. */
function sweep(sections, closed, ts) {
  const K = sections[0].length, M = sections.length, pos = [], idx = [], at = [];
  sections.forEach((s, i) => s.forEach(p => { pos.push(p.x, p.y, p.z); at.push(ts ? ts[i] : 0); }));
  const segs = closed ? M : M - 1;
  for (let i = 0; i < segs; i++) {
    const a = i * K, b = ((i + 1) % M) * K;
    for (let k = 0; k < K; k++) { const k2 = (k + 1) % K; idx.push(a + k, b + k, b + k2, a + k, b + k2, a + k2); }
  }
  if (!closed) for (const [i, flip] of [[0, false], [M - 1, true]]) {
    const c = V(0, 0, 0); sections[i].forEach(p => c.add(p)); c.multiplyScalar(1 / K);
    const base = pos.length / 3;                         // own ring: flat cap with a crisp edge
    sections[i].forEach(p => { pos.push(p.x, p.y, p.z); at.push(ts ? ts[i] : 0); });
    pos.push(c.x, c.y, c.z); at.push(ts ? ts[i] : 0);
    for (let k = 0; k < K; k++) { const a = base + k, b = base + (k + 1) % K; if (flip) idx.push(base + K, a, b); else idx.push(base + K, b, a); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("aT", new THREE.Float32BufferAttribute(at, 1));
  g.setIndex(idx); g.computeVertexNormals();
  return g;
}
const LENS_VS = "varying vec2 vL; attribute vec2 aL; void main(){ vL = aL; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }";
const LENS_FS = "uniform vec3 uTop; uniform vec3 uBot; uniform float uDensity; varying vec2 vL;\n" +
  "void main(){ vec3 t = mix(uBot, uTop, smoothstep(-.75, .15, vL.y)); t = pow(t, vec3(uDensity));\n" +
  "  float r = length(vL); t *= 1. - .1 * smoothstep(.8, 1., r);\n" +                   // the lens edge is a little darker
  "  gl_FragColor = vec4(pow(t, vec3(1. / 1.6)), 1.); }";
export function lensMaterials(lensId) {
  const L = LENSES[lensId] || LENSES.clear;
  const tint = new THREE.ShaderMaterial({ vertexShader: LENS_VS, fragmentShader: LENS_FS, transparent: true, depthWrite: false, side: THREE.DoubleSide,
    blending: THREE.MultiplyBlending, uniforms: { uTop: { value: new THREE.Vector3(...L.top) }, uBot: { value: new THREE.Vector3(...L.bot) }, uDensity: { value: 1 } } });
  const refl = new THREE.MeshPhysicalMaterial({ color: 0x000000, metalness: 0, roughness: 0.03, ior: 1.6, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, side: THREE.DoubleSide, specularColor: new THREE.Color(...L.rc) });
  refl.userData.additive = true; refl.userData.refl = L.refl;
  return { tint, refl };
}
export function setLens(G, lensId) {
  const L = LENSES[lensId] || LENSES.clear; G.lensId = lensId;
  G.lensTint.uniforms.uTop.value.set(...L.top); G.lensTint.uniforms.uBot.value.set(...L.bot);
  G.lensRefl.specularColor.setRGB(...L.rc); G.lensRefl.userData.refl = L.refl;
}

/* ---------- temples ---------- */
/* An arm of unit length along -z (scaled to reach the ear) and an ear piece in mm. side: +1 wearer's left. */
export function buildTemple(side, spec, mats) {
  const pivot = new THREE.Group(), M = 14, secs = [], ts = [];
  const at = (arr, t) => t < 0.55 ? lerp(arr[0], arr[1], t / 0.55) : lerp(arr[1], arr[2], (t - 0.55) / 0.45);
  for (let i = 0; i <= M; i++) {
    const t = i / M, w = at(spec.w, t), h = at(spec.h, t);
    secs.push(rrect(w, h, Math.min(w, h) * 0.42).map(([u, v]) => V(u, v - (spec.h[0] - h) * 0.12, -t))); ts.push(t);
  }
  const arm = new THREE.Mesh(sweep(secs, false, ts), mats.temple); pivot.add(arm);
  let sleeve = null;
  if (mats.tip) {                                              // acetate sleeve over the end of a wire temple
    const s2 = [], t2 = [];
    for (let i = 0; i <= 8; i++) { const t = 0.6 + 0.4 * i / 8, k = Math.min(1, i / 2); s2.push(rrect(lerp(1.6, 2.6, k), lerp(1.6, 4.2, k), 1.1).map(([u, v]) => V(u, v, -t))); t2.push(t); }
    sleeve = new THREE.Mesh(sweep(s2, false, t2), mats.tip); pivot.add(sleeve);
  }
  const tw = mats.tip ? 2.6 : spec.w[2], th = mats.tip ? 4.2 : spec.h[2], s3 = [], t3 = [];
  for (let i = 0; i <= 10; i++) {
    const s = i / 10, k = 1 - 0.45 * s * s;
    s3.push(rrect(tw * k, th * (1 + 0.25 * Math.sin(Math.PI * s)) * k, 1.2).map(([u, v]) => V(u - side * 3 * s * s, v - 15 * s * s, -36 * s))); t3.push(1 + 0.4 * s);
  }
  const tail = new THREE.Mesh(sweep(s3, false, t3), mats.tip || mats.temple); pivot.add(tail);
  for (const m of [arm, sleeve, tail]) if (m) { m.castShadow = true; m.renderOrder = 1; }
  return { pivot, arm, sleeve, tail, side };
}
const _z = V(0, 0, 0), _x = V(0, 0, 0), _y = V(0, 0, 0), _m = new THREE.Matrix4();
/* Point a temple from its hinge to the ear point (both in the glasses' own millimetres). */
export function aimTemple(T, hinge, ear) {
  _z.copy(hinge).sub(ear); const L = Math.max(30, _z.length()); _z.normalize();
  _x.set(0, 1, 0).cross(_z).normalize(); _y.copy(_z).cross(_x);
  T.pivot.position.copy(hinge); T.pivot.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z));
  if (T.model) { T.pivot.scale.z = Math.min(1.45, Math.max(0.8, L / (T.L0 * T.bend))); return; }   // a ready-made arm: turned as one piece, stretched so that its bend sits on the ear
  T.arm.scale.z = L; if (T.sleeve) T.sleeve.scale.z = L; T.tail.position.z = -L;
}

/* ---------- a whole pair ---------- */
