/* Ready-made glasses models (glTF, CC0 or CC-BY: see models/glasses/CREDITS.md), brought into the same layout as the generated
   frames: millimetres, x to the wearer's left, y up, z forward, origin at the middle of the bridge on the lens centre
   line at the front surface. Parts are told apart by node / material names: lenses, temples, everything else. */
import * as THREE from "./vendor/three.module.min.js";
import { GLTFLoader } from "./vendor/GLTFLoader.js";
import { lensMaterials } from "./frames.js";

export const MODELS = [
  { id: "m-round-gold", name: "Gold wire", file: "round-gold.glb", lens: "clear" },
  { id: "m-round-silver", name: "Silver round", file: "round-spectacles/round_spectacles_1k.gltf", lens: "clear" },
  { id: "m-aviator-gold", name: "Gold aviator", file: "aviator-gold.glb", lens: "green", lensRe: /glass_tinted/, scale: 0.01 },
  { id: "m-sun-black", name: "Black sun", file: "sun-black.glb", lens: "grey", lensRe: /plane/, scale: 0.0183 },
  { id: "m-square-black", name: "Black square", file: "square-black.glb", lens: "clear", lensRe: /frame\.1/, templeRe: /handles/, scale: 0.0693 },
  { id: "m-round-tortoise", name: "Tortoise round", file: "round-tortoise.glb", lens: "clear", lensRe: /lambert6/, templeRe: /lambert3/, scale: 0.023 },
  { id: "m-sun-round-gold", name: "Gold round sun", file: "sun-round-gold.glb", lens: "brown", lensRe: /glass__solid__white2?$/, templeRe: /metal_brushed_black|titanium_brushed_yellow2?$/, scale: 0.07 },
  { id: "m-rect-black", name: "Black rectangle", file: "rect-black.glb", lens: "clear", lensRe: /material_9$/, lensSheet: true, templeRe: /material_7$|glass_tinted1$/, scale: 0.0625 },
  { id: "m-square-brown", name: "Brown square", file: "square-brown.glb", lens: "clear", lensRe: /anisotropic3sg/, templeRe: /blinn8sg/, scale: 0.0062 },
  { id: "m-rect-titanium", name: "Titanium rectangle", file: "rect-titanium.glb", lens: "clear", lensRe: / glass$/, templeRe: / handle$/, scale: 0.0055 },
  { id: "m-square-red", name: "Red square", file: "square-red.glb", lens: "clear", lensRe: /cristallavanett$/, templeRe: /plasticorojo$/, scale: 0.038 },
  { id: "m-round-black", name: "Black round", file: "round-black.glb", lens: "clear", lensRe: / glass$/, templeRe: /glass\.001$/, scale: 0.044, rotY: Math.PI / 2 },
];
const EAR_DIST = 95, STRAIGHT = [6, 70], BEND_DROP = 6;   // hinge to the top of the ear, along the arm; the stretch of the arm that is straight; the drop that marks its bend (mm)
const loader = new GLTFLoader();

export async function loadModel(spec) {
  const gltf = await loader.loadAsync("./models/glasses/" + spec.file);
  gltf.scene.updateMatrixWorld(true);
  const parts = { lens: [], temple: [], front: [] };
  gltf.scene.traverse(o => {
    if (!o.isMesh || (spec.prefix && !o.name.startsWith(spec.prefix)) || (spec.skip && spec.skip.test(o.name))) return;
    let n = (o.name + " " + (o.parent?.name || "") + " " + (o.material?.name || "")).toLowerCase(), node = o.name.toLowerCase() + " " + (o.parent?.name || "").toLowerCase();
    const k = 1000 * (spec.scale ?? 1), g = o.geometry.clone().applyMatrix4(o.matrixWorld).scale(k, k, k); if (spec.rotY) g.rotateY(spec.rotY);
    for (const a of Object.keys(g.attributes)) if (!["position", "normal", "uv"].includes(a)) g.deleteAttribute(a);
    if (o.material.vertexColors) { o.material.vertexColors = false; o.material.needsUpdate = true; }   // the colour attribute is dropped above
    const kind = spec.templeRe?.test(n) ? "temple" : spec.lensRe ? (spec.lensRe.test(n) ? "lens" : "front") : /temple|earhook|(^|_)tip/.test(node) ? "temple" : /lens|glass$/.test((o.material?.name || "").toLowerCase()) || (/lens/.test(node) && !/frame|rim|pad/.test(n)) ? "lens" : "front";
    parts[kind].push({ g, mat: o.material });
  });
  if (parts.lens.length && (!parts.temple.length || spec.armFrom)) {   // arms that are part of the front mesh: whatever lies well behind the lenses
    const lz = new THREE.Box3(); for (const p of parts.lens) { p.g.computeBoundingBox(); lz.union(p.g.boundingBox); }
    const fz = new THREE.Box3(); for (const p of [...parts.front, ...parts.temple]) { p.g.computeBoundingBox(); fz.union(p.g.boundingBox); }
    const mid = (lz.min.z + lz.max.z) / 2, dir = Math.abs(fz.min.z - mid) > Math.abs(fz.max.z - mid) ? -1 : 1, fronts = [];
    for (const p of parts.front) {
      const g = p.g.index ? p.g.toNonIndexed() : p.g, q = g.attributes.position, sel = [[], []];
      for (let i = 0; i < q.count; i += 3) sel[((q.getZ(i) + q.getZ(i + 1) + q.getZ(i + 2)) / 3 - mid) * dir > (spec.armFrom ?? 8) ? 1 : 0].push(i, i + 1, i + 2);
      sel.forEach((keep, t) => {
        if (!keep.length) return; const out = new THREE.BufferGeometry();
        for (const k of ["position", "normal", "uv"]) if (g.attributes[k]) { const a = g.attributes[k], n = a.itemSize, arr = new Float32Array(keep.length * n); keep.forEach((src, j) => { for (let c = 0; c < n; c++) arr[j * n + c] = a.array[src * n + c]; }); out.setAttribute(k, new THREE.BufferAttribute(arr, n)); }
        (t ? parts.temple : fronts).push({ g: out, mat: p.mat });
      });
    }
    parts.front = fronts;
  }
  if (!parts.lens.length || !parts.temple.length) throw new Error("no lenses or temples found in " + spec.file);
  // frame of reference
  const box = list => { const b = new THREE.Box3(); for (const p of list) { p.g.computeBoundingBox(); b.union(p.g.boundingBox); } return b; };
  const lb = box(parts.lens), fb = box(parts.front.length ? parts.front : parts.lens), tb = box(parts.temple);
  const flip = tb.min.z + tb.max.z > fb.min.z + fb.max.z;   // temples must run to -z
  const org = new THREE.Vector3((lb.min.x + lb.max.x) / 2, (lb.min.y + lb.max.y) / 2, flip ? fb.min.z : fb.max.z);
  const M = new THREE.Matrix4().makeTranslation(-org.x, -org.y, -org.z); if (flip) M.premultiply(new THREE.Matrix4().makeRotationY(Math.PI));
  for (const k in parts) for (const p of parts[k]) p.g.applyMatrix4(M);
  const root = new THREE.Group(), zero = g => g.setAttribute("aT", new THREE.BufferAttribute(new Float32Array(g.attributes.position.count), 1));
  const frontMats = [];
  for (const p of parts.front) { zero(p.g); if (p.mat.transmission) p.mat.transmission = 0; p.mat.transparent = false; p.mat.depthWrite = true; const m = new THREE.Mesh(p.g, p.mat); m.castShadow = !p.mat.transparent; root.add(m); frontMats.push(p.mat); }
  // lenses: the app's own tint and reflection layers on the model's lens shape
  const lm = lensMaterials(spec.lens), lensMeshes = [];
  lm.tint.side = lm.refl.side = spec.lensSheet ? THREE.DoubleSide : THREE.FrontSide;   // most lenses are solids (both faces would tint twice); lensSheet marks a single sheet, which may face backwards
  const lbb = box(parts.lens), cx = (lbb.max.x - lbb.min.x) / 4, A = cx, B = (lbb.max.y - lbb.min.y) / 2, cy = (lbb.max.y + lbb.min.y) / 2;
  for (const p of parts.lens) {
    zero(p.g); const q = p.g.attributes.position, aL = new Float32Array(q.count * 2);
    for (let i = 0; i < q.count; i++) { aL[i * 2] = (Math.abs(q.getX(i)) - cx) / A * Math.sign(q.getX(i)); aL[i * 2 + 1] = (q.getY(i) - cy) / B; }
    p.g.setAttribute("aL", new THREE.BufferAttribute(aL, 2));
    const t = new THREE.Mesh(p.g, lm.tint), r = new THREE.Mesh(p.g, lm.refl); t.renderOrder = 5; r.renderOrder = 6; root.add(t, r); lensMeshes.push(t, r);
  }
  // temples: one piece per side, hinged at its front end and laid along -z so that it can be aimed at the ear
  const temples = [], hinge = new THREE.Vector3(), X = new THREE.Vector3(), Y = new THREE.Vector3(), Z = new THREE.Vector3(), v = new THREE.Vector3();
  for (const side of [1, -1]) {
    const pieces = [];
    for (const p of parts.temple) {
      const g = p.g.index ? p.g.toNonIndexed() : p.g, q = g.attributes.position, keep = [];
      for (let i = 0; i < q.count; i += 3) if ((q.getX(i) + q.getX(i + 1) + q.getX(i + 2)) * side > 0) keep.push(i, i + 1, i + 2);
      if (!keep.length) continue;
      const out = new THREE.BufferGeometry();
      for (const k of ["position", "normal", "uv"]) if (g.attributes[k]) { const a = g.attributes[k], n = a.itemSize, arr = new Float32Array(keep.length * n); keep.forEach((src, j) => { for (let c = 0; c < n; c++) arr[j * n + c] = a.array[src * n + c]; }); out.setAttribute(k, new THREE.BufferAttribute(arr, n)); }
      pieces.push({ g: out, mat: p.mat });
    }
    // hinge: the front end; ear point: EAR_DIST back along the arm's straight part (its tip droops behind the ear and must not set the aim)
    let zmax = -1e9; for (const p of pieces) { const q = p.g.attributes.position; for (let i = 0; i < q.count; i++) zmax = Math.max(zmax, q.getZ(i)); }
    const h = new THREE.Vector3(), e = new THREE.Vector3(); let nh = 0, ne = 0;
    for (const p of pieces) { const q = p.g.attributes.position; for (let i = 0; i < q.count; i++) { v.fromBufferAttribute(q, i); if (v.z > zmax - 4) { h.add(v); nh++; } if (Math.abs(v.z - (zmax - EAR_DIST)) < 5) { e.add(v); ne++; } } }
    h.divideScalar(nh || 1); if (ne) e.divideScalar(ne); else e.copy(h).setZ(h.z - EAR_DIST);
    // the slope of the straight part, from its surface (area-weighted line fit of x and y against z)
    { let w = 0, sz = 0, sx = 0, sy = 0, szz = 0, szx = 0, szy = 0; const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
      for (const p of pieces) { const q = p.g.attributes.position; for (let i = 0; i < q.count; i += 3) {
        a.fromBufferAttribute(q, i); b.fromBufferAttribute(q, i + 1); c.fromBufferAttribute(q, i + 2);
        if (Math.min(a.z, b.z, c.z) < zmax - STRAIGHT[1] || Math.max(a.z, b.z, c.z) > zmax - STRAIGHT[0]) continue;
        const ar = v.subVectors(b, a).cross(c.clone().sub(a)).length(); a.add(b).add(c).divideScalar(3);
        w += ar; sz += ar * a.z; sx += ar * a.x; sy += ar * a.y; szz += ar * a.z * a.z; szx += ar * a.z * a.x; szy += ar * a.z * a.y; } }
      const den = w * szz - sz * sz;
      if (w > 0 && den > w * w * 60) e.set(h.x - EAR_DIST * (w * szx - sz * sx) / den, h.y - EAR_DIST * (w * szy - sz * sy) / den, h.z - EAR_DIST); }
    Z.copy(h).sub(e); const L0 = Z.length(); Z.normalize(); X.set(0, 1, 0).cross(Z).normalize(); Y.copy(Z).cross(X);
    const inv = new THREE.Matrix4().makeBasis(X, Y, Z).setPosition(h).invert(), pivot = new THREE.Group(), T = { side, pivot, L0, bend: Infinity, mats: [], model: true };   // bend: where the tip starts to drop behind the ear, as a share of L0
    for (const p of pieces) {
      p.g.applyMatrix4(inv); const q = p.g.attributes.position, aT = new Float32Array(q.count);
      for (let i = 0; i < q.count; i++) aT[i] = Math.max(0, -q.getZ(i) / L0);
      p.g.setAttribute("aT", new THREE.BufferAttribute(aT, 1));
      for (let i = 0; i < q.count; i++) { const d = -q.getZ(i); if (d > 0.6 * L0 && q.getY(i) < -BEND_DROP) T.bend = Math.min(T.bend, d / L0); }
      const mat = p.mat.clone(); if (mat.transmission) mat.transmission = 0; mat.transparent = true; mat.userData.temple = true; T.mats.push(mat);
      const m = new THREE.Mesh(p.g, mat); m.castShadow = true; pivot.add(m);
    }
    if (!isFinite(T.bend)) T.bend = 1;   // an arm with no bend
    pivot.position.copy(h); pivot.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(X, Y, Z)); root.add(pivot); temples.push(T);
    if (side > 0) hinge.copy(h);
  }
  const all = box([...parts.front, ...parts.lens]);
  return { root, temples, hinge, width: all.max.x - all.min.x, lensTint: lm.tint, lensRefl: lm.refl, lensMeshes, mats: { frame: frontMats[0] }, lensId: spec.lens, color: "#000000", depth: spec.depth ?? 4, yOff: spec.yOff ?? -4.5, model: true };
}
