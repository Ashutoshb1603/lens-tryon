import * as THREE from "./vendor/three.module.min.js";
import { RoomEnvironment } from "./vendor/RoomEnvironment.js";
import { LENSES, buildTemple, aimTemple, setLens, wrapZ } from "./frames.js";
import { MODELS, loadModel } from "./models.js";

/* MediaPipe Tasks Vision: bundled copy first (works offline), CDNs as fallback */
let FaceLandmarker, ImageSegmenter, FilesetResolver;
const LOCAL = location.protocol !== "file:";
const MP_VER = "0.10.14";
for (const src of [
  ...(LOCAL ? ["./vendor/vision_bundle.mjs"] : []),
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`,
  `https://unpkg.com/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`,
]) {
  try { ({ FaceLandmarker, ImageSegmenter, FilesetResolver } = await import(src)); break; }
  catch (e) { console.warn("MediaPipe import failed from", src, e); }
}
const WASM_URLS = [
  ...(LOCAL ? [new URL("./vendor/wasm", location.href).href] : []),
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/wasm`,
  `https://unpkg.com/@mediapipe/tasks-vision@${MP_VER}/wasm`,
];
const FACE_MODEL_URLS = ["./models/face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"];
const SEG_MODEL_URLS = ["./models/selfie_multiclass_256x256.tflite",
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"];

/* ---------------- DOM, settings ---------------- */
const $ = id => document.getElementById(id);
const out = $("out"), ovl = $("ovl"), octx = ovl.getContext("2d"), vp = $("viewport"), video = $("video");
const statusEl = $("status"), fpsEl = $("fps");
const setStatus = (t, cls = "") => { statusEl.textContent = t; statusEl.className = "pill " + cls; };
const S = { shadow: 0.5, refl: 1, bright: 1, match: 1, dens: 1, occlude: true, split: false, debug: false, keyBg: true, tol: 40, see: 0.35, showOrig: false };
const FIT_DEFAULT = { size: 1, y: 0, x: 0, z: 0, tilt: 6, roll: 0 };
const FIT_KEYS = Object.keys(FIT_DEFAULT);
const FOV_TRACK = 63 * Math.PI / 180;  // vertical field of view the face tracker assumes for its rotation
const FOV_LIVE = 66 * Math.PI / 180, FOV_PHOTO = 34 * Math.PI / 180;   // assumed along the long side: webcam / portrait lens
const HEAD_W = 14.5;                   // cm between the sides of the face; fixes the depth scale
const AVG_HEAD = { ipd: 63, lvl: 0, px: 0, py: 3, pz: -13, brow: 3, ex: 73, ey: -5, ez: -75, ty: 10 };   // mm, relative to the nose bridge
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* ---------------- Renderer ----------------
   World = camera space in cm seen through a perspective camera with the tracker's field of view, so the glasses get
   the same perspective as the face. Everything is drawn into an off-screen target (picture, invisible face shape,
   shadow, glasses); a last pass softens what was added to the sharpness of the picture and adds its grain. */
const renderer = new THREE.WebGLRenderer({ canvas: out, antialias: false, alpha: false, preserveDrawingBuffer: true, powerPreference: "high-performance" });
renderer.setPixelRatio(1); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(63, 1, 4, 600);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
let rt = null;
const hairTex = new THREE.DataTexture(new Uint8Array([0]), 1, 1, THREE.RedFormat);
hairTex.minFilter = hairTex.magFilter = THREE.LinearFilter; hairTex.needsUpdate = true;
const U = { uLo: { value: new THREE.Vector3(0, 0, 0) }, uHi: { value: new THREE.Vector3(1, 1, 1) }, uHair: { value: hairTex }, uRes: { value: new THREE.Vector2(1, 1) }, uReflK: { value: 1 } };
/* All glasses materials: write display values (the target is not colour managed) squeezed into the picture's own
   black and white levels. Temples also fade out behind the ear and under hair that covers the ear. */
function decorate(mat) {
  if (mat.isShaderMaterial || mat.userData.done) return mat;
  mat.userData.done = true; const temple = !!mat.userData.temple, add = !!mat.userData.additive;
  mat.userData.hairK = { value: 0 }; mat.userData.cut = { value: 1 };
  mat.customProgramCacheKey = () => "g" + +temple + +add;   // the injected code differs, so the compiled program must not be shared
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, U, { uHairK: mat.userData.hairK, uCut: mat.userData.cut });
    sh.vertexShader = "attribute float aT; varying float vT;\n" + sh.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n vT = aT;");
    sh.fragmentShader = "uniform vec3 uLo; uniform vec3 uHi; uniform sampler2D uHair; uniform vec2 uRes; uniform float uHairK; uniform float uCut; uniform float uReflK; varying float vT;\n" +
      sh.fragmentShader.replace("#include <dithering_fragment>", "#include <dithering_fragment>\n vec3 enc = pow(clamp(gl_FragColor.rgb, 0., 1.), vec3(1. / 2.2));\n" +
        (add ? " gl_FragColor.rgb = enc * (uHi - uLo) * uReflK;\n" : " gl_FragColor.rgb = uLo + enc * (uHi - uLo);\n") +
        (temple ? " float hair = texture2D(uHair, vec2(gl_FragCoord.x / uRes.x, 1. - gl_FragCoord.y / uRes.y)).r;\n gl_FragColor.a *= (1. - smoothstep(uCut - .05, uCut + .02, vT)) * (1. - uHairK * smoothstep(.3, .6, hair) * smoothstep(.1, .28, vT));\n" : ""));
  };
  return mat;
}
// the tragus landmark's height is noisy (it follows the estimated nod), so only part of it is trusted
// one height for both ears (a head is symmetric; a one-sided reading would tilt one arm into the air)
const earY = m => m.ty + EAR_UP;
const quad = new THREE.PlaneGeometry(2, 2);
const bgMat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, uniforms: { tBg: { value: null } },
  vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: "uniform sampler2D tBg; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(tBg, vUv).rgb, 1.); }" });
const bgMesh = new THREE.Mesh(quad, bgMat); bgMesh.frustumCulled = false; bgMesh.renderOrder = -10; scene.add(bgMesh);
const compMat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false,
  uniforms: { tBg: { value: null }, tA: { value: null }, uPx: { value: new THREE.Vector2() }, uSigma: { value: 0.5 }, uGrain: { value: 0 }, uSeed: { value: 0 }, uSplit: { value: -1 }, uSplitDir: { value: 1 }, uMotion: { value: new THREE.Vector2() } },
  vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }",
  fragmentShader: `uniform sampler2D tBg, tA; uniform vec2 uPx, uMotion; uniform float uSigma, uGrain, uSeed, uSplit, uSplitDir; varying vec2 vUv;
    float rnd(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    void main(){
      vec3 bg = texture2D(tBg, vUv).rgb;
      if (uSplit >= 0. && (vUv.x - uSplit) * uSplitDir < 0.) { gl_FragColor = vec4(bg, 1.); return; }
      vec3 d = vec3(0.); float ws = 0.;
      for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        float w = (i == 0 ? 2. : 1.) * (j == 0 ? 2. : 1.), k = float((i + 1) * 3 + j + 1);
        vec2 o = (vec2(float(i), float(j)) * uSigma * 1.1 + uMotion * ((mod(k * 2., 9.) - 4.) / 8.)) * uPx;
        d += w * (texture2D(tA, vUv + o).rgb - texture2D(tBg, vUv + o).rgb); ws += w;
      }
      d /= ws;
      float m = smoothstep(.015, .12, max(abs(d.r), max(abs(d.g), abs(d.b))));
      vec2 p = floor(vUv / uPx) + uSeed; float n = rnd(p) + rnd(p + 17.) - 1.;
      vec3 g = (vec3(n) + (vec3(rnd(p + 3.), rnd(p + 5.), rnd(p + 7.)) - .5) * .5) * uGrain * m;
      gl_FragColor = vec4(bg + d + g, 1.);
    }` });
const compScene = new THREE.Scene(), compCam = new THREE.Camera(); { const m = new THREE.Mesh(quad, compMat); m.frustumCulled = false; compScene.add(m); }

/* lights */
const hemi = new THREE.HemisphereLight(0xffffff, 0x8a8078, 1), sun = new THREE.DirectionalLight(0xffffff, 1);
sun.castShadow = true; sun.shadow.mapSize.set(512, 512); sun.shadow.radius = 4; sun.shadow.bias = -0.002;
Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 11, bottom: -11, near: 20, far: 120 }); sun.shadow.camera.updateProjectionMatrix();
scene.add(hemi, sun, sun.target);

/* ---------------- Face shape: hides what is behind the face, catches the shadow ---------------- */
const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const NV = 478 + OVAL.length, facePos = new Float32Array(NV * 3), faceGeo = new THREE.BufferGeometry();
faceGeo.setAttribute("position", new THREE.BufferAttribute(facePos, 3));
{ const n = new Float32Array(NV * 3); for (let i = 2; i < n.length; i += 3) n[i] = 1; faceGeo.setAttribute("normal", new THREE.BufferAttribute(n, 3)); }   // the shadow shader needs some normal
const shGeo = new THREE.BufferGeometry(); shGeo.setAttribute("position", faceGeo.attributes.position); shGeo.setAttribute("normal", faceGeo.attributes.normal);
{ const adj = Array.from({ length: 478 }, () => new Set()), idx = [];
  for (const c of (FaceLandmarker?.FACE_LANDMARKS_TESSELATION || [])) { adj[c.start].add(c.end); adj[c.end].add(c.start); }
  for (let a = 0; a < 478; a++) for (const b of adj[a]) if (b > a) for (const c of adj[b]) if (c > b && adj[a].has(c)) idx.push(a, b, c);
  shGeo.setIndex(idx.slice());
  for (let i = 0; i < OVAL.length; i++) { const a = OVAL[i], b = OVAL[(i + 1) % OVAL.length], c = 478 + i, d = 478 + (i + 1) % OVAL.length; idx.push(a, b, d, a, d, c); }
  faceGeo.setIndex(idx); }
const faceOcc = new THREE.Mesh(faceGeo, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide })); faceOcc.renderOrder = -5; faceOcc.frustumCulled = false;
const shadowMat = new THREE.ShadowMaterial({ color: 0x24120a, opacity: 0.4, side: THREE.DoubleSide, depthWrite: false });
const faceSh = new THREE.Mesh(shGeo, shadowMat); faceSh.receiveShadow = true; faceSh.renderOrder = -4; faceSh.frustumCulled = false;
const headG = new THREE.Group(), fitG = new THREE.Group(); headG.add(fitG); scene.add(faceOcc, faceSh, headG);

/* ---------------- Glasses ---------------- */
const items = (await Promise.all(MODELS.map(sp => loadModel(sp).then(G => ({ name: sp.name, model: sp, fit: { ...FIT_DEFAULT }, G }), e => { console.warn("model failed", sp.file, e); return null; })))).filter(Boolean);
if (!items.length) { $("status").textContent = "Could not load the glasses models"; throw new Error("no glasses models"); }
let cur = items[0];
function adopt(G) {
  const main = G.model ? [] : [G.mats.frame];
  for (const T of G.temples) for (const m of G.model ? [] : [T.arm, T.sleeve, T.tail]) if (m) {
    const isMain = m.material === G.mats.temple && G.style?.templeMat !== "brow";
    m.material = m.material.clone(); m.material.userData.temple = true; m.material.userData.done = false; T.mats = (T.mats || []).concat(m.material); if (isMain) main.push(m.material);
  }
  G.main = main; G.root.traverse(o => { if (o.isMesh) decorate(o.material); });
  return G;
}
function ensure(it) { if (it.G && !it.G.main) adopt(it.G); return it.G; }
const TH = 352, thumbRT = new THREE.WebGLRenderTarget(TH, TH, { samples: 4 }), thumbScene = new THREE.Scene(), thumbCam = new THREE.OrthographicCamera(-76, 76, 76, -76, 1, 1000);
thumbScene.environment = scene.environment; thumbScene.add(new THREE.HemisphereLight(0xffffff, 0x999999, 2.2));
{ const d = new THREE.DirectionalLight(0xffffff, 2.5); d.position.set(60, 120, 200); thumbScene.add(d); }
const thumbPx = new Uint8Array(TH * TH * 4);
function thumb(it, cv) {
  const G = ensure(it), parent = G.root.parent; thumbScene.add(G.root);
  for (const T of G.temples) aimTemple(T, new THREE.Vector3(G.hinge.x * T.side, G.hinge.y, G.hinge.z), new THREE.Vector3((G.hinge.x + 4) * T.side, G.hinge.y - 6, G.hinge.z - 95));
  U.uLo.value.set(0, 0, 0); U.uHi.value.set(1, 1, 1); G.temples.forEach(T => T.mats.forEach(m => m.userData.hairK.value = 0));
  thumbCam.position.set(70, 34, 260); thumbCam.lookAt(0, -2, -22);
  const sh = renderer.shadowMap.enabled; renderer.shadowMap.enabled = false;
  renderer.setRenderTarget(thumbRT); renderer.setClearColor(0xe4e1dc, 1); renderer.clear(); renderer.render(thumbScene, thumbCam);
  renderer.readRenderTargetPixels(thumbRT, 0, 0, TH, TH, thumbPx); renderer.setRenderTarget(null); renderer.shadowMap.enabled = sh;
  thumbScene.remove(G.root); if (parent) parent.add(G.root);
  const img = new ImageData(TH, TH);
  for (let y = 0; y < TH; y++) img.data.set(thumbPx.subarray((TH - 1 - y) * TH * 4, (TH - y) * TH * 4), y * TH * 4);
  const t = document.createElement("canvas"); t.width = t.height = TH; t.getContext("2d").putImageData(img, 0, 0);
  cv.getContext("2d").drawImage(t, 0, 0, cv.width, cv.height);
}
const sw = $("swatches");
function renderSwatches() {
  sw.innerHTML = "";
  for (const it of items) {
    const el = document.createElement("div"); el.className = "sw" + (it === cur ? " active" : "");
    const cv = document.createElement("canvas"); cv.width = cv.height = 352; thumb(it, cv);
    const sp = document.createElement("span"); sp.textContent = it.name;
    el.append(cv, sp); el.onclick = () => select(it); asButton(el); it.el = el; sw.append(el);
  }
}
function select(it) {
  cur = it; ensure(it);
  sw.querySelectorAll(".sw").forEach(e => e.classList.remove("active")); it.el?.classList.add("active");
  $("customBox").style.display = it.custom ? "" : "none"; $("colorRow").style.display = it.custom || it.model ? "none" : ""; $("lensRow").style.display = it.custom ? "none" : "";
  $("dens").disabled = $("refl").disabled = !!it.custom;   // an uploaded picture has no separate lens material
  if (!it.custom) { $("color").value = it.G.color; $("lens").value = it.G.lensId; }
  syncFitUI(); requestStill();
}
for (const [k, L] of Object.entries(LENSES)) { const o = document.createElement("option"); o.value = k; o.textContent = L.name; $("lens").append(o); }
$("lens").addEventListener("change", e => { if (cur.custom) return; setLens(cur.G, e.target.value); thumb(cur, cur.el.querySelector("canvas")); requestStill(); });
$("color").addEventListener("input", e => {
  if (cur.custom) return; const G = cur.G; G.color = e.target.value;
  for (const m of G.main) { if (m.userData.tintable) { const c = new THREE.Color(G.color), b = new THREE.Color("#8a5a2b"); m.color.setRGB(Math.min(1.6, c.r / b.r), Math.min(1.6, c.g / b.g), Math.min(1.6, c.b / b.b)); } else m.color.set(G.color); }
  thumb(cur, cur.el.querySelector("canvas")); requestStill();
});

/* ---------------- Controls ---------------- */
const mm = v => (v > 0 ? "+" : "") + v.toFixed(1) + " mm", pct = v => Math.round(v * 100) + "%", dg = v => v.toFixed(1) + "°";
const FMT = { size: v => v.toFixed(2) + "×", y: mm, x: mm, z: mm, tilt: dg, roll: dg, shadow: pct, refl: pct, bright: pct, match: pct, dens: pct, tol: v => String(v), see: pct };
function syncFitUI() { for (const k of FIT_KEYS) { $(k).value = cur.fit[k]; $("v_" + k).textContent = FMT[k](+cur.fit[k]); } }
for (const k of FIT_KEYS) $(k).addEventListener("input", e => { cur.fit[k] = +e.target.value; $("v_" + k).textContent = FMT[k](cur.fit[k]); requestStill(); });
for (const k of ["shadow", "refl", "bright", "match", "dens", "tol", "see"]) {
  const el = $(k); $("v_" + k).textContent = FMT[k](+el.value);
  el.addEventListener("input", () => { S[k] = +el.value; $("v_" + k).textContent = FMT[k](S[k]); if ((k === "tol" || k === "see") && window.__recut) window.__recut(); requestStill(); });
}
document.querySelectorAll(".ctl, .toggle").forEach(c => { const i = c.querySelector("input, select"); if (i && !i.labels.length) i.setAttribute("aria-label", (c.querySelector("label") || c).firstChild.textContent.trim()); });
for (const k of ["occlude", "split", "debug", "keyBg"]) $(k).addEventListener("change", e => { S[k] = e.target.checked; if (k === "keyBg" && window.__recut) window.__recut(); requestStill(); });
$("resetBtn").onclick = () => { cur.fit = { ...FIT_DEFAULT, ...(cur.base || {}) }; syncFitUI(); requestStill(); };
const cmp = $("cmpBtn"), setOrig = v => { S.showOrig = v; requestStill(); };
cmp.addEventListener("pointerdown", () => setOrig(true));
for (const ev of ["pointerup", "pointerleave", "pointercancel", "blur"]) cmp.addEventListener(ev, () => setOrig(false));
cmp.addEventListener("keydown", e => { if (e.key === " " || e.key === "Enter") setOrig(true); }); cmp.addEventListener("keyup", () => setOrig(false));
// keyboard: labels that open a file picker and the frame swatches act like buttons
const asButton = el => { el.tabIndex = 0; el.setAttribute("role", "button"); el.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.click(); } }); };
document.querySelectorAll("label[for]").forEach(asButton);

/* ---------------- Smoothing ---------------- */
class OneEuro {
  constructor(minCutoff = 1.2, beta = 0.04, dCutoff = 1) { Object.assign(this, { minCutoff, beta, dCutoff, x: null, dx: 0, t: null }); }
  static a(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
  f(v, t) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max(1e-3, (t - this.t) / 1000); this.t = t;
    const dx = (v - this.x) / dt; this.dx += OneEuro.a(this.dCutoff, dt) * (dx - this.dx);
    this.x += OneEuro.a(this.minCutoff + this.beta * Math.abs(this.dx), dt) * (v - this.x);
    return this.x;
  }
  reset() { this.x = null; this.dx = 0; }
}
const filt = { u: new OneEuro(1.5, 1), v: new OneEuro(1.5, 1), w: new OneEuro(0.6, 0.05), z: new OneEuro(1, 0.6),
  q0: new OneEuro(1.5, 30), q1: new OneEuro(1.5, 30), q2: new OneEuro(1.5, 30), q3: new OneEuro(1.5, 30) };   // high beta: almost no smoothing once the head moves, so a fast shake does not trail
let lastQ = null, slow = null, lastUV = null;
const earS = [null, null];   // each arm's ear point and cut-off depth, smoothed (live)
const resetFilters = () => { Object.values(filt).forEach(f => f.reset()); lastQ = null; slow = null; lastUV = null; earS[0] = earS[1] = null; };

/* ---------------- Head pose ----------------
   Landmarks are un-projected into camera space (cm): depth from the face width, relative depth from the tracker.
   Rotation comes from the tracker's face matrix. Returns the head frame at the nose bridge and, in the head's own
   millimetres, where the pupils, brows and ears are. */
const P = new Float32Array(478 * 3), _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _m4 = new THREE.Matrix4(), _v = new THREE.Vector3(), _v2 = new THREE.Vector3();
function computePose(lm, mat, W, H, t, live) {
  const f = Math.max(W, H) / 2 / Math.tan((live ? FOV_LIVE : FOV_PHOTO) / 2);
  let hw = Math.hypot((lm[454].x - lm[234].x) * W, (lm[454].y - lm[234].y) * H, (lm[454].z - lm[234].z) * W);
  if (live) hw = filt.w.f(hw, t);
  // the ears are further from the camera than the face, so they look closer together than they are: solve for the distance
  let D0 = f * HEAD_W / hw; const un = (x, y, z, o, i) => { const d = D0 + z * W * D0 / f; o[i] = (x * W - W / 2) * d / f; o[i + 1] = (H / 2 - y * H) * d / f; o[i + 2] = -d; };
  for (let k = 0; k < 3; k++) { const A = [0, 0, 0], B = [0, 0, 0]; un(lm[234].x, lm[234].y, lm[234].z, A, 0); un(lm[454].x, lm[454].y, lm[454].z, B, 0); D0 *= HEAD_W / Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]); }
  // turned heads squash the far cheek, so there the tracker's own fitted head distance is the steadier measure
  if (mat) { let dm = -mat.data[14] * f / (H / 2 / Math.tan(FOV_TRACK / 2)) / 1.12; if (live) dm = filt.z.f(dm, t); D0 = dm; }
  for (let i = 0; i < 478; i++) un(lm[i].x, lm[i].y, lm[i].z, P, i * 3);
  // rotation
  let X, Y, Z;
  if (mat) { const m = mat.data; X = new THREE.Vector3(m[0], m[1], m[2]).normalize(); Y = new THREE.Vector3(m[4], m[5], m[6]).normalize(); Z = new THREE.Vector3(m[8], m[9], m[10]).normalize(); }
  else { const pt = i => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]); X = pt(454).sub(pt(234)).normalize(); Y = pt(10).sub(pt(152)); Y.addScaledVector(X, -Y.dot(X)).normalize(); Z = new THREE.Vector3().crossVectors(X, Y); }
  _q.setFromRotationMatrix(_m4.makeBasis(X, Y, Z));
  if (mat) {   // the tracker's rotation is relative to its own camera; turn it by the difference in viewing direction
    const dx = (lm[168].x - 0.5) * W, dy = (0.5 - lm[168].y) * H;
    _q.premultiply(_q2.setFromUnitVectors(_v.set(dx, dy, -H / 2 / Math.tan(FOV_TRACK / 2)).normalize(), _v2.set(dx, dy, -f).normalize()));
    X.set(1, 0, 0).applyQuaternion(_q); Z.set(0, 0, 1).applyQuaternion(_q);
  }
  let q = _q.toArray();
  let u = lm[168].x, v = lm[168].y, z = lm[168].z;
  if (live) {
    if (lastQ && q[0] * lastQ[0] + q[1] * lastQ[1] + q[2] * lastQ[2] + q[3] * lastQ[3] < 0) q = q.map(x => -x);
    q = q.map((x, i) => filt["q" + i].f(x, t)); const l = Math.hypot(...q) || 1; q = q.map(x => x / l); lastQ = q;
    u = filt.u.f(u * W, t) / W; v = filt.v.f(v * H, t) / H; 
  }
  const O = [0, 0, 0]; un(u, v, z, O, 0);
  const quat = new THREE.Quaternion().fromArray(q), inv = quat.clone().invert();
  const loc = i => _v.set(P[i * 3] - O[0], P[i * 3 + 1] - O[1], P[i * 3 + 2] - O[2]).applyQuaternion(inv).multiplyScalar(10).clone();
  const p1 = loc(468), p2 = loc(473), e1 = loc(234), e2 = loc(454), eL = e1.x > e2.x ? e1 : e2, eR = e1.x > e2.x ? e2 : e1;
  let brow = -99; for (const i of [9, 66, 105, 107, 296, 334, 336, 55, 285, 8]) { const b = loc(i); brow = Math.max(brow, b.z + b.x * b.x / 350); }
  // where the temple meets the top of the ear, read on each side from the face outline just in front of it
  const t1 = loc(127).add(loc(162)).multiplyScalar(0.5), t2 = loc(356).add(loc(389)).multiplyScalar(0.5), tL = t1.x > t2.x ? t1 : t2, tR = t1.x > t2.x ? t2 : t1;
  // the side of the face turned to the camera is measured better
  const zx = _v2.set(1, 0, 0).applyQuaternion(quat).z, wL = clamp(0.5 + 2.5 * zx, 0.08, 0.92), wR = 1 - wL;
  const m = { ipd: p1.distanceTo(p2), lvl: clamp(Math.atan2((p1.y - p2.y) * Math.sign(p1.x - p2.x), Math.abs(p1.x - p2.x)), -0.07, 0.07), px: (p1.x + p2.x) / 2, py: (p1.y + p2.y) / 2, pz: (p1.z + p2.z) / 2, brow,
    ex: Math.abs(eL.x) * wL + Math.abs(eR.x) * wR, ey: eL.y * wL + eR.y * wR, ez: eL.z * wL + eR.z * wR, ty: tL.y * wL + tR.y * wR };
  // the tracked mesh flattens when the head turns far, so its measurements are trusted less and an average head (or what was seen frontally) more
  const far = clamp((Math.abs(Math.atan2(Z.x, Z.z)) - 0.4) / 0.3, 0, 1); for (const k in m) m[k] += (AVG_HEAD[k] - m[k]) * far;
  if (live) { if (!slow) slow = { ...m }; else for (const k in m) slow[k] += (m[k] - slow[k]) * 0.12 * (1 - far); }
  const fit = live ? { ...slow } : m;
  const yaw = Math.atan2(Z.x, Z.z), pitch = Math.asin(clamp(-Z.y, -1, 1)), roll = Math.atan2(X.y, X.x);
  let motion = [0, 0]; if (live) { if (lastUV) motion = [(u - lastUV[0]) * W, (v - lastUV[1]) * H]; lastUV = [u, v]; }
  return { O, quat, fit, D0, f, hw, yaw, pitch, roll, zx, lm, motion, raw: m, dm: mat ? -mat.data[14] * f / (H / 2 / Math.tan(FOV_TRACK / 2)) : 0 };
}
/* project a point given in the head's millimetres to picture pixels */
function project(pose, x, y, z, W, H) {
  _v.set(x, y, z).multiplyScalar(0.1).applyQuaternion(pose.quat); const X = _v.x + pose.O[0], Y = _v.y + pose.O[1], d = -(_v.z + pose.O[2]);
  return [X / d * pose.f + W / 2, H / 2 - Y / d * pose.f];
}

/* ---------------- Reading the picture: light, levels, sharpness, grain ---------------- */
const look = { exp: 1, tint: [1, 1, 1], side: 0, lo: [0, 0, 0], hi: [1, 1, 1], sigma: 0.6, grain: 0.01, n: 0 };
const anCv = document.createElement("canvas"); anCv.width = anCv.height = 64; const anCtx = anCv.getContext("2d", { willReadFrequently: true });
const cropCv = document.createElement("canvas"); const cropCtx = cropCv.getContext("2d", { willReadFrequently: true });
const lin = v => Math.pow(v, 2.2);
function analyse(src, lm, W, H, pose, smooth) {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0; for (const i of OVAL) { x0 = Math.min(x0, lm[i].x); x1 = Math.max(x1, lm[i].x); y0 = Math.min(y0, lm[i].y); y1 = Math.max(y1, lm[i].y); }
  x0 = clamp(x0, 0, 1); x1 = clamp(x1, 0, 1); y0 = clamp(y0, 0, 1); y1 = clamp(y1, 0, 1); if (x1 - x0 < 0.02 || y1 - y0 < 0.02) return;
  anCtx.drawImage(src, x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H, 0, 0, 64, 64);
  const d = anCtx.getImageData(0, 0, 64, 64).data;
  const at = i => { const x = clamp(Math.round((lm[i].x - x0) / (x1 - x0) * 63), 1, 62), y = clamp(Math.round((lm[i].y - y0) / (y1 - y0) * 63), 1, 62); let r = 0, g = 0, b = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const k = ((y + dy) * 64 + x + dx) * 4; r += d[k]; g += d[k + 1]; b += d[k + 2]; } return [r / 2295, g / 2295, b / 2295]; };
  const avg = ids => { const s = [0, 0, 0]; for (const i of ids) { const c = at(i); s[0] += c[0] / ids.length; s[1] += c[1] / ids.length; s[2] += c[2] / ids.length; } return s; };
  const lum = c => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
  const a = avg([50, 205, 187, 117]), b = avg([280, 425, 411, 346]), skin = avg([50, 280, 151, 9, 199, 205, 425, 6]);
  const la = lum(a), lb = lum(b), mx = Math.max(skin[0], skin[1], skin[2], 1e-3);
  const ch = [[], [], []]; for (let i = 0; i < d.length; i += 4) { ch[0].push(d[i]); ch[1].push(d[i + 1]); ch[2].push(d[i + 2]); }
  ch.forEach(c => c.sort((p, q) => p - q));
  const n = { exp: clamp(lin(lum(skin)) / 0.3, 0.25, 2.2), tint: skin.map(v => 0.5 + 0.5 * v / mx), side: clamp((lb - la) / Math.max(0.05, la + lb) * 2.2, -1, 1),
    lo: ch.map(c => c[40] / 255), hi: ch.map(c => Math.max(c[4075] / 255, 0.5)) };
  // sharpness: steepest edges round the eye nearer the camera, against the contrast there
  const eye = pose.zx > 0 ? [362, 263] : [33, 133], ew = Math.hypot((lm[eye[0]].x - lm[eye[1]].x) * W, (lm[eye[0]].y - lm[eye[1]].y) * H);
  const cw = Math.round(clamp(ew * 1.5, 24, 220)), chh = Math.round(clamp(ew * 0.9, 16, 130)), cx = (lm[eye[0]].x + lm[eye[1]].x) / 2 * W, cy = (lm[eye[0]].y + lm[eye[1]].y) / 2 * H;
  const grab = (x, y, w, h) => { cropCv.width = w; cropCv.height = h; cropCtx.drawImage(src, Math.round(x - w / 2), Math.round(y - h / 2), w, h, 0, 0, w, h); const p = cropCtx.getImageData(0, 0, w, h).data, L = new Float32Array(w * h); for (let i = 0; i < w * h; i++) L[i] = 0.3 * p[i * 4] + 0.59 * p[i * 4 + 1] + 0.11 * p[i * 4 + 2]; return L; };
  { const L = grab(cx, cy, cw, chh), g = [];
    for (let y = 1; y < chh - 1; y++) for (let x = 1; x < cw - 1; x++) { const i = y * cw + x; g.push(Math.hypot(L[i + 1] - L[i - 1], L[i + cw] - L[i - cw]) / 2); }
    g.sort((p, q) => p - q); const s = Array.from(L).sort((p, q) => p - q), C = s[Math.floor(s.length * 0.97)] - s[Math.floor(s.length * 0.03)];
    n.sigma = clamp(C / (2.5 * Math.max(1, g[Math.floor(g.length * 0.995)])) * 0.75, 0.3, 4); }
  // grain: what is left of smooth cheek skin after taking out its local average
  { const ck = pose.zx > 0 ? 280 : 50, w = Math.round(clamp(ew * 0.5, 12, 40)), L = grab(lm[ck].x * W, lm[ck].y * H, w, w), r = [];
    for (let y = 1; y < w - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; r.push(Math.abs(L[i] - (L[i - 1] + L[i + 1] + L[i - w] + L[i + w]) / 4)); }
    r.sort((p, q) => p - q); n.grain = clamp(r[r.length >> 1] * 1.4826 / 1.118 / 255, 0, 0.06); }
  const k = smooth && look.n ? 0.2 : 1; look.n++;
  for (const key of ["exp", "side", "sigma", "grain"]) look[key] += (n[key] - look[key]) * k;
  for (const key of ["tint", "lo", "hi"]) for (let i = 0; i < 3; i++) look[key][i] += (n[key][i] - look[key][i]) * k;
}

/* ---------------- Hair mask ---------------- */
let hairBuf = null, hairOn = false, seg = null;
function setHair(s) {
  seg = s; hairOn = !!s; if (!s) return;
  const n = s.w * s.h; if (!hairBuf || hairBuf.length !== n) { hairBuf = new Uint8Array(n); hairTex.dispose(); hairTex.image = { data: hairBuf, width: s.w, height: s.h }; }
  for (let i = 0; i < n; i++) hairBuf[i] = s.hair[i] * 255; hairTex.needsUpdate = true;
}
function hairAt(px, py, W, H) {
  if (!seg) return 0; let s = 0, n = 0;
  for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const x = Math.round(px / W * seg.w) + dx, y = Math.round(py / H * seg.h) + dy; if (x < 0 || y < 0 || x >= seg.w || y >= seg.h) continue; s += seg.hair[y * seg.w + x]; n++; }
  return n ? s / n : 0;
}

/* ---------------- Render ---------------- */
let bgTex = null, bgKey = "";
const earCov = [0, 0];
function clearView() { renderer.setRenderTarget(null); renderer.setClearColor(0x08080a, 1); renderer.clear(); octx.clearRect(0, 0, ovl.width, ovl.height); }
function render(source, W, H, pose, live) {
  if (!rt || rt.width !== W || rt.height !== H) {
    renderer.setSize(W, H, false); rt?.dispose(); rt = new THREE.WebGLRenderTarget(W, H, { samples: 4 });
    U.uRes.value.set(W, H); compMat.uniforms.uPx.value.set(1 / W, 1 / H);
  }
  if (ovl.width !== W || ovl.height !== H) { ovl.width = W; ovl.height = H; }
  const key = W + "x" + H;
  if (!bgTex || bgKey !== key) { bgTex?.dispose(); bgTex = new THREE.Texture(source); bgTex.generateMipmaps = false; bgTex.minFilter = bgTex.magFilter = THREE.LinearFilter; bgKey = key; }
  bgTex.image = source; bgTex.needsUpdate = true; bgMat.uniforms.tBg.value = bgTex;
  octx.clearRect(0, 0, W, H);
  const G = cur.G, on = !!pose && !S.showOrig && !!G;
  if (pose) { cam.aspect = W / H; cam.fov = 2 * Math.atan(H / 2 / pose.f) * 180 / Math.PI; cam.updateProjectionMatrix(); }
  headG.visible = on; faceOcc.visible = on && S.occlude; faceSh.visible = on && S.shadow > 0;
  if (on) {
    const F = cur.fit, m = pose.fit, depth = G.depth;
    facePos.set(P);
    for (let i = 0; i < OVAL.length; i++) {   // side of the head: straight back from the edge of the face
      const j = OVAL[i] * 3; _v2.set(1, 0, 0).applyQuaternion(pose.quat);
      const lat = (P[j] - pose.O[0]) * _v2.x + (P[j + 1] - pose.O[1]) * _v2.y + (P[j + 2] - pose.O[2]) * _v2.z;
      _v.set(-Math.sign(lat) * Math.min(Math.abs(lat), SKIRT_IN), 0, -9).applyQuaternion(pose.quat);
      facePos[(478 + i) * 3] = P[j] + _v.x; facePos[(478 + i) * 3 + 1] = P[j + 1] + _v.y; facePos[(478 + i) * 3 + 2] = P[j + 2] + _v.z;
    }
    faceGeo.attributes.position.needsUpdate = true;
    headG.position.fromArray(pose.O); headG.quaternion.copy(pose.quat); headG.scale.setScalar(0.1);
    if (G.root.parent !== fitG) { fitG.clear(); fitG.add(G.root); }
    fitG.position.set(m.px + F.x, m.py - 5.5 + (cur.yOff || G.yOff || 0) + F.y, Math.max(1.5, m.brow) + depth + F.z);
    fitG.rotation.set(F.tilt * Math.PI / 180, 0, m.lvl - F.roll * Math.PI / 180); fitG.scale.setScalar(F.size);
    headG.updateMatrixWorld(true);
    for (const T of G.temples) {
      // the arm runs along the temple to the top of the ear root
      const near = clamp((_v2.set(T.side, 0, 0).applyQuaternion(pose.quat).z - 0.1) / 0.35, 0, 1);
      // live: the ear point is followed as a whole, so a quick turn cannot pair a stale ear reading with the new angle
      const i = T.side > 0 ? 0 : 1, e = live ? pose.raw : m, to = [e.ex + EAR_OUT, earY(e) - EAR_DROP * near, e.ez + EAR_BACK - EAR_FAR * near, e.ez + EAR_CUT + (EAR_SIDE + EAR_FAR) * near];
      if (live) { const s = earS[i] || (earS[i] = to.slice()); for (let k = 0; k < 4; k++) to[k] = s[k] += (to[k] - s[k]) * 0.2; }
      _v.set(T.side * to[0], to[1], to[2]); headG.localToWorld(_v); G.root.worldToLocal(_v);
      aimTemple(T, _v2.set(G.hinge.x * T.side, G.hinge.y, G.hinge.z), _v);
      // the arm goes out of sight where it passes behind the top of the ear
      const hz = headG.worldToLocal(G.root.localToWorld(_v2.set(G.hinge.x * T.side, G.hinge.y, G.hinge.z))).z,
        f = (hz - to[3]) / (hz - to[2]),
        cut = T.model ? f * _v2.set(G.hinge.x * T.side, G.hinge.y, G.hinge.z).distanceTo(_v) / (T.L0 * T.pivot.scale.z) : f;
      T.mats.forEach(mt => mt.userData.cut.value = S.occlude ? cut : 9);
      // hair that covers the ear also covers the arm
      const hp = project(pose, T.side * (m.ex + 2), m.ey - 8, m.ez - 20, W, H), cov = hairOn && S.occlude ? clamp((hairAt(hp[0], hp[1], W, H) - 0.3) / 0.3, 0, 1) : 0;
      earCov[i] = live ? earCov[i] + (cov - earCov[i]) * 0.3 : cov;
      T.mats.forEach(mt => mt.userData.hairK.value = earCov[i]);
    }
    // light
    const e = look.exp * S.bright, dir = Math.abs(look.side);
    hemi.intensity = Math.PI * e * (0.8 - 0.25 * dir); sun.intensity = Math.PI * e * (0.25 + 0.4 * dir);
    hemi.color.setRGB(...look.tint); sun.color.setRGB(...look.tint);
    _v.set(look.side * 0.3, 0.22, 1).normalize(); sun.target.position.fromArray(pose.O); sun.position.fromArray(pose.O).addScaledVector(_v, 60);
    G.root.traverse(o => { if (o.isMesh && o.material.isMeshStandardMaterial) o.material.envMapIntensity = o.material.userData.additive ? e * (o.material.userData.refl ?? 1) : e * (o.material.metalness > 0.5 ? 0.9 : 0.06); });
    U.uReflK.value = S.refl * 0.4; if (G.lensTint) G.lensTint.uniforms.uDensity.value = S.dens;
    shadowMat.opacity = clamp(S.shadow * (0.3 + 0.25 * dir), 0, 0.9);
    const k = S.match; U.uLo.value.set(...look.lo.map(v => v * Math.min(1, k))); U.uHi.value.set(...look.hi.map(v => 1 - (1 - v) * Math.min(1, k)));
    compMat.uniforms.uSigma.value = look.sigma * k; compMat.uniforms.uGrain.value = look.grain * 2 * k; compMat.uniforms.uSeed.value = live ? (compMat.uniforms.uSeed.value + 13.7) % 997 : 0;
    compMat.uniforms.uMotion.value.set(clamp(pose.motion[0] * 0.5 * k, -24, 24), clamp(-pose.motion[1] * 0.5 * k, -24, 24));
  }
  renderer.setRenderTarget(rt); renderer.render(scene, cam); renderer.setRenderTarget(null);
  compMat.uniforms.tBg.value = bgTex; compMat.uniforms.tA.value = rt.texture;
  compMat.uniforms.uSplit.value = S.split ? 0.5 : -1; compMat.uniforms.uSplitDir.value = mirrored ? -1 : 1;
  renderer.render(compScene, compCam);
  $("splitLine").style.display = $("tagA").style.display = $("tagB").style.display = S.split ? "block" : "none";
  if (pose && S.debug) drawDebug(pose, W, H);
  window.__state = { box: pose && OVAL.reduce((b, i) => [Math.min(b[0], pose.lm[i].x * W), Math.min(b[1], pose.lm[i].y * H), Math.max(b[2], pose.lm[i].x * W), Math.max(b[3], pose.lm[i].y * H)], [1e9, 1e9, 0, 0]), pose: pose && { yaw: pose.yaw, pitch: pose.pitch, roll: pose.roll, fit: pose.fit, raw: pose.raw, D0: pose.D0, dm: pose.dm, Oz: -pose.O[2] }, look, earCov };
}
let EAR_UP = 10, EAR_BACK = -18, EAR_OUT = 4, SKIRT_IN = 0, EAR_CUT = -4, EAR_SIDE = -14, EAR_FAR = 22, EAR_DROP = 6;   // where the arm rests: above the temple outline, behind and outside the tragus landmark (mm); skirt inset in cm; where the ear hides it; turned towards the camera, the ear point lies further back and lower
function drawDebug(pose, W, H) {
  const g = octx, lw = Math.max(1.5, W / 500), m = pose.fit;
  g.fillStyle = "#5ee0c6"; for (const i of OVAL) { g.beginPath(); g.arc(pose.lm[i].x * W, pose.lm[i].y * H, lw * 1.2, 0, 7); g.fill(); }
  const o = project(pose, 0, 0, 0, W, H), cols = ["#ff5a5a", "#5aff7a", "#5a8cff"];
  [[40, 0, 0], [0, 40, 0], [0, 0, 40]].forEach((a, i) => { const p = project(pose, ...a, W, H); g.strokeStyle = cols[i]; g.lineWidth = lw * 2; g.beginPath(); g.moveTo(...o); g.lineTo(...p); g.stroke(); });
  g.fillStyle = "#ffd75a"; for (const s of [1, -1]) { const p = project(pose, s * (m.ex + EAR_OUT), earY(m), m.ez + EAR_BACK, W, H); g.beginPath(); g.arc(p[0], p[1], lw * 3, 0, 7); g.fill(); }
}
const deg = r => (r * 180 / Math.PI).toFixed(0) + "°";
const poseText = p => `turn ${deg(p.yaw)} · nod ${deg(p.pitch)} · tilt ${deg(p.roll)}`;

/* ---------------- Models ---------------- */
let landmarker = null, segmenter = null, mode = "VIDEO";
async function fetchModel(urls, minSize) {
  const errs = [];
  for (const u of urls) {
    if (u.startsWith("./") && !LOCAL) continue;
    try { const r = await fetch(u); if (!r.ok) throw new Error("HTTP " + r.status);
      const buf = new Uint8Array(await r.arrayBuffer()); if (buf.length < minSize || buf[0] === 0x3c) throw new Error("not a model file"); return buf;
    } catch (e) { errs.push(`${u.startsWith("./") ? u : u.split("/")[2]}: ${e.message}`); }
  }
  throw new Error("Model download failed → " + errs.join(" | "));
}
/* A software WebGL renderer (VMs, remote desktops, blocked drivers) runs the tracker's "GPU" path several times slower
   than its CPU path, so try CPU first there. ?delegate=GPU|CPU overrides. */
function delegateOrder() {
  const q = (new URLSearchParams(location.search).get("delegate") || "").toUpperCase();
  if (q === "GPU" || q === "CPU") return [q, q === "GPU" ? "CPU" : "GPU"];
  const gl = renderer.getContext(), x = gl.getExtension("WEBGL_debug_renderer_info"), r = String(x ? gl.getParameter(x.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
  return /swiftshader|llvmpipe|software|basic render/i.test(r) ? ["CPU", "GPU"] : ["GPU", "CPU"];
}
async function createTask(make) {
  let lastErr;
  for (const w of WASM_URLS) {
    let fs; try { fs = await FilesetResolver.forVisionTasks(w); } catch (e) { lastErr = new Error("WASM load failed: " + e.message); continue; }
    for (const d of delegateOrder()) { try { return await make(fs, d); } catch (e) { console.warn(d + " delegate failed:", e); lastErr = new Error(d + " init failed: " + (e.message || e)); } }
  }
  throw lastErr;
}
async function init(localModel) {
  try {
    if (!FaceLandmarker) throw new Error(LOCAL ? "Could not load MediaPipe from ./vendor or any CDN" : "Opened as a file. Serve this folder over http://localhost instead");
    setStatus("Loading face model…");
    const model = localModel || await fetchModel(FACE_MODEL_URLS, 1e6);
    const lmk = await createTask((fs, d) => FaceLandmarker.createFromOptions(fs, { baseOptions: { modelAssetBuffer: model, delegate: d }, runningMode: "VIDEO", numFaces: 1,
      outputFacialTransformationMatrixes: true, minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5 }));
    setStatus("Loading hair model…");
    try {
      const segModel = await fetchModel(SEG_MODEL_URLS, 1e6);
      segmenter = await createTask((fs, d) => ImageSegmenter.createFromOptions(fs, { baseOptions: { modelAssetBuffer: segModel, delegate: d }, runningMode: "VIDEO", outputCategoryMask: false, outputConfidenceMasks: true }));
    } catch (e) { console.warn("Hair segmentation unavailable:", e); segmenter = null; }
    landmarker = lmk; mode = "VIDEO";
    setStatus(segmenter ? "Model ready" : "Model ready (no hair model)", "ok"); statusEl.title = "";
    $("camBtn").disabled = false; $("camBtn2").disabled = false; $("modelPick").style.display = "none";
    if (pendingPhoto) { const p = pendingPhoto; pendingPhoto = null; loadPhoto(p); }
  } catch (e) {
    console.error(e); const msg = String(e && e.message || e);
    setStatus("Model failed to load", "err"); statusEl.title = msg; $("hint").textContent = msg; $("modelPick").style.display = "";
  }
}
$("modelIn").addEventListener("change", async e => { const f = e.target.files[0]; e.target.value = ""; if (f) init(new Uint8Array(await f.arrayBuffer())); });
async function setMode(m) { if (mode === m) return; await landmarker.setOptions({ runningMode: m }); if (segmenter) await segmenter.setOptions({ runningMode: m }); mode = m; }
function segment(source, t) {
  let s = null;
  const cb = r => { const m = r.confidenceMasks; if (!m || m.length < 4) return; const skin = m[2].getAsFloat32Array().slice(), face = m[3].getAsFloat32Array(); for (let i = 0; i < skin.length; i++) skin[i] += face[i]; s = { hair: m[1].getAsFloat32Array().slice(), skin, w: m[1].width, h: m[1].height }; };
  try { if (mode === "VIDEO") segmenter.segmentForVideo(source, t, cb); else segmenter.segment(source, cb); }
  catch (e) { console.warn("Segmentation failed, switching it off:", e); segmenter = null; }
  return s;
}

/* ---------------- Camera ---------------- */
let stream = null, lastVT = -1, fpsAvg = 0, lastT = 0, rafId = 0, mirrored = false, livePose = null, tick = 0;
const frameCv = document.createElement("canvas"), frameCtx = frameCv.getContext("2d", { willReadFrequently: true });
let camPending = false;
async function startCamera() {
  if (camPending) return;
  if (stream) { stopCamera(); return; }
  camPending = true;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false }); }
  catch (e) { setStatus("Camera blocked — allow access or open via http://localhost", "err"); return; }
  finally { camPending = false; }
  video.srcObject = stream; await video.play();
  await setMode("VIDEO"); resetFilters(); look.n = 0; setHair(null);
  still = null; stillPose = null; mirrored = true; out.classList.add("mirror"); ovl.classList.add("mirror");
  frameCv.width = video.videoWidth; frameCv.height = video.videoHeight;
  $("empty").style.display = "none"; $("snapBtn").disabled = false; cmp.disabled = false; fpsEl.style.display = ""; vp.classList.add("live");
  $("camBtn").textContent = "Stop camera"; setStatus("Model ready", "ok");
  loop();
}
function stopCamera() {
  cancelAnimationFrame(rafId); stream.getTracks().forEach(t => t.stop()); stream = null; livePose = null;
  $("camBtn").textContent = "Start camera"; fpsEl.style.display = "none"; $("hint").textContent = "Camera stopped.";
  if (!still) { $("empty").style.display = ""; $("snapBtn").disabled = true; cmp.disabled = true; vp.classList.remove("live"); clearView(); }
}
function loop() {
  rafId = requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVT) return;
  lastVT = video.currentTime;
  if (frameCv.width !== video.videoWidth || frameCv.height !== video.videoHeight) { frameCv.width = video.videoWidth; frameCv.height = video.videoHeight; resetFilters(); }   // phone rotated
  const t = performance.now(), W = frameCv.width, H = frameCv.height;
  frameCtx.drawImage(video, 0, 0, W, H);          // freeze one frame: track and draw on the same pixels
  const res = landmarker.detectForVideo(frameCv, t), lm = res.faceLandmarks && res.faceLandmarks[0];
  if (lm) {
    livePose = computePose(lm, res.facialTransformationMatrixes && res.facialTransformationMatrixes[0], W, H, t, true);
    if (tick % 6 === 0) analyse(frameCv, lm, W, H, livePose, true);
    if (segmenter && S.occlude && tick % 8 === 3) setHair(segment(frameCv, t));
    tick++;
  } else { livePose = null; resetFilters(); }
  render(frameCv, W, H, livePose, true);
  $("hint").textContent = livePose ? "Tracking · " + poseText(livePose) : "No face found. Face the camera and keep your whole face in frame.";
  if (lastT) { const f = 1000 / (t - lastT); fpsAvg = fpsAvg ? fpsAvg * 0.9 + f * 0.1 : f; fpsEl.textContent = fpsAvg.toFixed(0) + " fps"; }
  lastT = t;
}
$("camBtn").onclick = startCamera; $("camBtn2").onclick = startCamera;

/* ---------------- Photo ---------------- */
let still = null, stillPose = null, pendingPhoto = null;
async function loadPhoto(img) {
  if (!landmarker) { pendingPhoto = img; return; }
  if (stream) stopCamera();
  const k = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight));
  still = document.createElement("canvas"); still.width = Math.round(img.naturalWidth * k); still.height = Math.round(img.naturalHeight * k);
  still.getContext("2d", { willReadFrequently: true }).drawImage(img, 0, 0, still.width, still.height);
  await setMode("IMAGE");
  mirrored = false; out.classList.remove("mirror"); ovl.classList.remove("mirror");
  const res = landmarker.detect(still), lm = res.faceLandmarks && res.faceLandmarks[0];
  stillPose = lm ? computePose(lm, res.facialTransformationMatrixes && res.facialTransformationMatrixes[0], still.width, still.height, 0, false) : null;
  look.n = 0; if (lm) analyse(still, lm, still.width, still.height, stillPose, false);
  setHair(stillPose && segmenter ? segment(still, 0) : null);
  $("empty").style.display = "none"; $("snapBtn").disabled = false; cmp.disabled = false; vp.classList.toggle("live", !!stillPose);
  $("hint").textContent = stillPose ? "Face found · " + poseText(stillPose) + " · drag the glasses to move them, scroll to resize" : "No face found. Try a clearer photo with the whole face visible.";
  requestStill();
}
function readImage(f, cb) { const img = new Image(); img.onload = () => { cb(img); URL.revokeObjectURL(img.src); }; img.onerror = () => { $("hint").textContent = "Could not read that image."; }; img.src = URL.createObjectURL(f); }
$("photoIn").addEventListener("change", e => { const f = e.target.files[0]; e.target.value = ""; if (f) readImage(f, loadPhoto); });
vp.addEventListener("dragover", e => e.preventDefault());
vp.addEventListener("drop", e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) readImage(f, loadPhoto); });
let stillPending = false;
function requestStill() {
  if (!still || stream || stillPending) return; stillPending = true;
  requestAnimationFrame(() => { stillPending = false; if (still && !stream) render(still, still.width, still.height, stillPose, false); });
}

/* ---------------- Drag to move, scroll to resize ---------------- */
/* ---------------- Your own glasses, from a front-on product picture ----------------
   The background is flood-filled away from the border, the two lenses are found by growing a region from where a lens
   should be, and the cut-out is put on a face-curved sheet with real 3D arms in the frame's colour behind it. */
function cutout(img) {
  const sc = Math.min(1, 900 / Math.max(img.width, img.height)), w = Math.round(img.width * sc), h = Math.round(img.height * sc);
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h; const cx = cv.getContext("2d", { willReadFrequently: true }); cx.drawImage(img, 0, 0, w, h);
  const id = cx.getImageData(0, 0, w, h), d = id.data, n = w * h, lab = new Uint8Array(n), st = new Int32Array(n);   // lab: 1 background, 2 lens
  let hasAlpha = 0; for (let i = 3; i < d.length; i += 4 * 97) if (d[i] < 128) hasAlpha++;
  const bg = [0, 0, 0]; { let c = 0; for (let x = 0; x < w; x += 3) for (const y of [0, h - 1]) { const i = (y * w + x) * 4; bg[0] += d[i]; bg[1] += d[i + 1]; bg[2] += d[i + 2]; c++; } bg.forEach((v, i) => bg[i] = v / c); }
  const dist = (i, r, g, b) => Math.abs(d[i * 4] - r) + Math.abs(d[i * 4 + 1] - g) + Math.abs(d[i * 4 + 2] - b);
  const flood = (seeds, ok, mark, box) => {
    let sp = 0, cnt = 0; for (const i of seeds) if (!lab[i] && ok(i, i)) { lab[i] = mark; st[sp++] = i; }
    while (sp) {
      const i = st[--sp], x = i % w, y = (i / w) | 0; cnt++;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= w || Y >= h || (box && (X < box[0] || X > box[1] || Y < box[2] || Y > box[3]))) continue;
        const j = Y * w + X; if (!lab[j] && ok(j, i)) { lab[j] = mark; st[sp++] = j; }
      }
    }
    return cnt;
  };
  if (hasAlpha > n / 97 * 0.05) { for (let i = 0; i < n; i++) if (d[i * 4 + 3] < 40) lab[i] = 1; }
  else if (S.keyBg) {
    const seeds = []; for (let x = 0; x < w; x++) seeds.push(x, (h - 1) * w + x); for (let y = 0; y < h; y++) seeds.push(y * w, y * w + w - 1);
    flood(seeds, i => dist(i, ...bg) < S.tol * 1.5, 1);
  }
  let x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (!lab[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 - x0 < 20 || y1 - y0 < 8) { x0 = 0; x1 = w - 1; y0 = 0; y1 = h - 1; }
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, box = [x0, x1, y0, y1]; let ly = 0, lc = 0; const lensCol = [];
  for (const fx of [0.27, 0.73]) {
    // the seed: the calmest spot around where the middle of a lens should be
    let best = -1, bv = 1e9;
    for (let fy = 0.35; fy <= 0.65; fy += 0.05) for (let dxs = -0.04; dxs <= 0.04; dxs += 0.04) {
      const x = Math.round(x0 + bw * (fx + dxs)), y = Math.round(y0 + bh * fy), i = y * w + x; if (lab[i]) continue;
      let v = 0; for (const o of [-6, 6, -6 * w, 6 * w]) { const j = i + o; if (j >= 0 && j < n) v += dist(j, d[i * 4], d[i * 4 + 1], d[i * 4 + 2]); }
      if (v < bv) { bv = v; best = i; }
    }
    if (best < 0) continue;
    const c = [d[best * 4], d[best * 4 + 1], d[best * 4 + 2]], before = lab.slice();
    const cnt = flood([best], (j, i) => dist(j, ...c) < S.tol * 2 && dist(j, d[i * 4], d[i * 4 + 1], d[i * 4 + 2]) < 12, 2, box);
    if (cnt < bw * bh * 0.03 || cnt > bw * bh * 0.42) { lab.set(before); continue; }   // not a lens: leaked or just a speck
    lensCol.push(c);
  }
  const fr = [0, 0, 0]; let fc = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const i = y * w + x; if (lab[i] === 2) { ly += y; lc++; } else if (!lab[i]) { fr[0] += d[i * 4]; fr[1] += d[i * 4 + 1]; fr[2] += d[i * 4 + 2]; fc++; } }
  const clear = lensCol.length && lensCol.every(c => Math.abs(c[0] - bg[0]) + Math.abs(c[1] - bg[1]) + Math.abs(c[2] - bg[2]) < 90 || c[0] + c[1] + c[2] > 600);
  for (let i = 0; i < n; i++) {
    if (lab[i] === 1) d[i * 4 + 3] = 0;
    else if (lab[i] === 2) { if (clear) { d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = 235; d[i * 4 + 3] = 14; } else d[i * 4 + 3] = Math.round(255 * (1 - S.see)); }
  }
  // soften the cut edge by one pixel
  const a = new Uint8Array(n); for (let i = 0; i < n; i++) a[i] = d[i * 4 + 3];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; if (lab[i] !== 2) d[i * 4 + 3] = Math.min(a[i], (a[i] * 4 + a[i - 1] + a[i + 1] + a[i - w] + a[i + w]) >> 3); }
  // where the arms join: the height of the frame at its outer ends
  let hy = 0, hc = 0; for (const xs of [x0 + 2, x0 + Math.round(bw * 0.03), x1 - 2, x1 - Math.round(bw * 0.03)]) for (let y = y0; y <= y1; y++) if (!lab[y * w + xs]) { hy += y; hc++; }
  const crop = document.createElement("canvas"); crop.width = bw; crop.height = bh; cx.putImageData(id, 0, 0); crop.getContext("2d").drawImage(cv, x0, y0, bw, bh, 0, 0, bw, bh);
  return { canvas: crop, lensY: lc ? (ly / lc - y0) / bh : 0.5, hingeY: hc ? (hy / hc - y0) / bh : 0.35, color: fc ? fr.map(v => v / fc / 255) : [0.1, 0.1, 0.1], lenses: lensCol.length, clear };
}
const CUSTOM_W = 138;   // mm across the frame front
function buildCustom(it) {
  const c = cutout(it.img), W = CUSTOM_W, Hh = W * c.canvas.height / c.canvas.width, yTop = c.lensY * Hh, old = it.G;
  const tex = new THREE.CanvasTexture(c.canvas); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  const geo = new THREE.PlaneGeometry(W, Hh, 32, 1), p = geo.attributes.position;
  for (let i = 0; i < p.count; i++) p.setXYZ(i, p.getX(i), p.getY(i) + yTop - Hh / 2, wrapZ(p.getX(i)));
  geo.computeVertexNormals(); geo.setAttribute("aT", new THREE.Float32BufferAttribute(new Float32Array(p.count), 1));
  const front = new THREE.MeshStandardMaterial({ map: tex, transparent: true, alphaTest: 0.02, roughness: 0.42, metalness: 0, side: THREE.DoubleSide, depthWrite: false });
  const back = new THREE.MeshStandardMaterial({ map: tex, alphaTest: 0.85, roughness: 0.6, color: 0x8a8a8a, side: THREE.DoubleSide });   // gives the sheet an edge when seen from the side
  const col = new THREE.Color().setRGB(...c.color, THREE.SRGBColorSpace);
  const temple = new THREE.MeshPhysicalMaterial({ color: col, roughness: 0.35, clearcoat: 0.5, clearcoatRoughness: 0.1, specularIntensity: 0.5, transparent: true, side: THREE.DoubleSide }); temple.userData.temple = true;
  const root = new THREE.Group(), mb = new THREE.Mesh(geo, back), mf = new THREE.Mesh(geo, front);
  mb.position.z = -2.2; mb.castShadow = true; mb.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: tex, alphaTest: 0.85 });
  mf.renderOrder = 5; root.add(mb, mf);
  const temples = [1, -1].map(side => { const T = buildTemple(side, { h: [6.5, 4.6, 4.2], w: [2.6, 2.4, 2.4] }, { temple }); root.add(T.pivot); return T; });
  it.G = adopt({ root, temples, hinge: new THREE.Vector3(W / 2 - 2.5, yTop - c.hingeY * Hh, wrapZ(W / 2) - 3), width: W, mats: { frame: front, temple }, depth: 6.5, custom: true });
  it.info = c;
  if (old) { old.root.removeFromParent(); old.root.traverse(o => { if (o.isMesh) { o.material.map?.dispose(); o.material.dispose(); o.geometry.dispose(); o.customDepthMaterial?.dispose(); } }); }
  return it;
}
window.__recut = () => { if (!cur.custom) return; buildCustom(cur); thumb(cur, cur.el.querySelector("canvas")); customNote(); requestStill(); };
function customNote() { const c = cur.info; if (c) $("customNote").textContent = c.lenses === 2 ? (c.clear ? "Found two clear lenses." : "Found two tinted lenses.") : "Could not find the lenses, so they stay as in the picture. A front-on photo on a plain background works best."; }
$("glassIn").addEventListener("change", e => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  readImage(f, img => {
    let it = items.find(x => x.custom); const isNew = !it;
    if (isNew) { it = { name: "Yours", custom: true, fit: { ...FIT_DEFAULT } }; items.push(it); }
    it.img = img; buildCustom(it);
    if (isNew) { const el = document.createElement("div"); el.className = "sw"; const cv = document.createElement("canvas"); cv.width = cv.height = 352; const sp = document.createElement("span"); sp.textContent = it.name; el.append(cv, sp); el.onclick = () => select(it); asButton(el); it.el = el; sw.append(el); }
    thumb(it, it.el.querySelector("canvas")); select(it); customNote();
  });
});

let drag = null;
const curPose = () => stream ? livePose : stillPose;
vp.addEventListener("pointerdown", e => { if (curPose() && e.target === out) { drag = { x: e.clientX, y: e.clientY }; vp.setPointerCapture(e.pointerId); } });
vp.addEventListener("pointermove", e => {
  const p = curPose(); if (!drag || !p) return;
  const b = out.getBoundingClientRect(), s = 1 / Math.min(b.width / out.width, b.height / out.height), k = p.D0 / p.f * 10;   // mm per picture pixel at the face
  const dx = (e.clientX - drag.x) * s * (mirrored ? -1 : 1) * k, dy = (e.clientY - drag.y) * s * k; drag = { x: e.clientX, y: e.clientY };
  const cr = Math.cos(p.roll), sr = Math.sin(p.roll), cl = (v, el) => clamp(v, +el.min, +el.max);
  cur.fit.x = cl(cur.fit.x + dx * cr - dy * sr, $("x")); cur.fit.y = cl(cur.fit.y - dx * sr - dy * cr, $("y"));
  syncFitUI(); requestStill();
});
for (const ev of ["pointerup", "pointercancel"]) vp.addEventListener(ev, () => { drag = null; });
vp.addEventListener("wheel", e => { if (!curPose()) return; e.preventDefault(); const el = $("size"); cur.fit.size = clamp(cur.fit.size * Math.exp(-e.deltaY * 0.0006), +el.min, +el.max); syncFitUI(); requestStill(); }, { passive: false });

/* ---------------- Snapshot ---------------- */
$("snapBtn").onclick = () => {
  const c = document.createElement("canvas"); c.width = out.width; c.height = out.height; const x = c.getContext("2d");
  if (mirrored) { x.translate(c.width, 0); x.scale(-1, 1); }
  x.drawImage(out, 0, 0);
  const a = document.createElement("a"); a.href = c.toDataURL("image/png"); a.download = "glasses-tryon.png"; a.click();
};

/* test hooks */
window.__app = { renderer, sun, shadowMat, faceSh, scene, items, select, S, look, requestStill, get cur() { return cur; }, set ear(v) { [EAR_UP, EAR_BACK, EAR_OUT = EAR_OUT, SKIRT_IN = SKIRT_IN, EAR_CUT = EAR_CUT, EAR_SIDE = EAR_SIDE, EAR_FAR = EAR_FAR, EAR_DROP = EAR_DROP] = v; requestStill(); }, get seg() { return seg; }, THREE, renderSwatches, adopt, decorate, FIT_DEFAULT, syncFitUI };
renderSwatches(); select(items[0]); clearView();
for (const id of ["photoIn", "glassIn"]) if ($(id).files.length) $(id).dispatchEvent(new Event("change"));   // files picked while the frame models were still loading
init();
