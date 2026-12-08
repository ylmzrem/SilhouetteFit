/**
 * Measurement-driven, smooth 3D human mannequin.
 *
 * Every body part is a high-resolution loft of elliptical / super-elliptical
 * cross-sections interpolated with Catmull-Rom splines, so the surface is
 * smooth from every angle (no triangles, no hard corners). Girths come from the
 * user's circumferences, stature drives real height (feet stay on the floor) and
 * a soft-tissue factor derived from waist/hip vs. height thickens or slims the
 * arms, legs, neck and face together.
 */
import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { BodyMeasurements } from '../types';

interface Ring {
  c: THREE.Vector3;
  rx: number;
  rzF: number; // half-depth towards +v (front)
  rzB?: number; // half-depth towards -v (back)
}

type Part = 'torso' | 'neck' | 'arm' | 'hand' | 'leg' | 'foot' | 'head' | 'bust' | 'glute' | 'detail';
type WearFn = (p: THREE.Vector3, part: Part) => boolean;

interface LoftOptions {
  u: THREE.Vector3;
  v: THREE.Vector3;
  seg?: number;
  sub?: number;
  power?: number;
  capStart?: boolean;
  capEnd?: boolean;
}

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const cr = (p0: number, p1: number, p2: number, p3: number, t: number) =>
  0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t);

function smoothRings(rings: Ring[], sub: number): Ring[] {
  const n = rings.length;
  const g = (i: number) => rings[clamp(i, 0, n - 1)];
  const out: Ring[] = [];
  for (let i = 0; i < n - 1; i++) {
    const [a, b, c, d] = [g(i - 1), g(i), g(i + 1), g(i + 2)];
    for (let s = 0; s < sub; s++) {
      const t = s / sub;
      out.push({
        c: V(cr(a.c.x, b.c.x, c.c.x, d.c.x, t), cr(a.c.y, b.c.y, c.c.y, d.c.y, t), cr(a.c.z, b.c.z, c.c.z, d.c.z, t)),
        rx: Math.max(0.05, cr(a.rx, b.rx, c.rx, d.rx, t)),
        rzF: Math.max(0.05, cr(a.rzF, b.rzF, c.rzF, d.rzF, t)),
        rzB: Math.max(0.05, cr(a.rzB ?? a.rzF, b.rzB ?? b.rzF, c.rzB ?? c.rzF, d.rzB ?? d.rzF, t)),
      });
    }
  }
  const last = rings[n - 1];
  out.push({ ...last, rzB: last.rzB ?? last.rzF });
  return out;
}

function cap(edge: Ring, neighbour: Ring, steps: number, atStart: boolean): Ring[] {
  const dir = edge.c.clone().sub(neighbour.c).normalize();
  const rzB = edge.rzB ?? edge.rzF;
  const len = Math.min(edge.rx, edge.rzF, rzB) * 0.9;
  const rings: Ring[] = [];
  for (let i = 1; i <= steps; i++) {
    const phi = (i / steps) * (Math.PI / 2);
    const k = Math.max(Math.cos(phi), 0.0);
    rings.push({ c: edge.c.clone().addScaledVector(dir, len * Math.sin(phi)), rx: edge.rx * k, rzF: edge.rzF * k, rzB: rzB * k });
  }
  return atStart ? rings.reverse() : rings;
}

function loft(rings: Ring[], o: LoftOptions): THREE.BufferGeometry {
  const seg = o.seg ?? 56;
  const p = o.power ?? 2;
  let rs = smoothRings(rings, o.sub ?? 6);
  if (o.capStart ?? true) rs = [...cap(rs[0], rs[1], 7, true), ...rs];
  if (o.capEnd ?? true) rs = [...rs, ...cap(rs[rs.length - 1], rs[rs.length - 2], 7, false)];

  const pos: number[] = [];
  const tmp = new THREE.Vector3();
  for (const r of rs) {
    for (let j = 0; j < seg; j++) {
      const a = (j / seg) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const x = r.rx * Math.sign(ca) * Math.pow(Math.abs(ca), 2 / p);
      const rz = sa >= 0 ? r.rzF : (r.rzB ?? r.rzF);
      const z = rz * Math.sign(sa) * Math.pow(Math.abs(sa), 2 / p);
      tmp.copy(r.c).addScaledVector(o.u, x).addScaledVector(o.v, z);
      pos.push(tmp.x, tmp.y, tmp.z);
    }
  }
  // Outward-facing winding: (ring direction x v) must point along u.
  const mid = Math.floor(rs.length / 2);
  const d = rs[Math.min(mid + 1, rs.length - 1)].c.clone().sub(rs[Math.max(mid - 1, 0)].c);
  const flip = d.clone().cross(o.v).dot(o.u) < 0;
  const idx: number[] = [];
  for (let i = 0; i < rs.length - 1; i++) {
    for (let j = 0; j < seg; j++) {
      const a = i * seg + j;
      const b = a + seg;
      const a1 = i * seg + ((j + 1) % seg);
      const b1 = a1 + seg;
      if (flip) idx.push(a, a1, b, b, a1, b1);
      else idx.push(a, b, a1, b, b1, a1);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setIndex(idx);
  const merged = mergeVertices(geo, 1e-4);
  merged.computeVertexNormals();
  return merged;
}

function ellipsoid(center: THREE.Vector3, r: THREE.Vector3, rotation = new THREE.Euler()): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(1, 48, 32);
  geo.scale(r.x, r.y, r.z);
  geo.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(rotation));
  geo.translate(center.x, center.y, center.z);
  return geo;
}

function paint(geo: THREE.BufferGeometry, part: Part, wear: WearFn, skin: THREE.Color, cloth: THREE.Color) {
  const p = geo.getAttribute('position');
  const colors = new Float32Array(p.count * 3);
  const v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const c = wear(v, part) ? cloth : skin;
    colors.set([c.r, c.g, c.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

/** Half axes (a, b) of an ellipse with circumference C and depth ratio k = b / a (Ramanujan). */
function halfAxes(C: number, k: number): [number, number] {
  const a = C / (Math.PI * (3 * (1 + k) - Math.sqrt((3 + k) * (1 + 3 * k))));
  return [a, a * k];
}

export interface BodyStats {
  height: number;
  softTissue: number;
  buildLabel: string;
}

export function bodyStats(m: BodyMeasurements): BodyStats {
  const softTissue = clamp(((m.waist_circ + m.hip_circ) / 2 / m.height) / 0.503 - 1, -0.25, 0.7);
  const buildLabel = softTissue < -0.1 ? 'Slim' : softTissue < 0.08 ? 'Average' : softTissue < 0.25 ? 'Full' : 'Plus';
  return { height: m.height, softTissue, buildLabel };
}

export function buildBody(m: BodyMeasurements, skinMat: THREE.Material, hairMat: THREE.Material): THREE.Group {
  const H = m.height;
  const hs = H / 170;
  const fem = m.gender_presentation === 'feminine';
  const f = bodyStats(m).softTissue;
  const group = new THREE.Group();
  const skin = new THREE.Color(fem ? '#d9a88a' : '#cf9c7d');
  const cloth = new THREE.Color(fem ? '#2f2e35' : '#2b303b');

  // --- girths -> half widths / depths (cm)
  let [chA, chB] = halfAxes(fem ? m.chest_circ * 0.9 : m.chest_circ, clamp((fem ? 0.66 : 0.68) + 0.2 * f, 0.6, 0.98));
  let [waA, waB] = halfAxes(m.waist_circ, clamp(0.72 + 0.28 * f, 0.62, 1.02));
  let [hiA, hiB] = halfAxes(m.hip_circ, clamp((fem ? 0.78 : 0.74) + 0.12 * f, 0.65, 0.98));
  if (m.chest_width) chA = m.chest_width / 2;
  if (m.waist_width) waA = m.waist_width / 2;
  if (m.hip_width) hiA = m.hip_width / 2;
  if (m.chest_depth) chB = m.chest_depth / 2;
  if (m.waist_depth) waB = m.waist_depth / 2;
  if (m.hip_depth) hiB = m.hip_depth / 2;
  const shH = m.shoulder_width / 2;

  // --- limb radii scale with stature and soft tissue
  const neckR = (fem ? 5.0 : 6.2) * hs * (1 + 0.45 * f);
  const upR = (fem ? 4.3 : 5.0) * hs * (1 + 0.8 * f);
  const elbowR = (fem ? 3.2 : 3.7) * hs * (1 + 0.45 * f);
  const foreR = (fem ? 3.7 : 4.4) * hs * (1 + 0.55 * f);
  const wristR = (fem ? 2.5 : 2.9) * hs * (1 + 0.15 * f);
  const thighR = (m.hip_circ * (fem ? 0.6 : 0.57)) / (2 * Math.PI);
  const kneeR = (fem ? 5.9 : 6.3) * hs * (1 + 0.4 * f);
  const calfR = (fem ? 5.5 : 6.0) * hs * (1 + 0.5 * f);
  const ankleR = 3.4 * hs * (1 + 0.15 * f);

  // --- vertical levels (fractions of stature, adult reference proportions)
  const headH = H / (fem ? 7.7 : 7.5);
  const yChin = H - headH;
  const yNeck = 0.84 * H;
  const yShoulder = 0.805 * H;
  const yArmpit = 0.762 * H;
  const yChest = 0.718 * H;
  const yWaist = (fem ? 0.618 : 0.605) * H;
  const yHip = 0.505 * H;
  const yCrotch = 0.468 * H;

  const wear: WearFn = (p, part) => {
    if (part === 'arm' || part === 'hand' || part === 'foot' || part === 'head' || part === 'neck' || part === 'detail') return false;
    if (fem) {
      if (part === 'bust') return true;
      if (part === 'torso' && p.y > 0.695 * H && p.y < 0.745 * H) return true;
      if (part === 'leg') return p.y > yCrotch + 0.006 * H + 0.08 * Math.max(0, p.z);
      return p.y < 0.548 * H;
    }
    if (part === 'leg') return p.y > 0.405 * H;
    return p.y < 0.565 * H;
  };

  const add = (geo: THREE.BufferGeometry, part: Part, mat: THREE.Material = skinMat) => {
    if (mat === skinMat) paint(geo, part, wear, skin, cloth);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  };
  const X = V(1, 0, 0);
  const Y = V(0, 1, 0);
  const Z = V(0, 0, 1);
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

  // --- torso + neck as one continuous surface
  const torso: Ring[] = [
    { c: V(0, yCrotch - 0.004 * H, -0.5), rx: hiA * 0.66, rzF: hiB * 0.62, rzB: hiB * 0.72 },
    { c: V(0, yHip, 0), rx: hiA, rzF: hiB * 0.9, rzB: hiB * (fem ? 1.08 : 1.02) },
    { c: V(0, lerp(yHip, yWaist, 0.5), 0), rx: lerp(hiA, waA, 0.55), rzF: lerp(hiB * 0.92, waB, 0.6), rzB: lerp(hiB, waB * 0.95, 0.6) },
    { c: V(0, yWaist, 0.3 * f * waB), rx: waA, rzF: waB * (1 + 0.12 * Math.max(f, 0)), rzB: waB * 0.94 },
    { c: V(0, lerp(yWaist, yChest, 0.55), 0), rx: lerp(waA, chA, 0.62), rzF: lerp(waB, chB, 0.6), rzB: lerp(waB, chB, 0.6) },
    { c: V(0, yChest, 0), rx: chA, rzF: chB, rzB: chB * 0.96 },
    { c: V(0, yArmpit, -0.3), rx: Math.max(chA * 0.97, fem ? 0 : shH * 0.86), rzF: chB * 0.93, rzB: chB * 0.98 },
    { c: V(0, yShoulder, -0.8), rx: shH * 0.9, rzF: chB * 0.7, rzB: chB * 0.8 },
    { c: V(0, lerp(yShoulder, yNeck, 0.55), -1.2), rx: shH * 0.66, rzF: chB * 0.48, rzB: chB * 0.6 },
    { c: V(0, yNeck, -1.2), rx: neckR * 1.4, rzF: neckR * 1.1, rzB: neckR * 1.25 },
    { c: V(0, yNeck + 0.018 * H, -0.9), rx: neckR, rzF: neckR * 0.95, rzB: neckR },
    { c: V(0, yChin + 0.18 * headH, -1.4), rx: neckR * 0.96, rzF: neckR * 0.9, rzB: neckR * 0.95 },
  ];
  add(loft(torso, { u: X, v: Z, power: 2.25, sub: 8 }), 'torso');

  // --- bust / chest muscles, glutes
  for (const s of [-1, 1]) {
    if (fem) {
      const b = 0.074 * m.chest_circ * (1 + 0.15 * f) * 0.95;
      add(ellipsoid(V(s * chA * 0.46, yChest - 0.8, chB * 0.74), V(b, b * 0.88, b * 0.8), new THREE.Euler(0, s * 0.35, 0)), 'bust');
    } else {
      add(ellipsoid(V(s * chA * 0.42, yChest + 0.022 * H, chB * 0.72), V(chA * 0.4, 0.045 * H, chB * 0.36), new THREE.Euler(0, s * 0.3, s * 0.12)), 'torso');
    }
    add(ellipsoid(V(s * hiA * 0.42, yHip - 0.012 * H, -hiB * 0.5), V(hiA * 0.48, 0.066 * H, hiB * (fem ? 0.62 : 0.55))), 'glute');
  }

  // --- legs
  for (const s of [-1, 1]) {
    const x0 = hiA * 0.48;
    const xk = Math.max(hiA * 0.36, kneeR + 2);
    const xa = Math.max(hiA * 0.33, ankleR + 4.5 * hs);
    const lx = (y: number) => (y > 0.29 * H ? lerp(xk, x0, (y - 0.29 * H) / (0.54 * H - 0.29 * H)) : lerp(xa, xk, (y - 0.05 * H) / (0.24 * H)));
    const leg: Ring[] = [
      { c: V(s * lx(0.545 * H), 0.545 * H, -0.5), rx: thighR * 0.92, rzF: thighR * 0.95 },
      { c: V(s * lx(0.48 * H), 0.48 * H, 0), rx: thighR, rzF: thighR * 1.0, rzB: thighR * 1.05 },
      { c: V(s * lx(0.415 * H), 0.415 * H, 0.3), rx: lerp(thighR, kneeR, 0.28), rzF: lerp(thighR, kneeR, 0.25) },
      { c: V(s * lx(0.35 * H), 0.35 * H, 0.4), rx: lerp(thighR, kneeR, 0.68), rzF: lerp(thighR, kneeR, 0.62) },
      { c: V(s * lx(0.29 * H), 0.29 * H, 0.6), rx: kneeR, rzF: kneeR * 1.04, rzB: kneeR },
      { c: V(s * lx(0.245 * H), 0.245 * H, -0.4), rx: calfR * 0.9, rzF: calfR * 0.88, rzB: calfR * 1.0 },
      { c: V(s * lx(0.205 * H), 0.205 * H, -1.2), rx: calfR, rzF: calfR * 0.9, rzB: calfR * 1.18 },
      { c: V(s * lx(0.14 * H), 0.14 * H, -0.8), rx: lerp(calfR, ankleR, 0.5), rzF: lerp(calfR, ankleR, 0.5) * 0.95 },
      { c: V(s * lx(0.08 * H), 0.08 * H, -0.3), rx: ankleR * 1.15, rzF: ankleR * 1.1 },
      { c: V(s * lx(0.05 * H), 0.05 * H, 0), rx: ankleR, rzF: ankleR * 1.1 },
    ];
    add(loft(leg, { u: X, v: Z, sub: 8 }), 'leg');

    // foot along +z
    const fx = s * lx(0.05 * H);
    const fs = hs * (1 + 0.1 * f);
    const foot: Ring[] = [
      { c: V(fx, 3.6 * fs, -4.2 * fs), rx: 3.0 * fs, rzF: 3.2 * fs },
      { c: V(fx, 4.6 * fs, -0.8 * fs), rx: 3.6 * fs, rzF: 4.0 * fs },
      { c: V(fx + s * 0.2, 3.8 * fs, 4.0 * fs), rx: 4.0 * fs, rzF: 3.4 * fs },
      { c: V(fx + s * 0.1, 2.7 * fs, 10.0 * fs), rx: 4.4 * fs, rzF: 2.3 * fs },
      { c: V(fx - s * 0.3, 1.9 * fs, 14.5 * fs), rx: 4.2 * fs, rzF: 1.6 * fs },
      { c: V(fx - s * 0.6, 1.4 * fs, 17.0 * fs), rx: 3.3 * fs, rzF: 1.2 * fs },
    ];
    add(loft(foot, { u: X, v: Y, power: 2.4 }), 'foot');
  }

  // --- arms in a relaxed A-pose that always clears the torso and hips
  const armLen = m.arm_length ?? 0.355 * H;
  const upLen = armLen * 0.55;
  const lowLen = armLen * 0.45;
  for (const s of [-1, 1]) {
    const S = V(s * (shH - upR * 0.45), yShoulder - 0.8, -0.6);
    const sx = Math.abs(S.x);
    let theta = THREE.MathUtils.degToRad(fem ? 8 : 7);
    for (const [need, y] of [
      [waA + upR + 1.5, yWaist],
      [hiA + foreR + 2.5, yHip + 0.02 * H],
      [chA + upR * 0.9, yChest - 0.02 * H],
    ] as const) {
      theta = Math.max(theta, Math.atan((need - sx) / (S.y - y)));
    }
    const d = V(s * Math.sin(theta), -Math.cos(theta), 0);
    const u = V(Math.cos(theta), s * Math.sin(theta), 0);
    const E = S.clone().addScaledVector(d, upLen).add(V(0, 0, -1.2));
    const W = E.clone().addScaledVector(d, lowLen).add(V(0, 0, 2.2));
    const at = (a: THREE.Vector3, b: THREE.Vector3, t: number) => a.clone().lerp(b, t);
    const arm: Ring[] = [
      { c: S.clone().addScaledVector(d, -2.5).add(V(-s * 1.5, 0, 0)), rx: upR * 1.05, rzF: upR * 1.05 },
      { c: S.clone().addScaledVector(d, 0.07 * upLen), rx: upR * 1.32, rzF: upR * 1.22, rzB: upR * 1.25 },
      { c: S.clone().addScaledVector(d, 0.3 * upLen), rx: upR * 1.1, rzF: upR * 1.05 },
      { c: S.clone().addScaledVector(d, 0.62 * upLen), rx: upR * 0.98, rzF: upR * 1.08, rzB: upR * 0.98 },
      { c: E, rx: elbowR * 1.05, rzF: elbowR },
      { c: at(E, W, 0.22), rx: foreR, rzF: foreR * 0.9 },
      { c: at(E, W, 0.58), rx: foreR * 0.8, rzF: foreR * 0.72 },
      { c: W, rx: wristR, rzF: wristR * 0.72 },
    ];
    add(loft(arm, { u, v: Z, sub: 8 }), 'arm');

    const hl = 0.108 * H;
    const hsf = hs * (1 + 0.15 * f);
    const handAt = (t: number) => W.clone().addScaledVector(d, t * hl).add(V(-s * 0.6 * t * t * hl * 0.15, 0, 0));
    const hand: Ring[] = [
      { c: handAt(-0.05), rx: wristR * 0.95, rzF: wristR * 0.7 },
      { c: handAt(0.25), rx: 4.1 * hsf, rzF: 1.45 * hsf },
      { c: handAt(0.5), rx: 4.3 * hsf, rzF: 1.25 * hsf },
      { c: handAt(0.72), rx: 3.8 * hsf, rzF: 1.0 * hsf },
      { c: handAt(0.92), rx: 2.8 * hsf, rzF: 0.85 * hsf },
    ];
    // width runs front-to-back (palm facing the thigh)
    add(loft(hand, { u: Z, v: u, power: 2.6 }), 'hand');
  }

  // --- head: jaw, cheeks and cranium as one smooth loft
  const W = headH * 0.345 * (1 + 0.1 * f);
  const D = headH * 0.43 * (1 + 0.04 * f);
  const hy = (t: number) => yChin + t * headH;
  const jaw = fem ? 0.8 : 0.9;
  const head: Ring[] = [
    { c: V(0, hy(0.02), D * 0.5), rx: W * 0.32, rzF: D * 0.22, rzB: D * 0.28 },
    { c: V(0, hy(0.13), D * 0.3), rx: W * 0.64, rzF: D * 0.52, rzB: D * 0.55 },
    { c: V(0, hy(0.3), D * 0.1), rx: W * jaw, rzF: D * 0.86, rzB: D * 0.84 },
    { c: V(0, hy(0.5), 0.02 * D), rx: W * 0.95, rzF: D * 0.95, rzB: D * 1.0 },
    { c: V(0, hy(0.68), -0.04 * D), rx: W, rzF: D * 0.94, rzB: D * 1.03 },
    { c: V(0, hy(0.85), -0.05 * D), rx: W * 0.88, rzF: D * 0.84, rzB: D * 0.92 },
    { c: V(0, hy(0.965), -0.06 * D), rx: W * 0.52, rzF: D * 0.5, rzB: D * 0.56 },
  ];
  add(loft(head, { u: X, v: Z, sub: 8 }), 'head');
  // nose, brow ridge and ears
  add(ellipsoid(V(0, hy(0.42), D * 0.93), V(W * 0.11, headH * 0.1, D * 0.14), new THREE.Euler(-0.25, 0, 0)), 'detail');
  add(ellipsoid(V(0, hy(0.565), D * 0.83), V(W * 0.62, headH * 0.04, D * 0.12)), 'detail');
  for (const s of [-1, 1]) {
    add(ellipsoid(V(s * W * 0.96, hy(0.5), -D * 0.08), V(W * 0.11, headH * 0.13, D * 0.16), new THREE.Euler(0, s * 0.5, 0)), 'detail');
    add(ellipsoid(V(s * W * 0.5, hy(0.38), D * 0.68), V(W * 0.3, headH * 0.09, D * 0.2)), 'detail'); // cheekbones
  }

  // --- hair
  if (fem) {
    const capGeo = new THREE.SphereGeometry(1, 64, 40, 0, Math.PI * 2, 0, Math.PI * 0.6);
    capGeo.scale(W * 1.1, headH * 0.47, D * 1.1);
    capGeo.rotateX(-0.42);
    capGeo.translate(0, hy(0.6), -D * 0.08);
    add(capGeo, 'detail', hairMat);
    const back: Ring[] = [
      { c: V(0, hy(0.72), -D * 0.45), rx: W * 1.02, rzF: D * 0.5 },
      { c: V(0, hy(0.3), -D * 0.62), rx: W * 1.12, rzF: D * 0.42 },
      { c: V(0, yNeck, -chB * 0.9), rx: W * 1.25, rzF: D * 0.3 },
      { c: V(0, yArmpit, -chB * 1.02 - 1.5), rx: shH * 0.62, rzF: 1.8 * hs },
      { c: V(0, yChest - 0.03 * H, -chB * 1.0 - 1.8), rx: shH * 0.5, rzF: 1.2 * hs },
    ];
    add(loft(back, { u: X, v: Z, power: 2.2 }), 'detail', hairMat);
  } else {
    const capGeo = new THREE.SphereGeometry(1, 64, 40, 0, Math.PI * 2, 0, Math.PI * 0.52);
    capGeo.scale(W * 1.07, headH * 0.42, D * 1.08);
    capGeo.rotateX(-0.3);
    capGeo.translate(0, hy(0.62), -D * 0.05);
    add(capGeo, 'detail', hairMat);
  }
  return group;
}
