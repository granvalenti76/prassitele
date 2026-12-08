// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { NOISE_LUT_SIZE } from '../noise'
import { gridCommonWgsl, HIDDEN_WGSL } from './gridShaders'

/** Grid render LOD: steps 1, 2, 4, 8, 16 samples per rendered quad side. */
export const LOD_LEVELS = 5
/** Rendered quad size the LOD aims for, in device pixels. */
export const LOD_TARGET_PX = 2.0 // printed as "2" in WGSL: an abstract number, fine as f32

const CAMERA_STRUCT = /* wgsl */ `
struct Camera {
  viewProj: mat4x4f,
  view: mat4x4f,
  pos: vec4f,
  right: vec4f,
  up: vec4f,
  fwd: vec4f,
  viewport: vec4f, // width px, height px, tan(fov/2), orthographic: target distance (0 = perspective)
  options: vec4f,  // wireframe, matcap id, 0, 0
};
`

/**
 * Gizmo drag preview, applied in the vertex shader so a drag costs nothing per sample: the same
 * blend as transformApply (the transform weighted by how free the vertex is), baked on release.
 * `u` is the uniform holding previewOn and the three preview rows.
 */
const PREVIEW_WGSL = (u: string): string => /* wgsl */ `
fn previewed(p: vec3f, maskv: f32) -> vec3f {
  if (${u}.previewOn == 0u) { return p; }
  let q = vec3f(dot(${u}.preview[0], vec4f(p, 1.0)), dot(${u}.preview[1], vec4f(p, 1.0)), dot(${u}.preview[2], vec4f(p, 1.0)));
  return mix(p, q, 1.0 - maskv);
}
fn previewedNormal(n: vec3f, maskv: f32) -> vec3f {
  if (${u}.previewOn == 0u) { return n; }
  let m = vec3f(dot(${u}.preview[0].xyz, n), dot(${u}.preview[1].xyz, n), dot(${u}.preview[2].xyz, n));
  return mix(n, m, 1.0 - maskv);
}
`

/**
 * Surface Noise (see noise.ts): 3 octaves of gradient noise with analytic derivatives, so the normal
 * comes with the height. The same field drives the render preview and the bake (noiseApply): it only
 * depends on the position. `u` is the uniform holding `noise`.
 */
const NOISE_WGSL = (u: string): string => /* wgsl */ `
struct SurfaceNoise {
  params: vec4f, // frequency, amplitude, on, 0
  curve: array<vec4f, ${NOISE_LUT_SIZE / 4}>,
};

fn noiseHash(c: vec3i) -> vec3f {
  // pcg3d: integers, so it keeps its quality at the high cell coordinates of a fine noise.
  var v = bitcast<vec3u>(c) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v) * (2.0 / 4294967296.0) - 1.0;
}

// Gradient noise: value in w, its gradient in xyz.
fn gradientNoise(p: vec3f) -> vec4f {
  let fl = floor(p);
  let i = vec3i(fl);
  let f = p - fl;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga = noiseHash(i);
  let gb = noiseHash(i + vec3i(1, 0, 0));
  let gc = noiseHash(i + vec3i(0, 1, 0));
  let gd = noiseHash(i + vec3i(1, 1, 0));
  let ge = noiseHash(i + vec3i(0, 0, 1));
  let gf = noiseHash(i + vec3i(1, 0, 1));
  let gg = noiseHash(i + vec3i(0, 1, 1));
  let gh = noiseHash(i + vec3i(1, 1, 1));
  let va = dot(ga, f);
  let vb = dot(gb, f - vec3f(1.0, 0.0, 0.0));
  let vc = dot(gc, f - vec3f(0.0, 1.0, 0.0));
  let vd = dot(gd, f - vec3f(1.0, 1.0, 0.0));
  let ve = dot(ge, f - vec3f(0.0, 0.0, 1.0));
  let vf = dot(gf, f - vec3f(1.0, 0.0, 1.0));
  let vg = dot(gg, f - vec3f(0.0, 1.0, 1.0));
  let vh = dot(gh, f - vec3f(1.0, 1.0, 1.0));
  let kxy = va - vb - vc + vd;
  let kyz = va - vc - ve + vg;
  let kzx = va - vb - ve + vf;
  let kxyz = -va + vb + vc - vd + ve - vf - vg + vh;
  let value = va + u.x * (vb - va) + u.y * (vc - va) + u.z * (ve - va) + u.x * u.y * kxy + u.y * u.z * kyz + u.z * u.x * kzx + u.x * u.y * u.z * kxyz;
  let grad = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.z * (ge - ga)
    + u.x * u.y * (ga - gb - gc + gd) + u.y * u.z * (ga - gc - ge + gg) + u.z * u.x * (ga - gb - ge + gf)
    + u.x * u.y * u.z * (-ga + gb + gc - gd + ge - gf - gg + gh)
    + du * vec3f(vb - va + u.y * kxy + u.z * kzx + u.y * u.z * kxyz,
                 vc - va + u.z * kyz + u.x * kxy + u.z * u.x * kxyz,
                 ve - va + u.x * kzx + u.y * kyz + u.x * u.y * kxyz);
  return vec4f(grad, value);
}

// Height of the noise at p in w, its gradient in xyz: octaves → value in 0..1 → curve → height.
fn noiseField(p: vec3f) -> vec4f {
  let freq = ${u}.noise.params.x;
  let n0 = gradientNoise(p * freq);
  let n1 = gradientNoise(p * freq * 2.03 + 17.0);
  let n2 = gradientNoise(p * freq * 4.01 + 31.0);
  // Gain: the sum seldom leaves ±0.5, so the value spans most of the curve's x range.
  let sum = (n0 + n1 * vec4f(2.03, 2.03, 2.03, 1.0) * 0.5 + n2 * vec4f(4.01, 4.01, 4.01, 1.0) * 0.25) * (2.0 / 1.75);
  let v = 0.5 + 0.5 * sum.w;
  let inside = v > 0.0 && v < 1.0;
  let x = clamp(v, 0.0, 1.0) * ${NOISE_LUT_SIZE - 1}.0;
  let k = min(u32(x), ${NOISE_LUT_SIZE - 2}u);
  let k1 = k + 1u;
  let c0 = ${u}.noise.curve[k / 4u][k % 4u];
  let c1 = ${u}.noise.curve[k1 / 4u][k1 % 4u];
  let amp = ${u}.noise.params.y;
  let height = amp * (2.0 * mix(c0, c1, x - f32(k)) - 1.0);
  // d(height)/dv = amp · 2 · curve slope; ∇v = 0.5 · ∇sum · freq.
  let slope = select(0.0, (c1 - c0) * ${NOISE_LUT_SIZE - 1}.0, inside);
  return vec4f(amp * slope * sum.xyz * freq, height);
}
`

/** The render preview of Surface Noise, after the gizmo preview: the displaced surface, masked vertices staying put. */
const NOISE_PREVIEW_WGSL = (u: string): string => /* wgsl */ `
${NOISE_WGSL(u)}
struct Displaced { pos: vec3f, normal: vec3f };
fn displaced(p: vec3f, n: vec3f, maskv: f32) -> Displaced {
  if (${u}.noise.params.z == 0.0 || maskv >= 1.0 || dot(n, n) < 1e-30) { return Displaced(p, n); }
  let nu = normalize(n);
  let e = noiseField(p);
  let free = 1.0 - maskv;
  return Displaced(p + nu * e.w * free, normalize(nu - (e.xyz - nu * dot(e.xyz, nu)) * free));
}
`

/** Shading shared by both mesh renderers: MatCap, mask tint, wireframe, G-buffer, background. */
const SHADING_WGSL = /* wgsl */ `
${HIDDEN_WGSL}
struct VSOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) quv: vec2f,
  @location(3) maskv: f32,
  // The surface without the Surface Noise preview: what sculpting and picking work on.
  @location(4) base: vec3f,
  @location(5) baseNormal: vec3f,
  // > 0 on a face with a hidden corner: the fragment is dropped (not drawn, not in the G-buffer).
  @location(6) hid: f32,
};

struct FSOut {
  @location(0) color: vec4f,
  @location(1) gpos: vec4f,
  @location(2) gnrm: vec4f,
};

fn hash31(c: vec3f) -> f32 {
  return fract(sin(dot(c, vec3f(127.1, 311.7, 74.7))) * 43758.5453);
}
fn hash33(c: vec3f) -> vec3f {
  return fract(sin(vec3f(dot(c, vec3f(127.1, 311.7, 74.7)), dot(c, vec3f(269.5, 183.3, 246.1)), dot(c, vec3f(113.5, 271.9, 124.6)))) * 43758.5453);
}
fn noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(hash31(i + vec3f(0.0, 1.0, 0.0)), hash31(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y),
    mix(mix(hash31(i + vec3f(0.0, 0.0, 1.0)), hash31(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(hash31(i + vec3f(0.0, 1.0, 1.0)), hash31(i + vec3f(1.0, 1.0, 1.0)), u.x), u.y),
    u.z);
}
fn fbm3(p: vec3f) -> f32 {
  return 0.5 * noise3(p) + 0.3 * noise3(p * 2.03 + 17.0) + 0.2 * noise3(p * 4.01 + 31.0);
}

// Clay Ball relief, in world units (the default sphere has radius 1), like real grey modelling clay:
// fingertip presses of very different sizes (two layers: broad pads and small dabs), short incisions
// left by nails and tools, and a fine grain. Detail finer than a few pixels fades out (pw: world size
// of a pixel) so the surface doesn't shimmer when seen from afar.

struct Press { h: f32, dist: f32, R: f32, t: f32, phase: f32 };

// One rounded pad per 3D cell, overlapping its neighbours; a smooth max keeps the deepest, so once
// subtracted the dents meet in soft ridges. Pads lie flat on the surface (tangent plane) and sink away as their centre
// gets farther from it, so the surface stays covered and nothing pops. R ≤ 0.7 cells: with the 0.3
// squash a pad never reaches past the neighbouring cells, so none is clipped into a straight seam.
fn pressLayer(p: vec3f, n: vec3f, cell: f32, seed: f32) -> Press {
  let i = floor(p / cell);
  var b = Press(0.0, 0.0, 1.0, 1.0, 0.0);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let c = i + vec3f(f32(x), f32(y), f32(z));
        let r = hash33(c + seed);
        let d3 = p - (c + r) * cell;
        let dn = dot(d3, n);
        let d = d3 - n * dn;
        let near = smoothstep(1.0, 0.4, abs(dn) / cell);
        // Oval like a fingertip: squashed along a random axis. Sizes vary a lot.
        let axis = normalize(hash33(c + seed + 19.0) - 0.5);
        let dist = length(d - axis * dot(d, axis) * 0.3);
        let R = cell * (0.25 + 0.45 * r.y * r.y);
        let t = clamp(dist / R, 0.0, 1.0);
        let pad = R * (0.05 + 0.12 * hash31(c + seed + 7.0)) * sqrt(1.0 - t * t) * near;
        let win = pad > b.h;
        // Polynomial smooth max: rounds the valley where two pads meet.
        let k = cell * 0.03;
        let hm = clamp(0.5 + 0.5 * (pad - b.h) / k, 0.0, 1.0);
        let h = mix(b.h, pad, hm) + k * hm * (1.0 - hm);
        b = Press(h, select(b.dist, dist, win), select(b.R, R, win), select(b.t, t, win), select(b.phase, r.z * 6.2832, win));
      }
    }
  }
  return b;
}

// Short straight nicks, a few per area, at random angles in the surface: V-shaped grooves.
fn incisions(p: vec3f, n: vec3f, cell: f32) -> f32 {
  let i = floor(p / cell);
  var g = 0.0;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let c = i + vec3f(f32(x), f32(y), f32(z));
        let r = hash33(c + 41.0);
        let present = step(0.55, hash31(c + 43.0));
        let d3 = p - (c + r) * cell;
        let near = smoothstep(0.8, 0.3, abs(dot(d3, n)) / cell);
        var dir = hash33(c + 47.0) - 0.5;
        dir = normalize(dir - n * dot(dir, n) + vec3f(1e-5));
        let len = cell * (0.15 + 0.35 * r.y);
        let along = clamp(dot(d3, dir), -len, len);
        let off = length(d3 - dir * along - n * dot(d3, n));
        let w = cell * (0.012 + 0.02 * r.z) * (1.0 - 0.7 * abs(along) / len); // tapers at the ends
        g = max(g, present * near * clamp(1.0 - off / w, 0.0, 1.0) * w * 0.8);
      }
    }
  }
  return g;
}

fn clayHeight(p: vec3f, n: vec3f, pw: f32) -> f32 {
  let big = pressLayer(p, n, 0.22, 0.0);
  let small = pressLayer(p, n, 0.07, 101.0);
  // Pressed in, not raised: a fingertip leaves a dent.
  var h = -big.h * smoothstep(1.5, 4.0, 0.22 / pw) - small.h * 0.8 * smoothstep(1.5, 4.0, 0.07 / pw);
  // Fingerprint on the broad pads: faint, broken, wandering ridges.
  let warp = noise3(p * 45.0) - 0.5;
  let wobble = noise3(p * 220.0) - 0.5;
  let breaks = smoothstep(0.3, 0.5, noise3(p * 200.0 + 5.0));
  let spacing = big.R / 14.0;
  let ridges = sin(6.2832 * (big.dist / spacing + warp * 1.2 + wobble * 0.2) + big.phase) * breaks * smoothstep(1.0, 0.7, big.t);
  h += ridges * spacing * 0.06 * smoothstep(3.0, 7.0, spacing / pw);
  // Nicks fade once their width (about 0.0015) drops under a couple of pixels.
  h -= incisions(p, n, 0.06) * smoothstep(0.6, 2.0, 0.0015 / pw);
  // Grain.
  let grainScale = 1.0 / 260.0;
  h += (noise3(p / grainScale) - 0.5) * grainScale * 0.12 * smoothstep(2.5, 6.0, grainScale / pw);
  return h;
}

// Procedural MatCaps (view-space normal → color), no texture assets. All four are lit from the front
// and above, like Gray, so the forms facing the viewer stay in the mid-tones whichever way the model
// turns; they differ in colour, wrap and sheen. Values are display colours (0–255), not linear.
// 0 Gray: light from above, an even falloff into the shadow.
// 1 Studio Clay: warm matte clay, a soft sheen and a cool rim.
// 2 Clay Ball: neutral grey clay, mottled, patted all over with fingertips (see clayHeight).
// 3 Wax: terracotta wax, a soft wrap into warm shadows and a broad sheen.
fn wrapLight(nv: vec3f, L: vec3f, w: f32) -> f32 {
  return clamp((dot(nv, normalize(L)) + w) / (1.0 + w), 0.0, 1.0);
}
fn matcap(nv: vec3f, id: u32, p: vec3f) -> vec3f {
  let z = clamp(nv.z, 0.0, 1.0);
  if (id == 1u) {
    let k = pow(wrapLight(nv, vec3f(-0.25, 0.45, 0.86), 0.1), 1.5);
    let sheen = pow(max(dot(nv, normalize(vec3f(-0.15, 0.4, 0.9))), 0.0), 10.0);
    let rim = pow(1.0 - z, 2.5) * (0.5 + 0.5 * nv.y);
    let dark = vec3f(30.0, 20.0, 15.0);
    let col = mix(dark, vec3f(196.0, 164.0, 128.0), k) + vec3f(34.0, 28.0, 22.0) * sheen + vec3f(48.0, 50.0, 56.0) * rim * 0.6;
    return col / 255.0;
  }
  if (id == 2u) {
    let k = pow(wrapLight(nv, vec3f(0.18, 0.45, 0.87), 0.15), 1.6);
    let rim = pow(1.0 - z, 2.5) * (0.5 + 0.5 * nv.y);
    let sheen = pow(max(dot(nv, normalize(vec3f(0.12, 0.42, 0.9))), 0.0), 8.0);
    let base = mix(vec3f(146.0, 146.0, 142.0), vec3f(170.0, 170.0, 166.0), smoothstep(0.3, 0.7, fbm3(p * 2.5)));
    let col = mix(vec3f(18.0), base, k) + vec3f(40.0) * rim * 0.6 + vec3f(16.0) * sheen;
    return col / 255.0;
  }
  if (id == 3u) {
    let L = normalize(vec3f(-0.22, 0.48, 0.85));
    let k = pow(wrapLight(nv, L, 0.3), 1.35);
    let spec = pow(max(dot(nv, normalize(L + vec3f(0.0, 0.0, 1.0))), 0.0), 18.0);
    let rim = pow(1.0 - z, 3.0) * (0.5 + 0.5 * nv.y);
    let col = mix(vec3f(48.0, 12.0, 6.0), vec3f(186.0, 88.0, 58.0), k) + vec3f(250.0, 200.0, 180.0) * spec * 0.2 + vec3f(230.0, 140.0, 110.0) * rim * 0.3;
    return col / 255.0;
  }
  // Gray (0–255): lit from above and in front, a broad sheen just above the centre, a soft rim on
  // the sides and top, and an even ramp down to near black at the bottom.
  let lin = dot(nv, normalize(vec3f(0.0, 0.42, 0.91)));
  let sheen = pow(max(dot(nv, normalize(vec3f(0.0, 0.4, 0.917))), 0.0), 12.0);
  let rimG = (1.0 - z) * (1.0 - z) * (0.6 + 0.4 * nv.y);
  let sky = pow(max(nv.y, 0.0), 3.0) * pow(1.0 - z, 3.0);
  return vec3f(max(22.0 + 115.0 * lin + 55.0 * sheen + 50.0 * rimG + 30.0 * sky, 5.0) / 255.0);
}

// Double-sided: a surface folded over by Move shows its
// back side shaded (normal flipped) instead of a hole.
@fragment
fn fsMesh(in: VSOut, @builtin(front_facing) front: bool) -> FSOut {
  if (in.hid > 0.0) { discard; }
  let n = select(-1.0, 1.0, front) * normalize(in.normal);
  var ns = n;
  if (u32(cam.options.y) == 2u) {
    // Bump from clayHeight without tangents (surface gradient from screen derivatives); shading only,
    // the G-buffer keeps the true normal for picking.
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    // Toned down: the relief should read as surface texture, not as form.
    let h = 0.3 * clayHeight(in.world, n, max(length(dpx), length(dpy)));
    let hx = dpdx(h);
    let hy = dpdy(h);
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    let grad = sign(det) * (hx * r1 + hy * r2);
    let bumped = abs(det) * n - grad;
    if (dot(bumped, bumped) > 1e-20) { ns = normalize(bumped); }
  }
  let nv = vec3f(dot(ns, cam.right.xyz), dot(ns, cam.up.xyz), -dot(ns, cam.fwd.xyz));
  var col = matcap(nv, u32(cam.options.y), in.world);
  col = mix(col, col * 0.3, clamp(in.maskv, 0.0, 1.0));
  let info = drawInfo();
  // Inactive meshes: greyed and darker.
  if (info.y == 0u) { col = mix(col, vec3f(dot(col, vec3f(0.3, 0.59, 0.11))), 0.7) * 0.7; }
  if (cam.options.x > 0.5) {
    // quv: corner coordinates of the quad (explicit) or grid coordinates (grids): lines at integers.
    let f = fract(in.quv);
    let e = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let line = 1.0 - smoothstep(0.0, fwidth(e) * 1.2, e);
    col = mix(col, vec3f(0.07, 0.07, 0.08), line * 0.8);
  }
  var out: FSOut;
  out.color = vec4f(col, 1.0);
  out.gpos = vec4f(in.base, f32(info.x) + 1.0); // w > 0.5: hit, w − 1: mesh id
  out.gnrm = vec4f(select(-1.0, 1.0, front) * normalize(in.baseNormal), 1.0);
  return out;
}

struct BgOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f };

@vertex
fn vsBg(@builtin(vertex_index) vi: u32) -> BgOut {
  let uv = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  var out: BgOut;
  out.clip = vec4f(uv * 2.0 - 1.0, 1.0, 1.0);
  out.uv = uv;
  return out;
}

@fragment
fn fsBg(in: BgOut) -> FSOut {
  let d = length((in.uv - vec2f(0.5, 0.55)) * vec2f(1.0, 1.25));
  var out: FSOut;
  out.color = vec4f(mix(vec3f(0.30), vec3f(0.13), clamp(d * 1.25, 0.0, 1.0)), 1.0);
  out.gpos = vec4f(0.0);
  out.gnrm = vec4f(0.0);
  return out;
}

// Neutral backdrop: flat grey, a barely-there vertical gradient.
@fragment
fn fsBgNeutral(in: BgOut) -> FSOut {
  var out: FSOut;
  out.color = vec4f(mix(vec3f(0.205), vec3f(0.175), in.uv.y), 1.0);
  out.gpos = vec4f(0.0);
  out.gnrm = vec4f(0.0);
  return out;
}
`

export const RENDER_WGSL = /* wgsl */ `
${CAMERA_STRUCT}
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> normals: array<vec4f>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read> quads: array<vec4u>;
struct Draw { id: u32, isActive: u32, previewOn: u32, _a: u32, preview: array<vec4f, 3>, noise: SurfaceNoise };
@group(0) @binding(5) var<uniform> draw: Draw;
fn drawInfo() -> vec2u { return vec2u(draw.id, draw.isActive); }
${PREVIEW_WGSL('draw')}
${NOISE_PREVIEW_WGSL('draw')}
${SHADING_WGSL}
// Vertex pulling: no vertex/index buffers, 6 vertices per quad fetched from storage.
@vertex
fn vsMesh(@builtin(vertex_index) vi: u32) -> VSOut {
  var corners = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
  var uvs = array<vec2f, 4>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let corner = corners[vi % 6u];
  let q = quads[vi / 6u];
  let idx = q[corner];
  let mv = maskOf(mask[idx]);
  let p = previewed(positions[idx].xyz, mv);
  let n = previewedNormal(normals[idx].xyz, mv);
  let d = displaced(p, n, mv);
  var out: VSOut;
  out.clip = cam.viewProj * vec4f(d.pos, 1.0);
  out.world = d.pos;
  out.normal = d.normal;
  out.base = p;
  out.baseNormal = n;
  out.quv = uvs[corner];
  out.maskv = mv;
  out.hid = select(0.0, 1.0, isHidden(mask[idx]));
  return out;
}

`

/**
 * Grid renderer: one instance per visible render tile, all sharing one index buffer per LOD. With
 * G = 0 a tile is a 16 × 16 quad block of a grid (vertex id = vy · 17 + vx; LOD l keeps every 2^l-th
 * vertex) drawn once per LOD from that LOD's visible list; otherwise it is G whole grids
 * (vertex id = j · S² + vy · S + vx), LOD 0 only. A vertex on a block edge facing a coarser block
 * is moved onto that block's edge segment, so neighbors never crack. Normals come from the full-
 * resolution grid neighbors (detail still shades at coarse LOD); the mask from w.
 */
export const RENDER_GRID_WGSL = /* wgsl */ `
${CAMERA_STRUCT}
struct GridRender { S: u32, B: u32, G: u32, numGrids: u32, lodStride: u32, drawId: u32, isActive: u32, previewOn: u32, preview: array<vec4f, 3>, noise: SurfaceNoise };
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> nbTable: array<u32>;
@group(0) @binding(3) var<uniform> grid: GridRender;
@group(0) @binding(4) var<storage, read> visible: array<u32>; // this LOD's visible tiles (dynamic offset)
@group(0) @binding(5) var<storage, read> lodInfo: array<u32>; // whole buffer: LOD of tile r at LOD_LEVELS·stride + r
${gridCommonWgsl('nbTable')}
fn drawInfo() -> vec2u { return vec2u(grid.drawId, grid.isActive); }
${PREVIEW_WGSL('grid')}
${NOISE_PREVIEW_WGSL('grid')}
${SHADING_WGSL}

const LOD_LEVELS = ${LOD_LEVELS}u;

fn previewedSample(v: vec4f) -> vec4f { return vec4f(previewed(v.xyz, v.w), v.w); }
fn samplePos(g: u32, x: u32, y: u32) -> vec4f { return previewedSample(positions[(g * grid.S + y) * grid.S + x]); }

fn stepPos(g: u32, p: vec2i, fallback: vec3f) -> vec3f {
  let S = i32(grid.S);
  let s = resolveSample(g, p, S);
  if (!s.ok) { return fallback; }
  return previewedSample(positions[sampleIndex(s.g, s.p, S)]).xyz;
}

fn sampleNormal(g: u32, x: u32, y: u32) -> vec3f {
  let at = vec2i(i32(x), i32(y));
  let p = samplePos(g, x, y).xyz;
  return cross(stepPos(g, at + vec2i(1, 0), p) - stepPos(g, at - vec2i(1, 0), p),
               stepPos(g, at + vec2i(0, 1), p) - stepPos(g, at - vec2i(0, 1), p));
}

fn tileStep(r: u32) -> u32 { return 1u << lodInfo[LOD_LEVELS * grid.lodStride + r]; }

// Step of the block across the edge of ours that sample (x, y) lies on; q is a sample just across.
fn neighborStep(g: u32, q: vec2i) -> u32 {
  let s = resolveSample(g, q, i32(grid.S));
  if (!s.ok) { return 1u; }
  let B = grid.B;
  return tileStep(s.g * B * B + min(u32(s.p.y) / 16u, B - 1u) * B + min(u32(s.p.x) / 16u, B - 1u));
}

@vertex
fn vsGrid(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VSOut {
  let S = grid.S;
  let tile = visible[inst];
  var out: VSOut;
  if (grid.G > 0u) {
    let per = S * S;
    let g = tile * grid.G + vi / per;
    let x = (vi % per) % S;
    let y = (vi % per) / S;
    if (g >= grid.numGrids) {
      out.clip = vec4f(0.0, 0.0, 2.0, 1.0); // degenerate, clipped
      return out;
    }
    let v = samplePos(g, x, y);
    let n = sampleNormal(g, x, y);
    let d = displaced(v.xyz, n, maskOf(v.w));
    out.clip = cam.viewProj * vec4f(d.pos, 1.0);
    out.world = d.pos;
    out.normal = d.normal;
    out.base = v.xyz;
    out.baseNormal = n;
    out.quv = vec2f(f32(x), f32(y));
    out.maskv = maskOf(v.w);
    out.hid = select(0.0, 1.0, isHidden(v.w));
    return out;
  }
  let B = grid.B;
  let g = tile / (B * B);
  let x0 = ((tile % (B * B)) % B) * 16u;
  let y0 = ((tile % (B * B)) / B) * 16u;
  let vx = vi % 17u;
  let vy = vi / 17u;
  var a = vec2u(x0 + vx, y0 + vy);
  var b = a;
  var f = 0.0;
  let alongX = vy == 0u || vy == 16u;
  let alongY = vx == 0u || vx == 16u;
  if (alongX != alongY) {
    var q = vec2i(i32(a.x) - 1, i32(a.y));
    if (vy == 0u) { q = vec2i(i32(a.x), i32(a.y) - 1); }
    else if (vy == 16u) { q = vec2i(i32(a.x), i32(a.y) + 1); }
    else if (vx == 16u) { q = vec2i(i32(a.x) + 1, i32(a.y)); }
    let sn = max(tileStep(tile), neighborStep(g, q));
    let t = select(vy, vx, alongX);
    let rest = t % sn;
    if (rest != 0u) {
      if (alongX) { a.x -= rest; b = vec2u(a.x + sn, a.y); }
      else { a.y -= rest; b = vec2u(a.x, a.y + sn); }
      f = f32(rest) / f32(sn);
    }
  }
  let va = samplePos(g, a.x, a.y);
  var v = va;
  var n = sampleNormal(g, a.x, a.y);
  var mv = maskOf(va.w);
  var hidden = isHidden(va.w);
  var d = displaced(va.xyz, n, mv);
  if (f > 0.0) {
    // On the edge segment of the coarser block: between the displaced samples, so neighbors never crack.
    let vb = samplePos(g, b.x, b.y);
    let nb = sampleNormal(g, b.x, b.y);
    let db = displaced(vb.xyz, nb, maskOf(vb.w));
    mv = mix(mv, maskOf(vb.w), f);
    hidden = hidden || isHidden(vb.w);
    d = Displaced(mix(d.pos, db.pos, f), mix(normalize(d.normal), normalize(db.normal), f));
    v = mix(va, vb, f);
    n = mix(normalize(n), normalize(nb), f);
  }
  out.clip = cam.viewProj * vec4f(d.pos, 1.0);
  out.world = d.pos;
  out.normal = d.normal;
  out.base = v.xyz;
  out.baseNormal = n;
  out.quv = vec2f(f32(x0 + vx), f32(y0 + vy));
  out.maskv = mv;
  out.hid = select(0.0, 1.0, hidden);
  return out;
}
`

/** Tile machinery shared by engine.ts and the sculpt kernels. Offsets are u32 indices into \`tiles\`. */
export const TILE = 256
export const MAX_DABS_PER_FRAME = 64
/** Centers of an agent's RBF deformation (handles and pins, mirrors included). */
export const MAX_RBF_CENTERS = 256
export const DAB_SLOTS = MAX_DABS_PER_FRAME * 2 // primary + mirrored
/** Tile lists (and their indirect args): one per dab slot, then the special lists below. */
export const SLOT_MOVE = DAB_SLOTS
export const SLOT_ALL = DAB_SLOTS + 1
export const SLOT_REFIT = DAB_SLOTS + 2
export const SLOT_NORMALS = DAB_SLOTS + 3
export const SLOT_SWAP = DAB_SLOTS + 4
export const SLOT_COUNT = DAB_SLOTS + 5
/** Undo records kept per mesh (ring). */
export const MAX_RECORDS = 128
export const ACC_STRIDE = 8
export const ACC_BASE = 4
export const HIST_BASE = ACC_BASE + DAB_SLOTS * ACC_STRIDE
/** Tile count of each list (the indirect x is capped at MAX_GROUPS; kernels loop over the rest). */
export const COUNT_BASE = HIST_BASE + MAX_RECORDS * 4
export const TILE_BASE = COUNT_BASE + Math.ceil(SLOT_COUNT / 4) * 4
/** WebGPU's guaranteed workgroups per dispatch dimension. */
export const MAX_GROUPS = 65535

/**
 * Sculpt kernels (local sculpting). The mesh is split into tiles of TILE vertices
 * (Morton order, see tiles.ts); one workgroup handles one tile. Per dab:
 *   cullDab   one thread per tile: tiles whose bounds reach the dab → tile list + indirect args,
 *             and copy-on-write undo: the first touch in a stroke reserves an arena block
 *   saveTiles copies the newly reserved tiles into the undo arena
 *   reduce / apply / smooth / refit   indirect, only on the listed tiles
 * At the end of the frame collectDirty lists moved tiles plus their neighbors for normals.
 *
 * Bindings stay within 9 storage buffers (Apple adapters expose 10). \`topo\` packs, in order:
 * vertex-neighbor CSR (base 0), vertex-face CSR (vfBase), quads (quadBase), tile vertex
 * order (orderBase), tile adjacency CSR (tileAdjBase). \`tiles\` packs: block allocation head,
 * clay-plane accumulators, undo history [start, end) per record, then per tile: bounds (8),
 * stamp, block, pending, dirty, then block → tile and the tile lists.
 * \`temp\` is the smooth scratch of explicit meshes.
 * The same source compiles for explicit meshes and for grids (GRID): grids have no normals, mask
 * or temp buffers (normals come from the grid neighbors, the mask lives in positions.w) and
 * \`topo\` is their neighbor table.
 * Indirect args live alone in group 1, used only by the kernels that append to lists, so an
 * indirect dispatch never sees them bound as storage.
 */
export const sculptWgsl = (grid: boolean): string => /* wgsl */ `
${CAMERA_STRUCT}
const GRID = ${grid};
struct Brush {
  kind: u32, dabCount: u32, sym: u32, numVerts: u32,
  numFaces: u32, vfBase: u32, quadBase: u32, record: u32,
  sign: f32, intensity: f32, falloff: f32, depth: f32,
  fill: f32, clampK: f32, shape: f32, drawId: f32, // drawId: mesh of the shown mesh (G-buffer w − 1)
  moveDelta: vec4f,
  moveCenter: vec4f, // xyz, w = radius
  numTiles: u32, orderBase: u32, tileAdjBase: u32, strokeId: u32,
  arenaCap: u32, listBase: u32, renderTiles: u32, lodStride: u32,
  gridInfo: vec4u, // grids: S, main tiles per side B, tiles per grid T, grids per tile G (0 = tiles inside grids)
  gridFlags: vec4u, // x: 1 = closed mesh (tiles facing away can be culled); y: dabs laid so far in this stroke
  xform: array<vec4f, 3>, // gizmo: affine transform rows; measureBounds: xform[0].x = 1 skips masked vertices
  previewOn: vec4u, // x: 1 while a gizmo drag previews \`preview\` on the shown mesh (render only, see previewed)
  preview: array<vec4f, 3>,
  alpha: vec4f, // x: 1 = the dab shape comes from alphaTex; y: its radial curve exponent (0 = none); z: 1 = separate imprints; w: Tilt
  fixedPlane: array<vec4f, 2>, // [0].w = 1: every dab works toward this plane (point [0].xyz, normal [1].xyz), not the one under it; [1].w: Round
  noise: SurfaceNoise, // Surface Noise of this mesh: margin of the render culling; of the op: what noiseApply bakes
};
struct DabIn { screen: vec2f, dir: vec2f, pressure: f32, radiusPx: f32, spacing: f32, baseRadiusPx: f32 };
struct Dab { center: vec3f, radius: f32, tangent: vec3f, pressure: f32, view: vec3f, valid: f32, baseRadius: f32, reach: f32 };

const BRUSH_CLAYBUILD = 0u;
const BRUSH_CLAYSTRIPS = 2u;
const BRUSH_STANDARD = 3u;
const BRUSH_NUDGE = 4u;
const BRUSH_MASK = 6u;
const BRUSH_DAM = 7u;
const BRUSH_POLISH = 8u;
const BRUSH_INFLATE = 10u;
const BRUSH_RAKE = 11u;
const RAKE_RIDGE = 0.25; // Rake: height of the ridges left between the tines above the plane, × groove depth
const RAKE_X2 = 0.238; // mean squared distance from the center, × radius², under the bell 1 − smoothstep(0, 1, d)
const CLAY_TILT = 3.0; // lean of the clay plane at Tilt 1, in layer heights from the dab's center to its rim
const INFLATE_DEPTH = 3.0; // how far along the view Inflate's column reaches, × radius
const FIXED = 256.0;
const REF_SPACING = 0.05; // the default stroke spacing: per-dab amounts are calibrated at this spacing
const TILE = ${TILE}u;
const NO_VERTEX = 0xffffffffu;
const ACC_STRIDE = ${ACC_STRIDE}u;
const ACC_BASE = ${ACC_BASE}u;
const HIST_BASE = ${HIST_BASE}u;
const COUNT_BASE = ${COUNT_BASE}u;
const TILE_BASE = ${TILE_BASE}u;
const MAX_GROUPS = ${MAX_GROUPS}u;
const LOD_LEVELS = ${LOD_LEVELS}u;
const LOD_TARGET_PX = ${LOD_TARGET_PX};
const SLOT_MOVE = ${SLOT_MOVE}u;
const SLOT_ALL = ${SLOT_ALL}u;
const SLOT_REFIT = ${SLOT_REFIT}u;
const SLOT_NORMALS = ${SLOT_NORMALS}u;
const SLOT_SWAP = ${SLOT_SWAP}u;

@group(0) @binding(0) var<uniform> brush: Brush;
@group(0) @binding(1) var<uniform> cam: Camera;
@group(0) @binding(2) var<uniform> dabIndex: vec4u;
@group(0) @binding(3) var<uniform> dabsIn: array<DabIn, ${MAX_DABS_PER_FRAME}>;
@group(0) @binding(4) var<storage, read_write> dabs: array<Dab>;
@group(0) @binding(5) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> normals: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> mask: array<f32>;
@group(0) @binding(8) var<storage, read_write> tiles: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> topo: array<u32>; // grids: the grid neighbor table
@group(0) @binding(10) var<storage, read_write> temp: array<vec4f>;
@group(0) @binding(11) var<storage, read_write> arena: array<vec4f>; // undo blocks: TILE × (xyz, mask)
@group(0) @binding(12) var gpos: texture_2d<f32>;
@group(0) @binding(13) var selTex: texture_2d<f32>; // Mask Rect / Lasso: the selection, in device px
@group(0) @binding(14) var alphaTex: texture_2d<f32>; // brush alpha (r32float, not filterable)
@group(0) @binding(15) var<uniform> rbf: array<vec4f, ${2 * MAX_RBF_CENTERS}>; // agent deform: per center (xyz, support radius), (weight xyz, 0)
@group(1) @binding(0) var<storage, read_write> args: array<atomic<u32>>; // x, y, z, _ per slot
// Grid render culling only (its own group 1 layout): drawIndexedIndirect args and visible tiles.
@group(1) @binding(1) var<storage, read_write> drawArgs: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> visible: array<u32>;

${gridCommonWgsl('topo')}
${HIDDEN_WGSL}
${NOISE_WGSL('brush')}

// ---------------------------------------------------------------- tiles

fn boundsAt(t: u32) -> u32 { return TILE_BASE + t * 8u; }
fn stampAt(t: u32) -> u32 { return TILE_BASE + brush.numTiles * 8u + t; }
fn blockAt(t: u32) -> u32 { return TILE_BASE + brush.numTiles * 9u + t; }
fn pendingAt(t: u32) -> u32 { return TILE_BASE + brush.numTiles * 10u + t; }
fn dirtyAt(t: u32) -> u32 { return TILE_BASE + brush.numTiles * 11u + t; }
fn blockTileAt(b: u32) -> u32 { return TILE_BASE + brush.numTiles * 12u + b; }
fn listAt(slot: u32, k: u32) -> u32 { return brush.listBase + slot * brush.numTiles + k; }

// Vertex (sample) handled by thread li of tile t, or NO_VERTEX. Grids: a tile is G whole grids
// (small grids), or a 16 × 16 block of one grid plus two tail tiles per grid for the last column
// and the last row (S = 16·B + 1).
fn tileVertex(t: u32, li: u32) -> u32 {
  if (!GRID) { return topo[brush.orderBase + t * TILE + li]; }
  let S = brush.gridInfo.x;
  let B = brush.gridInfo.y;
  let G = brush.gridInfo.w;
  let per = S * S;
  if (G > 0u) {
    let g = t * G + li / per;
    if (li >= G * per || g >= brush.numFaces) { return NO_VERTEX; }
    return g * per + li % per;
  }
  let T = brush.gridInfo.z;
  let g = t / T;
  let k = t % T;
  let Q = S - 1u;
  var x = Q;
  var y = li;
  if (k < B * B) {
    x = (k % B) * 16u + li % 16u;
    y = (k / B) * 16u + li / 16u;
  } else if (k == B * B) {
    if (li > Q) { return NO_VERTEX; }
  } else {
    if (li >= Q) { return NO_VERTEX; }
    x = li;
    y = Q;
  }
  return (g * S + y) * S + x;
}

// The mask channel as stored: mask + HIDDEN_OFFSET on hidden vertices (see HIDDEN_WGSL).
fn rawMask(i: u32) -> f32 {
  if (GRID) { return positions[i].w; }
  return mask[i];
}

fn setRawMask(i: u32, m: f32) {
  if (GRID) { positions[i].w = m; } else { mask[i] = m; }
}

// What sculpting sees: a hidden vertex is fully masked, so no brush or gizmo moves it.
fn maskAt(i: u32) -> f32 {
  let raw = rawMask(i);
  return select(raw, 1.0, isHidden(raw));
}

// Mask edits (pen, invert, clear, blur, Rect / Lasso) leave hidden vertices as they are.
fn setMask(i: u32, m: f32) {
  if (!isHidden(rawMask(i))) { setRawMask(i, m); }
}

fn setPos(i: u32, p: vec3f) {
  if (GRID) { positions[i] = vec4f(p, positions[i].w); } else { positions[i] = vec4f(p, 1.0); }
}

struct GridPoint { g: u32, p: vec2i };

fn gridPoint(i: u32) -> GridPoint {
  let S = brush.gridInfo.x;
  let r = i % (S * S);
  return GridPoint(i / (S * S), vec2i(i32(r % S), i32(r / S)));
}

// Position one step away on the grid (across seams); fallback on an open boundary.
fn gridStep(at: GridPoint, d: vec2i, fallback: vec3f) -> vec3f {
  let S = i32(brush.gridInfo.x);
  let s = resolveSample(at.g, at.p + d, S);
  if (!s.ok) { return fallback; }
  return positions[sampleIndex(s.g, s.p, S)].xyz;
}

// Explicit meshes keep vertex normals in a buffer; grids compute them from the 4 neighbors.
fn normalAt(i: u32) -> vec3f {
  if (!GRID) { return normals[i].xyz; }
  let at = gridPoint(i);
  let p = positions[i].xyz;
  let n = cross(gridStep(at, vec2i(1, 0), p) - gridStep(at, vec2i(-1, 0), p), gridStep(at, vec2i(0, 1), p) - gridStep(at, vec2i(0, -1), p));
  let l = length(n);
  return select(vec3f(0.0, 0.0, 1.0), n / l, l > 1e-20);
}

// Mean of the neighbors (grids: the 4 grid neighbors, one-sided on open boundaries).
fn neighborMean(i: u32) -> vec3f {
  if (GRID) {
    let at = gridPoint(i);
    let S = i32(brush.gridInfo.x);
    var sum = vec3f(0.0);
    var n = 0.0;
    for (var k = 0; k < 4; k++) {
      let d = select(select(vec2i(0, -1), vec2i(0, 1), k == 2), select(vec2i(-1, 0), vec2i(1, 0), k == 0), k < 2);
      let s = resolveSample(at.g, at.p + d, S);
      if (s.ok) {
        sum += positions[sampleIndex(s.g, s.p, S)].xyz;
        n += 1.0;
      }
    }
    return select(positions[i].xyz, sum / n, n > 0.0);
  }
  let s0 = topo[i];
  let s1 = topo[i + 1u];
  if (s1 <= s0) { return positions[i].xyz; }
  var avg = vec3f(0.0);
  for (var k = s0; k < s1; k++) { avg += positions[topo[k]].xyz; }
  return avg / f32(s1 - s0);
}
fn listTile(slot: u32, k: u32) -> u32 { return atomicLoad(&tiles[listAt(slot, k)]); }

fn appendTile(slot: u32, t: u32) {
  let k = atomicAdd(&tiles[COUNT_BASE + slot], 1u);
  atomicStore(&tiles[listAt(slot, k)], t);
  atomicMax(&args[slot * 4u], min(k + 1u, MAX_GROUPS));
}

// Tile count of a list, uniform across the workgroup (list kernels loop k += MAX_GROUPS).
var<workgroup> wgCount: u32;
fn listCount(slot: u32, li: u32) -> u32 {
  if (li == 0u) { wgCount = atomicLoad(&tiles[COUNT_BASE + slot]); }
  return workgroupUniformLoad(&wgCount);
}

fn loadF(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&tiles[i])); }

/** Distance from c to the tile's bounding box (0 inside). */
fn tileDistance(t: u32, c: vec3f) -> f32 {
  let b = boundsAt(t);
  let lo = vec3f(loadF(b), loadF(b + 1u), loadF(b + 2u));
  let hi = vec3f(loadF(b + 4u), loadF(b + 5u), loadF(b + 6u));
  return length(max(lo - c, vec3f(0.0)) + max(c - hi, vec3f(0.0)));
}

/** Whether the tile's bounding box may reach Inflate's view column (see applyDabAt). */
fn tileInColumn(t: u32, dab: Dab) -> bool {
  let b = boundsAt(t);
  let lo = vec3f(loadF(b), loadF(b + 1u), loadF(b + 2u));
  let hi = vec3f(loadF(b + 4u), loadF(b + 5u), loadF(b + 6u));
  let half = (hi - lo) * 0.5;
  let rel = (lo + hi) * 0.5 - dab.center;
  let along = dot(rel, dab.view);
  if (abs(along) >= INFLATE_DEPTH * dab.radius + dot(half, abs(dab.view))) { return false; }
  return length(rel - dab.view * along) < dab.radius + length(half);
}

// Marks a tile as touched by the current stroke. First touch: reserve an undo block (ring
// allocator) and flag the tile for saveTiles, which copies it before anything modifies it.
fn touch(t: u32, moves: bool) {
  if (moves) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  if (atomicExchange(&tiles[stampAt(t)], brush.strokeId) == brush.strokeId) { return; }
  let blk = atomicAdd(&tiles[0], 1u);
  atomicStore(&tiles[blockAt(t)], blk);
  atomicStore(&tiles[blockTileAt(blk % brush.arenaCap)], t);
  atomicStore(&tiles[pendingAt(t)], 1u);
  atomicMax(&tiles[HIST_BASE + brush.record * 4u + 1u], blk + 1u);
}

@compute @workgroup_size(1)
fn beginRecord() {
  let h = atomicLoad(&tiles[0]);
  atomicStore(&tiles[HIST_BASE + brush.record * 4u], h);
  atomicStore(&tiles[HIST_BASE + brush.record * 4u + 1u], h);
}

@compute @workgroup_size(64)
fn cullDab(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 64u, 0u, 0u);
  let t = gid.x;
  if (t >= brush.numTiles) { return; }
  let slot = dabIndex.x;
  let dab = dabs[slot];
  if (dab.valid < 0.5) { return; }
  if (brush.kind == BRUSH_INFLATE) {
    if (!tileInColumn(t, dab)) { return; }
  } else if (tileDistance(t, dab.center) >= dab.radius) { return; }
  appendTile(slot, t);
  touch(t, brush.kind != BRUSH_MASK);
}

@compute @workgroup_size(64)
fn cullMove(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 64u, 0u, 0u);
  let t = gid.x;
  if (t >= brush.numTiles) { return; }
  let c = brush.moveCenter.xyz;
  let R = brush.moveCenter.w;
  var hit = tileDistance(t, c) < R;
  if (brush.sym != 0u) { hit = hit || tileDistance(t, vec3f(-c.x, c.y, c.z)) < R; }
  if (!hit) { return; }
  appendTile(SLOT_MOVE, t);
  touch(t, true);
}

@compute @workgroup_size(64)
fn cullAll(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 64u, 0u, 0u);
  let t = gid.x;
  if (t >= brush.numTiles) { return; }
  appendTile(SLOT_ALL, t);
  touch(t, false);
}

var<workgroup> wgFlag: u32;

fn saveTilesAt(wid: vec3u, li: u32) {
  let t = listTile(dabIndex.x, wid.x);
  if (li == 0u) { wgFlag = atomicExchange(&tiles[pendingAt(t)], 0u); }
  if (workgroupUniformLoad(&wgFlag) == 0u) { return; }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let b = atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap;
  arena[b * TILE + li] = vec4f(positions[i].xyz, rawMask(i));
}

@compute @workgroup_size(256)
fn saveTiles(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { saveTilesAt(vec3u(k, 0u, 0u), li); }
}

// Undo and redo are the same operation: swap the record's saved tiles with the live ones.
// A record whose oldest block was overwritten by the ring is skipped (zero workgroups).
@compute @workgroup_size(1)
fn prepareSwap() {
  let h = HIST_BASE + brush.record * 4u;
  let start = atomicLoad(&tiles[h]);
  var n = 0u;
  if (atomicLoad(&tiles[0]) - start <= brush.arenaCap) { n = atomicLoad(&tiles[h + 1u]) - start; }
  atomicStore(&tiles[COUNT_BASE + SLOT_SWAP], n);
  atomicStore(&args[SLOT_SWAP * 4u], min(n, MAX_GROUPS));
}

fn swapBlocksAt(wid: vec3u, li: u32) {
  let b = (atomicLoad(&tiles[HIST_BASE + brush.record * 4u]) + wid.x) % brush.arenaCap;
  let t = atomicLoad(&tiles[blockTileAt(b)]);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 3u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let saved = arena[b * TILE + li];
  arena[b * TILE + li] = vec4f(positions[i].xyz, rawMask(i));
  setPos(i, saved.xyz);
  setRawMask(i, saved.w);
}

@compute @workgroup_size(256)
fn swapBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_SWAP, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { swapBlocksAt(vec3u(k, 0u, 0u), li); }
}

// A stamp being dragged: the tiles the stroke touched go back to how it found them (their undo blocks
// stay), before the stamp is applied again at its new size and turn.
fn restoreBlocksAt(wid: vec3u, li: u32) {
  let b = (atomicLoad(&tiles[HIST_BASE + brush.record * 4u]) + wid.x) % brush.arenaCap;
  let t = atomicLoad(&tiles[blockTileAt(b)]);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 3u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let saved = arena[b * TILE + li];
  setPos(i, saved.xyz);
  setRawMask(i, saved.w);
}

@compute @workgroup_size(256)
fn restoreBlocks(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_SWAP, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { restoreBlocksAt(vec3u(k, 0u, 0u), li); }
}

// Dirty bit 1: positions moved (normals of the tile and its neighbors); bit 2: bounds stale.
@compute @workgroup_size(64)
fn collectDirty(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 64u, 0u, 0u);
  let t = gid.x;
  if (t >= brush.numTiles) { return; }
  let d = atomicLoad(&tiles[dirtyAt(t)]);
  if ((d & 2u) != 0u) { appendTile(SLOT_REFIT, t); }
  if (GRID) { return; }
  var need = d != 0u;
  let a = brush.tileAdjBase;
  for (var k = topo[a + t]; k < topo[a + t + 1u] && !need; k++) {
    need = atomicLoad(&tiles[dirtyAt(topo[k])]) != 0u;
  }
  if (need) { appendTile(SLOT_NORMALS, t); }
}

var<workgroup> sP: array<vec4f, 256>;
var<workgroup> sN: array<vec4f, 256>;

fn refit(t: u32, li: u32, valid: bool) {
  var i = NO_VERTEX;
  if (valid) { i = tileVertex(t, li); }
  var lo = vec3f(3.0e38);
  var hi = vec3f(-3.0e38);
  if (i != NO_VERTEX) {
    lo = positions[i].xyz;
    hi = lo;
  }
  // A 16 × 16 grid block renders the quads up to the next block's first row and column: include them.
  let B = brush.gridInfo.y;
  if (GRID && valid && brush.gridInfo.w == 0u && t % brush.gridInfo.z < B * B && li < 33u) {
    let S = brush.gridInfo.x;
    let k = t % brush.gridInfo.z;
    let x0 = (k % B) * 16u;
    let y0 = (k / B) * 16u;
    var x = x0 + 16u;
    var y = y0 + li - 17u;
    if (li < 17u) { x = x0 + li; y = y0 + 16u; }
    let q = positions[((t / brush.gridInfo.z) * S + y) * S + x].xyz;
    lo = min(lo, q);
    hi = max(hi, q);
  }
  sP[li] = vec4f(lo, 0.0);
  sN[li] = vec4f(hi, 0.0);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sP[li] = min(sP[li], sP[li + s]);
      sN[li] = max(sN[li], sN[li + s]);
    }
    workgroupBarrier();
  }
  if (li == 0u && valid) {
    let b = boundsAt(t);
    for (var c = 0u; c < 3u; c++) {
      atomicStore(&tiles[b + c], bitcast<u32>(sP[0][c]));
      atomicStore(&tiles[b + 4u + c], bitcast<u32>(sN[0][c]));
    }
  }
}

fn refitTilesAt(wid: vec3u, li: u32) {
  refit(listTile(dabIndex.x, wid.x), li, true);
}

@compute @workgroup_size(256)
fn refitTiles(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { refitTilesAt(vec3u(k, 0u, 0u), li); }
}

// Grid render tiles inside the view frustum → visible list + instance count (one thread per render tile).
fn cullPreview(p: vec3f, maskv: f32) -> vec3f {
  if (brush.previewOn.x == 0u) { return p; }
  let q = vec3f(dot(brush.preview[0], vec4f(p, 1.0)), dot(brush.preview[1], vec4f(p, 1.0)), dot(brush.preview[2], vec4f(p, 1.0)));
  return mix(p, q, 1.0 - maskv);
}
fn cullSample(i: u32) -> vec3f { return cullPreview(positions[i].xyz, maskOf(positions[i].w)); }

@compute @workgroup_size(64)
fn cullRender(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 64u, 0u, 0u);
  let r = gid.x;
  if (r >= brush.renderTiles) { return; }
  var t = r;
  let B = brush.gridInfo.y;
  if (brush.gridInfo.w == 0u) { t = (r / (B * B)) * brush.gridInfo.z + r % (B * B); }
  let b = boundsAt(t);
  let lo = vec3f(loadF(b), loadF(b + 1u), loadF(b + 2u));
  let hi = vec3f(loadF(b + 4u), loadF(b + 5u), loadF(b + 6u));
  // Per clip plane: is some corner on the inner side of it?
  var lowOk = vec3<bool>(false);
  var highOk = vec3<bool>(false);
  // During a gizmo preview the tile lies between its box and the transformed box: test both.
  let corners = select(8u, 16u, brush.previewOn.x != 0u);
  // The Surface Noise preview moves samples by at most its amplitude.
  let margin = brush.noise.params.y * brush.noise.params.z;
  let clo = lo - margin;
  let chi = hi + margin;
  for (var c = 0u; c < corners; c++) {
    var p = vec3f(select(clo.x, chi.x, (c & 1u) != 0u), select(clo.y, chi.y, (c & 2u) != 0u), select(clo.z, chi.z, (c & 4u) != 0u));
    if (c >= 8u) { p = cullPreview(p, 0.0); }
    let q = cam.viewProj * vec4f(p, 1.0);
    lowOk = lowOk | (vec3f(q.x, q.y, q.z) >= vec3f(-q.w, -q.w, 0.0));
    highOk = highOk | (q.xyz <= vec3f(q.w));
  }
  // LOD of block tiles: the coarsest step (1..16 samples) that keeps rendered quads around
  // LOD_TARGET_PX on screen, from the tile's nearest depth. Stored for every tile (visible or not)
  // because the vertex shader snaps edges to the neighbors' steps.
  var lod = 0u;
  if (brush.gridInfo.w == 0u) {
    let ext = length(hi - lo);
    let depth = select(max(dot((lo + hi) * 0.5 - cam.pos.xyz, cam.fwd.xyz) - 0.5 * ext, 1e-4), cam.viewport.w, cam.viewport.w > 0.0);
    let pxPerQuad = (ext / 22.6) * cam.viewport.y / (2.0 * depth * cam.viewport.z); // 22.6 = 16·√2
    lod = u32(clamp(floor(log2(LOD_TARGET_PX / max(pxPerQuad, 1e-6))), 0.0, f32(LOD_LEVELS - 1u)));
  }
  visible[LOD_LEVELS * brush.lodStride + r] = lod;
  if (!(all(lowOk) && all(highOk))) { return; }
  // Closed meshes: skip blocks whose macro normal (from the block's corners) faces well away from
  // the camera. The margin keeps silhouettes and curved or folded blocks.
  if (brush.gridInfo.w == 0u && brush.gridFlags.x != 0u) {
    let S = brush.gridInfo.x;
    let k = r % (B * B);
    let g = r / (B * B);
    let x0 = (k % B) * 16u;
    let y0 = (k / B) * 16u;
    let base = g * S * S;
    let p00 = cullSample(base + y0 * S + x0);
    let p11 = cullSample(base + (y0 + 16u) * S + x0 + 16u);
    let p10 = cullSample(base + y0 * S + x0 + 16u);
    let p01 = cullSample(base + (y0 + 16u) * S + x0);
    let n = cross(p11 - p00, p01 - p10);
    let toCam = select(cam.pos.xyz - (p00 + p11 + p10 + p01) * 0.25, -cam.fwd.xyz, cam.viewport.w > 0.0);
    if (dot(n, toCam) < -0.3 * length(n) * length(toCam)) { return; }
  }
  let k = atomicAdd(&drawArgs[lod * 5u + 1u], 1u);
  visible[lod * brush.lodStride + k] = r;
}

@compute @workgroup_size(256)
fn refitAll(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x + wid.y * nwg.x;
  refit(t, li, t < brush.numTiles);
}

// ---------------------------------------------------------------- brushes

fn falloff(d: f32) -> f32 { return falloffFrom(d, 0.5); }

// Radial curve flat up to \`inner0\` (at zero falloff). Falloff in [-1, 1]: negative =
// harder edge, positive = softer.
fn falloffFrom(d: f32, inner0: f32) -> f32 {
  let inner = clamp(inner0 - 0.5 * brush.falloff, 0.0, 0.95);
  return 1.0 - smoothstep(inner, 1.0, d);
}

// Brush alpha at (u, v) in the brush frame, [-1, 1]²: u along the stroke (image x), v toward the
// screen top (image rows go down). Bilinear by hand: r32float can't be sampled with filtering.
fn alphaAt(u: f32, v: f32) -> f32 {
  let size = vec2i(textureDimensions(alphaTex));
  let p = vec2f(u * 0.5 + 0.5, 0.5 - v * 0.5) * vec2f(size) - 0.5;
  let i = vec2i(floor(p));
  let w = p - floor(p);
  let hi = size - vec2i(1);
  let a = textureLoad(alphaTex, clamp(i, vec2i(0), hi), 0).r;
  let b = textureLoad(alphaTex, clamp(i + vec2i(1, 0), vec2i(0), hi), 0).r;
  let c = textureLoad(alphaTex, clamp(i + vec2i(0, 1), vec2i(0), hi), 0).r;
  let d = textureLoad(alphaTex, clamp(i + vec2i(1, 1), vec2i(0), hi), 0).r;
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Dabs are discrete: the alpha averaged along the stroke over one dab spacing (a fraction of the
// diameter, so 2 × spacing in u) makes their sum the swept shape, and a sharp tip like
// DamStandard's doesn't leave a pit at every dab.
fn sweptAlpha(u: f32, v: f32, spacing: f32) -> f32 {
  let du = 2.0 * spacing;
  var a = 0.0;
  for (var k = 0; k < 4; k++) { a += alphaAt(u + du * (f32(k) - 1.5) / 4.0, v); }
  return a * 0.25;
}

// Move: cosine bell over the whole radius — zero slope at center and edge, and the
// gentlest maximum slope of the usual bells, so dragged surfaces stretch instead of folding.
// The falloff setting reshapes it: negative = broader, firmer grab; positive = narrower, softer.
// The GPU cos can dip just below -1 near d = 1: clamp, or pow of a negative base gives NaN.
fn moveFalloff(d: f32) -> f32 {
  let bell = max(0.5 + 0.5 * cos(3.14159265 * clamp(d, 0.0, 1.0)), 0.0);
  return pow(bell, exp2(brush.falloff * 1.5));
}

// Rake tines across the stroke, v in [-1, 1]: 1 at the bottom of the deepest groove, 0 between grooves.
// \`count\` tines over 80% of the width, each a little off its place, wider or narrower and deeper or
// shallower than the others, as on a hand tool; the same for every dab, so the grooves run on.
fn rakeTines(v: f32, count: f32) -> f32 {
  let n = max(round(count), 1.0);
  let pitch = 1.6 / n;
  let k = clamp(floor((v + 0.8) / pitch), 0.0, n - 1.0);
  var g = 0.0;
  for (var j = -1; j <= 1; j++) {
    let i = k + f32(j);
    if (i < 0.0 || i > n - 1.0) { continue; }
    let r1 = fract(sin(i * 12.9898 + 4.1) * 43758.5453);
    let r2 = fract(sin(i * 78.233 + 1.7) * 43758.5453);
    let c = -0.8 + (i + 0.5) * pitch + (r1 - 0.5) * 0.2 * pitch;
    let w = pitch * (0.34 + 0.14 * r2);
    let x = abs(v - c) / w;
    if (x < 1.0) { g = max(g, (0.65 + 0.35 * r2) * (0.5 + 0.5 * cos(3.14159265 * x))); }
  }
  return g;
}

fn superLen(u: f32, v: f32, e: f32) -> f32 {
  return pow(pow(abs(u), e) + pow(abs(v), e), 1.0 / e);
}

// How much a sample faces the viewer, as a brush weight. Only clearly back-facing samples (the far
// side of a thin wall) are left out, with a soft edge: at millions of samples the per-sample normals
// of steep walls flicker around 0, and a hard cut there leaves samples behind that their neighbors
// leave, which tilts their normals further away, and the holes grow dab after dab.
fn facing(n: vec3f, view: vec3f) -> f32 {
  return smoothstep(-0.5, -0.2, dot(n, view));
}

// 1. Turn screen-space dabs into world-space dabs by reading the G-buffer (picking),
//    no CPU readback. Mirrored dabs (symmetry X) go to [dabCount, 2·dabCount).
@compute @workgroup_size(64)
fn resolveDabs(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= brush.dabCount) { return; }
  let d = dabsIn[i];
  let size = vec2i(textureDimensions(gpos));
  let px = clamp(vec2i(d.screen), vec2i(0), size - vec2i(1));
  let g = textureLoad(gpos, px, 0);
  var out: Dab;
  out.valid = 0.0;
  // Only the shown mesh takes dabs: a dab over another one is dropped.
  if (g.w > 0.5 && abs(g.w - 1.0 - brush.drawId) < 0.5) {
    let depth = select(dot(g.xyz - cam.pos.xyz, cam.fwd.xyz), cam.viewport.w, cam.viewport.w > 0.0);
    let worldPerPx = 2.0 * depth * cam.viewport.z / cam.viewport.y;
    var t = cam.right.xyz * d.dir.x - cam.up.xyz * d.dir.y;
    if (dot(t, t) < 1e-8) { t = cam.right.xyz; }
    out.center = g.xyz;
    out.radius = max(d.radiusPx * worldPerPx, 1e-5);
    out.baseRadius = d.baseRadiusPx * worldPerPx;
    out.tangent = normalize(t);
    out.pressure = d.pressure;
    out.view = -cam.fwd.xyz;
    out.valid = 1.0;
  }
  dabs[i] = out;
  var m = out;
  m.center.x = -m.center.x;
  m.tangent.x = -m.tangent.x;
  m.view.x = -m.view.x;
  if (brush.sym == 0u) { m.valid = 0.0; }
  dabs[i + brush.dabCount] = m;
}

// 2. Clay plane: falloff-weighted mean position and normal under the dab (workgroup reduce + atomics).
fn reduceDabAt(wid: vec3u, li: u32) {
  let di = dabIndex.x;
  let dab = dabs[di];
  let i = tileVertex(listTile(di, wid.x), li);
  var p4 = vec4f(0.0);
  var n4 = vec4f(0.0);
  if (i != NO_VERTEX && dab.valid > 0.5) {
    let p = positions[i].xyz;
    let n = normalAt(i);
    let rel = (p - dab.center) / dab.radius;
    let d = length(rel);
    if (d < 1.0) {
      let w = (1.0 - smoothstep(0.0, 1.0, d)) * facing(n, dab.view);
      p4 = vec4f(rel * w, w);
      n4 = vec4f(n * w, w * dot(n, rel)); // w: for dabCurvature
    }
  }
  sP[li] = p4;
  sN[li] = n4;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sP[li] += sP[li + s];
      sN[li] += sN[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u && sP[0].w > 0.0) {
    let base = ACC_BASE + di * ACC_STRIDE;
    var sums = array<f32, 8>(sP[0].x, sP[0].y, sP[0].z, sP[0].w, sN[0].x, sN[0].y, sN[0].z, sN[0].w);
    // Only the Rake reads the curvature sum.
    for (var k = 0u; k < select(7u, 8u, brush.kind == BRUSH_RAKE); k++) {
      atomicAdd(&tiles[base + k], bitcast<u32>(i32(round(sums[k] * FIXED))));
    }
  }
}

@compute @workgroup_size(256)
fn reduceDab(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { reduceDabAt(vec3u(k, 0u, 0u), li); }
}

struct Plane { p: vec3f, n: vec3f };

fn accum(base: u32, k: u32) -> f32 { return f32(bitcast<i32>(atomicLoad(&tiles[base + k]))) / FIXED; }

fn dabPlane(di: u32, dab: Dab) -> Plane {
  let base = ACC_BASE + di * ACC_STRIDE;
  let w = accum(base, 3u);
  let sp = vec3f(accum(base, 0u), accum(base, 1u), accum(base, 2u));
  let sn = vec3f(accum(base, 4u), accum(base, 5u), accum(base, 6u));
  var pl: Plane;
  if (brush.fixedPlane[0].w > 0.5) {
    pl.p = brush.fixedPlane[0].xyz;
    pl.n = brush.fixedPlane[1].xyz;
    // The mirrored dabs follow the mirrored plane.
    if (di >= brush.dabCount) { pl.p.x = -pl.p.x; pl.n.x = -pl.n.x; }
    return pl;
  }
  pl.p = dab.center;
  pl.n = dab.view;
  if (w > 1e-3 && dot(sn, sn) > 1e-10) {
    pl.p = dab.center + sp / w * dab.radius;
    pl.n = normalize(sn);
  }
  return pl;
}

// Rake: mean curvature under the dab, × radius (convex > 0), from how the normals spread around the mean
// position. On h = −κ|x|²/2 the weighted mean of n·(p − p̄) is κ⟨|x|²⟩, and ⟨|x|²⟩ = RAKE_X2 for the bell
// of reduceDab. Grooves and ridges smaller than the dab average out.
fn dabCurvature(di: u32) -> f32 {
  let base = ACC_BASE + di * ACC_STRIDE;
  let w = accum(base, 3u);
  if (w <= 1e-3) { return 0.0; }
  let mean = vec3f(accum(base, 0u), accum(base, 1u), accum(base, 2u)) / w;
  let sn = vec3f(accum(base, 4u), accum(base, 5u), accum(base, 6u));
  return clamp((accum(base, 7u) - dot(sn, mean)) / w / RAKE_X2, -2.0, 2.0);
}

// 3. Deform: clay family, standard, nudge, inflate, dam standard, polish, mask pen.
fn applyDabAt(wid: vec3u, li: u32) {
  let di = dabIndex.x;
  let i = tileVertex(listTile(di, wid.x), li);
  if (i == NO_VERTEX) { return; }
  let dab = dabs[di];
  if (dab.valid < 0.5) { return; }
  var p = positions[i].xyz;
  let rel = p - dab.center;
  var d3 = length(rel) / dab.radius;
  // Inflate: distance from the axis of the dab's view column, fading out along its depth. The dab
  // center rises with the bulge, so a sphere around it would leave the base behind and stack a
  // smaller bump on each pass.
  if (brush.kind == BRUSH_INFLATE) {
    let along = dot(rel, dab.view);
    d3 = max(length(rel - dab.view * along), abs(along) / INFLATE_DEPTH) / dab.radius;
  }
  if (d3 >= 1.0) { return; }
  let n = normalAt(i);
  let face = facing(n, dab.view);
  if (face <= 0.0) { return; }
  let kind = brush.kind;
  let pl = dabPlane(di, dab);

  var t = dab.tangent - pl.n * dot(dab.tangent, pl.n);
  if (dot(t, t) < 1e-8) { t = cross(pl.n, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(pl.n.y) > 0.9)); }
  t = normalize(t);
  // The mirrored dab's frame comes out left-handed: flip it, or a lopsided alpha wouldn't mirror.
  let b = cross(pl.n, t) * select(1.0, -1.0, di >= brush.dabCount);
  let R = dab.radius;
  let u = dot(rel, t) / R;
  var v = dot(rel, b) / R;
  // Tilt leans the dab toward the top of the screen, measured on the dab's plane (the mirrored
  // dab: the mirrored direction).
  var up = cam.up.xyz;
  if (di >= brush.dabCount) { up.x = -up.x; }
  up -= pl.n * dot(up, pl.n);
  let upLen = length(up);
  if (upLen > 1e-4) { up /= upLen; } else { up = vec3f(0.0); }
  // DamStandard: the cut moves across the stroke toward that side (not at all when the stroke runs
  // up the screen), and the profile stretches to keep both rims where they were.
  var apex = 0.0;
  var dCut = d3; // distance from the dab's deepest point
  if (kind == BRUSH_DAM) {
    apex = 0.6 * brush.alpha.w * dot(b, up);
    let across = v;
    v = (v - apex) / select(1.0 - apex, 1.0 + apex, v < apex);
    dCut = sqrt(max(d3 * d3 - across * across + v * v, 0.0));
  }
  // Round: the dab's profile p goes toward 1 − (1 − p)⁴, so the bottom of the cut widens from a V into a U.
  let rounding = 1.0 + 3.0 * brush.fixedPlane[1].w;
  var f = 0.0;
  if (brush.alpha.x != 0.0) {
    // The alpha gives shape and height, times the brush curve, which falloff
    // shift softens. Without a curve the radial fade only rounds the corners the brush sphere
    // would cut off (an arc-shaped step on every dab).
    var radial = falloffFrom(dCut, 0.9);
    if (brush.alpha.y > 0.0) { radial = pow(max(1.0 - dCut, 0.0), brush.alpha.y * exp2(brush.falloff)); }
    // Separate imprints don't overlap into a swept shape: each one is the alpha itself.
    let shape = select(sweptAlpha(u, v, dabsIn[di % brush.dabCount].spacing), alphaAt(u, v), brush.alpha.z != 0.0);
    f = shape * radial;
    // The rounded dabs overlap more along the stroke: scaled back so the cut keeps its depth.
    if (kind == BRUSH_DAM) { f = (1.0 - pow(clamp(1.0 - f, 0.0, 1.0), rounding)) / (1.0 + 1.4 * pow(brush.fixedPlane[1].w, 0.6)); }
    f *= face;
  } else {
    var dShape = d3;
    var rim = 1.0;
    // The shape is inscribed in the brush circle, its corners touching it. On a curved surface a
    // corner can still leave the brush sphere: fade there, or the sphere cuts the falloff off
    // midway and every dab leaves an arc step.
    if (kind <= BRUSH_CLAYSTRIPS || kind == BRUSH_POLISH) {
      let inscribed = pow(2.0, max(0.5 - 1.0 / brush.shape, 0.0));
      dShape = superLen(u * inscribed, v * inscribed, brush.shape);
      rim = falloffFrom(d3, 0.9);
    }
    if (dShape >= 1.0) { return; }
    f = falloff(dShape) * rim * face;
  }
  if (f <= 0.0) { return; }
  let s = brush.intensity * dab.pressure * f;

  if (kind == BRUSH_MASK) {
    setMask(i, clamp(maskAt(i) + brush.sign * s * brush.fill, 0.0, 1.0));
    return;
  }
  let free = 1.0 - maskAt(i);

  if (kind <= BRUSH_CLAYSTRIPS) {
    // Clay: deposit toward a plane raised above the local mean surface; cavities fill first.
    let h = dot(p - pl.p, pl.n);
    let level = brush.depth * dab.baseRadius * brush.intensity * dab.pressure;
    let maxStep = level * brush.clampK;
    // Tilt: the plane leans across the dab, well above the surface on the high side and under it on the
    // low one, where nothing is laid. Each dab adds only a thin layer, so a mild lean would be lost in it.
    let off = level * (1.0 + CLAY_TILT * brush.alpha.w * dot(rel, up) / R);
    var delta = 0.0;
    if (brush.sign > 0.0) { delta = clamp(off - h, 0.0, maxStep); }
    else { delta = -clamp(h + off, 0.0, maxStep); }
    var share = f * brush.fill;
    if (kind == BRUSH_CLAYBUILD) {
      // Builds up like ZBrush's: each dab closes a small share of the gap to the plane, compounded over the
      // spacing as Polish does, so one stroke stays well short of the plane and keeps the falloff's soft
      // shape instead of reaching it everywhere as a flat strap with cliffs; the next strokes build on it.
      share = 1.0 - pow(1.0 - clamp(brush.fill, 0.0, 0.999), f * dabsIn[di % brush.dabCount].spacing / REF_SPACING);
    }
    p += pl.n * delta * share * free;
  } else if (kind == BRUSH_RAKE) {
    // Rake: like a clay brush it brings the surface toward the plane under it, so whatever was there is
    // raked over, not added to; below that plane the tines cut their grooves along the stroke, with
    // ridges between them. Each dab closes a share of the gap, compounded over the spacing as Clay Build.
    // The surface it rakes toward is curved like the one under it, so on a convex form the band is not
    // flattened into a chord with a rim at its edges.
    let groove = brush.depth * dab.baseRadius * brush.intensity * dab.pressure;
    let bend = -0.5 * dabCurvature(di) * (u * u + v * v - RAKE_X2) * R;
    let goal = bend + brush.sign * groove * (RAKE_RIDGE - rakeTines(v, brush.shape));
    let h = dot(p - pl.p, pl.n);
    let maxStep = groove * brush.clampK;
    let share = 1.0 - pow(1.0 - clamp(brush.fill, 0.0, 0.999), f * dabsIn[di % brush.dabCount].spacing / REF_SPACING);
    p += pl.n * clamp(goal - h, -maxStep, maxStep) * share * free;
  } else if (kind == BRUSH_STANDARD) {
    p += pl.n * brush.sign * brush.depth * dab.baseRadius * s * free;
  } else if (kind == BRUSH_NUDGE) {
    p += n * brush.sign * brush.depth * dab.baseRadius * s * free;
  } else if (kind == BRUSH_INFLATE) {
    // Each sample along its own normal. That amplifies any unevenness and stretches the mesh, so
    // every push also relaxes toward the neighbors (fill), in proportion.
    let relax = (neighborMean(i) - p) * clamp(brush.fill * s * free, 0.0, 1.0);
    p += n * brush.sign * brush.depth * dab.baseRadius * s * free + relax;
  } else if (kind == BRUSH_DAM) {
    // Narrow V cut across the stroke (sharpness = shape), plus a light pinch toward the stroke
    // line (fill) that tightens the crease edges. A flat cut with a strong pinch only bunches the
    // whole brush width into a wide trough.
    // With an alpha, the alpha is the cut profile (in s) and the pinch keeps the radial curve.
    var cut = 1.0 - pow(1.0 - pow(max(1.0 - abs(v), 0.0), brush.shape), rounding);
    var pinch = s;
    if (brush.alpha.x != 0.0) {
      cut = 1.0;
      pinch = brush.intensity * dab.pressure * falloff(dCut) * face;
    }
    p -= b * (dot(rel, b) - apex * R) * brush.fill * pinch * free;
    p -= pl.n * brush.sign * brush.depth * dab.baseRadius * s * cut * free;
  } else if (kind == BRUSH_POLISH) {
    // Flatten toward the plane: each dab closes fill × intensity × pressure of the gap at the default
    // spacing, compounded for other spacings so a pass flattens the same at any spacing.
    let h = dot(p - pl.p, pl.n);
    let perDab = clamp(brush.fill * brush.intensity * dab.pressure, 0.0, 0.999);
    let a = 1.0 - pow(1.0 - perDab, f * dabsIn[di % brush.dabCount].spacing / REF_SPACING);
    if (brush.sign * h > 0.0) { p -= pl.n * h * a * free; }
  }
  setPos(i, p);
}

@compute @workgroup_size(256)
fn applyDab(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { applyDabAt(vec3u(k, 0u, 0u), li); }
}

// Smooth. Explicit meshes: Laplacian toward the neighbor average, through temp (commitTemp), in
// several rounds per dab (see Engine.smoothRounds). A plain Laplacian also flattens the form under
// the brush: every round sinks a dome a little. So smoothMean first measures the mean curvature
// under the dab, and each sample gives back part of that share of its step: bumps and dips level
// out against each other, and the form they sit on sinks far less.
// Grids: the same stroke must smooth the same at any density, so the stencil is measured in world
// units: it reaches k samples away, k going from about a third of the radius down to 1 over
// successive dabs. The update subtracts part of a wider Laplacian (2k), which cancels on a
// constant curvature, so bumps melt faster than the form under them shrinks (all of it would leave
// the form intact but raise an edge on every step). Samples are updated in 3 colors, none reading
// its own, so the result doesn't depend on the order of the tiles.
const SMOOTH_COLORS = 3u;
const SMOOTH_KEEP_FORM = 0.5;
const SMOOTH_STEP_MAX = 0.8; // explicit meshes: above this a round overshoots the quads' checkerboard

// Explicit meshes: xyz = mean of the neighbors minus p, w = mean squared distance to them.
fn neighborSpread(i: u32, p: vec3f) -> vec4f {
  let s0 = topo[i];
  let s1 = topo[i + 1u];
  if (s1 <= s0) { return vec4f(0.0); }
  var sum = vec3f(0.0);
  var sq = 0.0;
  for (var k = s0; k < s1; k++) {
    let d = positions[topo[k]].xyz - p;
    sum += d;
    sq += dot(d, d);
  }
  return vec4f(sum, sq) / f32(s1 - s0);
}

// Explicit meshes: the weighted mean under the dab of the Laplacian along the normal, as a
// curvature (divided by the squared edge, times the radius), into the dab's accumulators 0 and 3.
fn smoothMeanAt(wid: vec3u, li: u32) {
  let di = dabIndex.x;
  let dab = dabs[di];
  let i = tileVertex(listTile(di, wid.x), li);
  var acc = vec4f(0.0);
  if (!GRID && i != NO_VERTEX) {
    let p = positions[i].xyz;
    let w = smoothWeight(i, p, dab);
    if (w > 0.0) {
      let lap = neighborSpread(i, p);
      if (lap.w > 0.0) { acc = vec4f(w * dot(lap.xyz, normalAt(i)) * dab.radius / lap.w, 0.0, 0.0, w); }
    }
  }
  sP[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) { sP[li] += sP[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u && sP[0].w > 0.0) {
    let base = ACC_BASE + di * ACC_STRIDE;
    atomicAdd(&tiles[base], bitcast<u32>(i32(round(sP[0].x * FIXED))));
    atomicAdd(&tiles[base + 3u], bitcast<u32>(i32(round(sP[0].w * FIXED))));
  }
}

@compute @workgroup_size(256)
fn smoothMean(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { smoothMeanAt(vec3u(k, 0u, 0u), li); }
}

// This dab's stencil reach, from the sample spacing of tiles under it. The mirrored dab takes the
// reach of its primary, so both sides smooth alike.
@compute @workgroup_size(1)
fn smoothPlan() {
  let di = dabIndex.x;
  if (di >= brush.dabCount && dabs[di - brush.dabCount].reach > 0.0) {
    dabs[di].reach = dabs[di - brush.dabCount].reach;
    return;
  }
  let n = atomicLoad(&tiles[COUNT_BASE + di]);
  let probes = min(n, 32u);
  var sum = 0.0;
  var count = 0.0;
  for (var q = 0u; q < probes; q++) {
    let t = listTile(di, q * n / probes);
    let a = tileVertex(t, 0u);
    let b = tileVertex(t, 1u);
    if (a != NO_VERTEX && b != NO_VERTEX) {
      sum += distance(positions[a].xyz, positions[b].xyz);
      count += 1.0;
    }
  }
  var steps = 0u;
  if (sum > 0.0) {
    let wanted = dabs[di].radius * count / (3.0 * sum);
    let most = max(1.0, f32((brush.gridInfo.x - 1u) / 2u));
    steps = u32(clamp(round(log2(max(wanted, 1.0))), 0.0, floor(log2(most))));
  }
  dabs[di].reach = f32(1u << (steps - (brush.gridFlags.y + di % brush.dabCount) % (steps + 1u)));
}

// Mean of the 4 samples k steps away, minus p; w = how many there are.
fn gridLaplacian(at: GridPoint, p: vec3f, k: i32, S: i32) -> vec4f {
  var sum = vec3f(0.0);
  var n = 0.0;
  for (var c = 0; c < 4; c++) {
    let d = select(select(vec2i(0, -1), vec2i(0, 1), c == 2), select(vec2i(-1, 0), vec2i(1, 0), c == 0), c < 2);
    let s = resolveSample(at.g, at.p + d * k, S);
    if (s.ok) {
      sum += positions[sampleIndex(s.g, s.p, S)].xyz;
      n += 1.0;
    }
  }
  if (n == 0.0) { return vec4f(0.0); }
  return vec4f(sum / n - p, n);
}

fn smoothWeight(i: u32, p: vec3f, dab: Dab) -> f32 {
  if (dab.valid < 0.5) { return 0.0; }
  let d3 = length(p - dab.center) / dab.radius;
  if (d3 >= 1.0) { return 0.0; }
  return falloff(d3) * facing(normalAt(i), dab.view) * brush.intensity * dab.pressure * brush.fill * (1.0 - maskAt(i));
}

fn smoothGridSample(i: u32, dab: Dab, color: u32) {
  let at = gridPoint(i);
  let k = i32(max(dab.reach, 1.0));
  let level = countTrailingZeros(u32(k));
  // Samples k apart must differ in color; the rest scatters the colors, or their k × k patches would show.
  let x = u32(at.p.x);
  let y = u32(at.p.y);
  let scatter = (x & u32(k - 1)) + 2u * (y & u32(k - 1));
  if (((x >> level) + (y >> level) + scatter) % SMOOTH_COLORS != color) { return; }
  let v = positions[i];
  let f = smoothWeight(i, v.xyz, dab);
  if (f <= 0.0) { return; }
  let S = i32(brush.gridInfo.x);
  let near = gridLaplacian(at, v.xyz, k, S);
  // An open boundary has no constant curvature to keep: plain Laplacian there.
  var delta = near.xyz;
  let far = gridLaplacian(at, v.xyz, 2 * k, S);
  if (near.w == 4.0 && far.w == 4.0) { delta = near.xyz - far.xyz * 0.25 * SMOOTH_KEEP_FORM; }
  positions[i] = vec4f(v.xyz + delta * clamp(f, 0.0, 1.0), v.w);
}

fn smoothDabAt(wid: vec3u, li: u32, color: u32) {
  let i = tileVertex(listTile(dabIndex.x, wid.x), li);
  if (i == NO_VERTEX) { return; }
  let dab = dabs[dabIndex.x];
  if (GRID) {
    smoothGridSample(i, dab, color);
    return;
  }
  let p = positions[i].xyz;
  let w = min(smoothWeight(i, p, dab), SMOOTH_STEP_MAX);
  var q = p;
  if (w > 0.0) {
    let lap = neighborSpread(i, p);
    let base = ACC_BASE + dabIndex.x * ACC_STRIDE;
    let total = accum(base, 3u);
    var keep = vec3f(0.0);
    if (total > 1e-2) { keep = normalAt(i) * (SMOOTH_KEEP_FORM * accum(base, 0u) / total * lap.w / dab.radius); }
    q = p + (lap.xyz - keep) * w;
  }
  temp[i] = vec4f(q, 1.0);
}

@compute @workgroup_size(256)
fn smoothDab(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { smoothDabAt(vec3u(k, 0u, 0u), li, 0u); }
}

@compute @workgroup_size(256)
fn smoothDabB(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { smoothDabAt(vec3u(k, 0u, 0u), li, 1u); }
}

@compute @workgroup_size(256)
fn smoothDabC(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { smoothDabAt(vec3u(k, 0u, 0u), li, 2u); }
}

fn commitTempAt(wid: vec3u, li: u32) {
  let i = tileVertex(listTile(dabIndex.x, wid.x), li);
  if (i != NO_VERTEX) { positions[i] = temp[i]; }
}

@compute @workgroup_size(256)
fn commitTemp(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(dabIndex.x, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { commitTempAt(vec3u(k, 0u, 0u), li); }
}

// Move: each frame a drag from the stroke-start positions (the tiles' undo blocks), weighted by
// the distance of the start position from the grab center (and its mirror).
fn moveApplyAt(wid: vec3u, li: u32) {
  let t = listTile(SLOT_MOVE, wid.x);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let start = arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li];
  let c = brush.moveCenter.xyz;
  let R = brush.moveCenter.w;
  let free = 1.0 - start.w;
  var w = vec2f(0.0);
  let d1 = length(start.xyz - c) / R;
  if (d1 < 1.0) { w.x = moveFalloff(d1) * free; }
  if (brush.sym != 0u) {
    let d2 = length(start.xyz - vec3f(-c.x, c.y, c.z)) / R;
    if (d2 < 1.0) { w.y = moveFalloff(d2) * free; }
  }
  if (w.x + w.y <= 0.0) { return; }
  let dl = brush.moveDelta.xyz;
  let dm = vec3f(-dl.x, dl.y, dl.z);
  setPos(i, start.xyz + dl * w.x + dm * w.y);
}

@compute @workgroup_size(256)
fn moveApply(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_MOVE, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { moveApplyAt(vec3u(k, 0u, 0u), li); }
}

// ---------------------------------------------------------------- gizmo

var<workgroup> wgAny: atomic<u32>;

// Gizmo drag start: every tile with a vertex not fully masked goes in the Move list (one workgroup per tile).
@compute @workgroup_size(256)
fn cullTransform(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x + wid.y * nwg.x;
  if (li == 0u) { atomicStore(&wgAny, 0u); }
  workgroupBarrier();
  if (t < brush.numTiles) {
    let i = tileVertex(t, li);
    if (i != NO_VERTEX && maskAt(i) < 1.0) { atomicStore(&wgAny, 1u); }
  }
  workgroupBarrier();
  if (li == 0u && t < brush.numTiles && atomicLoad(&wgAny) != 0u) {
    appendTile(SLOT_MOVE, t);
    touch(t, true);
  }
}

// Gizmo drag: the affine transform of the stroke-start positions, blended by how free (unmasked) a vertex is.
fn transformApplyAt(wid: vec3u, li: u32) {
  let t = listTile(SLOT_MOVE, wid.x);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let start = arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li];
  let free = 1.0 - start.w;
  if (free <= 0.0) { return; }
  let p = vec4f(start.xyz, 1.0);
  let q = vec3f(dot(brush.xform[0], p), dot(brush.xform[1], p), dot(brush.xform[2], p));
  setPos(i, mix(start.xyz, q, free));
}

@compute @workgroup_size(256)
fn transformApply(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_MOVE, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { transformApplyAt(vec3u(k, 0u, 0u), li); }
}

// Agent's soft transform: the affine transform, whole in the inner half of the sphere, so a surface
// there gets the factor asked for, then fading out with the Move bell.
// With symmetry the mirrored transform applies around the mirrored center.
fn softFalloff(d: f32) -> f32 { return moveFalloff((d - 0.5) * 2.0); }

fn softTransformApplyAt(wid: vec3u, li: u32) {
  let t = listTile(SLOT_MOVE, wid.x);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let start = arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li];
  let c = brush.moveCenter.xyz;
  let R = brush.moveCenter.w;
  let free = 1.0 - start.w;
  var w = vec2f(0.0);
  let d1 = length(start.xyz - c) / R;
  if (d1 < 1.0) { w.x = softFalloff(d1) * free; }
  if (brush.sym != 0u) {
    let d2 = length(start.xyz - vec3f(-c.x, c.y, c.z)) / R;
    if (d2 < 1.0) { w.y = softFalloff(d2) * free; }
  }
  if (w.x + w.y <= 0.0) { return; }
  let p = vec4f(start.xyz, 1.0);
  let q = vec3f(dot(brush.xform[0], p), dot(brush.xform[1], p), dot(brush.xform[2], p));
  let pm = vec4f(-start.x, start.y, start.z, 1.0);
  let qm = vec3f(-dot(brush.xform[0], pm), dot(brush.xform[1], pm), dot(brush.xform[2], pm));
  setPos(i, start.xyz + (q - start.xyz) * w.x + (qm - start.xyz) * w.y);
}

@compute @workgroup_size(256)
fn softTransformApply(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_MOVE, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { softTransformApplyAt(vec3u(k, 0u, 0u), li); }
}

// Agent's deformation with handles and pins: a sum of Wendland C2 bumps, one per center, with the
// weights solved on the CPU so each handle moves by its own displacement and each pin stays put.
// The bumps have compact support: beyond every center's radius the surface does not move at all.
// brush.xform[0].x holds the number of centers.
fn wendland(r: f32) -> f32 {
  if (r >= 1.0) { return 0.0; }
  let a = 1.0 - r;
  return a * a * a * a * (4.0 * r + 1.0);
}

fn rbfDeformApplyAt(wid: vec3u, li: u32) {
  let t = listTile(SLOT_MOVE, wid.x);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let start = arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li];
  let free = 1.0 - start.w;
  if (free <= 0.0) { return; }
  let n = min(u32(brush.xform[0].x), ${MAX_RBF_CENTERS}u);
  var d = vec3f(0.0);
  for (var k = 0u; k < n; k++) {
    let c = rbf[2u * k];
    let phi = wendland(length(start.xyz - c.xyz) / c.w);
    if (phi > 0.0) { d += rbf[2u * k + 1u].xyz * phi; }
  }
  setPos(i, start.xyz + d * free);
}

@compute @workgroup_size(256)
fn rbfDeformApply(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_MOVE, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { rbfDeformApplyAt(vec3u(k, 0u, 0u), li); }
}

// ---------------------------------------------------------------- surface noise

// The sample's position when the op began. The undo arena holds it for the tiles the op moves, and the
// other tiles (fully masked) don't move: neighbors can be read while the samples are being rewritten.
fn startSample(g: u32, p: vec2i) -> vec3f {
  let S = brush.gridInfo.x;
  let B = brush.gridInfo.y;
  let G = brush.gridInfo.w;
  let x = u32(p.x);
  let y = u32(p.y);
  var t = 0u;
  var li = 0u;
  if (G > 0u) {
    t = g / G;
    li = (g % G) * S * S + y * S + x;
  } else {
    // The inverse of tileVertex.
    var k = (y / 16u) * B + x / 16u;
    li = (y % 16u) * 16u + x % 16u;
    if (x == S - 1u) { k = B * B; li = y; }
    else if (y == S - 1u) { k = B * B + 1u; li = x; }
    t = g * brush.gridInfo.z + k;
  }
  if (atomicLoad(&tiles[stampAt(t)]) != brush.strokeId) { return positions[(g * S + y) * S + x].xyz; }
  return arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li].xyz;
}

fn startStep(at: GridPoint, d: vec2i, fallback: vec3f) -> vec3f {
  let s = resolveSample(at.g, at.p + d, i32(brush.gridInfo.x));
  if (!s.ok) { return fallback; }
  return startSample(s.g, s.p);
}

// The vertex normal before the op, like the renderer's: explicit normals are only refreshed after it.
fn startNormal(i: u32, p: vec3f) -> vec3f {
  if (!GRID) { return normals[i].xyz; }
  let at = gridPoint(i);
  let n = cross(startStep(at, vec2i(1, 0), p) - startStep(at, vec2i(-1, 0), p), startStep(at, vec2i(0, 1), p) - startStep(at, vec2i(0, -1), p));
  let l = length(n);
  return select(vec3f(0.0, 0.0, 1.0), n / l, l > 1e-15);
}

// Apply to Mesh: the height of the preview along the normal, weighted by how free the vertex is.
fn noiseApplyAt(wid: vec3u, li: u32) {
  let t = listTile(SLOT_MOVE, wid.x);
  if (li == 0u) { atomicOr(&tiles[dirtyAt(t)], 1u); }
  let i = tileVertex(t, li);
  if (i == NO_VERTEX) { return; }
  let start = arena[(atomicLoad(&tiles[blockAt(t)]) % brush.arenaCap) * TILE + li];
  let free = 1.0 - start.w;
  if (free <= 0.0) { return; }
  setPos(i, start.xyz + startNormal(i, start.xyz) * noiseField(start.xyz).w * free);
}

@compute @workgroup_size(256)
fn noiseApply(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_MOVE, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { noiseApplyAt(vec3u(k, 0u, 0u), li); }
}

// Float → uint with the same order, so bounds reduce with atomicMax.
fn orderedKey(f: f32) -> u32 {
  let u = bitcast<u32>(f);
  return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

var<workgroup> wgBounds: array<atomic<u32>, 7>;

// Gizmo pivot: bounds of the vertices (optionally only those with mask < 0.5) into the accumulator
// area, which every sculpt frame clears: max key of x, y, z, then of -x, -y, -z, then the count.
@compute @workgroup_size(256)
fn measureBounds(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x + wid.y * nwg.x;
  if (li < 7u) { atomicStore(&wgBounds[li], 0u); }
  workgroupBarrier();
  var i = NO_VERTEX;
  if (t < brush.numTiles) { i = tileVertex(t, li); }
  if (i != NO_VERTEX && (brush.xform[0].x < 0.5 || maskAt(i) < 0.5)) {
    let p = positions[i].xyz;
    for (var c = 0u; c < 3u; c++) {
      atomicMax(&wgBounds[c], orderedKey(p[c]));
      atomicMax(&wgBounds[c + 3u], orderedKey(-p[c]));
    }
    atomicAdd(&wgBounds[6], 1u);
  }
  workgroupBarrier();
  if (li < 6u) { atomicMax(&tiles[ACC_BASE + li], atomicLoad(&wgBounds[li])); }
  if (li == 6u) { atomicAdd(&tiles[ACC_BASE + 6u], atomicLoad(&wgBounds[6])); }
}

// Area-weighted vertex normals; face normals recomputed on the fly (no extra buffer).
fn vertexNormal(i: u32) {
  var n = vec3f(0.0);
  for (var k = topo[brush.vfBase + i]; k < topo[brush.vfBase + i + 1u]; k++) {
    let q = brush.quadBase + topo[k] * 4u;
    let a = positions[topo[q]].xyz;
    let b = positions[topo[q + 1u]].xyz;
    let c = positions[topo[q + 2u]].xyz;
    let d = positions[topo[q + 3u]].xyz;
    n += cross(c - a, d - b);
  }
  let l = length(n);
  normals[i] = vec4f(select(vec3f(0.0, 0.0, 1.0), n / l, l > 1e-20), 0.0);
}

@compute @workgroup_size(256)
fn vertexNormalsPass(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 256u, 0u, 0u);
  if (gid.x < brush.numVerts) { vertexNormal(gid.x); }
}

fn normalsTilesAt(wid: vec3u, li: u32) {
  let i = tileVertex(listTile(SLOT_NORMALS, wid.x), li);
  if (i != NO_VERTEX) { vertexNormal(i); }
}

@compute @workgroup_size(256)
fn normalsTiles(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = listCount(SLOT_NORMALS, li);
  for (var k = wid.x; k < n; k += MAX_GROUPS) { normalsTilesAt(vec3u(k, 0u, 0u), li); }
}

@compute @workgroup_size(256)
fn maskInvert(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 256u, 0u, 0u);
  if (gid.x < brush.numVerts) { setMask(gid.x, 1.0 - maskAt(gid.x)); }
}

@compute @workgroup_size(256)
fn maskClear(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = vec3u(gid2.x + gid2.y * nwg.x * 256u, 0u, 0u);
  if (gid.x < brush.numVerts) { setMask(gid.x, 0.0); }
}

// Mean of a vertex's mask and its neighbors'.
fn blurredMask(i: u32) -> f32 {
  var sum = maskAt(i);
  var n = 1.0;
  if (GRID) {
    let at = gridPoint(i);
    let S = i32(brush.gridInfo.x);
    for (var k = 0; k < 4; k++) {
      let d = select(select(vec2i(0, -1), vec2i(0, 1), k == 2), select(vec2i(-1, 0), vec2i(1, 0), k == 0), k < 2);
      let s = resolveSample(at.g, at.p + d, S);
      if (s.ok) {
        sum += maskOf(positions[sampleIndex(s.g, s.p, S)].w);
        n += 1.0;
      }
    }
  } else {
    for (var k = topo[i]; k < topo[i + 1u]; k++) {
      sum += maskOf(mask[topo[k]]);
      n += 1.0;
    }
  }
  return sum / n;
}

// One blur pass. Grids have no scratch buffer: they update one color of a checkerboard at a time
// (dabIndex.x), reading the other color. Explicit meshes go through temp (see maskBlurCommit).
@compute @workgroup_size(256)
fn maskBlur(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid2.x + gid2.y * nwg.x * 256u;
  if (i >= brush.numVerts) { return; }
  if (!GRID) {
    temp[i] = vec4f(blurredMask(i), 0.0, 0.0, 0.0);
    return;
  }
  let at = gridPoint(i);
  if (u32(at.p.x + at.p.y) % 2u == dabIndex.x) { setMask(i, blurredMask(i)); }
}

@compute @workgroup_size(256)
fn maskBlurCommit(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = gid2.x + gid2.y * nwg.x * 256u;
  if (gid < brush.numVerts) { setMask(gid, temp[gid].x); }
}

// Mask Rect / Lasso: every vertex whose projection falls inside the selection takes the
// mask value xform[0].x (1 mask, 0 unmask), seen or not. A selection that holds no vertex clears
// the whole mask, so Cmd+drag on the empty canvas still clears it.
fn selected(i: u32) -> bool {
  let q = cam.viewProj * vec4f(positions[i].xyz, 1.0);
  if (q.w <= 0.0) { return false; }
  let s = vec2f(q.x / q.w + 1.0, 1.0 - q.y / q.w) * 0.5 * cam.viewport.xy;
  if (any(s < vec2f(0.0)) || any(s >= vec2f(textureDimensions(selTex)))) { return false; }
  return textureLoad(selTex, vec2i(s), 0).r > 0.5;
}

// xform[0].y: 0 mask (value xform[0].x), 1 show only the selection, 2 hide the selection.
const SELECT_MASK = 0u;
const SELECT_SHOW = 1u;
const SELECT_HIDE = 2u;

// Pass 1: does the selection hold any vertex (for SELECT_SHOW, any visible one)? (ACC_BASE,
// cleared every frame, as the flag.)
@compute @workgroup_size(256)
fn maskSelectCount(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let gid = gid2.x + gid2.y * nwg.x * 256u;
  if (li == 0u) { atomicStore(&wgAny, 0u); }
  workgroupBarrier();
  let showMode = u32(brush.xform[0].y) == SELECT_SHOW;
  if (gid < brush.numVerts && selected(gid) && !(showMode && isHidden(rawMask(gid)))) { atomicStore(&wgAny, 1u); }
  workgroupBarrier();
  if (li == 0u && atomicLoad(&wgAny) != 0u) { atomicMax(&tiles[ACC_BASE], 1u); }
}

@compute @workgroup_size(256)
fn maskSelect(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = gid2.x + gid2.y * nwg.x * 256u;
  if (gid >= brush.numVerts) { return; }
  let mode = u32(brush.xform[0].y);
  let none = atomicLoad(&tiles[ACC_BASE]) == 0u;
  if (mode == SELECT_MASK) {
    if (none) { setMask(gid, 0.0); }
    else if (selected(gid)) { setMask(gid, brush.xform[0].x); }
    return;
  }
  let raw = rawMask(gid);
  if (mode == SELECT_SHOW) {
    // Hide what lies outside; a selection that holds nothing visible inverts the visibility.
    if (none) { setRawMask(gid, withHidden(maskOf(raw), !isHidden(raw))); }
    else if (!selected(gid)) { setRawMask(gid, withHidden(maskOf(raw), true)); }
  } else if (selected(gid)) {
    setRawMask(gid, withHidden(maskOf(raw), true));
  }
}

// Show everything again (Cmd+Shift+click on the empty canvas).
@compute @workgroup_size(256)
fn showAll(@builtin(global_invocation_id) gid2: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let gid = gid2.x + gid2.y * nwg.x * 256u;
  if (gid < brush.numVerts) { setRawMask(gid, maskOf(rawMask(gid))); }
}
`
