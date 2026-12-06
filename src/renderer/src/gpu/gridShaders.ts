// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { NO_NEIGHBOR, SAME_WAY } from '../grids'

/**
 * Grid addressing shared by every grid kernel (see grids.ts). `table` names the storage
 * array<u32> holding the grid neighbor table in the including module. Coordinates are vec2i so
 * that a sample one step outside the grid can be resolved in the neighbor grid ("ghost" fetch).
 */
export const gridCommonWgsl = (table: string): string => /* wgsl */ `
const NO_NEIGHBOR = ${NO_NEIGHBOR}u;
const SAME_WAY = ${SAME_WAY}u;

fn sampleIndex(g: u32, p: vec2i, S: i32) -> u32 { return (g * u32(S) + u32(p.y)) * u32(S) + u32(p.x); }

// Point at parameter t along edge e (corner e → corner e+1) and depth d into the grid.
fn edgeCoord(e: u32, t: i32, d: i32, S: i32) -> vec2i {
  switch e {
    case 0u: { return vec2i(t, d); }
    case 1u: { return vec2i(S - 1 - d, t); }
    case 2u: { return vec2i(S - 1 - t, S - 1 - d); }
    default: { return vec2i(d, S - 1 - t); }
  }
}

struct GridSample { g: u32, p: vec2i, ok: bool };

// Resolves a sample outside grid g across one edge (not diagonally, less than S steps out) into
// the neighbor grid. ok = false on an open boundary.
fn resolveSample(g: u32, p: vec2i, S: i32) -> GridSample {
  var r = GridSample(g, p, true);
  if (p.x >= 0 && p.y >= 0 && p.x < S && p.y < S) { return r; }
  var e = 3u;
  var t = S - 1 - p.y;
  var out = -p.x;
  if (p.y < 0) { e = 0u; t = p.x; out = -p.y; }
  else if (p.x >= S) { e = 1u; t = p.y; out = p.x - S + 1; }
  else if (p.y >= S) { e = 2u; t = S - 1 - p.x; out = p.y - S + 1; }
  let nb = ${table}[g * 4u + e];
  if (nb == NO_NEIGHBOR) { r.ok = false; return r; }
  let h = (nb & ~SAME_WAY) >> 2u;
  var th = S - 1 - t;
  if ((nb & SAME_WAY) != 0u) { th = t; }
  r.g = h;
  r.p = edgeCoord(nb & 3u, th, out, S);
  return r;
}
`

/**
 * Hidden vertices (Cmd+Shift Rect / Lasso) live in the mask channel, so they
 * follow the levels and the undo like the mask: stored value = mask + HIDDEN_OFFSET. A hidden
 * vertex reads as fully masked for sculpting; a face with a hidden corner is not drawn nor picked.
 * Must match HIDDEN_OFFSET in visibility.ts.
 */
export const HIDDEN_WGSL = /* wgsl */ `
const HIDDEN_OFFSET: f32 = 2.0;
fn isHidden(raw: f32) -> bool { return raw >= 1.5; }
fn maskOf(raw: f32) -> f32 { return select(raw, raw - HIDDEN_OFFSET, raw >= 1.5); }
fn withHidden(m: f32, hidden: bool) -> f32 { return select(m, m + HIDDEN_OFFSET, hidden); }
// Mask of a point between two (subdivision, edge blends): the mean mask, hidden if either is.
fn blendRaw2(a: f32, b: f32) -> f32 { return withHidden((maskOf(a) + maskOf(b)) * 0.5, isHidden(a) || isHidden(b)); }
fn blendRaw4(a: f32, b: f32, c: f32, d: f32) -> f32 {
  return withHidden((maskOf(a) + maskOf(b) + maskOf(c) + maskOf(d)) * 0.25, isHidden(a) || isHidden(b) || isHidden(c) || isHidden(d));
}
`

/**
 * Catmull-Clark from grid level S to 2S-1, one thread per fine sample. Interior and border
 * samples use the regular rules (border rows read the neighbor grid); grid corners use the
 * general rule over the grids sharing that level-1 vertex. Open boundaries are pinned and
 * boundary edges take the midpoint, like subdividePositions on the CPU. The w channel (mask)
 * is carried like prolongMask: vertex points keep it, edge and face points average it (hidden
 * if any of their sources is hidden).
 */
export const GRID_SUBDIV_WGSL = /* wgsl */ `
struct Params { S: i32, numGrids: u32, rowThreads: u32, total: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(3) var<storage, read> gridNeighbors: array<u32>;
@group(0) @binding(4) var<storage, read> gridCorners: array<u32>; // level-1 vertex, bit 31 = open boundary
@group(0) @binding(5) var<storage, read> cornerGroups: array<u32>;

${gridCommonWgsl('gridNeighbors')}
${HIDDEN_WGSL}

fn C(s: GridSample) -> vec4f { return src[sampleIndex(s.g, s.p, params.S)]; }
fn at(g: u32, p: vec2i) -> GridSample { return resolveSample(g, p, params.S); }

// Face point of the quad whose lowest corner is p (may reach one step outside the grid).
fn facePoint(g: u32, p: vec2i) -> vec4f {
  let a = at(g, p);
  let b = at(g, p + vec2i(1, 0));
  let c = at(g, p + vec2i(1, 1));
  let d = at(g, p + vec2i(0, 1));
  if (!(a.ok && b.ok && c.ok && d.ok)) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let ca = C(a); let cb = C(b); let cc = C(c); let cd = C(d);
  return vec4f(((ca + cb + cc + cd) * 0.25).xyz, blendRaw4(ca.w, cb.w, cc.w, cd.w));
}

// Edge point between p and p + dir; the two faces lie on either side of the edge.
fn edgePoint(g: u32, p: vec2i, dir: vec2i) -> vec4f {
  let a = C(at(g, p));
  let b = C(at(g, p + dir));
  let side = vec2i(dir.y, dir.x);
  let f0 = facePoint(g, p - side);
  let f1 = facePoint(g, p);
  let mid = vec4f(((a + b) * 0.5).xyz, blendRaw2(a.w, b.w));
  if (f0.w < 0.0 || f1.w < 0.0) { return mid; }
  return vec4f(((a + b + f0 + f1) * 0.25).xyz, mid.w);
}

fn cornerPoint(g: u32, c: u32) -> vec4f {
  let S = params.S;
  let P = C(GridSample(g, edgeCoord(c, 0, 0, S), true));
  let cv = gridCorners[g * 4u + c];
  if ((cv & 0x80000000u) != 0u) { return P; }
  let v = cv & 0x7fffffffu;
  let s0 = cornerGroups[v];
  let s1 = cornerGroups[v + 1u];
  let n = f32(s1 - s0);
  if (s1 - s0 < 3u) { return P; }
  var Q = vec3f(0.0);
  var R = vec3f(0.0);
  for (var k = s0; k < s1; k++) {
    let h = cornerGroups[k] >> 2u;
    let ch = cornerGroups[k] & 3u;
    Q += (src[sampleIndex(h, edgeCoord(ch, 0, 0, S), S)].xyz + src[sampleIndex(h, edgeCoord(ch, 1, 0, S), S)].xyz +
          src[sampleIndex(h, edgeCoord(ch, 1, 1, S), S)].xyz + src[sampleIndex(h, edgeCoord(ch, 0, 1, S), S)].xyz) * 0.25;
    R += (P.xyz + src[sampleIndex(h, edgeCoord(ch, 1, 0, S), S)].xyz) * 0.5;
  }
  return vec4f((Q / n + 2.0 * R / n + (n - 3.0) * P.xyz) / n, P.w);
}

fn vertexPoint(g: u32, p: vec2i) -> vec4f {
  let S = params.S;
  let edgeX = p.x == 0 || p.x == S - 1;
  let edgeY = p.y == 0 || p.y == S - 1;
  if (edgeX && edgeY) {
    var c = 0u;
    if (p.x == S - 1 && p.y == 0) { c = 1u; }
    else if (p.x == S - 1 && p.y == S - 1) { c = 2u; }
    else if (p.x == 0 && p.y == S - 1) { c = 3u; }
    return cornerPoint(g, c);
  }
  let P = C(at(g, p));
  let n0 = at(g, p + vec2i(1, 0));
  let n1 = at(g, p + vec2i(-1, 0));
  let n2 = at(g, p + vec2i(0, 1));
  let n3 = at(g, p + vec2i(0, -1));
  if (!(n0.ok && n1.ok && n2.ok && n3.ok)) { return P; } // on an open boundary: pinned
  let Q = (facePoint(g, p) + facePoint(g, p - vec2i(1, 0)) + facePoint(g, p - vec2i(1, 1)) + facePoint(g, p - vec2i(0, 1))).xyz * 0.25;
  let R = (C(n0) + C(n1) + C(n2) + C(n3)).xyz * 0.25 * 0.5 + P.xyz * 0.5;
  return vec4f((Q + 2.0 * R + P.xyz) * 0.25, P.w);
}

@compute @workgroup_size(256)
fn subdivide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * params.rowThreads;
  if (i >= params.total) { return; }
  let Sf = 2 * params.S - 1;
  let per = u32(Sf * Sf);
  let g = i / per;
  let r = i % per;
  let X = i32(r % u32(Sf));
  let Y = i32(r / u32(Sf));
  let c = vec2i(X / 2, Y / 2);
  var out: vec4f;
  if (X % 2 == 0 && Y % 2 == 0) { out = vertexPoint(g, c); }
  else if (Y % 2 == 0) { out = edgePoint(g, c, vec2i(1, 0)); }
  else if (X % 2 == 0) { out = edgePoint(g, c, vec2i(0, 1)); }
  else { out = facePoint(g, c); }
  dst[i] = out;
}
`

/**
 * Makes the copies of every duplicated border sample identical (their average): edge samples
 * shared by two grids, then grid corners shared by every grid around a level-1 vertex.
 */
export const GRID_STITCH_WGSL = /* wgsl */ `
struct Params { S: i32, numGrids: u32, rowThreads: u32, total: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> samples: array<vec4f>;
@group(0) @binding(2) var<storage, read> gridNeighbors: array<u32>;
@group(0) @binding(3) var<storage, read> cornerGroups: array<u32>;

${gridCommonWgsl('gridNeighbors')}

// One thread per (grid edge, interior sample along it); the lower entry of each pair does the work.
@compute @workgroup_size(256)
fn stitchEdges(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x + gid.y * params.rowThreads;
  if (i >= params.total) { return; }
  let S = params.S;
  let along = u32(S - 2);
  let entry = i / along;
  let t = i32(i % along) + 1;
  let nb = gridNeighbors[entry];
  if (nb == NO_NEIGHBOR || (nb & ~SAME_WAY) < entry) { return; }
  var th = S - 1 - t;
  if ((nb & SAME_WAY) != 0u) { th = t; }
  let a = sampleIndex(entry >> 2u, edgeCoord(entry & 3u, t, 0, S), S);
  let b = sampleIndex((nb & ~SAME_WAY) >> 2u, edgeCoord(nb & 3u, th, 0, S), S);
  let m = (samples[a] + samples[b]) * 0.5;
  samples[a] = m;
  samples[b] = m;
}

// One thread per level-1 vertex (total = vertex count).
@compute @workgroup_size(256)
fn stitchCorners(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x + gid.y * params.rowThreads;
  if (v >= params.total) { return; }
  let S = params.S;
  let s0 = cornerGroups[v];
  let s1 = cornerGroups[v + 1u];
  var m = vec4f(0.0);
  for (var k = s0; k < s1; k++) {
    m += samples[sampleIndex(cornerGroups[k] >> 2u, edgeCoord(cornerGroups[k] & 3u, 0, 0, S), S)];
  }
  m /= f32(s1 - s0);
  for (var k = s0; k < s1; k++) {
    samples[sampleIndex(cornerGroups[k] >> 2u, edgeCoord(cornerGroups[k] & 3u, 0, 0, S), S)] = m;
  }
}
`

/**
 * Moving between grid levels (the GPU version of stepDown / stepUp in subdiv.ts).
 *   encodeDetail  fine level → detail: (fine − smooth) in the tangent frame of smooth, where smooth
 *                 is the subdivided coarse level; 3 × f16 + the mask (f16) per sample
 *   decodeDetail  smooth + detail → fine level (mask: the stored one, or smooth's prolonged one)
 *   carryDown     coarse += mean of (fine − smooth) over the fine sample above each coarse sample
 *                 and its 4 neighbors: the large-scale part of fine edits moves to the coarse level
 * Frames: n from the 4 grid neighbors of smooth, t toward +x projected off n, b = n × t.
 */
export const GRID_DETAIL_WGSL = /* wgsl */ `
struct Params { S: i32, numGrids: u32, rowThreads: u32, total: u32, keepMask: u32, Sc: i32, _a: u32, _b: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> outBuf: array<vec4f>;
@group(0) @binding(2) var<storage, read> inA: array<vec4f>;
@group(0) @binding(3) var<storage, read> inB: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> detail: array<vec2u>;
@group(0) @binding(5) var<storage, read> gridNeighbors: array<u32>;

${gridCommonWgsl('gridNeighbors')}

fn smoothAt(g: u32, p: vec2i, fallback: vec3f) -> vec3f {
  let s = resolveSample(g, p, params.S);
  if (!s.ok) { return fallback; }
  return inB[sampleIndex(s.g, s.p, params.S)].xyz;
}

fn frameAt(i: u32) -> mat3x3f {
  let S = params.S;
  let per = u32(S * S);
  let g = i / per;
  let p = vec2i(i32((i % per) % u32(S)), i32((i % per) / u32(S)));
  let c = inB[i].xyz;
  let dx = smoothAt(g, p + vec2i(1, 0), c) - smoothAt(g, p - vec2i(1, 0), c);
  let dy = smoothAt(g, p + vec2i(0, 1), c) - smoothAt(g, p - vec2i(0, 1), c);
  var n = cross(dx, dy);
  n = select(vec3f(0.0, 0.0, 1.0), normalize(n), dot(n, n) > 1e-30);
  var t = dx - n * dot(dx, n);
  t = select(normalize(cross(n, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9))), normalize(t), dot(t, t) > 1e-30);
  return mat3x3f(t, cross(n, t), n);
}

fn threadId(gid: vec3u) -> u32 { return gid.x + gid.y * params.rowThreads; }

@compute @workgroup_size(256)
fn encodeDetail(@builtin(global_invocation_id) gid: vec3u) {
  let i = threadId(gid);
  if (i >= params.total) { return; }
  let F = frameAt(i);
  let d = inA[i].xyz - inB[i].xyz;
  detail[i] = vec2u(pack2x16float(vec2f(dot(d, F[0]), dot(d, F[1]))), pack2x16float(vec2f(dot(d, F[2]), inA[i].w)));
}

@compute @workgroup_size(256)
fn decodeDetail(@builtin(global_invocation_id) gid: vec3u) {
  let i = threadId(gid);
  if (i >= params.total) { return; }
  let F = frameAt(i);
  let a = unpack2x16float(detail[i].x);
  let b = unpack2x16float(detail[i].y);
  outBuf[i] = vec4f(inB[i].xyz + F * vec3f(a.x, a.y, b.x), select(inB[i].w, b.y, params.keepMask != 0u));
}

// One thread per coarse sample (side Sc); inA = fine samples, inB = smooth (both side S = 2·Sc − 1).
@compute @workgroup_size(256)
fn carryDown(@builtin(global_invocation_id) gid: vec3u) {
  let i = threadId(gid);
  if (i >= params.total) { return; }
  let Sc = params.Sc;
  let S = params.S;
  let per = u32(Sc * Sc);
  let g = i / per;
  let p = vec2i(i32((i % per) % u32(Sc)), i32((i % per) / u32(Sc))) * 2;
  let center = sampleIndex(g, p, S);
  var sum = inA[center].xyz - inB[center].xyz;
  var n = 1.0;
  for (var k = 0; k < 4; k++) {
    let d = select(select(vec2i(0, -1), vec2i(0, 1), k == 2), select(vec2i(-1, 0), vec2i(1, 0), k == 0), k < 2);
    let s = resolveSample(g, p + d, S);
    if (s.ok) {
      let j = sampleIndex(s.g, s.p, S);
      sum += inA[j].xyz - inB[j].xyz;
      n += 1.0;
    }
  }
  outBuf[i] = vec4f(outBuf[i].xyz + sum / n, inA[center].w);
}
`
