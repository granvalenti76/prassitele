// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { buildAdjacency, type Adjacency, type QuadMesh } from './mesh'
import { isHidden, maskOf, withHidden } from './visibility'

/**
 * Catmull-Clark topology from a coarse level to the next one.
 * Fine vertex layout: [vertex points (N)] [edge points (E)] [face points (F)],
 * so coarse vertex v keeps index v on the fine level.
 */
export interface SubdivTopology {
  coarseVertexCount: number
  edges: Uint32Array // a, b per edge
  edgeFaces: Int32Array // f0, f1 per edge (-1 on boundary)
  faceStart: Uint32Array // F + 1 offsets into faceVerts
  faceVerts: Uint32Array // unique corners per face (3 or 4)
  fine: QuadMesh // topology only; positions filled by subdividePositions
}

export interface Level {
  mesh: QuadMesh
  adj: Adjacency
  /** How to build this level from the previous one (null on level 0). */
  topo: SubdivTopology | null
  /** Detail over the subdivided lower level, in its tangent frame (t, b, n), 3 floats per vertex. */
  detail: Float32Array | null
  /** Mask as last read from the GPU (null = never masked). */
  mask: Float32Array | null
}

export function buildSubdivTopology(mesh: QuadMesh): SubdivTopology {
  const { quads, quadCount: F, vertexCount: N } = mesh
  const faceStart = new Uint32Array(F + 1)
  const faceVertsList: number[] = []
  for (let f = 0; f < F; f++) {
    faceStart[f] = faceVertsList.length
    const tri = quads[f * 4 + 3] === quads[f * 4 + 2]
    for (let k = 0; k < (tri ? 3 : 4); k++) faceVertsList.push(quads[f * 4 + k])
  }
  faceStart[F] = faceVertsList.length
  const faceVerts = new Uint32Array(faceVertsList)

  const edgeIndex = new Map<number, number>()
  const edges: number[] = []
  const edgeFaces: number[] = []
  const faceEdges = new Uint32Array(faceVerts.length)
  for (let f = 0; f < F; f++) {
    const s = faceStart[f], n = faceStart[f + 1] - s
    for (let k = 0; k < n; k++) {
      const a = faceVerts[s + k], b = faceVerts[s + ((k + 1) % n)]
      const key = a < b ? a * N + b : b * N + a
      let e = edgeIndex.get(key)
      if (e === undefined) {
        e = edges.length / 2
        edgeIndex.set(key, e)
        edges.push(a, b)
        edgeFaces.push(f, -1)
      } else {
        edgeFaces[e * 2 + 1] = f
      }
      faceEdges[s + k] = e
    }
  }

  const E = edges.length / 2
  const fineQuads = new Uint32Array(faceVerts.length * 4)
  let q = 0
  for (let f = 0; f < F; f++) {
    const s = faceStart[f], n = faceStart[f + 1] - s
    for (let k = 0; k < n; k++) {
      fineQuads[q++] = faceVerts[s + k]
      fineQuads[q++] = N + faceEdges[s + k]
      fineQuads[q++] = N + E + f
      fineQuads[q++] = N + faceEdges[s + ((k + n - 1) % n)]
    }
  }
  const fineCount = N + E + F
  return {
    coarseVertexCount: N,
    edges: new Uint32Array(edges),
    edgeFaces: new Int32Array(edgeFaces),
    faceStart,
    faceVerts,
    fine: { positions: new Float32Array(fineCount * 4), quads: fineQuads, vertexCount: fineCount, quadCount: fineQuads.length / 4 }
  }
}

/** Catmull-Clark positions (boundary edges → midpoints, boundary vertices pinned). */
export function subdividePositions(t: SubdivTopology, P: Float32Array): Float32Array {
  const N = t.coarseVertexCount
  const F = t.faceStart.length - 1
  const E = t.edges.length / 2
  const out = new Float32Array(t.fine.vertexCount * 4)
  const fp = new Float32Array(F * 3)

  for (let f = 0; f < F; f++) {
    const s = t.faceStart[f], n = t.faceStart[f + 1] - s
    let x = 0, y = 0, z = 0
    for (let k = s; k < s + n; k++) {
      const v = t.faceVerts[k] * 4
      x += P[v]; y += P[v + 1]; z += P[v + 2]
    }
    fp[f * 3] = x / n; fp[f * 3 + 1] = y / n; fp[f * 3 + 2] = z / n
    const o = (N + E + f) * 4
    out[o] = x / n; out[o + 1] = y / n; out[o + 2] = z / n; out[o + 3] = 1
  }

  // Per-vertex accumulators for the vertex rule.
  const faceSum = new Float32Array(N * 3), faceCnt = new Uint32Array(N)
  const midSum = new Float32Array(N * 3), edgeCnt = new Uint32Array(N)
  const boundary = new Uint8Array(N)

  for (let f = 0; f < F; f++) {
    for (let k = t.faceStart[f]; k < t.faceStart[f + 1]; k++) {
      const v = t.faceVerts[k]
      faceSum[v * 3] += fp[f * 3]; faceSum[v * 3 + 1] += fp[f * 3 + 1]; faceSum[v * 3 + 2] += fp[f * 3 + 2]
      faceCnt[v]++
    }
  }

  for (let e = 0; e < E; e++) {
    const a = t.edges[e * 2], b = t.edges[e * 2 + 1]
    const f0 = t.edgeFaces[e * 2], f1 = t.edgeFaces[e * 2 + 1]
    const mx = (P[a * 4] + P[b * 4]) / 2, my = (P[a * 4 + 1] + P[b * 4 + 1]) / 2, mz = (P[a * 4 + 2] + P[b * 4 + 2]) / 2
    const o = (N + e) * 4
    if (f1 < 0) {
      out[o] = mx; out[o + 1] = my; out[o + 2] = mz
      boundary[a] = boundary[b] = 1
    } else {
      out[o] = (mx * 2 + fp[f0 * 3] + fp[f1 * 3]) / 4
      out[o + 1] = (my * 2 + fp[f0 * 3 + 1] + fp[f1 * 3 + 1]) / 4
      out[o + 2] = (mz * 2 + fp[f0 * 3 + 2] + fp[f1 * 3 + 2]) / 4
    }
    out[o + 3] = 1
    for (const v of [a, b]) {
      midSum[v * 3] += mx; midSum[v * 3 + 1] += my; midSum[v * 3 + 2] += mz
      edgeCnt[v]++
    }
  }

  for (let v = 0; v < N; v++) {
    const o = v * 4
    const n = edgeCnt[v]
    if (boundary[v] || n < 3 || faceCnt[v] === 0) {
      out[o] = P[o]; out[o + 1] = P[o + 1]; out[o + 2] = P[o + 2]
    } else {
      for (let c = 0; c < 3; c++) {
        const Q = faceSum[v * 3 + c] / faceCnt[v]
        const R = midSum[v * 3 + c] / n
        out[o + c] = (Q + 2 * R + (n - 3) * P[o + c]) / n
      }
    }
    out[o + 3] = 1
  }
  return out
}

/** Per-vertex tangent frame (t, b, n) of a surface, 9 floats per vertex. */
function frames(mesh: QuadMesh, adj: Adjacency, P: Float32Array): Float32Array {
  const N = mesh.vertexCount
  const nrm = new Float32Array(N * 3)
  const q = mesh.quads
  for (let f = 0; f < mesh.quadCount; f++) {
    const a = q[f * 4] * 4, b = q[f * 4 + 1] * 4, c = q[f * 4 + 2] * 4, d = q[f * 4 + 3] * 4
    const ux = P[c] - P[a], uy = P[c + 1] - P[a + 1], uz = P[c + 2] - P[a + 2]
    const vx = P[d] - P[b], vy = P[d + 1] - P[b + 1], vz = P[d + 2] - P[b + 2]
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    for (let k = 0; k < 4; k++) {
      if (k === 3 && q[f * 4 + 3] === q[f * 4 + 2]) continue
      const v = q[f * 4 + k] * 3
      nrm[v] += nx; nrm[v + 1] += ny; nrm[v + 2] += nz
    }
  }
  const out = new Float32Array(N * 9)
  const nb = adj.vertexNeighbors
  for (let v = 0; v < N; v++) {
    let nx = nrm[v * 3], ny = nrm[v * 3 + 1], nz = nrm[v * 3 + 2]
    let l = Math.hypot(nx, ny, nz) || 1
    nx /= l; ny /= l; nz /= l
    // Tangent toward the first neighbor, projected on the tangent plane.
    let tx = 1, ty = 0, tz = 0
    if (nb[v + 1] > nb[v]) {
      const w = nb[nb[v]] * 4
      tx = P[w] - P[v * 4]; ty = P[w + 1] - P[v * 4 + 1]; tz = P[w + 2] - P[v * 4 + 2]
    }
    const dn = tx * nx + ty * ny + tz * nz
    tx -= nx * dn; ty -= ny * dn; tz -= nz * dn
    l = Math.hypot(tx, ty, tz)
    if (l < 1e-12) {
      tx = Math.abs(nx) < 0.9 ? 1 : 0; ty = Math.abs(nx) < 0.9 ? 0 : 1; tz = 0
      const d2 = tx * nx + ty * ny
      tx -= nx * d2; ty -= ny * d2; tz -= nz * d2
      l = Math.hypot(tx, ty, tz) || 1
    }
    tx /= l; ty /= l; tz /= l
    const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx
    out.set([tx, ty, tz, bx, by, bz, nx, ny, nz], v * 9)
  }
  return out
}

export function encodeDetail(level: Level, S: Float32Array, P: Float32Array): Float32Array {
  const fr = frames(level.mesh, level.adj, S)
  const N = level.mesh.vertexCount
  const D = new Float32Array(N * 3)
  for (let v = 0; v < N; v++) {
    const dx = P[v * 4] - S[v * 4], dy = P[v * 4 + 1] - S[v * 4 + 1], dz = P[v * 4 + 2] - S[v * 4 + 2]
    for (let k = 0; k < 3; k++) {
      const o = v * 9 + k * 3
      D[v * 3 + k] = dx * fr[o] + dy * fr[o + 1] + dz * fr[o + 2]
    }
  }
  return D
}

export function decodeDetail(level: Level, S: Float32Array): Float32Array {
  const P = S.slice()
  const D = level.detail
  if (!D) return P
  const fr = frames(level.mesh, level.adj, S)
  for (let v = 0; v < level.mesh.vertexCount; v++) {
    for (let k = 0; k < 3; k++) {
      const d = D[v * 3 + k], o = v * 9 + k * 3
      P[v * 4] += fr[o] * d; P[v * 4 + 1] += fr[o + 1] * d; P[v * 4 + 2] += fr[o + 2] * d
    }
  }
  return P
}

export function createLevel(mesh: QuadMesh, topo: SubdivTopology | null): Level {
  return { mesh, adj: buildAdjacency(mesh), topo, detail: null, mask: null }
}

/** New finer level from the given one (detail = 0). */
export function divide(level: Level): Level {
  const topo = buildSubdivTopology(level.mesh)
  const fine: QuadMesh = { ...topo.fine, positions: subdividePositions(topo, level.mesh.positions) }
  const out = createLevel(fine, topo)
  if (level.mask) out.mask = prolongMask(topo, level.mask)
  return out
}

/**
 * Leaving `fine` for `coarse`: carry the large-scale part of what was sculpted on the fine
 * level down to the coarse cage (ring-averaged displacement at each coarse vertex), then
 * store what remains as tangent-space detail so it follows later edits of the coarse level.
 */
export function stepDown(coarse: Level, fine: Level): void {
  const Pf = fine.mesh.positions
  const Pc = coarse.mesh.positions
  const oldS = subdividePositions(fine.topo!, Pc)
  const nb = fine.adj.vertexNeighbors
  for (let v = 0; v < coarse.mesh.vertexCount; v++) {
    let x = Pf[v * 4] - oldS[v * 4], y = Pf[v * 4 + 1] - oldS[v * 4 + 1], z = Pf[v * 4 + 2] - oldS[v * 4 + 2]
    let n = 1
    for (let k = nb[v]; k < nb[v + 1]; k++) {
      const w = nb[k] * 4
      x += Pf[w] - oldS[w]; y += Pf[w + 1] - oldS[w + 1]; z += Pf[w + 2] - oldS[w + 2]
      n++
    }
    Pc[v * 4] += x / n; Pc[v * 4 + 1] += y / n; Pc[v * 4 + 2] += z / n
  }
  fine.detail = encodeDetail(fine, subdividePositions(fine.topo!, Pc), Pf)
  // Coarse vertex v is fine vertex v: the coarse mask is the fine one restricted.
  if (fine.mask) coarse.mask = fine.mask.slice(0, coarse.mesh.vertexCount)
}

/** Entering `fine` from `coarse`: rebuild it from the (possibly edited) coarse level plus its detail. */
export function stepUp(coarse: Level, fine: Level): void {
  fine.mesh.positions = decodeDetail(fine, subdividePositions(fine.topo!, coarse.mesh.positions))
  // Keep the fine mask (and its detail) unless the mask was edited on the coarse level meanwhile.
  const c = coarse.mask
  if (c && !(fine.mask && c.every((v, i) => v === fine.mask![i]))) fine.mask = prolongMask(fine.topo!, c)
}

/**
 * Mask on the next level: vertex points keep their value, edge and face points average their
 * corners; a point made from a hidden vertex is hidden too (see visibility.ts).
 */
export function prolongMask(t: SubdivTopology, mask: Float32Array): Float32Array {
  const N = t.coarseVertexCount
  const E = t.edges.length / 2
  const out = new Float32Array(t.fine.vertexCount)
  out.set(mask.subarray(0, N))
  for (let e = 0; e < E; e++) {
    const a = mask[t.edges[e * 2]], b = mask[t.edges[e * 2 + 1]]
    out[N + e] = withHidden((maskOf(a) + maskOf(b)) / 2, isHidden(a) || isHidden(b))
  }
  for (let f = 0; f + 1 < t.faceStart.length; f++) {
    let s = 0, hidden = false
    for (let k = t.faceStart[f]; k < t.faceStart[f + 1]; k++) {
      const m = mask[t.faceVerts[k]]
      s += maskOf(m)
      hidden ||= isHidden(m)
    }
    out[N + E + f] = withHidden(s / (t.faceStart[f + 1] - t.faceStart[f]), hidden)
  }
  return out
}
