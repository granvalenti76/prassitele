// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { QuadMesh } from './mesh'
import type { SubdivTopology } from './subdiv'

/** Marks a grid edge on an open boundary. */
export const NO_NEIGHBOR = 0xffffffff
/** Bit set on a neighbor entry when the shared edge runs the same way in both grids (inconsistent winding). */
export const SAME_WAY = 0x80000000

/**
 * Grid levels: from level 1 up, every level-1 quad is a regular grid of S × S samples
 * (S = 2^(L-1) + 1 at level L), stored contiguously: sample (g, x, y) at g·S² + y·S + x.
 * Grid corners are the level-1 quad corners: c0 = (0,0), c1 = (S-1,0), c2 = (S-1,S-1),
 * c3 = (0,S-1); edge e runs from corner e to corner e+1. Samples on grid borders are
 * duplicated in the neighboring grids and kept identical by a stitch pass.
 *
 * These tables depend only on the level-1 topology, so they serve every grid level.
 */
export interface GridTopology {
  numGrids: number
  /** Level-1 vertex at each grid corner (4 per grid). */
  corners: Uint32Array
  /**
   * Per grid edge: neighbor grid · 4 + its edge, | SAME_WAY when the edge is not reversed,
   * or NO_NEIGHBOR on a boundary.
   */
  neighbors: Uint32Array
  /** CSR over level-1 vertices (same format as Adjacency): grid · 4 + corner of every grid touching it. */
  cornerGroups: Uint32Array
  /** Per level-1 vertex: 1 on an open boundary (Catmull-Clark pins those). */
  boundary: Uint8Array
  /** Level-1 vertex count. */
  vertexCount: number
}

const spread10 = (v: number): number => {
  v &= 0x3ff
  v = (v | (v << 16)) & 0x30000ff
  v = (v | (v << 8)) & 0x300f00f
  v = (v | (v << 4)) & 0x30c30c3
  v = (v | (v << 2)) & 0x9249249
  return v
}

/**
 * Grid tables for the level-1 mesh `topo.fine` (positions `level1`), grids in Morton order of
 * their centers so that consecutive grids are spatially close (tiles group them at low levels).
 */
export function buildGridTopology(topo: SubdivTopology, level1: Float32Array): GridTopology {
  const fine: QuadMesh = topo.fine
  const G = fine.quadCount
  const V = fine.vertexCount
  const q = fine.quads

  // Morton order of grid centers.
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  const centers = new Float32Array(G * 3)
  for (let g = 0; g < G; g++) {
    for (let c = 0; c < 3; c++) {
      let s = 0
      for (let k = 0; k < 4; k++) s += level1[q[g * 4 + k] * 4 + c]
      centers[g * 3 + c] = s / 4
      min[c] = Math.min(min[c], s / 4)
      max[c] = Math.max(max[c], s / 4)
    }
  }
  const keys = new Float64Array(G)
  for (let g = 0; g < G; g++) {
    let key = 0
    for (let c = 0; c < 3; c++) {
      const v = Math.floor(((centers[g * 3 + c] - min[c]) / Math.max(1e-12, max[c] - min[c])) * 1023)
      key |= spread10(v) << c
    }
    keys[g] = key >>> 0
  }
  const order = Array.from({ length: G }, (_, g) => g).sort((a, b) => keys[a] - keys[b])

  const corners = new Uint32Array(G * 4)
  order.forEach((src, g) => corners.set(q.subarray(src * 4, src * 4 + 4), g * 4))

  // Edge adjacency: each undirected level-1 edge is shared by at most two grids.
  const neighbors = new Uint32Array(G * 4).fill(NO_NEIGHBOR)
  const open = new Map<number, number>()
  for (let g = 0; g < G; g++) {
    for (let e = 0; e < 4; e++) {
      const a = corners[g * 4 + e], b = corners[g * 4 + ((e + 1) % 4)]
      const key = a < b ? a * V + b : b * V + a
      const other = open.get(key)
      if (other === undefined) {
        open.set(key, g * 4 + e)
        continue
      }
      open.delete(key)
      const og = other >> 2, oe = other & 3
      const sameWay = corners[og * 4 + oe] === a ? SAME_WAY : 0
      neighbors[g * 4 + e] = (other | sameWay) >>> 0
      neighbors[other] = ((g * 4 + e) | sameWay) >>> 0
    }
  }

  const boundary = new Uint8Array(V)
  for (let g = 0; g < G; g++) {
    for (let e = 0; e < 4; e++) {
      if (neighbors[g * 4 + e] !== NO_NEIGHBOR) continue
      boundary[corners[g * 4 + e]] = 1
      boundary[corners[g * 4 + ((e + 1) % 4)]] = 1
    }
  }

  const counts = new Uint32Array(V)
  for (let i = 0; i < G * 4; i++) counts[corners[i]]++
  const cornerGroups = new Uint32Array(V + 1 + G * 4)
  let offset = V + 1
  for (let v = 0; v < V; v++) {
    cornerGroups[v] = offset
    offset += counts[v]
  }
  cornerGroups[V] = offset
  const cursor = cornerGroups.slice(0, V)
  for (let i = 0; i < G * 4; i++) cornerGroups[cursor[corners[i]]++] = i

  return { numGrids: G, corners, neighbors, cornerGroups, boundary, vertexCount: V }
}

/** Level-1 grid samples (S = 2): each grid's four corners from the level-1 vertex positions and mask. */
export function level1Samples(grids: GridTopology, level1: Float32Array, mask: Float32Array | null = null): Float32Array {
  const out = new Float32Array(grids.numGrids * 4 * 4)
  // Corner c → sample (x, y): c0 (0,0) → 0, c1 (1,0) → 1, c2 (1,1) → 3, c3 (0,1) → 2.
  const slot = [0, 1, 3, 2]
  for (let g = 0; g < grids.numGrids; g++) {
    for (let c = 0; c < 4; c++) {
      const v = grids.corners[g * 4 + c]
      out.set(level1.subarray(v * 4, v * 4 + 3), (g * 4 + slot[c]) * 4)
      out[(g * 4 + slot[c]) * 4 + 3] = mask ? mask[v] : 0 // w = mask
    }
  }
  return out
}

/**
 * Level-1 vertex positions and mask back from level-1 grid samples (S = 2): the mean of each
 * vertex's corner copies (identical after a stitch).
 */
export function level1FromSamples(grids: GridTopology, samples: Float32Array): { positions: Float32Array; mask: Float32Array } {
  const V = grids.vertexCount
  const positions = new Float32Array(V * 4)
  const mask = new Float32Array(V)
  const count = new Uint32Array(V)
  const slot = [0, 1, 3, 2]
  for (let g = 0; g < grids.numGrids; g++) {
    for (let c = 0; c < 4; c++) {
      const v = grids.corners[g * 4 + c], o = (g * 4 + slot[c]) * 4
      for (let k = 0; k < 3; k++) positions[v * 4 + k] += samples[o + k]
      mask[v] += samples[o + 3]
      count[v]++
    }
  }
  for (let v = 0; v < V; v++) {
    const n = count[v] || 1
    for (let k = 0; k < 3; k++) positions[v * 4 + k] /= n
    positions[v * 4 + 3] = 1
    mask[v] /= n
  }
  return { positions, mask }
}

/** Samples per grid side at grid level `gl` (gl = 0 is level 1, S = 2). */
export const gridSide = (gl: number): number => (1 << gl) + 1
