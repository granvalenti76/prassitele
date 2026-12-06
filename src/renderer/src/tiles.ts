// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { packCsr, type QuadMesh } from './mesh'

/** Vertices per tile: one compute workgroup handles one tile. */
export const TILE_SIZE = 256
/** Padding entry of the last tile's vertex list. */
export const NO_VERTEX = 0xffffffff

/**
 * Tiled sculpting: the mesh split into tiles of TILE_SIZE spatially close vertices.
 * Sculpt kernels only run on the tiles a dab can reach, so their cost follows the
 * brush footprint instead of the polycount.
 */
export interface TileLayout {
  numTiles: number
  /** Vertex indices in Morton order; tile t owns entries [t·TILE_SIZE, (t+1)·TILE_SIZE). */
  order: Uint32Array
  /** CSR (same format as Adjacency): tiles sharing at least one face with tile t. */
  adjacency: Uint32Array
}

const spread10 = (v: number): number => {
  v &= 0x3ff
  v = (v | (v << 16)) & 0x30000ff
  v = (v | (v << 8)) & 0x300f00f
  v = (v | (v << 4)) & 0x30c30c3
  v = (v | (v << 2)) & 0x9249249
  return v
}

/** Indices 0..n-1 sorted by a 30-bit key (LSD radix sort, two 15-bit passes). */
function sortByKey(keys: Uint32Array): Uint32Array {
  const n = keys.length
  let src = new Uint32Array(n), dst = new Uint32Array(n)
  for (let i = 0; i < n; i++) src[i] = i
  const counts = new Uint32Array(1 << 15)
  for (const shift of [0, 15]) {
    counts.fill(0)
    for (let i = 0; i < n; i++) counts[(keys[i] >>> shift) & 0x7fff]++
    let sum = 0
    for (let b = 0; b < counts.length; b++) {
      const c = counts[b]
      counts[b] = sum
      sum += c
    }
    for (let i = 0; i < n; i++) {
      const v = src[i]
      dst[counts[(keys[v] >>> shift) & 0x7fff]++] = v
    }
    ;[src, dst] = [dst, src]
  }
  return src
}

export function buildTiles(mesh: QuadMesh): TileLayout {
  const { positions: P, vertexCount: N, quads, quadCount: F } = mesh
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  for (let v = 0; v < N; v++) {
    for (let c = 0; c < 3; c++) {
      const x = P[v * 4 + c]
      if (x < min[c]) min[c] = x
      if (x > max[c]) max[c] = x
    }
  }
  const scale = [0, 1, 2].map((c) => 1023 / Math.max(1e-12, max[c] - min[c]))
  const keys = new Uint32Array(N)
  for (let v = 0; v < N; v++) {
    const x = Math.floor((P[v * 4] - min[0]) * scale[0])
    const y = Math.floor((P[v * 4 + 1] - min[1]) * scale[1])
    const z = Math.floor((P[v * 4 + 2] - min[2]) * scale[2])
    keys[v] = spread10(x) | (spread10(y) << 1) | (spread10(z) << 2)
  }
  const sorted = sortByKey(keys)

  const numTiles = Math.max(1, Math.ceil(N / TILE_SIZE))
  const order = new Uint32Array(numTiles * TILE_SIZE).fill(NO_VERTEX)
  order.set(sorted)
  const tileOf = new Uint32Array(N)
  for (let k = 0; k < N; k++) tileOf[sorted[k]] = Math.floor(k / TILE_SIZE)

  // Tile neighbors through faces that straddle tiles (a handful per tile: linear dedupe is enough).
  const lists: number[][] = Array.from({ length: numTiles }, () => [])
  const corner = [0, 0, 0, 0]
  for (let f = 0; f < F; f++) {
    for (let c = 0; c < 4; c++) corner[c] = tileOf[quads[f * 4 + c]]
    if (corner[0] === corner[1] && corner[1] === corner[2] && corner[2] === corner[3]) continue
    for (let a = 0; a < 4; a++) {
      for (let b = 0; b < 4; b++) {
        const ta = corner[a], tb = corner[b]
        if (ta !== tb && !lists[ta].includes(tb)) lists[ta].push(tb)
      }
    }
  }
  const adjacency = packCsr(numTiles, (push) => {
    for (let t = 0; t < numTiles; t++) for (const u of lists[t]) push(t, u)
  })
  return { numTiles, order, adjacency }
}
