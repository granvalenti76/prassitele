// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { QuadMesh } from './mesh'

/**
 * Quad remesh of a closed surface, in two stages:
 *
 * 1. Voxel sampling (surface nets): the source is voxelized, meshed with one vertex per surface
 *    cell and one quad per grid edge the surface crosses, then relaxed and projected back onto the
 *    source. Inside / outside comes from the winding number along axis rays (overlapping closed
 *    parts merge), and the same rays give the exact crossings on the grid edges. Before meshing,
 *    cells whose surface would not be one disk get a corner flipped inside, so the result is a
 *    closed manifold. Alone this is Blender's voxel remesh: even quads, but on diagonal slopes the
 *    voxel faces tile as rhombi (vertices with 3 and 6 edges).
 * 2. Field-aligned extraction (Instant Meshes, Jakob et al. 2015) on that dense sampling: a smooth
 *    4-way direction field and a position lattice of the target edge length are solved over a graph
 *    hierarchy, the lattice is extracted as a quad-dominant mesh, every polygon is split into quads
 *    (one Catmull-Clark step), and the result is relaxed and projected onto the source. Edge loops
 *    then run along the forms, with few poles.
 *
 * If the extraction can't produce a valid closed manifold, the voxel mesh at the target density is
 * returned instead (`aligned` false).
 */

export interface RemeshSource {
  /** Vertex positions, `stride` floats per vertex (xyz first). */
  positions: Float32Array
  stride: number
  /** a, b, c, d per face; d == c for a triangle. */
  quads: Uint32Array
  /**
   * Known closed (grid levels: their borders repeat vertices, so the edge check below can't see
   * it); otherwise every edge must have its reverse.
   */
  closed?: boolean
}

export interface RemeshResult {
  mesh: QuadMesh
  /** False when the field-aligned extraction failed and this is the voxel mesh. */
  aligned: boolean
}

/** Voxel budget: the spacing grows until the grid fits (bounds the reachable quad count). */
const MAX_VOXELS = 48_000_000
const MAX_DIM = 640
const RELAX_ITERATIONS = 4
/** Components smaller than this are voxel noise, not parts of the model. */
const MIN_COMPONENT_QUADS = 16
/** Lattice spacing over sample spacing: samples per lattice cell ≈ this squared. */
const SAMPLES_PER_SCALE = 2.5
const ORIENTATION_ITERATIONS = 12
const POSITION_ITERATIONS = 12
/** Graph cleanup rounds of the extraction before falling back to the voxel mesh. */
const CLEANUP_ROUNDS = 12

/**
 * `close` > 0 (world units) first closes the solid: gaps and holes narrower than about twice it fill
 * up, convex forms and edges stay. The filled surface is left where the closing put it, not pulled
 * back onto the source.
 */
export function remesh(src: RemeshSource, target: number, progress: (f: number) => void = () => {}, close = 0): RemeshResult {
  const tris = triangles(src)
  if (!src.closed && hasOpenEdges(src)) throw new Error('the mesh is open: remeshing needs a closed surface')
  const P = src.positions, st = src.stride

  // Area, and K = Σ area·(|nx| + |ny| + |nz|): surface nets give K / h² quads (each is a voxel face).
  let area = 0, K = 0
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * st, b = tris[t + 1] * st, c = tris[t + 2] * st
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2]
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2]
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    area += Math.hypot(nx, ny, nz) / 2
    K += (Math.abs(nx) + Math.abs(ny) + Math.abs(nz)) / 2
  }
  for (let v = 0; v < P.length; v += st) {
    for (let c = 0; c < 3; c++) {
      lo[c] = Math.min(lo[c], P[v + c])
      hi[c] = Math.max(hi[c], P[v + c])
    }
  }
  if (!(area > 0)) throw new Error('empty surface')
  const bounds = { lo, hi }

  // Final edge ρ; the lattice is extracted at 2ρ and every polygon then split in quads of edge ρ.
  const rho = Math.sqrt(area / Math.max(1, target))
  const scale = 2 * rho
  const projector = new Projector(src, tris, rho)
  // After a closing, only what is still the source's own surface is projected onto it.
  if (close > 0) projector.limit = 1.5 * rho
  const samples = voxelMesh(src, tris, bounds, scale / SAMPLES_PER_SCALE, (f) => progress(0.3 * f), close)
  relax(samples, projector, 2, (f) => progress(0.3 + 0.1 * f))
  const polygons = fieldAligned(samples, scale, (f) => progress(0.4 + 0.4 * f))
  if (polygons) {
    const mesh = mergeDoublets(splitToQuads(tidyPolygons(polygons)))
    relax(mesh, projector, RELAX_ITERATIONS, (f) => progress(0.8 + 0.2 * f))
    if (isClosedManifold(mesh)) return { mesh, aligned: true }
  }
  const mesh = voxelMesh(src, tris, bounds, Math.sqrt(K / Math.max(1, target)), (f) => progress(0.8 + 0.1 * f), close)
  relax(mesh, projector, RELAX_ITERATIONS, (f) => progress(0.9 + 0.1 * f))
  return { mesh, aligned: false }
}

/** Surface nets of the source at voxel spacing h (grown to fit the voxel budget), small parts dropped. */
function voxelMesh(src: RemeshSource, tris: Uint32Array, b: { lo: number[]; hi: number[] }, h: number, progress: (f: number) => void, close = 0): Nets {
  // A closing grows the solid first: room for it around the bounds.
  const padFor = (h: number): number => 2 + (close > 0 ? Math.ceil(close / h) + 1 : 0)
  const dimsFor = (h: number): number[] => [0, 1, 2].map((c) => Math.ceil((b.hi[c] - b.lo[c]) / h) + 1 + 2 * padFor(h))
  let dims = dimsFor(h)
  while (dims[0] * dims[1] * dims[2] > MAX_VOXELS || Math.max(...dims) > MAX_DIM) dims = dimsFor((h *= 1.05))
  // An irrational-ish offset keeps grid lines off the source vertices (fewer exact ties).
  const origin = [0, 1, 2].map((c) => b.lo[c] - (padFor(h) + 0.0123 * (c + 1)) * h)
  const grid: Grid = { dims, origin, h }
  const hits = [0, 1, 2].map((a) => castAxis(src, tris, grid, a))
  progress(0.6)
  const inside = classify(grid, hits[2])
  if (close > 0) closeSolid(grid, inside, close / h)
  repair(grid, inside)
  progress(0.8)
  const mesh = dropSmallComponents(surfaceNets(grid, inside, hits))
  progress(1)
  return mesh
}

/**
 * Morphological closing of the solid by a ball of radius r (voxels): grown by r, then shrunk by r.
 * Distances are chamfer distances (3-4-5 weights, within a few percent of Euclidean).
 */
function closeSolid(g: Grid, inside: Uint8Array, r: number): void {
  const grown = chamferDistance(g, inside, 1)
  const solid = new Uint8Array(inside.length)
  for (let i = 0; i < solid.length; i++) solid[i] = grown[i] <= r ? 1 : 0
  const shrunk = chamferDistance(g, solid, 0)
  for (let i = 0; i < solid.length; i++) inside[i] = solid[i] && shrunk[i] > r ? 1 : 0
}

/** Distance (voxels) from every grid point to the nearest point whose value in `set` is `value`. */
function chamferDistance(g: Grid, set: Uint8Array, value: number): Float32Array {
  const [nx, ny, nz] = g.dims
  const d = new Float32Array(set.length)
  for (let i = 0; i < d.length; i++) d[i] = set[i] === value ? 0 : 1e9
  // The 13 neighbors before a point in scan order, with their chamfer weights.
  const before: [number, number, number, number][] = []
  for (let dz = -1; dz <= 0; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dz === 0 && (dy > 0 || (dy === 0 && dx >= 0))) continue
        const n = Math.abs(dx) + Math.abs(dy) + Math.abs(dz)
        before.push([dx, dy, dz, n === 1 ? 1 : n === 2 ? 4 / 3 : 5 / 3])
      }
    }
  }
  const pass = (sign: number): void => {
    const z0 = sign > 0 ? 0 : nz - 1, y0 = sign > 0 ? 0 : ny - 1, x0 = sign > 0 ? 0 : nx - 1
    for (let z = z0; z >= 0 && z < nz; z += sign) {
      for (let y = y0; y >= 0 && y < ny; y += sign) {
        for (let x = x0; x >= 0 && x < nx; x += sign) {
          const i = x + nx * (y + ny * z)
          let best = d[i]
          if (best === 0) continue
          for (const [dx, dy, dz, w] of before) {
            const qx = x + dx * sign, qy = y + dy * sign, qz = z + dz * sign
            if (qx < 0 || qy < 0 || qz < 0 || qx >= nx || qy >= ny || qz >= nz) continue
            const v = d[qx + nx * (qy + ny * qz)] + w
            if (v < best) best = v
          }
          d[i] = best
        }
      }
    }
  }
  pass(1)
  pass(-1)
  return d
}

interface Grid {
  dims: number[]
  origin: number[]
  h: number
}

/** Axis-ray hits per column, sorted along the axis: CSR offsets, coordinates and winding sign. */
interface AxisHits {
  start: Uint32Array
  coord: Float64Array
  sign: Int8Array
}

function triangles(src: RemeshSource): Uint32Array {
  const Q = src.quads
  const out: number[] = []
  for (let f = 0; f < Q.length; f += 4) {
    out.push(Q[f], Q[f + 1], Q[f + 2])
    if (Q[f + 3] !== Q[f + 2]) out.push(Q[f], Q[f + 2], Q[f + 3])
  }
  return new Uint32Array(out)
}

/** True when some edge has no reverse partner (open border or inconsistent winding). */
function hasOpenEdges(src: RemeshSource): boolean {
  const Q = src.quads
  const N = src.positions.length / src.stride
  const balance = new Map<number, number>()
  for (let f = 0; f < Q.length; f += 4) {
    const n = Q[f + 3] === Q[f + 2] ? 3 : 4
    for (let k = 0; k < n; k++) {
      const a = Q[f + k], b = Q[f + ((k + 1) % n)]
      if (a === b) continue
      // +1 for a → b, −1 for b → a: closed and consistently wound means every edge sums to 0.
      const key = a < b ? a * N + b : b * N + a
      balance.set(key, (balance.get(key) ?? 0) + (a < b ? 1 : -1))
    }
  }
  for (const v of balance.values()) if (v !== 0) return true
  return false
}

/**
 * Rays along axis `a` through the grid points: one column per (b, c) grid index, b = a + 1, c = a + 2.
 * A ray hits a triangle when its foot lies inside the triangle's projection; points on an edge go to
 * exactly one of the two triangles sharing it (the edge function is evaluated in a canonical vertex
 * order, plus a tie rule that is antisymmetric in the edge direction), so closed meshes are hit
 * consistently. Sign: +1 when the triangle faces +a.
 */
function castAxis(src: RemeshSource, tris: Uint32Array, g: Grid, a: number): AxisHits {
  const P = src.positions, st = src.stride
  const b = (a + 1) % 3, c = (a + 2) % 3
  const nb = g.dims[b], nc = g.dims[c], h = g.h
  const ob = g.origin[b], oc = g.origin[c]
  let col = new Uint32Array(1024), coord = new Float64Array(1024), sign = new Int8Array(1024)
  let n = 0
  const push = (column: number, x: number, s: number): void => {
    if (n === col.length) {
      const grow = <T extends Uint32Array | Float64Array | Int8Array>(arr: T): T => {
        const out = new (arr.constructor as new (n: number) => T)(arr.length * 2)
        out.set(arr)
        return out
      }
      col = grow(col)
      coord = grow(coord)
      sign = grow(sign)
    }
    col[n] = column
    coord[n] = x
    sign[n++] = s
  }
  // Edge function of (p, q) at (x, y), with p and q in lexicographic order so both triangles of an
  // edge compute the very same value.
  const edge = (pb: number, pc: number, qb: number, qc: number, x: number, y: number): number => {
    if (pb > qb || (pb === qb && pc > qc)) return -((pb - qb) * (y - qc) - (pc - qc) * (x - qb))
    return (qb - pb) * (y - pc) - (qc - pc) * (x - pb)
  }
  const ins = (w: number, db: number, dc: number): boolean => w > 0 || (w === 0 && (dc > 0 || (dc === 0 && db > 0)))

  for (let t = 0; t < tris.length; t += 3) {
    let i0 = tris[t] * st, i1 = tris[t + 1] * st, i2 = tris[t + 2] * st
    let b0 = P[i0 + b], c0 = P[i0 + c], b1 = P[i1 + b], c1 = P[i1 + c], b2 = P[i2 + b], c2 = P[i2 + c]
    const area = (b1 - b0) * (c2 - c0) - (c1 - c0) * (b2 - b0)
    if (area === 0) continue
    const s = area > 0 ? 1 : -1
    if (area < 0) {
      // Counter-clockwise in (b, c) for the inside test.
      ;[i1, i2] = [i2, i1]
      ;[b1, b2] = [b2, b1]
      ;[c1, c2] = [c2, c1]
    }
    const j0 = Math.max(0, Math.ceil((Math.min(b0, b1, b2) - ob) / h))
    const j1 = Math.min(nb - 1, Math.floor((Math.max(b0, b1, b2) - ob) / h))
    const k0 = Math.max(0, Math.ceil((Math.min(c0, c1, c2) - oc) / h))
    const k1 = Math.min(nc - 1, Math.floor((Math.max(c0, c1, c2) - oc) / h))
    for (let k = k0; k <= k1; k++) {
      const y = oc + k * h
      for (let j = j0; j <= j1; j++) {
        const x = ob + j * h
        const w0 = edge(b1, c1, b2, c2, x, y)
        if (!ins(w0, b2 - b1, c2 - c1)) continue
        const w1 = edge(b2, c2, b0, c0, x, y)
        if (!ins(w1, b0 - b2, c0 - c2)) continue
        const w2 = edge(b0, c0, b1, c1, x, y)
        if (!ins(w2, b1 - b0, c1 - c0)) continue
        const sum = w0 + w1 + w2
        if (sum <= 0) continue
        push(j + nb * k, (w0 * P[i0 + a] + w1 * P[i1 + a] + w2 * P[i2 + a]) / sum, s)
      }
    }
  }

  // Counting sort by column, then each (short) column by coordinate.
  const columns = nb * nc
  const start = new Uint32Array(columns + 1)
  for (let i = 0; i < n; i++) start[col[i] + 1]++
  for (let i = 0; i < columns; i++) start[i + 1] += start[i]
  const cursor = start.slice(0, columns)
  const outCoord = new Float64Array(n), outSign = new Int8Array(n)
  for (let i = 0; i < n; i++) {
    const at = cursor[col[i]]++
    outCoord[at] = coord[i]
    outSign[at] = sign[i]
  }
  for (let k = 0; k < columns; k++) {
    for (let i = start[k] + 1; i < start[k + 1]; i++) {
      const x = outCoord[i], s = outSign[i]
      let j = i - 1
      while (j >= start[k] && outCoord[j] > x) {
        outCoord[j + 1] = outCoord[j]
        outSign[j + 1] = outSign[j]
        j--
      }
      outCoord[j + 1] = x
      outSign[j + 1] = s
    }
  }
  return { start, coord: outCoord, sign: outSign }
}

/** Grid points inside the surface (winding number ≠ 0), from the z rays. */
function classify(g: Grid, z: AxisHits): Uint8Array {
  const [nx, ny, nz] = g.dims
  const inside = new Uint8Array(nx * ny * nz)
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const column = i + nx * j
      let hit = z.start[column]
      const end = z.start[column + 1]
      if (hit === end) continue
      let winding = 0
      for (let k = 0; k < nz; k++) {
        const zk = g.origin[2] + k * g.h
        // Crossing a face that looks down (−z) going up enters the solid.
        while (hit < end && z.coord[hit] < zk) winding -= z.sign[hit++]
        if (winding !== 0) inside[i + nx * (j + ny * k)] = 1
      }
    }
  }
  return inside
}

// Cell corner m sits at (m & 1, m >> 1 & 1, m >> 2 & 1).
const CUBE_EDGES: [number, number][] = []
for (let m = 0; m < 8; m++) for (const bit of [1, 2, 4]) if (!(m & bit)) CUBE_EDGES.push([m, m | bit])
const CUBE_FACES: number[][] = []
for (const [bit, u, v] of [[1, 2, 4], [2, 4, 1], [4, 1, 2]]) {
  for (const side of [0, bit]) CUBE_FACES.push([side, side | u, side | u | v, side | v])
}

/** Corner sets (by bit) connected through cube edges; the empty set counts as connected. */
function connected(set: number): boolean {
  if (!set) return true
  let reached = set & -set
  for (let grew = true; grew; ) {
    grew = false
    for (const [p, q] of CUBE_EDGES) {
      const pq = (1 << p) | (1 << q)
      if ((set & pq) === pq && (reached & pq) && (reached & pq) !== pq) {
        reached |= pq
        grew = true
      }
    }
  }
  return reached === set
}

/** Per corner configuration: the corner to flip inside (0..7), or −1 when its surface is one disk. */
const FIX = new Int8Array(256)
{
  const bad = (cfg: number): boolean =>
    CUBE_FACES.some(([p, q, r, s]) => {
      const f = [p, q, r, s].map((m) => (cfg >> m) & 1)
      return f[0] === f[2] && f[1] === f[3] && f[0] !== f[1]
    }) || !connected(cfg) || !connected(~cfg & 255)
  for (let cfg = 0; cfg < 256; cfg++) {
    FIX[cfg] = -1
    if (!bad(cfg)) continue
    const outs = [0, 1, 2, 3, 4, 5, 6, 7].filter((m) => !((cfg >> m) & 1))
    FIX[cfg] = outs.find((m) => !bad(cfg | (1 << m))) ?? outs[0]
  }
}

/** Flips corners inside until every cell's surface is a single disk (only ever grows the solid). */
function repair(g: Grid, inside: Uint8Array): void {
  const [nx, ny, nz] = g.dims
  const sx = 1, sy = nx, sz = nx * ny
  const offsets = [0, sx, sy, sx + sy, sz, sz + sx, sz + sy, sz + sx + sy]
  const config = (p: number): number => {
    let cfg = 0
    for (let m = 0; m < 8; m++) cfg |= inside[p + offsets[m]] << m
    return cfg
  }
  const queue: number[] = []
  for (let k = 0; k < nz - 1; k++) {
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const p = i + nx * (j + ny * k)
        if (FIX[config(p)] >= 0) queue.push(p)
      }
    }
  }
  while (queue.length) {
    const p = queue.pop()!
    const m = FIX[config(p)]
    if (m < 0) continue
    const q = p + offsets[m]
    inside[q] = 1
    // The 8 cells sharing the flipped point (the padding keeps them inside the grid).
    for (const o of offsets) queue.push(q - o)
  }
}

interface Nets extends QuadMesh {
  positions: Float32Array
}

function surfaceNets(g: Grid, inside: Uint8Array, hits: AxisHits[]): Nets {
  const { dims, origin, h } = g
  const [nx, ny] = dims
  const cnx = nx - 1, cny = ny - 1
  const strides = [1, nx, nx * ny]
  const cellIds = new Map<number, number>()
  const sums: number[] = []
  const quads: number[] = []
  const vertexOf = (ci: number, cj: number, ck: number): number => {
    const key = ci + cnx * (cj + cny * ck)
    let id = cellIds.get(key)
    if (id === undefined) {
      id = cellIds.size
      cellIds.set(key, id)
      sums.push(0, 0, 0, 0)
    }
    return id
  }
  const idx = [0, 0, 0]
  const corner = [0, 0, 0]
  const ids = [0, 0, 0, 0]
  for (let a = 0; a < 3; a++) {
    const b = (a + 1) % 3, c = (a + 2) % 3
    const H = hits[a]
    for (let k = 0; k < dims[2]; k++) {
      for (let j = 0; j < dims[1]; j++) {
        for (let i = 0; i < dims[0]; i++) {
          idx[0] = i
          idx[1] = j
          idx[2] = k
          if (idx[a] + 1 >= dims[a]) continue
          const p = i + nx * (j + ny * k)
          const inP = inside[p]
          if (inP === inside[p + strides[a]]) continue
          // Crossing on this edge: the mean of the ray hits in it, or its midpoint.
          const x0 = origin[a] + idx[a] * h
          const column = idx[b] + dims[b] * idx[c]
          let sum = 0, count = 0
          for (let q = H.start[column]; q < H.start[column + 1]; q++) {
            const x = H.coord[q]
            if (x >= x0 && x < x0 + h) {
              sum += x
              count++
            }
          }
          const cross = [origin[0] + i * h, origin[1] + j * h, origin[2] + k * h]
          cross[a] = count ? sum / count : x0 + h / 2
          // The 4 cells around the edge, counter-clockwise seen from +a.
          const around = [[-1, -1], [0, -1], [0, 0], [-1, 0]]
          for (let r = 0; r < 4; r++) {
            corner[a] = idx[a]
            corner[b] = idx[b] + around[r][0]
            corner[c] = idx[c] + around[r][1]
            const v = vertexOf(corner[0], corner[1], corner[2])
            ids[r] = v
            sums[v * 4] += cross[0]
            sums[v * 4 + 1] += cross[1]
            sums[v * 4 + 2] += cross[2]
            sums[v * 4 + 3]++
          }
          // Outward normal: from the inside point toward the outside one.
          if (inP) quads.push(ids[0], ids[1], ids[2], ids[3])
          else quads.push(ids[0], ids[3], ids[2], ids[1])
        }
      }
    }
  }
  const V = cellIds.size
  const positions = new Float32Array(V * 4)
  for (let v = 0; v < V; v++) {
    const n = sums[v * 4 + 3]
    positions[v * 4] = sums[v * 4] / n
    positions[v * 4 + 1] = sums[v * 4 + 1] / n
    positions[v * 4 + 2] = sums[v * 4 + 2] / n
    positions[v * 4 + 3] = 1
  }
  return { positions, quads: new Uint32Array(quads), vertexCount: V, quadCount: quads.length / 4 }
}

/** Removes connected components below MIN_COMPONENT_QUADS and compacts the vertices. */
function dropSmallComponents(m: Nets): Nets {
  const parent = new Int32Array(m.vertexCount).map((_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]]
    return x
  }
  for (let f = 0; f < m.quadCount; f++) {
    const r = find(m.quads[f * 4])
    for (let k = 1; k < 4; k++) parent[find(m.quads[f * 4 + k])] = r
  }
  const size = new Map<number, number>()
  for (let f = 0; f < m.quadCount; f++) {
    const r = find(m.quads[f * 4])
    size.set(r, (size.get(r) ?? 0) + 1)
  }
  if ([...size.values()].every((s) => s >= MIN_COMPONENT_QUADS)) return m
  const remap = new Int32Array(m.vertexCount).fill(-1)
  const quads: number[] = []
  const pos: number[] = []
  for (let f = 0; f < m.quadCount; f++) {
    if (size.get(find(m.quads[f * 4]))! < MIN_COMPONENT_QUADS) continue
    for (let k = 0; k < 4; k++) {
      const v = m.quads[f * 4 + k]
      if (remap[v] < 0) {
        remap[v] = pos.length / 4
        pos.push(m.positions[v * 4], m.positions[v * 4 + 1], m.positions[v * 4 + 2], 1)
      }
      quads.push(remap[v])
    }
  }
  return { positions: new Float32Array(pos), quads: new Uint32Array(quads), vertexCount: pos.length / 4, quadCount: quads.length / 4 }
}

/** Closest points on the source triangles that face the same way, through a uniform bin grid. */
class Projector {
  private readonly start: Uint32Array
  private readonly items: Uint32Array
  private readonly normals: Float32Array
  private readonly lo: number[]
  private readonly dims: number[]
  private readonly cell: number
  readonly out = new Float64Array(3)
  /** Farther than this from the source, a point is not projected (it belongs to a filled gap). */
  limit = Infinity

  constructor(private readonly src: RemeshSource, private readonly tris: Uint32Array, h: number) {
    const P = src.positions, st = src.stride, T = tris.length / 3
    this.cell = h
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
    for (let v = 0; v < P.length; v += st) {
      for (let c = 0; c < 3; c++) {
        lo[c] = Math.min(lo[c], P[v + c])
        hi[c] = Math.max(hi[c], P[v + c])
      }
    }
    this.lo = lo
    this.dims = [0, 1, 2].map((c) => Math.max(1, Math.ceil((hi[c] - lo[c]) / h) + 1))
    this.normals = new Float32Array(T * 3)
    const range = new Int32Array(T * 6)
    const counts = new Uint32Array(this.dims[0] * this.dims[1] * this.dims[2] + 1)
    for (let t = 0; t < T; t++) {
      const a = tris[t * 3] * st, b = tris[t * 3 + 1] * st, c = tris[t * 3 + 2] * st
      const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2]
      const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2]
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
      const l = Math.hypot(nx, ny, nz) || 1
      this.normals.set([nx / l, ny / l, nz / l], t * 3)
      for (let k = 0; k < 3; k++) {
        range[t * 6 + k] = this.bin(Math.min(P[a + k], P[b + k], P[c + k]), k)
        range[t * 6 + 3 + k] = this.bin(Math.max(P[a + k], P[b + k], P[c + k]), k)
      }
      this.eachBin(range, t, (i) => counts[i + 1]++)
    }
    for (let i = 1; i < counts.length; i++) counts[i] += counts[i - 1]
    this.start = counts
    this.items = new Uint32Array(counts[counts.length - 1])
    const cursor = counts.slice(0, -1)
    for (let t = 0; t < T; t++) this.eachBin(range, t, (i) => (this.items[cursor[i]++] = t))
  }

  private bin(x: number, k: number): number {
    return Math.min(this.dims[k] - 1, Math.max(0, Math.floor((x - this.lo[k]) / this.cell)))
  }

  private eachBin(range: Int32Array, t: number, fn: (i: number) => void): void {
    const [nx, ny] = this.dims
    for (let z = range[t * 6 + 2]; z <= range[t * 6 + 5]; z++)
      for (let y = range[t * 6 + 1]; y <= range[t * 6 + 4]; y++)
        for (let x = range[t * 6]; x <= range[t * 6 + 3]; x++) fn(x + nx * (y + ny * z))
  }

  /** Closest point (into `out`) within one bin of p (else three) on a triangle facing like n; false if none. */
  project(px: number, py: number, pz: number, n: number[]): boolean {
    return this.search(px, py, pz, n, 1) || this.search(px, py, pz, n, 3)
  }

  private search(px: number, py: number, pz: number, n: number[], r: number): boolean {
    const P = this.src.positions, st = this.src.stride, tris = this.tris
    const [nx, ny] = this.dims
    const bx = this.bin(px, 0), by = this.bin(py, 1), bz = this.bin(pz, 2)
    let best = Infinity
    const q = [0, 0, 0]
    for (let z = Math.max(0, bz - r); z <= Math.min(this.dims[2] - 1, bz + r); z++) {
      for (let y = Math.max(0, by - r); y <= Math.min(ny - 1, by + r); y++) {
        for (let x = Math.max(0, bx - r); x <= Math.min(nx - 1, bx + r); x++) {
          const i = x + nx * (y + ny * z)
          for (let s = this.start[i]; s < this.start[i + 1]; s++) {
            const t = this.items[s]
            const N = this.normals
            if (N[t * 3] * n[0] + N[t * 3 + 1] * n[1] + N[t * 3 + 2] * n[2] <= 0) continue
            const a = tris[t * 3] * st, b = tris[t * 3 + 1] * st, c = tris[t * 3 + 2] * st
            closestOnTriangle(px, py, pz, P, a, b, c, q)
            const d = (q[0] - px) ** 2 + (q[1] - py) ** 2 + (q[2] - pz) ** 2
            if (d < best) {
              best = d
              this.out[0] = q[0]
              this.out[1] = q[1]
              this.out[2] = q[2]
            }
          }
        }
      }
    }
    return best <= this.limit * this.limit
  }
}

/** Closest point to p on triangle (a, b, c) (offsets into P), Ericson's region test. */
function closestOnTriangle(px: number, py: number, pz: number, P: Float32Array, a: number, b: number, c: number, out: number[]): void {
  const ax = P[a], ay = P[a + 1], az = P[a + 2]
  const abx = P[b] - ax, aby = P[b + 1] - ay, abz = P[b + 2] - az
  const acx = P[c] - ax, acy = P[c + 1] - ay, acz = P[c + 2] - az
  const apx = px - ax, apy = py - ay, apz = pz - az
  const set = (u: number, v: number): void => {
    out[0] = ax + abx * u + acx * v
    out[1] = ay + aby * u + acy * v
    out[2] = az + abz * u + acz * v
  }
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz
  if (d1 <= 0 && d2 <= 0) return set(0, 0)
  const bpx = px - P[b], bpy = py - P[b + 1], bpz = pz - P[b + 2]
  const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz
  if (d3 >= 0 && d4 <= d3) return set(1, 0)
  const vc = d1 * d4 - d3 * d2
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return set(d1 / (d1 - d3), 0)
  const cpx = px - P[c], cpy = py - P[c + 1], cpz = pz - P[c + 2]
  const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz
  if (d6 >= 0 && d5 <= d6) return set(0, 1)
  const vb = d5 * d2 - d1 * d6
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return set(0, d2 / (d2 - d6))
  const va = d3 * d6 - d5 * d4
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6))
    return set(1 - w, w)
  }
  const denom = 1 / (va + vb + vc)
  set(vb * denom, vc * denom)
}

/** Tangential smoothing (evens out the quads) alternated with projection onto the source. */
function relax(m: Nets, projector: Projector, iterations: number, progress: (f: number) => void): void {
  const V = m.vertexCount, F = m.quadCount, Q = m.quads, X = m.positions
  // Vertex neighbors (CSR) from the quad edges; each undirected edge appears once per direction.
  const deg = new Uint32Array(V + 1)
  for (let f = 0; f < F * 4; f++) deg[Q[f] + 1]++
  for (let v = 0; v < V; v++) deg[v + 1] += deg[v]
  const nbr = new Uint32Array(deg[V])
  const cur = deg.slice(0, V)
  for (let f = 0; f < F; f++) for (let k = 0; k < 4; k++) nbr[cur[Q[f * 4 + k]]++] = Q[f * 4 + ((k + 1) % 4)]
  const normals = new Float32Array(V * 3)
  const next = new Float32Array(X.length)
  const n = [0, 0, 0]
  for (let it = 0; it <= iterations; it++) {
    normals.fill(0)
    for (let f = 0; f < F; f++) {
      const a = Q[f * 4] * 4, b = Q[f * 4 + 1] * 4, c = Q[f * 4 + 2] * 4, d = Q[f * 4 + 3] * 4
      // Quad normal from its diagonals (length ∝ area).
      const ux = X[c] - X[a], uy = X[c + 1] - X[a + 1], uz = X[c + 2] - X[a + 2]
      const vx = X[d] - X[b], vy = X[d + 1] - X[b + 1], vz = X[d + 2] - X[b + 2]
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
      for (let k = 0; k < 4; k++) {
        const v = Q[f * 4 + k] * 3
        normals[v] += nx
        normals[v + 1] += ny
        normals[v + 2] += nz
      }
    }
    next.set(X)
    for (let v = 0; v < V; v++) {
      const l = Math.hypot(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]) || 1
      n[0] = normals[v * 3] / l
      n[1] = normals[v * 3 + 1] / l
      n[2] = normals[v * 3 + 2] / l
      let px = X[v * 4], py = X[v * 4 + 1], pz = X[v * 4 + 2]
      if (it > 0) {
        let ax = 0, ay = 0, az = 0
        for (let s = deg[v]; s < deg[v + 1]; s++) {
          ax += X[nbr[s] * 4]
          ay += X[nbr[s] * 4 + 1]
          az += X[nbr[s] * 4 + 2]
        }
        const k = 1 / (deg[v + 1] - deg[v])
        let dx = ax * k - px, dy = ay * k - py, dz = az * k - pz
        const dn = dx * n[0] + dy * n[1] + dz * n[2]
        dx -= dn * n[0]
        dy -= dn * n[1]
        dz -= dn * n[2]
        px += 0.8 * dx
        py += 0.8 * dy
        pz += 0.8 * dz
      }
      if (projector.project(px, py, pz, n)) {
        px = projector.out[0]
        py = projector.out[1]
        pz = projector.out[2]
      }
      next[v * 4] = px
      next[v * 4 + 1] = py
      next[v * 4 + 2] = pz
    }
    X.set(next)
    progress((it + 1) / (iterations + 1))
  }
}

// ---------------------------------------------------------------- field-aligned extraction

/** Sample graph of one hierarchy level: positions, unit normals, areas, CSR neighbors. */
interface Graph {
  n: number
  V: Float64Array
  N: Float64Array
  A: Float64Array
  start: Uint32Array
  nbr: Uint32Array
  /** This level's vertex → vertex of the next coarser level (set by coarsen). */
  parent: Int32Array | null
}

function graphFromMesh(m: Nets): Graph {
  const n = m.vertexCount, F = m.quadCount, Q = m.quads, X = m.positions
  const V = new Float64Array(n * 3), N = new Float64Array(n * 3), A = new Float64Array(n)
  for (let v = 0; v < n; v++) for (let c = 0; c < 3; c++) V[v * 3 + c] = X[v * 4 + c]
  for (let f = 0; f < F; f++) {
    const a = Q[f * 4] * 4, b = Q[f * 4 + 1] * 4, c = Q[f * 4 + 2] * 4, d = Q[f * 4 + 3] * 4
    const ux = X[c] - X[a], uy = X[c + 1] - X[a + 1], uz = X[c + 2] - X[a + 2]
    const vx = X[d] - X[b], vy = X[d + 1] - X[b + 1], vz = X[d + 2] - X[b + 2]
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    const ar = Math.hypot(nx, ny, nz) / 8 // quad area / 4 per corner
    for (let k = 0; k < 4; k++) {
      const v = Q[f * 4 + k]
      N[v * 3] += nx
      N[v * 3 + 1] += ny
      N[v * 3 + 2] += nz
      A[v] += ar
    }
  }
  normalizeRows(N, n)
  // On a closed manifold each undirected edge is a → b in one quad and b → a in the other.
  const start = new Uint32Array(n + 1)
  for (let f = 0; f < F * 4; f++) start[Q[f] + 1]++
  for (let v = 0; v < n; v++) start[v + 1] += start[v]
  const nbr = new Uint32Array(start[n])
  const cur = start.slice(0, n)
  for (let f = 0; f < F; f++) for (let k = 0; k < 4; k++) nbr[cur[Q[f * 4 + k]]++] = Q[f * 4 + ((k + 1) % 4)]
  return { n, V, N, A, start, nbr, parent: null }
}

function normalizeRows(N: Float64Array, n: number): void {
  for (let v = 0; v < n; v++) {
    const l = Math.hypot(N[v * 3], N[v * 3 + 1], N[v * 3 + 2])
    if (l > 1e-30) for (let c = 0; c < 3; c++) N[v * 3 + c] /= l
    else N[v * 3 + 2] = 1
  }
}

/** Next coarser level: greedy pairing of neighbors with similar normals and areas. Null when it stalls. */
function coarsen(g: Graph): Graph | null {
  const { n, V, N, A, start, nbr } = g
  const parent = new Int32Array(n).fill(-1)
  let nc = 0
  for (let i = 0; i < n; i++) {
    if (parent[i] >= 0) continue
    let best = -1, bestScore = -Infinity
    for (let s = start[i]; s < start[i + 1]; s++) {
      const j = nbr[s]
      if (parent[j] >= 0) continue
      const score = (N[i * 3] * N[j * 3] + N[i * 3 + 1] * N[j * 3 + 1] + N[i * 3 + 2] * N[j * 3 + 2]) * Math.min(A[i] / A[j], A[j] / A[i])
      if (score > bestScore) {
        bestScore = score
        best = j
      }
    }
    parent[i] = nc
    if (best >= 0) parent[best] = nc
    nc++
  }
  if (nc > 0.8 * n) return null
  const cV = new Float64Array(nc * 3), cN = new Float64Array(nc * 3), cA = new Float64Array(nc)
  for (let i = 0; i < n; i++) {
    const c = parent[i]
    cA[c] += A[i]
    for (let k = 0; k < 3; k++) {
      cV[c * 3 + k] += V[i * 3 + k] * A[i]
      cN[c * 3 + k] += N[i * 3 + k] * A[i]
    }
  }
  for (let c = 0; c < nc; c++) for (let k = 0; k < 3; k++) cV[c * 3 + k] /= cA[c]
  normalizeRows(cN, nc)
  // Members of each coarse vertex, then their distinct coarse neighbors.
  const mStart = new Uint32Array(nc + 1)
  for (let i = 0; i < n; i++) mStart[parent[i] + 1]++
  for (let c = 0; c < nc; c++) mStart[c + 1] += mStart[c]
  const members = new Uint32Array(n)
  const mCur = mStart.slice(0, nc)
  for (let i = 0; i < n; i++) members[mCur[parent[i]]++] = i
  const stamp = new Int32Array(nc).fill(-1)
  const cStart = new Uint32Array(nc + 1)
  const list: number[] = []
  for (let c = 0; c < nc; c++) {
    stamp[c] = c
    for (let m = mStart[c]; m < mStart[c + 1]; m++) {
      const i = members[m]
      for (let s = start[i]; s < start[i + 1]; s++) {
        const cj = parent[nbr[s]]
        if (stamp[cj] !== c) {
          stamp[cj] = c
          list.push(cj)
        }
      }
    }
    cStart[c + 1] = list.length
  }
  g.parent = parent
  return { n: nc, V: cV, N: cN, A: cA, start: cStart, nbr: new Uint32Array(list), parent: null }
}

/** Unit tangent at vertex i of `T` (any direction perpendicular to n). */
function anyTangent(N: Float64Array, i: number, T: Float64Array): void {
  const nx = N[i * 3], ny = N[i * 3 + 1], nz = N[i * 3 + 2]
  // cross(n, axis least aligned with n)
  let tx: number, ty: number, tz: number
  if (Math.abs(nx) < 0.6) [tx, ty, tz] = [0, nz, -ny]
  else [tx, ty, tz] = [-nz, 0, nx]
  const l = Math.hypot(tx, ty, tz)
  T[i * 3] = tx / l
  T[i * 3 + 1] = ty / l
  T[i * 3 + 2] = tz / l
}

/** Projects row i of X into the tangent plane of N[i] (as a direction) and normalizes it. */
function toTangent(X: Float64Array, N: Float64Array, i: number): void {
  const nx = N[i * 3], ny = N[i * 3 + 1], nz = N[i * 3 + 2]
  let x = X[i * 3], y = X[i * 3 + 1], z = X[i * 3 + 2]
  const d = x * nx + y * ny + z * nz
  x -= d * nx
  y -= d * ny
  z -= d * nz
  const l = Math.hypot(x, y, z)
  if (l < 1e-12) return anyTangent(N, i, X)
  X[i * 3] = x / l
  X[i * 3 + 1] = y / l
  X[i * 3 + 2] = z / l
}

/**
 * Extrinsic 4-RoSy smoothing (Gauss-Seidel): each direction moves to the weighted mean of its
 * neighbors', each neighbor first rotated by the multiple of 90° that matches best.
 */
function smoothOrientations(g: Graph, Q: Float64Array, iterations: number): void {
  const { n, N, start, nbr } = g
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < n; i++) {
      const nx = N[i * 3], ny = N[i * 3 + 1], nz = N[i * 3 + 2]
      let qx = Q[i * 3], qy = Q[i * 3 + 1], qz = Q[i * 3 + 2]
      let w = 0
      for (let s = start[i]; s < start[i + 1]; s++) {
        const j = nbr[s]
        const mx = N[j * 3], my = N[j * 3 + 1], mz = N[j * 3 + 2]
        const px = Q[j * 3], py = Q[j * 3 + 1], pz = Q[j * 3 + 2]
        // A = {q, n × q}, B = {p, m × p}: the pair with the largest |dot|.
        const ax = ny * qz - nz * qy, ay = nz * qx - nx * qz, az = nx * qy - ny * qx
        const bx = my * pz - mz * py, by = mz * px - mx * pz, bz = mx * py - my * px
        const d00 = qx * px + qy * py + qz * pz, d01 = qx * bx + qy * by + qz * bz
        const d10 = ax * px + ay * py + az * pz, d11 = ax * bx + ay * by + az * bz
        let best = Math.abs(d00), ia = 0, ib = 0, dp = d00
        if (Math.abs(d01) > best) [best, ia, ib, dp] = [Math.abs(d01), 0, 1, d01]
        if (Math.abs(d10) > best) [best, ia, ib, dp] = [Math.abs(d10), 1, 0, d10]
        if (Math.abs(d11) > best) [best, ia, ib, dp] = [Math.abs(d11), 1, 1, d11]
        const sgn = dp < 0 ? -1 : 1
        const rx = ia ? ax : qx, ry = ia ? ay : qy, rz = ia ? az : qz
        const tx = (ib ? bx : px) * sgn, ty = (ib ? by : py) * sgn, tz = (ib ? bz : pz) * sgn
        qx = rx * w + tx
        qy = ry * w + ty
        qz = rz * w + tz
        w += 1
        const dn = qx * nx + qy * ny + qz * nz
        qx -= dn * nx
        qy -= dn * ny
        qz -= dn * nz
        const l = Math.hypot(qx, qy, qz)
        if (l > 1e-20) {
          qx /= l
          qy /= l
          qz /= l
        }
      }
      if (w > 0) {
        Q[i * 3] = qx
        Q[i * 3 + 1] = qy
        Q[i * 3 + 2] = qz
      }
    }
  }
}

/** Scratch for the lattice helpers (avoids allocating in the inner loops). */
const L = { mx: 0, my: 0, mz: 0, ax: 0, ay: 0, az: 0, bx: 0, by: 0, bz: 0, ai: 0, aj: 0, bi: 0, bj: 0 }

/** Point near both tangent planes, between p0 and p1 (Instant Meshes' middle_point), into L.m. */
function middlePoint(V: Float64Array, N: Float64Array, i: number, j: number): void {
  const p0x = V[i * 3], p0y = V[i * 3 + 1], p0z = V[i * 3 + 2], n0x = N[i * 3], n0y = N[i * 3 + 1], n0z = N[i * 3 + 2]
  const p1x = V[j * 3], p1y = V[j * 3 + 1], p1z = V[j * 3 + 2], n1x = N[j * 3], n1y = N[j * 3 + 1], n1z = N[j * 3 + 2]
  const n0p0 = n0x * p0x + n0y * p0y + n0z * p0z, n0p1 = n0x * p1x + n0y * p1y + n0z * p1z
  const n1p0 = n1x * p0x + n1y * p0y + n1z * p0z, n1p1 = n1x * p1x + n1y * p1y + n1z * p1z
  const n0n1 = n0x * n1x + n0y * n1y + n0z * n1z
  const denom = 1 / (1 - n0n1 * n0n1 + 1e-4)
  const l0 = 2 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * denom
  const l1 = 2 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * denom
  L.mx = 0.5 * (p0x + p1x) - 0.25 * (n0x * l0 + n1x * l1)
  L.my = 0.5 * (p0y + p1y) - 0.25 * (n0y * l0 + n1y * l1)
  L.mz = 0.5 * (p0z + p1z) - 0.25 * (n0z * l0 + n1z * l1)
}

/**
 * The closest pair of lattice points of vertex i (origin o0, axes q0, t0) and of j around the
 * middle point: positions into L.a / L.b, lattice indices (in each one's own axes) into L.ai..L.bj.
 */
function latticePair(
  o0x: number, o0y: number, o0z: number, q0x: number, q0y: number, q0z: number, t0x: number, t0y: number, t0z: number,
  o1x: number, o1y: number, o1z: number, q1x: number, q1y: number, q1z: number, t1x: number, t1y: number, t1z: number,
  scale: number
): void {
  const inv = 1 / scale
  const fi0 = Math.floor(((L.mx - o0x) * q0x + (L.my - o0y) * q0y + (L.mz - o0z) * q0z) * inv)
  const fj0 = Math.floor(((L.mx - o0x) * t0x + (L.my - o0y) * t0y + (L.mz - o0z) * t0z) * inv)
  const fi1 = Math.floor(((L.mx - o1x) * q1x + (L.my - o1y) * q1y + (L.mz - o1z) * q1z) * inv)
  const fj1 = Math.floor(((L.mx - o1x) * t1x + (L.my - o1y) * t1y + (L.mz - o1z) * t1z) * inv)
  let best = Infinity
  for (let a = 0; a < 4; a++) {
    const ia = fi0 + (a & 1), ja = fj0 + (a >> 1)
    const ax = o0x + (q0x * ia + t0x * ja) * scale, ay = o0y + (q0y * ia + t0y * ja) * scale, az = o0z + (q0z * ia + t0z * ja) * scale
    for (let b = 0; b < 4; b++) {
      const ib = fi1 + (b & 1), jb = fj1 + (b >> 1)
      const bx = o1x + (q1x * ib + t1x * jb) * scale, by = o1y + (q1y * ib + t1y * jb) * scale, bz = o1z + (q1z * ib + t1z * jb) * scale
      const d = (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
      if (d < best) {
        best = d
        L.ax = ax
        L.ay = ay
        L.az = az
        L.bx = bx
        L.by = by
        L.bz = bz
        L.ai = ia
        L.aj = ja
        L.bi = ib
        L.bj = jb
      }
    }
  }
}

/**
 * Position lattice smoothing (Gauss-Seidel): each vertex's lattice origin moves to the mean of the
 * matching lattice points of its neighbors, stays in its tangent plane, then snaps to the lattice
 * point nearest its own sample.
 */
function smoothPositions(g: Graph, Q: Float64Array, O: Float64Array, scale: number, iterations: number): void {
  const { n, V, N, start, nbr } = g
  const inv = 1 / scale
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < n; i++) {
      const nx = N[i * 3], ny = N[i * 3 + 1], nz = N[i * 3 + 2]
      const qx = Q[i * 3], qy = Q[i * 3 + 1], qz = Q[i * 3 + 2]
      const tx = ny * qz - nz * qy, ty = nz * qx - nx * qz, tz = nx * qy - ny * qx
      const vx = V[i * 3], vy = V[i * 3 + 1], vz = V[i * 3 + 2]
      let ox = O[i * 3], oy = O[i * 3 + 1], oz = O[i * 3 + 2]
      let w = 0
      for (let s = start[i]; s < start[i + 1]; s++) {
        const j = nbr[s]
        const mx = N[j * 3], my = N[j * 3 + 1], mz = N[j * 3 + 2]
        const px = Q[j * 3], py = Q[j * 3 + 1], pz = Q[j * 3 + 2]
        middlePoint(V, N, i, j)
        latticePair(ox, oy, oz, qx, qy, qz, tx, ty, tz,
          O[j * 3], O[j * 3 + 1], O[j * 3 + 2], px, py, pz, my * pz - mz * py, mz * px - mx * pz, mx * py - my * px, scale)
        ox = (L.ax * w + L.bx) / (w + 1)
        oy = (L.ay * w + L.by) / (w + 1)
        oz = (L.az * w + L.bz) / (w + 1)
        w += 1
        const dn = (ox - vx) * nx + (oy - vy) * ny + (oz - vz) * nz
        ox -= dn * nx
        oy -= dn * ny
        oz -= dn * nz
      }
      if (w > 0) {
        const dx = vx - ox, dy = vy - oy, dz = vz - oz
        const a = Math.round((dx * qx + dy * qy + dz * qz) * inv), b = Math.round((dx * tx + dy * ty + dz * tz) * inv)
        O[i * 3] = ox + (qx * a + tx * b) * scale
        O[i * 3 + 1] = oy + (qy * a + ty * b) * scale
        O[i * 3 + 2] = oz + (qz * a + tz * b) * scale
      }
    }
  }
}

/**
 * Solves both fields over the hierarchy of the sample mesh and extracts the lattice as polygons
 * (counter-clockwise seen from outside) with their vertex positions; null if it can't be made a
 * clean closed manifold.
 */
function fieldAligned(samples: Nets, scale: number, progress: (f: number) => void): Polygons | null {
  const levels = [graphFromMesh(samples)]
  while (levels[levels.length - 1].n > 64 && levels.length < 30) {
    const next = coarsen(levels[levels.length - 1])
    if (!next) break
    levels.push(next)
  }
  const top = levels.length - 1
  const Qs = levels.map((g) => new Float64Array(g.n * 3))
  const Os = levels.map((g) => new Float64Array(g.n * 3))
  for (let i = 0; i < levels[top].n; i++) anyTangent(levels[top].N, i, Qs[top])
  for (let l = top; l >= 0; l--) {
    const g = levels[l]
    if (l < top) {
      const parent = g.parent!, Qc = Qs[l + 1]
      for (let i = 0; i < g.n; i++) {
        for (let k = 0; k < 3; k++) Qs[l][i * 3 + k] = Qc[parent[i] * 3 + k]
        toTangent(Qs[l], g.N, i)
      }
    }
    smoothOrientations(g, Qs[l], l === 0 ? 2 * ORIENTATION_ITERATIONS : ORIENTATION_ITERATIONS)
  }
  progress(0.3)
  Os[top].set(levels[top].V)
  for (let l = top; l >= 0; l--) {
    const g = levels[l]
    if (l < top) {
      const parent = g.parent!, Oc = Os[l + 1], O = Os[l]
      for (let i = 0; i < g.n; i++) {
        // The coarse origin, moved into this vertex's tangent plane.
        let d = 0
        for (let k = 0; k < 3; k++) d += (Oc[parent[i] * 3 + k] - g.V[i * 3 + k]) * g.N[i * 3 + k]
        for (let k = 0; k < 3; k++) O[i * 3 + k] = Oc[parent[i] * 3 + k] - d * g.N[i * 3 + k]
      }
    }
    smoothPositions(g, Qs[l], Os[l], scale, l === 0 ? 2 * POSITION_ITERATIONS : POSITION_ITERATIONS)
  }
  progress(0.8)
  const out = extract(levels[0], Qs[0], Os[0], scale)
  progress(1)
  return out
}

interface Polygons {
  /** xyz per vertex. */
  positions: number[]
  normals: number[]
  faces: number[][]
}

/**
 * Lattice → mesh. Sample edges whose lattice points coincide merge their samples into one output
 * vertex; edges one lattice step apart become output edges. Each vertex orders its edges by angle
 * around its normal, which makes every edge loop a face (a closed orientable surface). Edges that
 * dangle or that a face crosses twice, and pinches where a face touches a vertex twice, are removed
 * until the faces are clean.
 */
function extract(g: Graph, Q: Float64Array, O: Float64Array, scale: number): Polygons | null {
  const { n, V, N, start, nbr } = g
  const parent = new Int32Array(n).map((_, i) => i)
  const find = (x: number): number => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]]
    return x
  }
  // In-plane rotation of integer lattice coordinates by −90° (k times).
  const rotInv = (x: number, y: number, k: number): [number, number] => {
    for (let r = 0; r < (k & 3); r++) [x, y] = [y, -x]
    return [x, y]
  }
  const unit: [number, number][] = []
  for (let i = 0; i < n; i++) {
    const nx = N[i * 3], ny = N[i * 3 + 1], nz = N[i * 3 + 2]
    const qx = Q[i * 3], qy = Q[i * 3 + 1], qz = Q[i * 3 + 2]
    const tx = ny * qz - nz * qy, ty = nz * qx - nx * qz, tz = nx * qy - ny * qx
    for (let s = start[i]; s < start[i + 1]; s++) {
      const j = nbr[s]
      if (j < i) continue
      const mx = N[j * 3], my = N[j * 3 + 1], mz = N[j * 3 + 2]
      const px = Q[j * 3], py = Q[j * 3 + 1], pz = Q[j * 3 + 2]
      const bx = my * pz - mz * py, by = mz * px - mx * pz, bz = mx * py - my * px
      // Which 90° turns align the two frames (as in smoothOrientations).
      const d = [qx * px + qy * py + qz * pz, qx * bx + qy * by + qz * bz, tx * px + ty * py + tz * pz, tx * bx + ty * by + tz * bz]
      let k = 0
      for (let c = 1; c < 4; c++) if (Math.abs(d[c]) > Math.abs(d[k])) k = c
      const ra = k >> 1
      const rb = (k & 1) + (d[k] < 0 ? 2 : 0)
      middlePoint(V, N, i, j)
      latticePair(O[i * 3], O[i * 3 + 1], O[i * 3 + 2], qx, qy, qz, tx, ty, tz, O[j * 3], O[j * 3 + 1], O[j * 3 + 2], px, py, pz, bx, by, bz, scale)
      // O_j − O_i in lattice steps, in the aligned frame.
      const [ax, ay] = rotInv(L.ai, L.aj, ra)
      const [cx, cy] = rotInv(L.bi, L.bj, rb)
      const dx = ax - cx, dy = ay - cy
      if (dx === 0 && dy === 0) parent[find(i)] = find(j)
      else if (Math.abs(dx) + Math.abs(dy) === 1) unit.push([i, j])
    }
  }

  // Output vertices: one per cluster, at the mean of its lattice points.
  const id = new Int32Array(n).fill(-1)
  const positions: number[] = [], normals: number[] = [], counts: number[] = []
  for (let i = 0; i < n; i++) {
    const r = find(i)
    if (id[r] < 0) {
      id[r] = counts.length
      counts.push(0)
      positions.push(0, 0, 0)
      normals.push(0, 0, 0)
    }
    const c = id[r]
    id[i] = c
    counts[c]++
    for (let k = 0; k < 3; k++) {
      positions[c * 3 + k] += O[i * 3 + k]
      normals[c * 3 + k] += N[i * 3 + k]
    }
  }
  const nv = counts.length
  for (let c = 0; c < nv; c++) {
    for (let k = 0; k < 3; k++) positions[c * 3 + k] /= counts[c]
    const l = Math.hypot(normals[c * 3], normals[c * 3 + 1], normals[c * 3 + 2]) || 1
    for (let k = 0; k < 3; k++) normals[c * 3 + k] /= l
  }
  const adj: Set<number>[] = Array.from({ length: nv }, () => new Set())
  for (const [i, j] of unit) {
    const a = id[i], b = id[j]
    if (a === b) continue
    adj[a].add(b)
    adj[b].add(a)
  }

  // Neighbors in counter-clockwise order around each vertex normal (fixed: removals keep it).
  const angle = (v: number, w: number): number => {
    const nx = normals[v * 3], ny = normals[v * 3 + 1], nz = normals[v * 3 + 2]
    let ex: number, ey: number, ez: number
    if (Math.abs(nx) < 0.6) [ex, ey, ez] = [0, nz, -ny]
    else [ex, ey, ez] = [-nz, 0, nx]
    const fx = ny * ez - nz * ey, fy = nz * ex - nx * ez, fz = nx * ey - ny * ex
    const dx = positions[w * 3] - positions[v * 3], dy = positions[w * 3 + 1] - positions[v * 3 + 1], dz = positions[w * 3 + 2] - positions[v * 3 + 2]
    return Math.atan2(dx * fx + dy * fy + dz * fz, dx * ex + dy * ey + dz * ez)
  }
  const order: number[][] = adj.map((set, v) => [...set].sort((a, b) => angle(v, a) - angle(v, b)))
  const removeEdge = (a: number, b: number): void => {
    order[a] = order[a].filter((x) => x !== b)
    order[b] = order[b].filter((x) => x !== a)
  }
  const pruneDangling = (): void => {
    const stack = order.map((_, v) => v).filter((v) => order[v].length === 1)
    while (stack.length) {
      const v = stack.pop()!
      if (order[v].length !== 1) continue
      const w = order[v][0]
      removeEdge(v, w)
      if (order[w].length === 1) stack.push(w)
    }
  }

  for (let round = 0; round < CLEANUP_ROUNDS; round++) {
    pruneDangling()
    // Faces: the loop left of each directed edge; after a → b comes b → (the neighbor of b just
    // clockwise of a).
    const used = order.map((list) => new Uint8Array(list.length))
    const faces: number[][] = []
    const bad: [number, number][] = []
    for (let u = 0; u < nv; u++) {
      for (let k = 0; k < order[u].length; k++) {
        if (used[u][k]) continue
        const face: number[] = []
        let a = u, ka = k
        for (let steps = 0; steps < 4 * nv; steps++) {
          used[a][ka] = 1
          face.push(a)
          const b = order[a][ka]
          const list = order[b]
          const back = list.indexOf(a)
          const kb = (back + list.length - 1) % list.length
          a = b
          ka = kb
          if (a === u && ka === k) break
        }
        // A face must not repeat a vertex (which also catches repeated edges and 2-gons).
        const seen = new Map<number, number>()
        let pinch = -1
        face.forEach((v, idx) => {
          if (pinch < 0 && seen.has(v)) pinch = idx
          seen.set(v, idx)
        })
        if (face.length < 3 || pinch >= 0) {
          const at = Math.max(pinch, 1)
          bad.push([face[at - 1], face[at % face.length]])
        } else faces.push(face)
      }
    }
    if (!bad.length) {
      // Compact away vertices no face uses.
      const remap = new Int32Array(nv).fill(-1)
      const pos: number[] = [], nrm: number[] = []
      for (const f of faces) {
        for (let k = 0; k < f.length; k++) {
          const v = f[k]
          if (remap[v] < 0) {
            remap[v] = pos.length / 3
            pos.push(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2])
            nrm.push(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2])
          }
          f[k] = remap[v]
        }
      }
      return faces.length >= 6 ? { positions: pos, normals: nrm, faces } : null
    }
    for (const [a, b] of bad) removeEdge(a, b)
  }
  return null
}

/**
 * Before the quad split (where a vertex's edge count becomes its valence and a face's size its
 * center's): vertices on only two faces are dissolved (they'd become 2-valent doublets), and
 * faces over 5 sides get quads cut off along their shortest chords (they'd become big poles).
 */
function tidyPolygons(p: Polygons): Polygons {
  const nv = p.positions.length / 3
  const faces = p.faces
  const key = (a: number, b: number): number => (a < b ? a * nv + b : b * nv + a)
  const edges = new Set<number>()
  for (const f of faces) for (let k = 0; k < f.length; k++) edges.add(key(f[k], f[(k + 1) % f.length]))
  const vertexFaces: number[][] = Array.from({ length: nv }, () => [])
  faces.forEach((f, i) => f.forEach((v) => vertexFaces[v].push(i)))
  for (let v = 0; v < nv; v++) {
    if (vertexFaces[v].length !== 2) continue
    const [f1, f2] = vertexFaces[v].map((i) => faces[i])
    if (f1.length < 4 || f2.length < 4) continue
    const k = f1.indexOf(v)
    const prev = f1[(k + f1.length - 1) % f1.length], next = f1[(k + 1) % f1.length]
    if (edges.has(key(prev, next))) continue
    for (const f of [f1, f2]) f.splice(f.indexOf(v), 1)
    edges.delete(key(prev, v))
    edges.delete(key(v, next))
    edges.add(key(prev, next))
  }
  const dist = (a: number, b: number): number =>
    Math.hypot(p.positions[a * 3] - p.positions[b * 3], p.positions[a * 3 + 1] - p.positions[b * 3 + 1], p.positions[a * 3 + 2] - p.positions[b * 3 + 2])
  const out: number[][] = []
  for (let f of faces) {
    while (f.length > 5) {
      let best = -1, bestLen = Infinity
      for (let i = 0; i < f.length; i++) {
        const a = f[i], b = f[(i + 3) % f.length]
        const d = dist(a, b)
        if (d < bestLen && !edges.has(key(a, b))) {
          bestLen = d
          best = i
        }
      }
      if (best < 0) break
      const quad = [0, 1, 2, 3].map((k) => f[(best + k) % f.length])
      out.push(quad)
      edges.add(key(quad[0], quad[3]))
      f = f.filter((v) => v !== quad[1] && v !== quad[2])
    }
    out.push(f)
  }
  // Compact away the dissolved vertices.
  const remap = new Int32Array(nv).fill(-1)
  const positions: number[] = [], normals: number[] = []
  for (const f of out) {
    for (let k = 0; k < f.length; k++) {
      const v = f[k]
      if (remap[v] < 0) {
        remap[v] = positions.length / 3
        for (let c = 0; c < 3; c++) {
          positions.push(p.positions[v * 3 + c])
          normals.push(p.normals[v * 3 + c])
        }
      }
      f[k] = remap[v]
    }
  }
  return { positions, normals, faces: out }
}

/** Every polygon into quads around its center (Catmull-Clark topology, plain averages). */
function splitToQuads(p: Polygons): Nets {
  const nv = p.positions.length / 3
  const pos = p.positions.slice()
  const mid = new Map<number, number>()
  const edgeVertex = (a: number, b: number): number => {
    const key = a < b ? a * nv + b : b * nv + a
    let m = mid.get(key)
    if (m === undefined) {
      m = pos.length / 3
      mid.set(key, m)
      for (let k = 0; k < 3; k++) pos.push((pos[a * 3 + k] + pos[b * 3 + k]) / 2)
    }
    return m
  }
  const quads: number[] = []
  for (const f of p.faces) {
    const c = pos.length / 3
    for (let k = 0; k < 3; k++) pos.push(f.reduce((s, v) => s + pos[v * 3 + k], 0) / f.length)
    for (let k = 0; k < f.length; k++) {
      const v = f[k], next = f[(k + 1) % f.length], prev = f[(k + f.length - 1) % f.length]
      quads.push(v, edgeVertex(v, next), c, edgeVertex(prev, v))
    }
  }
  const V = pos.length / 3
  const positions = new Float32Array(V * 4)
  for (let v = 0; v < V; v++) positions.set([pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2], 1], v * 4)
  return { positions, quads: new Uint32Array(quads), vertexCount: V, quadCount: quads.length / 4 }
}

/**
 * A 2-valent vertex v sits between two quads (v, a, x, b) and (v, b, y, a): they become (a, x, b, y)
 * and v goes. Repeats until none is left (a merge can leave a new one at a or b).
 */
function mergeDoublets(m: Nets): Nets {
  const quads: (number[] | null)[] = []
  for (let f = 0; f < m.quadCount; f++) quads.push([0, 1, 2, 3].map((k) => m.quads[f * 4 + k]))
  const vertexFaces: number[][] = Array.from({ length: m.vertexCount }, () => [])
  quads.forEach((q, f) => q!.forEach((v) => vertexFaces[v].push(f)))
  const alive = new Uint8Array(m.vertexCount).fill(1)
  const stack = vertexFaces.map((_, v) => v).filter((v) => vertexFaces[v].length === 2)
  while (stack.length) {
    const v = stack.pop()!
    const fs = vertexFaces[v]
    if (!alive[v] || fs.length !== 2) continue
    const rot = (q: number[]): number[] => {
      const k = q.indexOf(v)
      return [0, 1, 2, 3].map((i) => q[(k + i) % 4])
    }
    const [, a, x, b] = rot(quads[fs[0]]!)
    const [, b2, y, a2] = rot(quads[fs[1]]!)
    if (a !== a2 || b !== b2 || x === y) continue
    quads[fs[0]] = [a, x, b, y]
    quads[fs[1]] = null
    alive[v] = 0
    vertexFaces[v] = []
    for (const w of [a, b]) {
      vertexFaces[w] = vertexFaces[w].filter((f) => f !== fs[1])
      if (vertexFaces[w].length === 2) stack.push(w)
    }
    vertexFaces[y] = vertexFaces[y].map((f) => (f === fs[1] ? fs[0] : f))
  }
  const remap = new Int32Array(m.vertexCount).fill(-1)
  const pos: number[] = [], out: number[] = []
  for (const q of quads) {
    if (!q) continue
    for (const v of q) {
      if (remap[v] < 0) {
        remap[v] = pos.length / 4
        pos.push(m.positions[v * 4], m.positions[v * 4 + 1], m.positions[v * 4 + 2], 1)
      }
      out.push(remap[v])
    }
  }
  return { positions: new Float32Array(pos), quads: new Uint32Array(out), vertexCount: pos.length / 4, quadCount: out.length / 4 }
}

/** Every directed edge exactly once, with its reverse, and no degenerate quad. */
function isClosedManifold(m: Nets): boolean {
  const V = m.vertexCount
  const dir = new Map<number, number>()
  for (let f = 0; f < m.quadCount; f++) {
    for (let k = 0; k < 4; k++) {
      const a = m.quads[f * 4 + k], b = m.quads[f * 4 + ((k + 1) % 4)]
      if (a === b) return false
      const key = a * V + b
      if (dir.has(key)) return false
      dir.set(key, f)
    }
  }
  for (const key of dir.keys()) if (!dir.has((key % V) * V + Math.floor(key / V))) return false
  return true
}

/**
 * Fuses parts after a remesh, like clay pressed together: vertices in creases (where the mean of
 * their neighbors lies outside the surface) move to it, which fills the joins with a round of
 * about `radius`; the others move only a little, so convex edges soften but stay. In place.
 */
export function blendCreases(mesh: QuadMesh, radius: number, convex = 0.15): number {
  const N = mesh.vertexCount, P = mesh.positions, Q = mesh.quads
  const nb: Set<number>[] = Array.from({ length: N }, () => new Set<number>())
  let edgeSum = 0, edges = 0
  for (let f = 0; f < mesh.quadCount; f++) {
    for (let k = 0; k < 4; k++) {
      const a = Q[f * 4 + k], b = Q[f * 4 + ((k + 1) % 4)]
      if (a === b) continue
      if (!nb[a].has(b)) {
        nb[a].add(b); nb[b].add(a)
        edgeSum += Math.hypot(P[a * 4] - P[b * 4], P[a * 4 + 1] - P[b * 4 + 1], P[a * 4 + 2] - P[b * 4 + 2]); edges++
      }
    }
  }
  const list = nb.map((s) => [...s])
  const edge = edgeSum / Math.max(1, edges)
  // Diffusion spreads about one edge per step's square root: enough steps to reach `radius`.
  const iterations = Math.min(300, Math.max(1, Math.ceil(2 * (radius / edge) ** 2)))
  const normal = new Float32Array(N * 3), next = new Float32Array(N * 3)
  for (let it = 0; it < iterations; it++) {
    normal.fill(0)
    for (let f = 0; f < mesh.quadCount; f++) {
      const a = Q[f * 4] * 4, b = Q[f * 4 + 1] * 4, c = Q[f * 4 + 2] * 4, d = Q[f * 4 + 3] * 4
      const ux = P[c] - P[a], uy = P[c + 1] - P[a + 1], uz = P[c + 2] - P[a + 2]
      const vx = P[d] - P[b], vy = P[d + 1] - P[b + 1], vz = P[d + 2] - P[b + 2]
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
      for (let k = 0; k < 4; k++) { const v = Q[f * 4 + k] * 3; normal[v] += nx; normal[v + 1] += ny; normal[v + 2] += nz }
    }
    for (let i = 0; i < N; i++) {
      const l = list[i]
      if (!l.length) { next.set([P[i * 4], P[i * 4 + 1], P[i * 4 + 2]], i * 3); continue }
      let mx = 0, my = 0, mz = 0
      for (const j of l) { mx += P[j * 4]; my += P[j * 4 + 1]; mz += P[j * 4 + 2] }
      const lx = mx / l.length - P[i * 4], ly = my / l.length - P[i * 4 + 1], lz = mz / l.length - P[i * 4 + 2]
      const out = lx * normal[i * 3] + ly * normal[i * 3 + 1] + lz * normal[i * 3 + 2]
      const w = out > 0 ? 0.5 : 0.5 * convex
      next[i * 3] = P[i * 4] + lx * w; next[i * 3 + 1] = P[i * 4 + 1] + ly * w; next[i * 3 + 2] = P[i * 4 + 2] + lz * w
    }
    for (let i = 0; i < N; i++) { P[i * 4] = next[i * 3]; P[i * 4 + 1] = next[i * 3 + 1]; P[i * 4 + 2] = next[i * 3 + 2] }
  }
  return iterations
}
