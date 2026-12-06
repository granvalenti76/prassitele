/**
 * Numbers that tell an agent whether a change made the sculpt better: how far its silhouettes are
 * from target outlines (taken from a reference), and how clean the surface is. Pure functions on a
 * surface read back as positions (`stride` floats per vertex) and faces (a, b, c, d; d == c for a triangle).
 */

/** Target outlines, in world units, row by row. */
export interface Targets {
  /** Seen from the front: half the width at a height (mean of the +X and −X sides). */
  front: { y: number; half: number }[]
  /** Seen from the side: the front (max Z) and the back (min Z) at a height, either one optional. */
  side: { y: number; front?: number; back?: number }[]
  /** Seen from the top: half the width at a depth Z. */
  top: { z: number; half: number }[]
  /** Differences up to this are reading error and cost nothing. */
  tolerance: number
}

export interface RowResult {
  /** The height (front, side) or depth (top) of the row. */
  at: number
  /** Which edge: 'half' (front, top), 'front' or 'back' (side). */
  edge: 'half' | 'front' | 'back'
  target: number
  /** Null when no vertex lies in the row's band. */
  sculpt: number | null
  /** sculpt − target; for 'back', positive means the sculpt does not reach as far back. */
  diff: number | null
  /** |diff| beyond the tolerance (the whole target when the band is empty). */
  excess: number
}

export interface SilhouetteResult {
  rows: { front: RowResult[]; side: RowResult[]; top: RowResult[] }
  /** Mean excess over every row: the number to bring down. */
  mean: number
  /** Mean |right − left| half-width over the front rows: zero when symmetric. */
  asymmetry: number
}

/** Half-thickness of the band a row reads: wide enough to hold vertices at blockout density. */
export function rowBand(tolerance: number): number {
  return tolerance * 0.6
}

/** The sculpt's silhouettes against the targets. */
export function silhouette(pos: Float32Array, stride: number, t: Targets): SilhouetteResult {
  const band = rowBand(t.tolerance)
  const n = pos.length / stride
  const frontRows = t.front.map(() => ({ maxX: -Infinity, minX: Infinity }))
  const sideRows = t.side.map(() => ({ maxZ: -Infinity, minZ: Infinity }))
  const topRows = t.top.map(() => ({ maxX: -Infinity, minX: Infinity }))
  for (let v = 0; v < n; v++) {
    const o = v * stride
    const x = pos[o], y = pos[o + 1], z = pos[o + 2]
    t.front.forEach((r, i) => {
      if (Math.abs(y - r.y) <= band) {
        const s = frontRows[i]
        if (x > s.maxX) s.maxX = x
        if (x < s.minX) s.minX = x
      }
    })
    t.side.forEach((r, i) => {
      if (Math.abs(y - r.y) <= band) {
        const s = sideRows[i]
        if (z > s.maxZ) s.maxZ = z
        if (z < s.minZ) s.minZ = z
      }
    })
    t.top.forEach((r, i) => {
      if (Math.abs(z - r.z) <= band) {
        const s = topRows[i]
        if (x > s.maxX) s.maxX = x
        if (x < s.minX) s.minX = x
      }
    })
  }
  const row = (at: number, edge: RowResult['edge'], target: number, sculpt: number | null): RowResult => {
    if (sculpt === null) return { at, edge, target, sculpt, diff: null, excess: Math.abs(target) }
    const diff = sculpt - target
    return { at, edge, target, sculpt, diff, excess: Math.max(0, Math.abs(diff) - t.tolerance) }
  }
  let asym = 0, asymRows = 0
  const front = t.front.map((r, i) => {
    const s = frontRows[i]
    if (s.maxX === -Infinity) return row(r.y, 'half', r.half, null)
    asym += Math.abs(s.maxX + s.minX)
    asymRows++
    return row(r.y, 'half', r.half, (s.maxX - s.minX) / 2)
  })
  const side = t.side.flatMap((r, i) => {
    const s = sideRows[i]
    const out: RowResult[] = []
    if (r.front !== undefined) out.push(row(r.y, 'front', r.front, s.maxZ === -Infinity ? null : s.maxZ))
    // Back: + means the sculpt stops short of the target, as reference.py reports it.
    if (r.back !== undefined) out.push(row(r.y, 'back', r.back, s.minZ === Infinity ? null : s.minZ))
    return out
  })
  const top = t.top.map((r, i) => {
    const s = topRows[i]
    return row(r.z, 'half', r.half, s.maxX === -Infinity ? null : (s.maxX - s.minX) / 2)
  })
  const all = [...front, ...side, ...top]
  return {
    rows: { front, side, top },
    mean: all.length ? all.reduce((a, r) => a + r.excess, 0) / all.length : 0,
    asymmetry: asymRows ? asym / asymRows : 0
  }
}

/** Neighbors of each vertex along the face edges, as offsets into one list. */
export interface Adjacency { offsets: Uint32Array; list: Uint32Array }

const adjacencyCache = new WeakMap<Uint32Array, Adjacency>()

export function adjacency(quads: Uint32Array, vertexCount: number): Adjacency {
  const cached = adjacencyCache.get(quads)
  if (cached && cached.offsets.length === vertexCount + 1) return cached
  const sets: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>())
  for (let q = 0; q < quads.length; q += 4) {
    const f = quads[q + 3] === quads[q + 2] ? [quads[q], quads[q + 1], quads[q + 2]] : [quads[q], quads[q + 1], quads[q + 2], quads[q + 3]]
    for (let i = 0; i < f.length; i++) {
      const a = f[i], b = f[(i + 1) % f.length]
      if (a === b || a >= vertexCount || b >= vertexCount) continue
      sets[a].add(b)
      sets[b].add(a)
    }
  }
  const offsets = new Uint32Array(vertexCount + 1)
  for (let v = 0; v < vertexCount; v++) offsets[v + 1] = offsets[v] + sets[v].size
  const list = new Uint32Array(offsets[vertexCount])
  for (let v = 0; v < vertexCount; v++) list.set([...sets[v]], offsets[v])
  const adj = { offsets, list }
  adjacencyCache.set(quads, adj)
  return adj
}

/** Distance from a vertex to the mean of its neighbors: near zero on a smooth form, large on a bump or a crease. */
export function bumpiness(pos: Float32Array, stride: number, adj: Adjacency, v: number): number {
  const a = adj.offsets[v], b = adj.offsets[v + 1]
  if (b === a) return 0
  let x = 0, y = 0, z = 0
  for (let k = a; k < b; k++) {
    const o = adj.list[k] * stride
    x += pos[o]; y += pos[o + 1]; z += pos[o + 2]
  }
  const m = b - a, o = v * stride
  return Math.hypot(pos[o] - x / m, pos[o + 1] - y / m, pos[o + 2] - z / m)
}

/** Root mean square and 99th percentile of bumpiness over some vertices (all when `which` is null). */
export function roughness(pos: Float32Array, stride: number, adj: Adjacency, which: Iterable<number> | null): { rms: number; p99: number; count: number } {
  const values: number[] = []
  if (which) for (const v of which) values.push(bumpiness(pos, stride, adj, v))
  else for (let v = 0; v < adj.offsets.length - 1; v++) values.push(bumpiness(pos, stride, adj, v))
  if (!values.length) return { rms: 0, p99: 0, count: 0 }
  const rms = Math.sqrt(values.reduce((s, x) => s + x * x, 0) / values.length)
  values.sort((p, q) => p - q)
  return { rms, p99: values[Math.min(values.length - 1, Math.floor(values.length * 0.99))], count: values.length }
}

/** The vertices that moved by more than `min` between two states, with their neighbors. */
export function changedRegion(a: Float32Array, b: Float32Array, stride: number, adj: Adjacency, min: number): Set<number> {
  const out = new Set<number>()
  for (let v = 0, o = 0; o < a.length; v++, o += stride) {
    if (Math.hypot(a[o] - b[o], a[o + 1] - b[o + 1], a[o + 2] - b[o + 2]) > min) {
      out.add(v)
      for (let k = adj.offsets[v]; k < adj.offsets[v + 1]; k++) out.add(adj.list[k])
    }
  }
  return out
}
