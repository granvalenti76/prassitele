// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { gridSide, type GridTopology } from './grids'
import type { QuadMesh } from './mesh'

/** First line of the OBJ files Prassitele writes: their coordinates are kept as they are on import. */
export const OBJ_HEADER = '# Prassitele'

/** What one mesh exports: its active level, explicit or as grids on the GPU. */
export type ObjSource =
  | { kind: 'mesh'; name: string; mesh: QuadMesh }
  | { kind: 'grid'; name: string; topo: GridTopology; gl: number; samples: GPUBuffer }

export interface ObjSink {
  write(chunk: string): Promise<void>
}

/** Text is flushed to the sink in chunks of about this many characters. */
const CHUNK_CHARS = 4 << 20
/** Grid samples are read back from the GPU this many grids at a time. */
const GRID_BATCH_BYTES = 64 << 20

const num = (x: number): string => {
  const r = Math.round(x * 1e6) / 1e6
  return Object.is(r, -0) ? '0' : String(r)
}

/**
 * Writes the sources as one OBJ, one `o` object per mesh, in world coordinates. Grid levels
 * are welded: grid border samples (duplicated between neighboring grids) become one vertex.
 * Vertices are written just before the first face that uses them, so a grid level is streamed
 * from the GPU in batches without holding the whole mesh in memory.
 */
export async function writeObj(device: GPUDevice, sources: ObjSource[], sink: ObjSink, progress: (done: number) => void): Promise<void> {
  let buf: string[] = []
  let size = 0
  const out = (line: string): void => {
    buf.push(line)
    size += line.length + 1
  }
  // Called between batches: hands the text gathered so far to the sink.
  const flush = async (force = false): Promise<void> => {
    if (!buf.length || (!force && size < CHUNK_CHARS)) return
    await sink.write(buf.join('\n') + '\n')
    buf = []
    size = 0
  }
  out(`${OBJ_HEADER} — ${sources.length} ${sources.length === 1 ? 'mesh' : 'meshes'}`)
  let base = 1 // OBJ indices are 1-based and global across objects
  const total = sources.reduce((s, src) => s + quadCount(src), 0)
  let done = 0
  for (const src of sources) {
    out(`o ${src.name.replace(/\s+/g, '_') || 'Mesh'}`)
    if (src.kind === 'mesh') {
      const { positions: P, quads: Q, vertexCount, quadCount: F } = src.mesh
      for (let v = 0; v < vertexCount; v++) {
        out(`v ${num(P[v * 4])} ${num(P[v * 4 + 1])} ${num(P[v * 4 + 2])}`)
        if ((v & 0xffff) === 0) await flush()
      }
      for (let f = 0; f < F; f++) {
        const a = Q[f * 4] + base, b = Q[f * 4 + 1] + base, c = Q[f * 4 + 2] + base, d = Q[f * 4 + 3] + base
        out(d === c ? `f ${a} ${b} ${c}` : `f ${a} ${b} ${c} ${d}`)
        if ((f & 0xffff) === 0) {
          progress((done + f) / total)
          await flush()
        }
      }
      base += vertexCount
    } else {
      base = await writeGrids(device, src, base, out, flush, (f) => progress((done + f) / total))
    }
    done += quadCount(src)
  }
  await flush(true)
  progress(1)
}

function quadCount(src: ObjSource): number {
  if (src.kind === 'mesh') return src.mesh.quadCount
  const q = gridSide(src.gl) - 1
  return src.topo.numGrids * q * q
}

/** One grid level, welded. Returns the next free OBJ index. */
async function writeGrids(
  device: GPUDevice, src: Extract<ObjSource, { kind: 'grid' }>, base: number,
  out: (line: string) => void, flush: () => Promise<void>, progress: (faces: number) => void
): Promise<number> {
  const { topo } = src
  const S = gridSide(src.gl), Q = S - 1, inner = S - 2
  const V = topo.vertexCount
  const cornerIndex = new Float64Array(V).fill(-1)
  /** Undirected level-1 edge → OBJ index of its first inner sample, counted from the lower vertex. */
  const edgeIndex = new Map<number, number>()
  let next = base
  const gridBytes = S * S * 16
  const batch = Math.max(1, Math.floor(GRID_BATCH_BYTES / gridBytes))
  const ids = new Float64Array(S * S)
  // Grid sample on edge e at step k (1..S-2) from corner e toward corner e + 1.
  const edgeSample = (e: number, k: number): number => {
    if (e === 0) return k
    if (e === 1) return k * S + Q
    if (e === 2) return Q * S + Q - k
    return (Q - k) * S
  }
  const cornerSample = [0, Q, Q * S + Q, Q * S]

  for (let g0 = 0; g0 < topo.numGrids; g0 += batch) {
    const n = Math.min(batch, topo.numGrids - g0)
    const data = await readRange(device, src.samples, g0 * gridBytes, n * gridBytes)
    for (let j = 0; j < n; j++) {
      const g = g0 + j
      const at = (s: number): string => {
        const o = (j * S * S + s) * 4
        return `v ${num(data[o])} ${num(data[o + 1])} ${num(data[o + 2])}`
      }
      // Corners: the level-1 vertices.
      for (let c = 0; c < 4; c++) {
        const v = topo.corners[g * 4 + c]
        if (cornerIndex[v] < 0) {
          cornerIndex[v] = next++
          out(at(cornerSample[c]))
        }
        ids[cornerSample[c]] = cornerIndex[v]
      }
      // Edges: shared with the neighboring grid, numbered from the lower level-1 vertex.
      for (let e = 0; e < 4 && inner > 0; e++) {
        const a = topo.corners[g * 4 + e], b = topo.corners[g * 4 + ((e + 1) % 4)]
        const key = a < b ? a * V + b : b * V + a
        let first = edgeIndex.get(key)
        if (first === undefined) {
          first = next
          next += inner
          edgeIndex.set(key, first)
          for (let i = 0; i < inner; i++) out(at(edgeSample(e, a < b ? i + 1 : inner - i)))
        }
        for (let k = 1; k <= inner; k++) ids[edgeSample(e, k)] = first + (a < b ? k - 1 : inner - k)
      }
      // Inner samples: this grid's own.
      for (let y = 1; y < Q; y++) {
        for (let x = 1; x < Q; x++) {
          ids[y * S + x] = next++
          out(at(y * S + x))
        }
      }
      for (let y = 0; y < Q; y++) {
        for (let x = 0; x < Q; x++) {
          const s = y * S + x
          out(`f ${ids[s]} ${ids[s + 1]} ${ids[s + S + 1]} ${ids[s + S]}`)
        }
      }
      if ((j & 63) === 63) await flush()
    }
    progress((g0 + n) * Q * Q)
    await flush()
  }
  return next
}

export async function readRange(device: GPUDevice, src: GPUBuffer, offset: number, size: number): Promise<Float32Array> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const enc = device.createCommandEncoder()
  enc.copyBufferToBuffer(src, offset, staging, 0, size)
  device.queue.submit([enc.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const data = new Float32Array(staging.getMappedRange().slice(0))
  staging.destroy()
  return data
}

/**
 * OBJ reader (v / f, quads and triangles, n-gons fanned): one mesh per `o` object (or per `g`
 * group in files without objects). Files written by Prassitele keep their coordinates, so a
 * saved scene comes back where it was; other files are normalized together to a unit sphere,
 * keeping their objects' relative placement.
 */
export function parseObj(text: string): { name: string; mesh: QuadMesh }[] {
  const pos: number[] = []
  const objects: { name: string; faces: number[] }[] = []
  const splitOn = /^o\s/m.test(text) ? 'o' : 'g'
  let current: { name: string; faces: number[] } | null = null
  for (const line of text.split('\n')) {
    if (line.startsWith('v ')) {
      const p = line.trim().split(/\s+/)
      pos.push(+p[1], +p[2], +p[3])
    } else if (line.startsWith(`${splitOn} `)) {
      current = { name: line.slice(2).trim().replace(/_/g, ' '), faces: [] }
      objects.push(current)
    } else if (line.startsWith('f ')) {
      if (!current) objects.push((current = { name: '', faces: [] }))
      const vertexCount = pos.length / 3
      const idx = line
        .trim()
        .split(/\s+/)
        .slice(1)
        .map((t) => {
          const i = parseInt(t.split('/')[0], 10)
          return i < 0 ? vertexCount + i : i - 1
        })
      if (idx.length === 4) current.faces.push(idx[0], idx[1], idx[2], idx[3])
      else for (let k = 1; k + 1 < idx.length; k++) current.faces.push(idx[0], idx[k], idx[k + 1], idx[k + 1])
    }
  }
  const meshes = objects.filter((o) => o.faces.length)
  if (!meshes.length) throw new Error('OBJ without faces')

  // Prassitele files keep their coordinates; others are normalized all together.
  let center = [0, 0, 0], radius = 1
  if (!text.startsWith(OBJ_HEADER)) {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
    for (let i = 0; i < pos.length; i += 3) {
      for (let c = 0; c < 3; c++) {
        min[c] = Math.min(min[c], pos[i + c])
        max[c] = Math.max(max[c], pos[i + c])
      }
    }
    center = [0, 1, 2].map((c) => (min[c] + max[c]) / 2)
    radius = 0
    for (let i = 0; i < pos.length; i += 3) radius = Math.max(radius, Math.hypot(pos[i] - center[0], pos[i + 1] - center[1], pos[i + 2] - center[2]))
    radius ||= 1
  }

  // Each object keeps only the vertices its faces use, renumbered in order of first use.
  return meshes.map((o, k) => {
    const remap = new Map<number, number>()
    const quads = new Uint32Array(o.faces.length)
    o.faces.forEach((v, i) => {
      let r = remap.get(v)
      if (r === undefined) remap.set(v, (r = remap.size))
      quads[i] = r
    })
    const positions = new Float32Array(remap.size * 4)
    for (const [v, r] of remap) {
      for (let c = 0; c < 3; c++) positions[r * 4 + c] = (pos[v * 3 + c] - center[c]) / radius
      positions[r * 4 + 3] = 1
    }
    return { name: o.name || (meshes.length > 1 ? `Oggetto ${k + 1}` : ''), mesh: { positions, quads, vertexCount: remap.size, quadCount: quads.length / 4 } }
  })
}
