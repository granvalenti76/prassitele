// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { Engine, UndoRecord } from './gpu/engine'
import { GridGpu } from './gpu/gridSubdiv'
import { buildGridTopology, gridSide, level1FromSamples, level1Samples } from './grids'
import { mirrorX, type QuadMesh } from './mesh'
import { createNoise, type NoiseSettings } from './noise'
import { parseObj, readRange, writeObj, type ObjSource } from './obj'
import { blendCreases, type RemeshResult, type RemeshSource } from './remesh'
import { createLevel, divide, stepDown, stepUp, type Level } from './subdiv'

/** Explicit levels (0 and 1) above this are too heavy for the CPU subdivision and adjacency. */
export const MAX_QUADS = 4_300_000
/** Grid levels: samples on the GPU (16 bytes each, plus the undo arena and the lower levels). */
export const MAX_GRID_SAMPLES = 72_000_000
/** Remesh source from a grid level: subsampled to about this many quads per target quad (and these bounds). */
const REMESH_SOURCE_PER_TARGET = 6
const REMESH_SOURCE_MIN = 300_000
const REMESH_SOURCE_MAX = 3_000_000
/** Undo entries kept per Tool (GPU records also expire earlier when the undo arena wraps). */
const MAX_HISTORY = 200

/**
 * Grid level: a subdivision level from 2 up, stored as grids over the level-1 quads, GPU only.
 * Level index i ≥ 2 is grid level gl = i − 1 (S = 2^gl + 1 samples per grid side).
 */
export interface GridLevel {
  gl: number
  /** Positions + mask (vec4), sculpted in place while the level is shown. */
  samples: GPUBuffer
  /** Detail over the subdivided lower level, kept while a lower level is shown (f16, see GRID_DETAIL_WGSL). */
  detail: GPUBuffer | null
  /** Tool mask epoch when the level was left: its stored mask is still current if nothing was masked since. */
  maskEpoch: number
}

export type ToolLevel = Level | GridLevel
export const isGridLevel = (l: ToolLevel): l is GridLevel => 'gl' in l

/** One undoable step of a Tool: a GPU edit on a level, or a change of subdivision level. */
export type HistoryEntry =
  | { kind: 'edit'; rec: UndoRecord; mask: boolean }
  | { kind: 'level'; from: number; to: number }

/**
 * One editable mesh with its subdivision levels: a Tool. All visible meshes are drawn
 * together; only the active one (`ToolLibrary.current`) is sculpted, masked and transformed.
 */
export interface Tool {
  id: number
  name: string
  /** Drawn beside the active mesh (the active one is always drawn). */
  visible: boolean
  /** Levels 0 and 1 explicit (CPU + GPU), from 2 up grids (GPU). */
  levels: ToolLevel[]
  active: number
  thumb: string | null
  /** Grid tables and kernels, from the first grid level on. */
  grids: GridGpu | null
  /** Bumped by every mask edit (and its undo / redo). */
  maskEpoch: number
  /** Surface Noise: per mesh, kept across levels, history and remesh. */
  noise: NoiseSettings
  /** Undo stack (oldest first) and redo stack (next redo last). */
  history: HistoryEntry[]
  future: HistoryEntry[]
}

export class ToolLibrary {
  tools: Tool[] = []
  current: Tool | null = null
  busy = false
  /** Draw only the active mesh (benchmarks). */
  private solo = false
  private nextId = 1
  private thumbTimer = 0

  constructor(private readonly engine: Engine, private readonly onChange: () => void) {}

  get level(): ToolLevel | null {
    return this.current ? this.current.levels[this.current.active] : null
  }

  /** Quads of level i of a Tool. */
  quadCount(tool: Tool, i: number): number {
    const l = tool.levels[i]
    if (!isGridLevel(l)) return l.mesh.quadCount
    const q = gridSide(l.gl) - 1
    return tool.grids!.topo.numGrids * q * q
  }

  /** Vertices of level i (grid levels: samples, border samples counted once per grid). */
  vertexCount(tool: Tool, i: number): number {
    const l = tool.levels[i]
    if (!isGridLevel(l)) return l.mesh.vertexCount
    return tool.grids!.bytesAt(l.gl) / 16
  }

  /** Pull the sculpted positions and the mask of an explicit active level back from the GPU (grid levels live there). */
  private async sync(): Promise<void> {
    const level = this.level
    if (!level || isGridLevel(level)) return
    level.mesh.positions = await this.engine.readPositions()
    const mask = await this.engine.readMask()
    level.mask = level.mask || mask.some((v) => v !== 0) ? mask : null
  }

  private upload(): void {
    const tool = this.current!
    const l = tool.levels[tool.active]
    this.engine.currentId = tool.id
    this.engine.noise = tool.noise
    if (isGridLevel(l)) this.engine.setGridMesh(l, tool.grids!, l.gl, l.samples)
    else this.engine.setMesh(l, l.mesh, l.adj, l.mask)
    this.refreshScene()
    this.onChange()
    this.scheduleThumb(0)
  }

  /** Puts the other visible meshes (their active levels) on the GPU and draws them beside the active one. */
  private refreshScene(): void {
    const others = this.solo ? [] : this.tools.filter((t) => t !== this.current && t.visible)
    for (const t of others) {
      const l = t.levels[t.active]
      if (isGridLevel(l)) this.engine.ensureGridMesh(l, t.grids!, l.gl, l.samples)
      else this.engine.ensureMesh(l, l.mesh, l.adj, l.mask)
    }
    this.engine.setOthers(others.map((t) => ({ key: t.levels[t.active], id: t.id, noise: t.noise })))
  }

  /**
   * Runs `write` on the active level of each mesh (as OBJ sources; the shown one synced from the
   * GPU first), with level changes and Tool edits blocked until it finishes.
   */
  exportLevels(tools: Tool[], write: (sources: ObjSource[]) => Promise<void>): Promise<void> {
    return this.run(async () => {
      await this.sync()
      await write(this.sources(tools))
    }) as Promise<void>
  }

  /** The active level of each mesh as an OBJ source (the shown one must be synced first). */
  private sources(tools: Tool[]): ObjSource[] {
    return tools.map((t): ObjSource => {
      const l = t.levels[t.active]
      return isGridLevel(l)
        ? { kind: 'grid', name: t.name, topo: t.grids!.topo, gl: l.gl, samples: l.samples }
        : { kind: 'mesh', name: t.name, mesh: l.mesh }
    })
  }

  /**
   * Merge Down: the mesh and the one below it in the list become a single mesh (in the upper
   * one's place and name), from their active levels; grid levels are welded like on OBJ export.
   * The pieces stay separate shells: a Remesh fuses them. One level, no mask, fresh history.
   */
  mergeDown(tool: Tool): Promise<string | null> {
    const below = this.tools[this.tools.indexOf(tool) + 1]
    if (!below) return Promise.resolve('No mesh below to merge with')
    const quads = this.quadCount(tool, tool.active) + this.quadCount(below, below.active)
    if (quads > MAX_QUADS) {
      return Promise.resolve(`Merge Down: ${quads.toLocaleString('en')} quads, the limit is ${MAX_QUADS.toLocaleString('en')}: step down a level or Remesh first`)
    }
    return this.run(async () => {
      await this.sync()
      const mesh = await this.bake([tool, below])
      for (const t of [tool, below]) {
        this.freeLevels(t, 0)
        t.grids?.destroy()
        t.grids = null
      }
      this.tools.splice(this.tools.indexOf(below), 1)
      tool.levels = [createLevel(mesh, null)]
      tool.active = 0
      tool.history = []
      tool.future = []
      tool.maskEpoch++
      this.current = tool
      this.upload()
      return null
    }).then((r) => r ?? null)
  }

  /**
   * Mirror: a new mesh, right below this one, that is its mirror image across x = 0 (the scene's
   * center), from its active level; faces flipped so they still face out. One level, no mask, fresh history.
   */
  mirror(tool: Tool): Promise<string | null> {
    const quads = this.quadCount(tool, tool.active)
    if (quads > MAX_QUADS) {
      return Promise.resolve(`Mirror: ${quads.toLocaleString('en')} quads, the limit is ${MAX_QUADS.toLocaleString('en')}: step down a level first`)
    }
    return this.run(async () => {
      await this.sync()
      const copy = mirrorX(await this.bake([tool]))
      this.insertAfter(tool, `${tool.name} mirror`, copy)
      return null
    }).then((r) => r ?? null)
  }

  /** The active levels of `tools` as one explicit mesh, grid levels welded like on OBJ export (the shown one synced first). */
  private async bake(tools: Tool[]): Promise<QuadMesh> {
    const parts: string[] = []
    await writeObj(this.engine.device, this.sources(tools), { write: async (chunk) => void parts.push(chunk) }, () => {})
    const meshes = parseObj(parts.join('')).map((o) => o.mesh)
    const vertexCount = meshes.reduce((n, m) => n + m.vertexCount, 0)
    const positions = new Float32Array(vertexCount * 4)
    const quads = new Uint32Array(meshes.reduce((n, m) => n + m.quads.length, 0))
    let v = 0, q = 0
    for (const m of meshes) {
      positions.set(m.positions, v * 4)
      for (let i = 0; i < m.quads.length; i++) quads[q + i] = m.quads[i] + v
      v += m.vertexCount
      q += m.quads.length
    }
    return { positions, quads, vertexCount, quadCount: quads.length / 4 }
  }

  setVisible(tool: Tool, visible: boolean): void {
    tool.visible = visible
    this.refreshScene()
    this.onChange()
  }

  setSolo(solo: boolean): void {
    this.solo = solo
    this.refreshScene()
  }

  private async run<T>(fn: () => Promise<T>): Promise<T | undefined> {
    if (this.busy) return undefined
    this.busy = true
    try {
      return await fn()
    } finally {
      this.busy = false
      this.onChange()
    }
  }

  scheduleThumb(delay = 600): void {
    clearTimeout(this.thumbTimer)
    const tool = this.current
    this.thumbTimer = window.setTimeout(() => {
      if (!tool || tool !== this.current) return
      void this.engine.captureThumbnail().then((url) => {
        tool.thumb = url
        this.onChange()
      })
    }, delay)
  }

  add(name: string, mesh: QuadMesh): Promise<void> {
    return this.run(async () => {
      await this.sync()
      this.append(name, mesh)
    }) as Promise<void>
  }

  /** New Scene: every mesh goes, with its levels and history, and `mesh` becomes the only one. */
  reset(name: string, mesh: QuadMesh): Promise<void> {
    return this.run(async () => {
      for (const t of this.tools) {
        this.freeLevels(t, 0)
        t.grids?.destroy()
        t.grids = null
      }
      this.tools = []
      this.append(name, mesh)
    }) as Promise<void>
  }

  private append(name: string, mesh: QuadMesh): void {
    this.insertAfter(this.tools[this.tools.length - 1] ?? null, name, mesh)
  }

  /** A new one-level mesh in the list right after `before` (first when null), made active. */
  private insertAfter(before: Tool | null, name: string, mesh: QuadMesh): void {
    const tool: Tool = {
      id: this.nextId++, name, visible: true, levels: [createLevel(mesh, null)], active: 0, thumb: null, grids: null, maskEpoch: 0, noise: createNoise(), history: [], future: []
    }
    this.tools.splice(before ? this.tools.indexOf(before) + 1 : 0, 0, tool)
    this.current = tool
    this.upload()
  }

  select(tool: Tool): Promise<void> {
    if (tool === this.current) return Promise.resolve()
    return this.run(async () => {
      await this.sync()
      this.current = tool
      this.upload()
    }) as Promise<void>
  }

  duplicate(tool: Tool): Promise<void> {
    return this.run(async () => {
      await this.sync()
      const enc = this.engine.device.createCommandEncoder()
      const grids = tool.grids ? new GridGpu(this.engine.device, tool.grids.topo) : null
      const copyBuffer = (src: GPUBuffer): GPUBuffer => {
        const dst = this.engine.device.createBuffer({ label: src.label, size: src.size, usage: src.usage })
        enc.copyBufferToBuffer(src, 0, dst, 0, src.size)
        return dst
      }
      const levels = tool.levels.map((l): ToolLevel => isGridLevel(l)
        ? { ...l, samples: copyBuffer(l.samples), detail: l.detail && copyBuffer(l.detail) }
        : { ...l, mesh: { ...l.mesh, positions: l.mesh.positions.slice() }, detail: l.detail?.slice() ?? null, mask: l.mask?.slice() ?? null })
      this.engine.device.queue.submit([enc.finish()])
      // The copy starts a fresh history: GPU undo records belong to the original's levels.
      const copy: Tool = {
        id: this.nextId++, name: `${tool.name} copy`, visible: true, levels, active: tool.active, thumb: tool.thumb, grids, maskEpoch: tool.maskEpoch, noise: { ...createNoise(tool.noise), on: tool.noise.on }, history: [], future: []
      }
      this.tools.splice(this.tools.indexOf(tool) + 1, 0, copy)
      this.current = copy
      this.upload()
    }) as Promise<void>
  }

  remove(tool: Tool): Promise<void> {
    if (this.tools.length <= 1) return Promise.resolve()
    return this.run(async () => {
      const i = this.tools.indexOf(tool)
      this.tools.splice(i, 1)
      this.freeLevels(tool, 0)
      tool.grids?.destroy()
      tool.grids = null
      if (tool === this.current) {
        this.current = this.tools[Math.min(i, this.tools.length - 1)]
        this.upload()
      } else this.refreshScene()
    }) as Promise<void>
  }

  /** Frees levels from index `from` up (GPU meshes and grid buffers). */
  private freeLevels(tool: Tool, from: number): void {
    for (const l of tool.levels.slice(from)) {
      this.engine.dropMesh(l)
      if (isGridLevel(l)) {
        l.samples.destroy()
        l.detail?.destroy()
      }
    }
  }

  /**
   * Replaces the active mesh with a quad remesh of its shown level (about `target` quads): one
   * new level, no mask, fresh history; the old levels are freed. `aligned` false: the field-aligned
   * extraction failed and the voxel mesh was used. `blend` > 0 fills the joins between parts with a
   * round of about that radius (see blendCreases). `close` > 0 fills gaps and holes narrower than
   * about twice it before the surface is rebuilt (see remesh).
   */
  async remesh(target: number, progress: (f: number) => void, blend = 0, close = 0): Promise<{ error: string | null; aligned: boolean }> {
    const tool = this.current
    let error: string | null = null, aligned = true
    if (!tool) return { error, aligned }
    await this.run(async () => {
      await this.sync()
      try {
        const result = await runRemesh(await this.remeshSource(tool, target), target, progress, close)
        const mesh = result.mesh
        aligned = result.aligned
        // Parts fused like clay: the joins filled with a round of about `blend` (world units).
        if (blend > 0) blendCreases(mesh, blend)
        this.freeLevels(tool, 0)
        tool.grids?.destroy()
        tool.grids = null
        tool.levels = [createLevel(mesh, null)]
        tool.active = 0
        tool.history = []
        tool.future = []
        tool.maskEpoch++
        this.upload()
      } catch (err) {
        error = (err as Error).message
      }
    })
    return { error, aligned }
  }

  /** The surface of a Tool's shown level, current positions included; grid levels subsampled to about `quads`, at least 300k. */
  surface(tool: Tool, quads: number): Promise<RemeshSource> {
    return this.run(async () => {
      await this.sync()
      return this.remeshSource(tool, quads)
    }) as Promise<RemeshSource>
  }

  /** The shown level as a remesh source; grid levels read back subsampled (every st-th sample). */
  private async remeshSource(tool: Tool, target: number): Promise<RemeshSource> {
    const l = tool.levels[tool.active]
    if (!isGridLevel(l)) return { positions: l.mesh.positions, stride: 4, quads: l.mesh.quads }
    const topo = tool.grids!.topo
    const S = gridSide(l.gl), Q = S - 1
    const cap = Math.min(REMESH_SOURCE_MAX, Math.max(REMESH_SOURCE_MIN, target * REMESH_SOURCE_PER_TARGET))
    let st = 1
    while (st < Q && topo.numGrids * (Q / st) ** 2 > cap) st *= 2
    const m = Q / st + 1
    const positions = new Float32Array(topo.numGrids * m * m * 3)
    const quads = new Uint32Array(topo.numGrids * (m - 1) * (m - 1) * 4)
    const gridBytes = S * S * 16
    const batch = Math.max(1, Math.floor((64 << 20) / gridBytes))
    let v = 0, q = 0
    for (let g0 = 0; g0 < topo.numGrids; g0 += batch) {
      const n = Math.min(batch, topo.numGrids - g0)
      const data = await readRange(this.engine.device, l.samples, g0 * gridBytes, n * gridBytes)
      for (let j = 0; j < n; j++) {
        // Border samples repeat in the neighboring grids (identical after the stitch pass).
        const base = v
        for (let y = 0; y < m; y++) {
          for (let x = 0; x < m; x++) {
            const o = (j * S * S + y * st * S + x * st) * 4
            positions.set([data[o], data[o + 1], data[o + 2]], v++ * 3)
          }
        }
        for (let y = 0; y < m - 1; y++) {
          for (let x = 0; x < m - 1; x++) {
            const s = base + y * m + x
            quads.set([s, s + 1, s + m + 1, s + m], q)
            q += 4
          }
        }
      }
    }
    return { positions, stride: 3, quads, closed: !topo.boundary.some((b) => b) }
  }

  rename(tool: Tool, name: string): void {
    tool.name = name.trim() || tool.name
    this.onChange()
  }

  // ---------------------------------------------------------------- history

  /** A new GPU edit on the active level (stroke, mask op). Clears the redo stack. */
  pushEdit(rec: UndoRecord | null, mask = false): void {
    const tool = this.current
    if (!tool || !rec) return
    if (mask) tool.maskEpoch++
    this.push(tool, { kind: 'edit', rec, mask })
  }

  private push(tool: Tool, entry: HistoryEntry): void {
    tool.history.push(entry)
    if (tool.history.length > MAX_HISTORY) tool.history.shift()
    tool.future = []
  }

  /** Undo the last step. Returns false when there is nothing (left) to undo. */
  async undo(): Promise<boolean> {
    return this.step('undo')
  }

  async redo(): Promise<boolean> {
    return this.step('redo')
  }

  private async step(dir: 'undo' | 'redo'): Promise<boolean> {
    const tool = this.current
    if (!tool || this.busy) return false
    const from = dir === 'undo' ? tool.history : tool.future
    const to = dir === 'undo' ? tool.future : tool.history
    const entry = from.pop()
    if (!entry) return false
    if (entry.kind === 'edit') {
      if (!this.engine.isRecordValid(entry.rec)) {
        // Expired (arena wrapped or level freed): so is everything older than it.
        if (dir === 'undo') tool.history = []
        else tool.future = []
        this.onChange()
        return false
      }
      this.engine.swapRecord(entry.rec)
      if (entry.mask) tool.maskEpoch++
    } else {
      await this.moveToLevel(dir === 'undo' ? entry.from : entry.to)
    }
    to.push(entry)
    this.onChange()
    return true
  }

  // ---------------------------------------------------------------- levels

  /** Move to level `target` as a user action (undoable). */
  async setLevel(target: number): Promise<void> {
    const tool = this.current
    if (!tool || target === tool.active || target < 0 || target >= tool.levels.length) return
    const from = tool.active
    await this.moveToLevel(target)
    if (tool.active === target) this.push(tool, { kind: 'level', from, to: target })
  }

  /** Move to level `target`, carrying sculpted forms down and re-applying stored detail going up. */
  private moveToLevel(target: number): Promise<void> {
    const tool = this.current
    if (!tool || target === tool.active || target < 0 || target >= tool.levels.length) return Promise.resolve()
    return this.run(async () => {
      await this.sync()
      while (tool.active > target) {
        const coarse = tool.levels[tool.active - 1], fine = tool.levels[tool.active]
        if (isGridLevel(fine)) await this.gridStepDown(tool, fine, coarse)
        else stepDown(coarse as Level, fine)
        tool.active--
      }
      while (tool.active < target) {
        const coarse = tool.levels[tool.active], fine = tool.levels[tool.active + 1]
        if (isGridLevel(fine)) await this.gridStepUp(tool, coarse, fine)
        else stepUp(coarse as Level, fine)
        tool.active++
      }
      this.upload()
    }) as Promise<void>
  }

  /** Level-1 grid samples (S = 2) of the explicit level 1, on the GPU. */
  private level1Buffer(tool: Tool): GPUBuffer {
    const l1 = tool.levels[1] as Level
    const buf = tool.grids!.createSamples(0, 'level 1 samples')
    this.engine.device.queue.writeBuffer(buf, 0, level1Samples(tool.grids!.topo, l1.mesh.positions, l1.mask) as GPUAllowSharedBufferSource)
    return buf
  }

  /**
   * Leaving grid level `fine` for `coarse`: carry the large-scale part of the fine edits down,
   * then store what remains as detail over the subdivided (updated) coarse level.
   */
  private async gridStepDown(tool: Tool, fine: GridLevel, coarse: ToolLevel): Promise<void> {
    const gpu = tool.grids!
    const device = this.engine.device
    const smooth = gpu.createSamples(fine.gl, 'smooth')
    fine.detail ??= gpu.createDetail(fine.gl)
    if (isGridLevel(coarse)) {
      const enc = device.createCommandEncoder()
      gpu.encodeSubdivide(enc, coarse.gl, coarse.samples, smooth)
      gpu.carryDown(enc, fine.gl, fine.samples, smooth, coarse.samples)
      gpu.encodeSubdivide(enc, coarse.gl, coarse.samples, smooth)
      gpu.encodeDetail(enc, fine.gl, fine.samples, smooth, fine.detail)
      device.queue.submit([enc.finish()])
    } else {
      // The coarse level is the explicit level 1: carry into its grid form, then back to the CPU.
      const c = this.level1Buffer(tool)
      let enc = device.createCommandEncoder()
      gpu.encodeSubdivide(enc, 0, c, smooth)
      gpu.carryDown(enc, fine.gl, fine.samples, smooth, c)
      device.queue.submit([enc.finish()])
      const back = level1FromSamples(gpu.topo, await this.readBuffer(c))
      coarse.mesh.positions = back.positions
      if (coarse.mask || back.mask.some((v) => v !== 0)) coarse.mask = back.mask
      device.queue.writeBuffer(c, 0, level1Samples(gpu.topo, coarse.mesh.positions, coarse.mask) as GPUAllowSharedBufferSource)
      enc = device.createCommandEncoder()
      gpu.encodeSubdivide(enc, 0, c, smooth)
      gpu.encodeDetail(enc, fine.gl, fine.samples, smooth, fine.detail)
      device.queue.submit([enc.finish()])
      await gpu.flush()
      c.destroy()
    }
    await gpu.flush()
    smooth.destroy()
    fine.maskEpoch = tool.maskEpoch
  }

  /** Entering grid level `fine` from `coarse`: subdivide the (possibly edited) coarse level and add the detail. */
  private async gridStepUp(tool: Tool, coarse: ToolLevel, fine: GridLevel): Promise<void> {
    const gpu = tool.grids!
    const device = this.engine.device
    const smooth = gpu.createSamples(fine.gl, 'smooth')
    const c = isGridLevel(coarse) ? coarse.samples : this.level1Buffer(tool)
    const enc = device.createCommandEncoder()
    gpu.encodeSubdivide(enc, fine.gl - 1, c, smooth)
    if (fine.detail) gpu.decodeDetail(enc, fine.gl, smooth, fine.detail, fine.samples, fine.maskEpoch === tool.maskEpoch)
    else enc.copyBufferToBuffer(smooth, 0, fine.samples, 0, smooth.size)
    device.queue.submit([enc.finish()])
    await gpu.flush()
    smooth.destroy()
    if (!isGridLevel(coarse)) c.destroy()
    // While shown, the level's samples are the truth: the detail is rebuilt when it is left.
    fine.detail?.destroy()
    fine.detail = null
  }

  private async readBuffer(src: GPUBuffer): Promise<Float32Array> {
    const device = this.engine.device
    const staging = device.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const enc = device.createCommandEncoder()
    enc.copyBufferToBuffer(src, 0, staging, 0, src.size)
    device.queue.submit([enc.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const out = new Float32Array(staging.getMappedRange().slice(0))
    staging.destroy()
    return out
  }

  /** Subdivide: new level on top; below the top it just goes one level up. Returns an error message. */
  async subdivide(): Promise<string | null> {
    const tool = this.current
    if (!tool) return null
    if (tool.active < tool.levels.length - 1) {
      await this.setLevel(tool.active + 1)
      return null
    }
    const nextQuads = this.quadCount(tool, tool.active) * 4
    if (tool.active === 0 && nextQuads > MAX_QUADS) {
      return `Level 2 would have ${nextQuads.toLocaleString('en')} quads: the base mesh can have at most ${(MAX_QUADS / 4).toLocaleString('en')}`
    }
    const top = tool.levels[tool.active]
    if (tool.active >= 1) {
      const gl = isGridLevel(top) ? top.gl + 1 : 1
      const samples = (tool.grids?.topo.numGrids ?? (top as Level).mesh.quadCount) * gridSide(gl) ** 2
      if (samples > MAX_GRID_SAMPLES) {
        return `The next level would have ${nextQuads.toLocaleString('en')} quads: over the memory budget (${MAX_GRID_SAMPLES.toLocaleString('en')} samples)`
      }
    }
    const from = tool.active
    await this.run(async () => {
      await this.sync()
      if (tool.active === 0) {
        tool.levels.push(divide(tool.levels[0] as Level))
      } else {
        const device = this.engine.device
        if (!tool.grids) {
          const l1 = tool.levels[1] as Level
          tool.grids = new GridGpu(device, buildGridTopology(l1.topo!, l1.mesh.positions))
        }
        const gpu = tool.grids
        const gl = isGridLevel(top) ? top.gl + 1 : 1
        const src = isGridLevel(top) ? top.samples : this.level1Buffer(tool)
        const samples = gpu.createSamples(gl)
        const enc = device.createCommandEncoder()
        gpu.encodeSubdivide(enc, gl - 1, src, samples)
        device.queue.submit([enc.finish()])
        await gpu.flush()
        if (!isGridLevel(top)) src.destroy()
        tool.levels.push({ gl, samples, detail: null, maskEpoch: tool.maskEpoch })
      }
      tool.active++
      this.upload()
    })
    if (tool.active === from + 1) this.push(tool, { kind: 'level', from, to: from + 1 })
    return null
  }

  async unsubdivide(): Promise<string | null> {
    const tool = this.current
    if (!tool) return null
    if (tool.active === 0) return 'Already at the lowest level'
    await this.setLevel(tool.active - 1)
    return null
  }

  /** Delete Higher: also forgets the history steps that need the deleted levels. */
  deleteHigher(): void {
    const tool = this.current
    if (!tool || this.busy) return
    this.freeLevels(tool, tool.active + 1)
    tool.levels.length = tool.active + 1
    if (tool.grids && !tool.levels.some(isGridLevel)) {
      tool.grids.destroy()
      tool.grids = null
    }
    const keep = (e: HistoryEntry): boolean => e.kind === 'edit' || Math.max(e.from, e.to) <= tool.active
    // History is linear: drop everything up to the last entry that touches a deleted level.
    let cut = tool.history.length
    while (cut > 0 && keep(tool.history[cut - 1])) cut--
    tool.history = tool.history.slice(cut)
    tool.future = []
    this.onChange()
  }
}

function runRemesh(source: RemeshSource, target: number, progress: (f: number) => void, close = 0): Promise<RemeshResult> {
  const worker = new Worker(new URL('./remesh.worker.ts', import.meta.url), { type: 'module' })
  return new Promise<RemeshResult>((resolve, reject) => {
    worker.onmessage = (e: MessageEvent<{ progress?: number; mesh?: QuadMesh; aligned?: boolean; error?: string }>) => {
      if (e.data.progress !== undefined) return progress(e.data.progress)
      if (e.data.mesh) resolve({ mesh: e.data.mesh, aligned: !!e.data.aligned })
      else reject(new Error(e.data.error ?? 'remesh failed'))
    }
    worker.onerror = (e) => reject(new Error(e.message))
    worker.postMessage({ source, target, close })
  }).finally(() => worker.terminate())
}
