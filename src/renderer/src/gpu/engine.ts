// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import logoUrl from '../assets/logo.png'
import type { AlphaImage } from '../alpha'
import { BrushKind, type BrushCalibration } from '../brushes'
import type { Camera } from '../camera'
import type { Vec3 } from '../math'
import { gridSide } from '../grids'
import type { Adjacency, QuadMesh } from '../mesh'
import { NOISE_UNIFORM_BYTES, noiseUniform, type NoiseSettings } from '../noise'
import { buildTiles } from '../tiles'
import type { GridGpu } from './gridSubdiv'
import {
  ACC_BASE, ACC_STRIDE, COUNT_BASE, DAB_SLOTS, LOD_LEVELS, MAX_DABS_PER_FRAME, MAX_GROUPS, MAX_RBF_CENTERS, MAX_RECORDS, RENDER_GRID_WGSL, RENDER_WGSL, SLOT_ALL, SLOT_COUNT,
  SLOT_MOVE, SLOT_NORMALS, SLOT_REFIT, SLOT_SWAP, TILE, TILE_BASE, sculptWgsl
} from './shaders'

export { MAX_DABS_PER_FRAME, MAX_RBF_CENTERS }
/** App logo pasted into session thumbnails (top-left, 48 px on 512). */
const logo = new Image()
logo.src = logoUrl
/** Rows of the dynamic-offset index uniform: row k holds k (a dab or list slot). */
const INDEX_ROWS = 256
const DAB_INDEX_STRIDE = 256
const BRUSH_UNIFORM_SIZE = 320 + NOISE_UNIFORM_BYTES
const CAMERA_UNIFORM_SIZE = 224
/** Undo arena per mesh: one block (TILE × vec4: position + mask) per tile saved by a stroke. */
const ARENA_BUDGET_BYTES = 512 * 1024 * 1024
const BLOCK_BYTES = TILE * 16
/** GPU memory kept for meshes not on screen (other levels and Tools), least recently used first out. */
const CACHE_BUDGET_BYTES = 1536 * 1024 * 1024
/** Bytes of `tiles` before the per-tile arrays: block head, accumulators, undo history. */
const HISTORY_READBACK_BYTES = TILE_BASE * 4
// Smooth on explicit meshes: Laplacian rounds per dab = GAIN × (radius / edge)², at most MAX per dab
// and PER_FRAME in a frame (each round is two small dispatches).
const SMOOTH_ROUNDS_GAIN = 0.03
const SMOOTH_ROUNDS_MAX = 24
const SMOOTH_ROUNDS_PER_FRAME = 256

/** Mean edge length of a quad mesh, from a spread of its faces. */
function meanEdge(mesh: QuadMesh): number {
  const P = mesh.positions, Q = mesh.quads
  const step = Math.max(1, Math.floor(mesh.quadCount / 2048))
  let sum = 0, count = 0
  for (let f = 0; f < mesh.quadCount; f += step) {
    const a = Q[f * 4] * 4, b = Q[f * 4 + 1] * 4
    sum += Math.hypot(P[a] - P[b], P[a + 1] - P[b + 1], P[a + 2] - P[b + 2])
    count++
  }
  return count ? sum / count : 0
}

/** Axis-aligned bounds of the shown mesh (see measureBounds); `count` vertices fell inside. */
export interface Bounds {
  min: Vec3
  max: Vec3
  count: number
}

export interface StrokeParams {
  kind: BrushKind
  sign: 1 | -1
  intensity: number
  falloff: number
  calibration: BrushCalibration
  sym: boolean
  /** Brush alpha (shape and height of the dab), or null for the built-in shape. */
  alpha?: AlphaImage | null
  /** Radial curve exponent applied to the alpha (see BrushDef.curve). */
  curve?: number
  /** The dabs are separate imprints of the alpha, far apart, not a continuous stroke. */
  stamp?: boolean
  /** Every dab works toward this plane instead of the one under it (an agent's hatch with Polish). */
  plane?: { point: Vec3; normal: Vec3 }
}

/** One dab in device pixels; `time` is the input event timestamp (performance.now base). */
export interface DabSample {
  x: number
  y: number
  dirX: number
  dirY: number
  pressure: number
  radiusPx: number
  /** The radius at full pressure (the brush size): deposit heights scale with it, so the Size Pressure curve only changes the width. */
  baseRadiusPx: number
  /** Dab spacing along the stroke, as a fraction of the brush diameter (the stabilizer's Spacing). */
  spacing: number
  time: number
}

export interface Hover {
  hit: boolean
  /** Mesh id of the surface under the cursor (see setOthers), -1 on empty canvas. */
  id: number
  pos: Vec3
  normal: Vec3
  px: number
  py: number
}

export interface RenderOptions {
  wireframe: boolean
  matcap: number
  /** Viewport backdrop: 'studio' (vignette) or 'neutral' (flat grey). */
  background: 'studio' | 'neutral'
}

export interface EngineStats {
  gpuSculptMs: number
  gpuRenderMs: number
  dabsLastFrame: number
  latencyAvgMs: number
  latencyP95Ms: number
}

/**
 * A subdivision level stored as grids (see grids.ts): one vec4 per sample (xyz + mask).
 * Sculpt tiles are G whole grids (S ≤ 9) or 16 × 16 blocks of a grid plus two tail tiles for its
 * last column and row; render tiles are the whole-grid tiles or the 16 × 16 blocks.
 */
interface GridLayout {
  gpu: GridGpu
  gl: number
  S: number
  /** Blocks per grid side (block tiles), 0 with whole-grid tiles. */
  B: number
  /** Sculpt tiles per grid (block tiles). */
  T: number
  /** Grids per tile (whole-grid tiles), 0 with block tiles. */
  G: number
  numGrids: number
  /** No open boundary: render culling may drop blocks facing away. */
  closed: boolean
  renderTiles: number
  /** LOD levels drawn (block tiles: LOD_LEVELS; whole-grid tiles: 1), one index buffer each. */
  lods: number
  indexBuffers: GPUBuffer[]
  indexCounts: number[]
  renderUniform: GPUBuffer
  /** Per LOD the visible render tiles (lodStride entries each), then every tile's LOD. */
  visible: GPUBuffer
  lodStride: number
  /** drawIndexedIndirect args, one set per LOD. */
  drawArgs: GPUBuffer
  cullBindGroup: GPUBindGroup
  renderBindGroups: GPUBindGroup[]
}

/** GPU-resident mesh: geometry, tiles and its undo arena. Kept in a cache while other meshes are shown. */
export interface GpuMesh {
  readonly key: object
  /** Grid level layout, or null for an explicit mesh. */
  grid: GridLayout | null
  /** Buffers this mesh owns (freed with it; grids share their neighbor table and dummies). */
  owned: GPUBuffer[]
  vertexCount: number
  quadCount: number
  /** Explicit meshes: mean edge length when the positions were last uploaded (Smooth sizes its work with it). */
  edge: number
  numTiles: number
  positions: GPUBuffer
  normals: GPUBuffer
  mask: GPUBuffer
  temp: GPUBuffer
  /** neighbor CSR | vertex-face CSR | quads (256-byte aligned) | tile vertex order | tile adjacency CSR */
  topology: GPUBuffer
  /** see SCULPT_WGSL: head, accumulators, history, per-tile state, tile lists */
  tiles: GPUBuffer
  arena: GPUBuffer
  /** indirect dispatch args, 16 bytes per list slot */
  args: GPUBuffer
  vfBase: number
  quadBase: number
  orderBase: number
  tileAdjBase: number
  listBase: number
  arenaCap: number
  bytes: number
  /** Records created; record n lives in history slot n % MAX_RECORDS. */
  serial: number
  /** Records whose beginRecord has been submitted. */
  begun: number
  /** Last history readback: block head, record starts, and how many records it covers. */
  head: number
  starts: Uint32Array
  startsCover: number
  fullRefresh: boolean
  lastUsed: number
  sculptBindGroup: GPUBindGroup | null
  argsBindGroup: GPUBindGroup
  renderBindGroup: GPUBindGroup | null
  /** Brush uniform of this mesh (shown: the stroke; drawn beside it: its layout, for culling and refresh). */
  uniform: GPUBuffer
  /** Explicit meshes: mesh id and active flag for the renderer (grids keep them in renderUniform). */
  drawUniform: GPUBuffer | null
}

/** One undoable GPU edit (a stroke or a mask operation). Undo and redo both swap it. */
export interface UndoRecord {
  readonly mesh: GpuMesh
  readonly serial: number
}

type Op =
  | { type: 'begin'; params: StrokeParams; rec: UndoRecord; move?: { center: Vec3; radius: number }; transform?: boolean }
  | { type: 'dabs'; params: StrokeParams; dabs: DabSample[] }
  | { type: 'stamp'; params: StrokeParams; dab: DabSample }
  | { type: 'move'; params: StrokeParams; delta: Vec3; time: number }
  | { type: 'transform'; params: StrokeParams; rows: Float32Array; time: number }
  | { type: 'softTransform'; params: StrokeParams; rows: Float32Array; time: number }
  | { type: 'rbf'; params: StrokeParams; centers: Float32Array; count: number; time: number }
  | { type: 'noise'; params: StrokeParams; noise: NoiseSettings }
  | { type: 'swap' | 'maskInvert' | 'maskClear' | 'maskBlur' | 'showAll'; rec: UndoRecord }
  | { type: 'maskSelect'; rec: UndoRecord; shape: OffscreenCanvas; value: number; mode: SelectMode }
  | { type: 'bounds'; freeOnly: boolean; resolve: (b: Bounds | null) => void }

/** What a Rect / Lasso selection does: mask (with a value), show only it, or hide it. Matches SELECT_* in shaders.ts. */
export const SELECT_MASK = 0, SELECT_SHOW = 1, SELECT_HIDE = 2
export type SelectMode = typeof SELECT_MASK | typeof SELECT_SHOW | typeof SELECT_HIDE

interface Readback {
  buffer: GPUBuffer
  busy: boolean
}

interface Timestamps {
  set: GPUQuerySet
  resolve: GPUBuffer
  read: GPUBuffer
  busy: boolean
}

const COMPUTE_ENTRIES = [
  'resolveDabs', 'reduceDab', 'applyDab', 'smoothPlan', 'smoothMean', 'smoothDab', 'smoothDabB', 'smoothDabC', 'commitTemp', 'moveApply',
  'vertexNormalsPass', 'normalsTiles', 'maskInvert', 'maskClear', 'maskBlur', 'maskBlurCommit', 'maskSelectCount', 'maskSelect', 'showAll', 'beginRecord', 'saveTiles',
  'swapBlocks', 'restoreBlocks', 'refitTiles', 'refitAll', 'transformApply', 'softTransformApply', 'rbfDeformApply', 'noiseApply', 'measureBounds'
] as const
/** Kernels that append to tile lists: they also bind the indirect args (group 1). */
const LIST_ENTRIES = ['cullDab', 'cullMove', 'cullAll', 'cullTransform', 'collectDirty', 'prepareSwap'] as const
type ComputeEntry = (typeof COMPUTE_ENTRIES)[number] | (typeof LIST_ENTRIES)[number] | 'cullRender'
type Kernels = Record<ComputeEntry, GPUComputePipeline>

/** Workgroup count as (x, y) within WebGPU's per-dimension limit; kernels rebuild the linear id. */
const split = (groups: number): [number, number] => {
  const x = Math.max(1, Math.min(groups, MAX_GROUPS))
  return [x, Math.ceil(groups / x)]
}

export class Engine {
  readonly stats: EngineStats = { gpuSculptMs: 0, gpuRenderMs: 0, dabsLastFrame: 0, latencyAvgMs: 0, latencyP95Ms: 0 }
  hover: Hover = { hit: false, id: -1, pos: [0, 0, 0], normal: [0, 0, 1], px: -1, py: -1 }
  hoverPixel: [number, number] = [-1, -1]
  /** GPU sculpt time of every timed frame that sculpted, with its dab count (the bench clears and reads it). */
  sculptSamples: { ms: number; dabs: number }[] = []

  /** Mesh id of the shown mesh: written to the G-buffer, dabs only land on it. */
  currentId = 0
  /** Surface Noise settings of the shown mesh, read every frame: previewed while on. */
  noise: NoiseSettings | null = null

  private ops: Op[] = []
  private mesh: GpuMesh | null = null
  /** Other meshes drawn beside the shown mesh (not sculpted), with their ids and Surface Noise. */
  private others: { mesh: GpuMesh; id: number; noise: NoiseSettings | null }[] = []
  /** Gizmo drag preview of the shown mesh (affine rows), applied while rendering only. */
  private preview: Float32Array | null = null
  private readonly cache = new Map<object, GpuMesh>()
  private useClock = 0
  private readonly strokeRecords = new WeakMap<StrokeParams, UndoRecord>()
  private width = 0
  private height = 0
  private depth!: GPUTexture
  private gpos!: GPUTexture
  /** Mask Rect / Lasso selection, uploaded per selection (r = 1 inside). */
  private selTex!: GPUTexture
  /** Brush alpha of the latest stroke that had one (1 × 1 until then). */
  private alphaTex: GPUTexture
  private alphaImage: AlphaImage | null = null
  private gnrm!: GPUTexture
  private latencies: number[] = []
  private readbacks: Readback[]
  private historyReadback: Readback
  private timestamp: Timestamps | null = null
  private lastMove: { center: Vec3; radius: number } | null = null
  /** Dabs laid so far in the stroke being encoded (Smooth cycles its stencil reach over them). */
  private strokeDabs = 0

  private readonly cameraUniform: GPUBuffer
  private readonly dabIndex: GPUBuffer
  private readonly dabsIn: GPUBuffer
  /** Centers and weights of an agent's RBF deformation (binding 15). */
  private readonly rbfIn: GPUBuffer
  private readonly dabs: GPUBuffer
  private readonly argsReset: Uint32Array
  private readonly sculptLayout: GPUBindGroupLayout
  private readonly argsLayout: GPUBindGroupLayout
  /** Sculpt kernels compiled for explicit meshes and for grids. */
  private readonly compute: Kernels
  private readonly computeGrid: Kernels
  private readonly cullLayout: GPUBindGroupLayout
  /** Stand-ins for the normals / mask / temp buffers that grids do not have (writable bindings may not alias). */
  private readonly dummies: [GPUBuffer, GPUBuffer, GPUBuffer]
  private readonly meshPipeline: GPURenderPipeline
  private readonly gridPipeline: GPURenderPipeline
  private readonly gridRenderLayout: GPUBindGroupLayout
  private readonly bgPipeline: GPURenderPipeline
  private readonly bgNeutralPipeline: GPURenderPipeline
  private background: RenderOptions['background'] = 'studio'

  static async create(canvas: HTMLCanvasElement): Promise<Engine> {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this Electron build')
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('No WebGPU adapter')
    if (adapter.limits.maxStorageBuffersPerShaderStage < 9) throw new Error('The GPU exposes fewer than 9 storage buffers per stage')
    const features: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : []
    const device = await adapter.requestDevice({
      requiredFeatures: features,
      requiredLimits: {
        // Color + 2× rgba32float G-buffer = 40 bytes/sample (default limit is 32; Apple GPUs allow 128).
        maxColorAttachmentBytesPerSample: adapter.limits.maxColorAttachmentBytesPerSample,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
        // Sculpt kernels bind 9 storage buffers (default limit is 8; Apple adapters expose 10).
        maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage
      }
    })
    device.lost.then((info) => console.error('GPU device lost', info.message))
    return new Engine(canvas, device)
  }

  private readonly context: GPUCanvasContext
  private readonly format: GPUTextureFormat

  private constructor(private readonly canvas: HTMLCanvasElement, readonly device: GPUDevice) {
    this.context = canvas.getContext('webgpu')!
    this.format = navigator.gpu.getPreferredCanvasFormat()
    this.context.configure({ device, format: this.format, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })

    const U = GPUBufferUsage
    this.cameraUniform = device.createBuffer({ size: CAMERA_UNIFORM_SIZE, usage: U.UNIFORM | U.COPY_DST })
    this.dabIndex = device.createBuffer({ size: INDEX_ROWS * DAB_INDEX_STRIDE, usage: U.UNIFORM | U.COPY_DST })
    const indices = new Uint32Array((INDEX_ROWS * DAB_INDEX_STRIDE) / 4)
    for (let i = 0; i < INDEX_ROWS; i++) indices[(i * DAB_INDEX_STRIDE) / 4] = i
    device.queue.writeBuffer(this.dabIndex, 0, indices)
    this.dabsIn = device.createBuffer({ size: MAX_DABS_PER_FRAME * 32, usage: U.UNIFORM | U.COPY_DST })
    this.rbfIn = device.createBuffer({ size: MAX_RBF_CENTERS * 32, usage: U.UNIFORM | U.COPY_DST })
    this.dabs = device.createBuffer({ size: DAB_SLOTS * 64, usage: U.STORAGE })
    this.argsReset = new Uint32Array(SLOT_COUNT * 4)
    for (let s = 0; s < SLOT_COUNT; s++) this.argsReset.set([0, 1, 1, 0], s * 4)
    this.readbacks = [0, 1, 2].map(() => ({
      buffer: device.createBuffer({ size: 512, usage: U.MAP_READ | U.COPY_DST }),
      busy: false
    }))
    this.historyReadback = { buffer: device.createBuffer({ size: HISTORY_READBACK_BYTES, usage: U.MAP_READ | U.COPY_DST }), busy: false }
    if (device.features.has('timestamp-query')) {
      this.timestamp = {
        set: device.createQuerySet({ type: 'timestamp', count: 4 }),
        resolve: device.createBuffer({ size: 32, usage: U.QUERY_RESOLVE | U.COPY_SRC }),
        read: device.createBuffer({ size: 32, usage: U.MAP_READ | U.COPY_DST }),
        busy: false
      }
    }

    const S = GPUShaderStage.COMPUTE
    const storage = (binding: number, readOnly = false): GPUBindGroupLayoutEntry => ({
      binding, visibility: S, buffer: { type: readOnly ? 'read-only-storage' : 'storage' }
    })
    this.sculptLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: S, buffer: { type: 'uniform' } },
        { binding: 1, visibility: S, buffer: { type: 'uniform' } },
        { binding: 2, visibility: S, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
        { binding: 3, visibility: S, buffer: { type: 'uniform' } },
        storage(4), storage(5), storage(6), storage(7), storage(8), storage(9, true), storage(10), storage(11),
        { binding: 12, visibility: S, texture: { sampleType: 'unfilterable-float' } },
        { binding: 13, visibility: S, texture: { sampleType: 'float' } },
        { binding: 14, visibility: S, texture: { sampleType: 'unfilterable-float' } },
        { binding: 15, visibility: S, buffer: { type: 'uniform' } }
      ]
    })
    this.alphaTex = device.createTexture({ size: [1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING })
    this.argsLayout = device.createBindGroupLayout({ entries: [storage(0)] })
    this.cullLayout = device.createBindGroupLayout({ entries: [storage(1), storage(2)] })
    this.dummies = [0, 1, 2].map(() => device.createBuffer({ label: 'dummy', size: 16, usage: U.STORAGE })) as [GPUBuffer, GPUBuffer, GPUBuffer]
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.sculptLayout] })
    const listLayout = device.createPipelineLayout({ bindGroupLayouts: [this.sculptLayout, this.argsLayout] })
    const cullLayout = device.createPipelineLayout({ bindGroupLayouts: [this.sculptLayout, this.cullLayout] })
    const kernels = (grid: boolean): Kernels => {
      const module = device.createShaderModule({ label: grid ? 'sculpt grid' : 'sculpt', code: sculptWgsl(grid) })
      const pipeline = (entryPoint: ComputeEntry, l: GPUPipelineLayout): [ComputeEntry, GPUComputePipeline] =>
        [entryPoint, device.createComputePipeline({ label: entryPoint, layout: l, compute: { module, entryPoint } })]
      return Object.fromEntries([
        ...COMPUTE_ENTRIES.map((e) => pipeline(e, layout)),
        ...LIST_ENTRIES.map((e) => pipeline(e, listLayout)),
        ...(grid ? [pipeline('cullRender', cullLayout)] : [])
      ]) as Kernels
    }
    this.compute = kernels(false)
    this.computeGrid = kernels(true)

    const renderModule = device.createShaderModule({ label: 'render', code: RENDER_WGSL })
    const targets: GPUColorTargetState[] = [{ format: this.format }, { format: 'rgba32float' }, { format: 'rgba32float' }]
    this.meshPipeline = device.createRenderPipeline({
      label: 'mesh',
      layout: 'auto',
      vertex: { module: renderModule, entryPoint: 'vsMesh' },
      fragment: { module: renderModule, entryPoint: 'fsMesh', targets },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
    })
    const gridModule = device.createShaderModule({ label: 'render grid', code: RENDER_GRID_WGSL })
    const V = GPUShaderStage.VERTEX
    this.gridRenderLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: V | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: V | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 4, visibility: V, buffer: { type: 'read-only-storage', hasDynamicOffset: true } },
        { binding: 5, visibility: V, buffer: { type: 'read-only-storage' } }
      ]
    })
    this.gridPipeline = device.createRenderPipeline({
      label: 'grid',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.gridRenderLayout] }),
      vertex: { module: gridModule, entryPoint: 'vsGrid' },
      fragment: { module: gridModule, entryPoint: 'fsMesh', targets },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
    })
    const bg = (entryPoint: string): GPURenderPipeline => device.createRenderPipeline({
      label: 'background',
      layout: 'auto',
      vertex: { module: renderModule, entryPoint: 'vsBg' },
      fragment: { module: renderModule, entryPoint, targets },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' }
    })
    this.bgPipeline = bg('fsBg')
    this.bgNeutralPipeline = bg('fsBgNeutral')
  }

  get vertexCount(): number { return this.mesh?.vertexCount ?? 0 }
  get quadCount(): number { return this.mesh?.quadCount ?? 0 }

  // ---------------------------------------------------------------- mesh

  /**
   * Shows the mesh identified by `key` (a subdivision level). Its GPU buffers, tiles and undo
   * history are reused when it is still cached; positions and mask are always re-uploaded
   * because the CPU copy may have changed meanwhile (level switches move forms between levels).
   */
  setMesh(key: object, mesh: QuadMesh, adj: Adjacency, mask: Float32Array | null): void {
    this.show(this.uploadMesh(key, mesh, adj, mask))
  }

  /** Puts another mesh's explicit level on the GPU without showing it; a cached copy is already current. */
  ensureMesh(key: object, mesh: QuadMesh, adj: Adjacency, mask: Float32Array | null): void {
    const m = this.cache.get(key)
    if (!m || m.vertexCount !== mesh.vertexCount || m.quadCount !== mesh.quadCount) this.uploadMesh(key, mesh, adj, mask)
  }

  private uploadMesh(key: object, mesh: QuadMesh, adj: Adjacency, mask: Float32Array | null): GpuMesh {
    let m = this.cache.get(key)
    if (m && (m.vertexCount !== mesh.vertexCount || m.quadCount !== mesh.quadCount)) {
      this.dropMesh(key)
      m = undefined
    }
    if (!m) {
      m = this.createMesh(key, mesh, adj)
      this.cache.set(key, m)
    }
    const { queue } = this.device
    queue.writeBuffer(m.positions, 0, mesh.positions as GPUAllowSharedBufferSource)
    m.edge = meanEdge(mesh)
    if (mask) queue.writeBuffer(m.mask, 0, mask as GPUAllowSharedBufferSource)
    else {
      const enc = this.device.createCommandEncoder()
      enc.clearBuffer(m.mask)
      queue.submit([enc.finish()])
    }
    m.fullRefresh = true
    return m
  }

  /**
   * Gizmo drag preview: the shown mesh is drawn (and picked) transformed by `rows`, blended by its
   * mask like transformApply, without touching its samples. Null ends it; bake with begin/setTransform.
   */
  setPreview(rows: Float32Array | null): void {
    this.preview = rows
  }

  private show(m: GpuMesh): void {
    if (m !== this.mesh) this.preview = null
    m.lastUsed = ++this.useClock
    this.mesh = m
    this.others = this.others.filter((o) => o.mesh !== m)
    this.ops = []
    this.evict()
  }

  /**
   * The other visible meshes, drawn dimmed beside the shown mesh: their levels (already on the
   * GPU through ensureMesh / ensureGridMesh), mesh ids and Surface Noise.
   */
  setOthers(list: { key: object; id: number; noise: NoiseSettings | null }[]): void {
    this.others = []
    for (const { key, id, noise } of list) {
      const m = this.cache.get(key)
      if (!m || m === this.mesh) continue
      m.lastUsed = ++this.useClock
      this.others.push({ mesh: m, id, noise })
    }
    this.evict()
  }

  /** Frees a cached mesh (deleted level or Tool). Its undo records become invalid. */
  dropMesh(key: object): void {
    const m = this.cache.get(key)
    if (!m) return
    for (const b of m.owned) b.destroy()
    this.cache.delete(key)
    this.others = this.others.filter((o) => o.mesh !== m)
    if (this.mesh === m) {
      this.mesh = null
      this.ops = []
    }
  }

  private evict(): void {
    const drawn = new Set([this.mesh, ...this.others.map((o) => o.mesh)])
    const idle = [...this.cache.values()].filter((m) => !drawn.has(m)).sort((a, b) => a.lastUsed - b.lastUsed)
    let bytes = idle.reduce((s, m) => s + m.bytes, 0)
    for (const m of idle) {
      if (bytes <= CACHE_BUDGET_BYTES) break
      bytes -= m.bytes
      this.dropMesh(m.key)
    }
  }

  private createMesh(key: object, mesh: QuadMesh, adj: Adjacency): GpuMesh {
    const U = GPUBufferUsage
    const { make, owned, bytes } = this.allocator()
    const N = mesh.vertexCount, F = mesh.quadCount
    const tl = buildTiles(mesh)
    const nt = tl.numTiles
    const nb = adj.vertexNeighbors, vf = adj.vertexFaces
    const vfBase = nb.length
    const quadBase = Math.ceil((vfBase + vf.length) / 64) * 64
    const orderBase = quadBase + mesh.quads.length
    const tileAdjBase = orderBase + tl.order.length
    const topo = new Uint32Array(tileAdjBase + tl.adjacency.length)
    topo.set(nb, 0)
    topo.set(vf, vfBase)
    for (let i = 0; i <= N; i++) topo[vfBase + i] += vfBase
    topo.set(mesh.quads, quadBase)
    topo.set(tl.order, orderBase)
    topo.set(tl.adjacency, tileAdjBase)
    for (let i = 0; i <= nt; i++) topo[tileAdjBase + i] += tileAdjBase

    const positions = make(N * 16, U.STORAGE | U.COPY_SRC, 'positions')
    const normals = make(N * 16, U.STORAGE, 'normals')
    const mask = make(N * 4, U.STORAGE | U.COPY_SRC, 'mask')
    const temp = make(N * 16, U.STORAGE, 'temp')
    const topology = make(topo, U.STORAGE, 'topology')
    const drawUniform = make(64 + NOISE_UNIFORM_BYTES, U.UNIFORM, 'draw')
    return this.finishMesh(key, null, { positions, normals, mask, temp, topology, drawUniform }, N, F, nt,
      { vfBase, quadBase, orderBase, tileAdjBase }, make, owned, bytes)
  }

  /** Buffer factory that records what it allocates (owned buffers and their bytes). */
  private allocator(): {
    make: (data: ArrayBufferView | number, usage: number, label: string) => GPUBuffer
    owned: GPUBuffer[]
    bytes: { total: number }
  } {
    const owned: GPUBuffer[] = []
    const bytes = { total: 0 }
    const make = (data: ArrayBufferView | number, usage: number, label: string): GPUBuffer => {
      const size = Math.max(16, Math.ceil((typeof data === 'number' ? data : data.byteLength) / 4) * 4)
      bytes.total += size
      const buffer = this.device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST })
      if (typeof data !== 'number') this.device.queue.writeBuffer(buffer, 0, data as GPUAllowSharedBufferSource)
      owned.push(buffer)
      return buffer
    }
    return { make, owned, bytes }
  }

  /** Tiles, undo arena and bookkeeping shared by explicit and grid meshes. */
  private finishMesh(
    key: object, grid: GridLayout | null,
    b: { positions: GPUBuffer; normals: GPUBuffer; mask: GPUBuffer; temp: GPUBuffer; topology: GPUBuffer; drawUniform: GPUBuffer | null },
    N: number, F: number, nt: number,
    bases: { vfBase: number; quadBase: number; orderBase: number; tileAdjBase: number },
    make: (data: ArrayBufferView | number, usage: number, label: string) => GPUBuffer, owned: GPUBuffer[], bytes: { total: number }
  ): GpuMesh {
    const U = GPUBufferUsage
    // Every stroke saves each tile at most once, so the tile count (+ a margin) always fits one
    // stroke, even a whole-mesh mask op; history depth then grows up to the budget.
    const arenaCap = Math.max(nt + 8192, Math.min(nt * 16, Math.floor(ARENA_BUDGET_BYTES / BLOCK_BYTES)))
    const listBase = TILE_BASE + 12 * nt + arenaCap
    const args = make(this.argsReset, U.STORAGE | U.INDIRECT, 'args')
    return {
      key,
      grid,
      owned,
      vertexCount: N,
      quadCount: F,
      edge: 0,
      numTiles: nt,
      ...b,
      tiles: make((listBase + SLOT_COUNT * nt) * 4, U.STORAGE | U.COPY_SRC, 'tiles'),
      arena: make(arenaCap * BLOCK_BYTES, U.STORAGE, 'undo arena'),
      args,
      ...bases,
      listBase,
      arenaCap,
      bytes: bytes.total,
      serial: 0,
      begun: 0,
      head: 0,
      starts: new Uint32Array(MAX_RECORDS),
      startsCover: 0,
      fullRefresh: true,
      lastUsed: 0,
      sculptBindGroup: null,
      argsBindGroup: this.device.createBindGroup({ layout: this.argsLayout, entries: [{ binding: 0, resource: { buffer: args } }] }),
      renderBindGroup: null,
      uniform: make(BRUSH_UNIFORM_SIZE, U.UNIFORM, 'brush uniform')
    }
  }

  /**
   * Shows grid level `gl` of a Tool (`key`: its level). The mesh sculpts `samples` (vec4: xyz +
   * mask) in place: the level owns that buffer, the engine never frees it. A cached mesh (tiles,
   * undo history) is reused while it still points at the same buffer.
   */
  setGridMesh(key: object, gpu: GridGpu, gl: number, samples: GPUBuffer): void {
    const m = this.gridMesh(key, gpu, gl, samples)
    m.fullRefresh = true
    this.show(m)
  }

  /** Puts another mesh's grid level on the GPU without showing it. */
  ensureGridMesh(key: object, gpu: GridGpu, gl: number, samples: GPUBuffer): void {
    this.gridMesh(key, gpu, gl, samples)
  }

  private gridMesh(key: object, gpu: GridGpu, gl: number, samples: GPUBuffer): GpuMesh {
    let m = this.cache.get(key)
    if (m && (m.grid?.gpu !== gpu || m.grid.gl !== gl || m.positions !== samples)) {
      this.dropMesh(key)
      m = undefined
    }
    if (!m) {
      m = this.createGridMesh(key, gpu, gl, samples)
      this.cache.set(key, m)
    }
    return m
  }

  private createGridMesh(key: object, gpu: GridGpu, gl: number, positions: GPUBuffer): GpuMesh {
    const U = GPUBufferUsage
    const { make, owned, bytes } = this.allocator()
    const S = gridSide(gl), Q = S - 1
    const numGrids = gpu.topo.numGrids
    const wholeGrids = S <= 9
    const G = wholeGrids ? Math.floor(TILE / (S * S)) : 0
    const B = wholeGrids ? 0 : Q / 16
    const T = wholeGrids ? 0 : B * B + 2
    const numTiles = wholeGrids ? Math.ceil(numGrids / G) : numGrids * T
    const renderTiles = wholeGrids ? numTiles : numGrids * B * B
    const lods = wholeGrids ? 1 : LOD_LEVELS

    // One index buffer per LOD shared by every render tile: a 16 × 16 quad block keeping every
    // step-th vertex, or G grids of Q × Q quads (LOD 0 only).
    const indexBuffers: GPUBuffer[] = []
    const indexCounts: number[] = []
    for (let l = 0; l < lods; l++) {
      const indices: number[] = []
      const quad = (a: number, dx: number, dy: number): void => { indices.push(a, a + dx, a + dx + dy, a, a + dx + dy, a + dy) }
      const st = 1 << l
      if (wholeGrids) {
        for (let j = 0; j < G; j++) for (let y = 0; y < Q; y++) for (let x = 0; x < Q; x++) quad(j * S * S + y * S + x, 1, S)
      } else {
        for (let y = 0; y < 16; y += st) for (let x = 0; x < 16; x += st) quad(y * 17 + x, st, 17 * st)
      }
      indexBuffers.push(make(new Uint32Array(indices), U.INDEX, `grid indices LOD ${l}`))
      indexCounts.push(indices.length)
    }
    // Each LOD's visible list starts on a 256-byte boundary (dynamic offset).
    const lodStride = Math.ceil(renderTiles / 64) * 64
    // The tile LODs always sit after LOD_LEVELS lists (the cull kernel writes them there).
    const visible = make((LOD_LEVELS + 1) * lodStride * 4, U.STORAGE | U.COPY_SRC, 'visible tiles')
    const drawArgs = make(lods * 20, U.STORAGE | U.INDIRECT | U.COPY_SRC, 'draw args')
    const renderUniform = make(new Uint32Array([S, B, G, numGrids, lodStride, 0, 0, 0, ...new Array(12 + NOISE_UNIFORM_BYTES / 4).fill(0)]), U.UNIFORM, 'grid render')
    const grid: GridLayout = {
      gpu, gl, S, B, T, G, numGrids, renderTiles, lods, indexBuffers, indexCounts,
      closed: !gpu.topo.boundary.some((b) => b !== 0),
      renderUniform,
      visible,
      lodStride,
      drawArgs,
      cullBindGroup: this.device.createBindGroup({
        layout: this.cullLayout,
        entries: [{ binding: 1, resource: { buffer: drawArgs } }, { binding: 2, resource: { buffer: visible } }]
      }),
      renderBindGroups: []
    }
    const N = numGrids * S * S
    return this.finishMesh(key, grid, { positions, normals: this.dummies[0], mask: this.dummies[1], temp: this.dummies[2], topology: gpu.neighbors, drawUniform: null },
      N, numGrids * Q * Q, numTiles, { vfBase: 0, quadBase: 0, orderBase: 0, tileAdjBase: 0 }, make, owned, bytes)
  }

  /** Async copy of the current positions (for export / level switches). */
  readPositions(): Promise<Float32Array> {
    return this.readBuffer(this.mesh!.positions, this.mesh!.vertexCount * 16)
  }

  readMask(): Promise<Float32Array> {
    return this.readBuffer(this.mesh!.mask, this.mesh!.vertexCount * 4)
  }

  /** What the last rendered frame shows at these device pixels: the surface a dab laid there would land on. */
  async pickPixels(points: [number, number][]): Promise<{ hit: boolean; id: number; pos: Vec3 }[]> {
    const staging = this.device.createBuffer({ size: Math.max(1, points.length) * 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const enc = this.device.createCommandEncoder()
    const inside = points.map(([x, y]) => x >= 0 && y >= 0 && x < this.width && y < this.height)
    points.forEach(([x, y], i) => {
      if (inside[i]) enc.copyTextureToBuffer({ texture: this.gpos, origin: { x: Math.floor(x), y: Math.floor(y) } }, { buffer: staging, offset: i * 256, bytesPerRow: 256 }, { width: 1, height: 1 })
    })
    this.device.queue.submit([enc.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const data = new Float32Array(staging.getMappedRange())
    const out = points.map((_, i) => {
      const o = i * 64
      const hit = inside[i] && data[o + 3] > 0.5
      return { hit, id: hit ? Math.round(data[o + 3] - 1) : -1, pos: [data[o], data[o + 1], data[o + 2]] as Vec3 }
    })
    staging.destroy()
    return out
  }

  private async readBuffer(src: GPUBuffer, size: number): Promise<Float32Array> {
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const enc = this.device.createCommandEncoder()
    enc.copyBufferToBuffer(src, 0, staging, 0, size)
    this.device.queue.submit([enc.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const out = new Float32Array(staging.getMappedRange().slice(0))
    staging.destroy()
    return out
  }

  // ---------------------------------------------------------------- ops (consumed on the next frame)

  private newRecord(): UndoRecord {
    const m = this.mesh!
    return { mesh: m, serial: m.serial++ }
  }

  beginStroke(params: StrokeParams, move?: { center: Vec3; radius: number }): UndoRecord {
    const rec = this.newRecord()
    this.strokeRecords.set(params, rec)
    this.ops.push({ type: 'begin', params, rec, move })
    return rec
  }

  addDabs(params: StrokeParams, dabs: DabSample[]): void {
    if (dabs.length) this.ops.push({ type: 'dabs', params, dabs })
  }

  /** A stamp being dragged: what the stroke did so far is undone and `dab` applied instead; the latest one per frame wins. */
  setStamp(params: StrokeParams, dab: DabSample): void {
    const last = this.ops[this.ops.length - 1]
    if (last?.type === 'stamp' && last.params === params) { last.dab = dab; return }
    this.ops.push({ type: 'stamp', params, dab })
  }

  setMoveDelta(params: StrokeParams, delta: Vec3, time: number): void {
    const last = this.ops[this.ops.length - 1]
    if (last?.type === 'move' && last.params === params) { last.delta = delta; return }
    this.ops.push({ type: 'move', params, delta, time })
  }

  /** Starts a gizmo drag: the tiles not fully masked are saved for undo, then setTransform moves them. */
  beginTransform(params: StrokeParams): UndoRecord {
    const rec = this.newRecord()
    this.strokeRecords.set(params, rec)
    this.ops.push({ type: 'begin', params, rec, transform: true })
    return rec
  }

  /** Gizmo drag: affine transform (3 rows of 4) of the drag-start positions; the latest one per frame wins. */
  setTransform(params: StrokeParams, rows: Float32Array, time: number): void {
    const last = this.ops[this.ops.length - 1]
    if (last?.type === 'transform' && last.params === params) { last.rows = rows; return }
    this.ops.push({ type: 'transform', params, rows, time })
  }

  /** After beginStroke with a move sphere: affine transform (3 rows of 4) of the start positions, faded out toward the sphere's radius like Move. */
  setSoftTransform(params: StrokeParams, rows: Float32Array, time: number): void {
    this.ops.push({ type: 'softTransform', params, rows, time })
  }

  /**
   * After beginStroke with a sphere that holds every center's support: moves the start positions by
   * a sum of Wendland bumps, `centers` holding (x, y, z, radius), (weight x, y, z, 0) per center.
   */
  setRbfDeform(params: StrokeParams, centers: Float32Array, count: number, time: number): void {
    if (count > MAX_RBF_CENTERS) throw new Error(`At most ${MAX_RBF_CENTERS} RBF centers`)
    this.ops.push({ type: 'rbf', params, centers, count, time })
  }

  /** Apply to Mesh, after beginTransform: bakes `noise` into the tiles not fully masked. */
  applyNoise(params: StrokeParams, noise: NoiseSettings): void {
    this.ops.push({ type: 'noise', params, noise })
  }

  /** Bounds of the shown mesh (with freeOnly, of its vertices with mask < 0.5), measured on the next frame. */
  measureBounds(freeOnly: boolean): Promise<Bounds | null> {
    if (!this.mesh) return Promise.resolve(null)
    return new Promise((resolve) => this.ops.push({ type: 'bounds', freeOnly, resolve }))
  }

  maskInvert(): UndoRecord | null { return this.maskOp('maskInvert') }
  maskClear(): UndoRecord | null { return this.maskOp('maskClear') }
  maskBlur(): UndoRecord | null { return this.maskOp('maskBlur') }

  /**
   * Mask Rect / Lasso: `shape` is the selection drawn in white at canvas resolution; the vertices
   * projected inside it get `value` (1 mask, 0 unmask). A selection with no vertex clears the mask.
   */
  maskSelect(shape: OffscreenCanvas, value: number): UndoRecord | null {
    return this.select(shape, SELECT_MASK, value)
  }

  /**
   * Visibility from a Rect / Lasso: Show keeps only the vertices projected
   * inside visible (a selection with no visible vertex inverts the visibility), Hide hides them.
   * Hidden vertices live in the mask channel (see HIDDEN_WGSL), so this is undone like a mask edit.
   */
  visibilitySelect(shape: OffscreenCanvas, mode: typeof SELECT_SHOW | typeof SELECT_HIDE): UndoRecord | null {
    return this.select(shape, mode, 0)
  }

  /** Shows every hidden vertex again. */
  showAll(): UndoRecord | null { return this.maskOp('showAll') }

  private select(shape: OffscreenCanvas, mode: SelectMode, value: number): UndoRecord | null {
    if (!this.mesh) return null
    const rec = this.newRecord()
    this.ops.push({ type: 'maskSelect', rec, shape, value, mode })
    return rec
  }

  private maskOp(type: 'maskInvert' | 'maskClear' | 'maskBlur' | 'showAll'): UndoRecord | null {
    if (!this.mesh) return null
    const rec = this.newRecord()
    this.ops.push({ type, rec })
    return rec
  }

  /** Undo or redo `rec` (the same swap). Callers check isRecordValid first. */
  swapRecord(rec: UndoRecord): void {
    this.ops.push({ type: 'swap', rec })
  }

  /**
   * False when the record can no longer be swapped: its mesh is not on screen or was freed,
   * its history slot was reused, or the arena ring overwrote its blocks (known from the last readback).
   */
  isRecordValid(rec: UndoRecord): boolean {
    const m = rec.mesh
    if (m !== this.mesh || this.cache.get(m.key) !== m) return false
    if (m.serial > rec.serial + MAX_RECORDS) return false
    if (rec.serial < m.startsCover && m.head - m.starts[rec.serial % MAX_RECORDS] > m.arenaCap) return false
    return true
  }

  /** Square crop of the viewport center, read back after the next frame, as a PNG data URL.
   *  With `withLogo` the app logo is pasted in the top-left corner. */
  captureThumbnail(size = 112, withLogo = false): Promise<string> {
    return new Promise((resolve) => this.captures.push({ size, withLogo, resolve }))
  }
  private captures: { size: number; withLogo: boolean; resolve: (url: string) => void }[] = []

  // ---------------------------------------------------------------- frame

  render(camera: Camera, options: RenderOptions): void {
    if (!this.mesh) return
    this.ensureTargets()
    const { device } = this
    const mesh = this.mesh

    const { view, viewProj } = camera.matrices(this.width, this.height)
    const cam = new Float32Array(CAMERA_UNIFORM_SIZE / 4)
    cam.set(viewProj, 0)
    cam.set(view, 16)
    cam.set([...camera.position, 1], 32)
    cam.set([...camera.right, 0], 36)
    cam.set([...camera.up, 0], 40)
    cam.set([...camera.forward, 0], 44)
    cam.set([this.width, this.height, Math.tan(camera.fovY / 2), camera.ortho ? camera.distance : 0], 48)
    cam.set([options.wireframe ? 1 : 0, options.matcap, 0, 0], 52)
    this.background = options.background
    device.queue.writeBuffer(this.cameraUniform, 0, cam)

    this.thinDabs()
    // Take this frame's ops: one stroke's params at a time (at most MAX_DABS_PER_FRAME dabs),
    // or a single swap / mask op (each needs its own record in the brush uniform).
    const frameOps: Op[] = []
    let params: StrokeParams | null = null
    let dabCount = 0
    let moveDelta: Vec3 | null = null
    let xform: Float32Array | null = null
    let bakedNoise: NoiseSettings | null = null
    let inputTime = Infinity
    while (this.ops.length) {
      const op = this.ops[0]
      if ('params' in op) {
        if (params && op.params !== params) break
        if (!params && frameOps.length) break
        params = op.params
      } else if (frameOps.length) break
      if (op.type === 'dabs') {
        const room = MAX_DABS_PER_FRAME - dabCount
        if (room <= 0) break
        if (op.dabs.length > room) {
          frameOps.push({ ...op, dabs: op.dabs.slice(0, room) })
          op.dabs = op.dabs.slice(room)
          dabCount = MAX_DABS_PER_FRAME
          break
        }
        dabCount += op.dabs.length
      }
      if (op.type === 'move') { moveDelta = op.delta; inputTime = Math.min(inputTime, op.time) }
      if (op.type === 'transform' || op.type === 'softTransform') { xform = op.rows; inputTime = Math.min(inputTime, op.time) }
      if (op.type === 'rbf') {
        xform = new Float32Array([op.count])
        inputTime = Math.min(inputTime, op.time)
        this.device.queue.writeBuffer(this.rbfIn, 0, op.centers)
      }
      if (op.type === 'noise') bakedNoise = op.noise
      if (op.type === 'bounds') xform = new Float32Array([op.freeOnly ? 1 : 0])
      if (op.type === 'maskSelect') xform = new Float32Array([op.value, op.mode])
      frameOps.push(op)
      this.ops.shift()
      if (!('params' in op)) break
    }
    const single = frameOps.length && !params ? frameOps[0] : null
    // A swap left over from another mesh (switched since it was queued) is dropped.
    if (single && 'rec' in single && single.rec.mesh !== mesh) frameOps.length = 0
    const rec = params ? this.strokeRecords.get(params) : frameOps.length && single && 'rec' in single ? single.rec : undefined

    const dabList = frameOps.flatMap((op) => (op.type === 'dabs' ? op.dabs : op.type === 'stamp' ? [op.dab] : []))
    for (const d of dabList) inputTime = Math.min(inputTime, d.time)
    const begin = frameOps.find((op) => op.type === 'begin')
    const move = begin?.type === 'begin' ? begin.move : undefined
    // Move and gizmo drags keep their tile list for the whole drag.
    const grab = begin?.type === 'begin' && (!!begin.move || !!begin.transform)
    if (begin) this.strokeDabs = 0
    if (params?.alpha) this.useAlpha(params.alpha)
    this.writeBrushUniform(mesh, params, rec, dabList.length, moveDelta, bakedNoise ?? this.noise, move, xform)
    if (dabList.length) {
      const data = new Float32Array(dabList.length * 8)
      dabList.forEach((d, i) => data.set([d.x, d.y, d.dirX, d.dirY, d.pressure, d.radiusPx, d.spacing, d.baseRadiusPx], i * 8))
      device.queue.writeBuffer(this.dabsIn, 0, data)
    }
    this.stats.dabsLastFrame = dabList.length
    this.strokeDabs += dabList.length

    const enc = device.createCommandEncoder()
    const ts = this.timestamp && !this.timestamp.busy ? this.timestamp : null
    const sculpting = frameOps.length > 0 || mesh.fullRefresh
    let moved = false
    let boundsRequest: Extract<Op, { type: 'bounds' }> | null = null
    let boundsReadback: (() => void) | null = null
    if (sculpting) {
      // Fresh tile lists every frame; the Move list lives for the whole stroke.
      device.queue.writeBuffer(mesh.args, 0, this.argsReset, 0, SLOT_MOVE * 4)
      device.queue.writeBuffer(mesh.args, (SLOT_MOVE + 1) * 16, this.argsReset, (SLOT_MOVE + 1) * 4)
      if (grab) device.queue.writeBuffer(mesh.args, SLOT_MOVE * 16, this.argsReset, 0, 4)
      enc.clearBuffer(mesh.tiles, ACC_BASE * 4, DAB_SLOTS * ACC_STRIDE * 4)
      enc.clearBuffer(mesh.tiles, COUNT_BASE * 4, SLOT_MOVE * 4)
      enc.clearBuffer(mesh.tiles, (COUNT_BASE + SLOT_MOVE + 1) * 4, (SLOT_COUNT - SLOT_MOVE - 1) * 4)
      if (grab) enc.clearBuffer(mesh.tiles, (COUNT_BASE + SLOT_MOVE) * 4, 4)
      enc.clearBuffer(mesh.tiles, (TILE_BASE + 11 * mesh.numTiles) * 4, mesh.numTiles * 4)

      // One compute pass for all sculpt work, timed as a whole.
      const pass = enc.beginComputePass(
        ts ? { timestampWrites: { querySet: ts.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {}
      )
      const k = this.kernels(pass, mesh)
      const vertexGroups = Math.ceil(mesh.vertexCount / 256)
      const tileGroups = Math.ceil(mesh.numTiles / 64)
      if (mesh.fullRefresh) {
        k.run('refitAll', mesh.numTiles)
        if (!mesh.grid) k.run('vertexNormalsPass', vertexGroups)
        mesh.fullRefresh = false
      }
      for (const op of frameOps) {
        switch (op.type) {
          case 'begin':
            k.run('beginRecord', 1)
            if (op.move) {
              k.run('cullMove', tileGroups)
              k.list('saveTiles', SLOT_MOVE)
            } else if (op.transform) {
              k.run('cullTransform', mesh.numTiles)
              k.list('saveTiles', SLOT_MOVE)
            }
            break
          case 'dabs':
            break // all of this frame's dabs are encoded together below
          case 'stamp':
            k.run('prepareSwap', 1)
            k.list('restoreBlocks', SLOT_SWAP)
            moved = true
            break
          case 'move':
            k.list('moveApply', SLOT_MOVE)
            k.list('refitTiles', SLOT_MOVE)
            moved = true
            break
          case 'transform':
            k.list('transformApply', SLOT_MOVE)
            k.list('refitTiles', SLOT_MOVE)
            moved = true
            break
          case 'softTransform':
            k.list('softTransformApply', SLOT_MOVE)
            k.list('refitTiles', SLOT_MOVE)
            moved = true
            break
          case 'rbf':
            k.list('rbfDeformApply', SLOT_MOVE)
            k.list('refitTiles', SLOT_MOVE)
            moved = true
            break
          case 'noise':
            k.list('noiseApply', SLOT_MOVE)
            k.list('refitTiles', SLOT_MOVE)
            moved = true
            break
          case 'bounds':
            k.run('measureBounds', mesh.numTiles)
            boundsRequest = op
            break
          case 'swap':
            k.run('prepareSwap', 1)
            k.list('swapBlocks', SLOT_SWAP)
            moved = true
            break
          case 'maskInvert':
          case 'maskClear':
          case 'showAll':
            k.run('beginRecord', 1)
            k.run('cullAll', tileGroups)
            k.list('saveTiles', SLOT_ALL)
            k.run(op.type, vertexGroups)
            break
          case 'maskBlur': {
            k.run('beginRecord', 1)
            k.run('cullAll', tileGroups)
            k.list('saveTiles', SLOT_ALL)
            // Blur is counted in samples: a finer mesh takes more passes to show it on screen.
            const passes = Math.max(1, Math.ceil(Math.log2(mesh.quadCount / 500)))
            for (let p = 0; p < passes; p++) {
              k.run('maskBlur', vertexGroups, 0)
              if (mesh.grid) k.run('maskBlur', vertexGroups, 1)
              else k.run('maskBlurCommit', vertexGroups)
            }
            // Grids: the stitch below makes the copies of border samples agree again.
            moved = true
            break
          }
          case 'maskSelect': {
            const width = Math.min(op.shape.width, this.width), height = Math.min(op.shape.height, this.height)
            device.queue.copyExternalImageToTexture({ source: op.shape }, { texture: this.selTex }, { width, height })
            k.run('beginRecord', 1)
            k.run('cullAll', tileGroups)
            k.list('saveTiles', SLOT_ALL)
            k.run('maskSelectCount', vertexGroups)
            k.run('maskSelect', vertexGroups)
            break
          }
        }
      }
      if (dabList.length) {
        this.encodeDabs(k, params!, dabList, tileGroups, camera.worldPerPixel(this.height, this.hover.hit ? camera.depthOf(this.hover.pos) : camera.distance))
        if (params!.kind !== BrushKind.Mask) moved = true
      }
      if (moved) {
        k.run('collectDirty', tileGroups)
        k.list('refitTiles', SLOT_REFIT)
        if (!mesh.grid) k.list('normalsTiles', SLOT_NORMALS)
      }
      pass.end()
      if (boundsRequest) boundsReadback = this.encodeBoundsReadback(enc, mesh, boundsRequest)
      // Grids: border samples are duplicated in neighboring grids; make the copies agree again.
      if (moved && mesh.grid) mesh.grid.gpu.encodeStitch(enc, mesh.grid.gl, mesh.positions)
      if (rec) mesh.begun = Math.max(mesh.begun, rec.serial + 1)
    }

    if (mesh.grid) this.encodeGridCull(enc, mesh)
    this.encodeOthers(enc)
    const history = sculpting && rec && !this.historyReadback.busy ? this.historyReadback : null
    if (history) enc.copyBufferToBuffer(mesh.tiles, 0, history.buffer, 0, HISTORY_READBACK_BYTES)
    const colorTexture = this.context.getCurrentTexture()
    this.encodeRender(enc, colorTexture, ts)
    // Skip captures while the viewport is collapsed; they stay queued for a later frame.
    const capture = this.captures.length && Math.min(this.width, this.height) >= 64 ? this.encodeCapture(enc, colorTexture) : null
    const readback = this.encodeHoverReadback(enc)
    if (ts) {
      enc.resolveQuerySet(ts.set, 0, 4, ts.resolve, 0)
      enc.copyBufferToBuffer(ts.resolve, 0, ts.read, 0, 32)
    }
    device.queue.submit([enc.finish()])

    if (history) this.finishHistoryReadback(history, mesh, mesh.begun)
    boundsReadback?.()
    if (readback) this.finishHoverReadback(readback)
    if (capture) void this.finishCapture(capture)
    if (ts) this.finishTimestamps(ts, sculpting && (dabList.length > 0 || moveDelta !== null || (xform !== null && !boundsRequest)), sculpting, dabList.length)
    if (inputTime !== Infinity) {
      void device.queue.onSubmittedWorkDone().then(() => this.recordLatency(performance.now() - inputTime))
    }
  }

  /**
   * A fast stroke with a small brush queues more dabs than one frame takes; deferring the rest
   * grows a backlog that keeps sculpting after the release. Instead the queued dabs of the stroke
   * at the head of the queue are thinned evenly along the path to one frame's worth, the last one
   * kept, with their spacing widened to match (the swept alpha and Polish read it).
   */
  private thinDabs(): void {
    const head = this.ops[0]
    if (!head || !('params' in head)) return
    let end = 0
    let total = 0
    for (; end < this.ops.length; end++) {
      const op = this.ops[end]
      if (!('params' in op) || op.params !== head.params) break
      if (op.type === 'dabs') total += op.dabs.length
    }
    if (total <= MAX_DABS_PER_FRAME) return
    const stroke = this.ops.slice(0, end)
    const all = stroke.flatMap((op) => (op.type === 'dabs' ? op.dabs : []))
    const ratio = all.length / MAX_DABS_PER_FRAME
    const kept = Array.from({ length: MAX_DABS_PER_FRAME }, (_, i) => {
      const d = all[Math.min(all.length, Math.ceil((i + 1) * ratio)) - 1]
      return { ...d, spacing: d.spacing * ratio }
    })
    const firstDabs = stroke.findIndex((op) => op.type === 'dabs')
    const thinned = stroke.flatMap((op, i): Op[] =>
      op.type !== 'dabs' ? [op] : i === firstDabs ? [{ ...op, dabs: kept }] : [])
    this.ops.splice(0, end, ...thinned)
  }

  /** Grid render tiles in the view frustum → visible list and indirect draw args (every frame). */
  private encodeGridCull(enc: GPUCommandEncoder, mesh: GpuMesh): void {
    const grid = mesh.grid!
    this.device.queue.writeBuffer(grid.drawArgs, 0, new Uint32Array(grid.indexCounts.flatMap((n) => [n, 0, 0, 0, 0])))
    const pass = enc.beginComputePass()
    pass.setPipeline(this.computeGrid.cullRender)
    pass.setBindGroup(0, this.getSculptBindGroup(mesh), [0])
    pass.setBindGroup(1, grid.cullBindGroup)
    pass.dispatchWorkgroups(...split(Math.ceil(grid.renderTiles / 64)))
    pass.end()
  }

  /** Dispatch helpers on one pass: `run` with a direct workgroup count, `list` over a tile list. */
  private kernels(pass: GPUComputePassEncoder, m: GpuMesh): {
    run: (entry: ComputeEntry, groups: number, row?: number) => void
    list: (entry: ComputeEntry, slot: number) => void
  } {
    const bg = this.getSculptBindGroup(m)
    const lists = new Set<ComputeEntry>(LIST_ENTRIES)
    const K = m.grid ? this.computeGrid : this.compute
    return {
      run: (entry, groups, row = 0) => {
        pass.setPipeline(K[entry])
        pass.setBindGroup(0, bg, [row * DAB_INDEX_STRIDE])
        if (lists.has(entry)) pass.setBindGroup(1, m.argsBindGroup)
        pass.dispatchWorkgroups(...split(groups))
      },
      list: (entry, slot) => {
        pass.setPipeline(K[entry])
        pass.setBindGroup(0, bg, [slot * DAB_INDEX_STRIDE])
        pass.dispatchWorkgroupsIndirect(m.args, slot * 16)
      }
    }
  }

  /** Copies the bounds accumulators after the frame's sculpt pass; call the result after submit to resolve them. */
  private encodeBoundsReadback(enc: GPUCommandEncoder, mesh: GpuMesh, req: Extract<Op, { type: 'bounds' }>): () => void {
    const staging = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    enc.copyBufferToBuffer(mesh.tiles, ACC_BASE * 4, staging, 0, 28)
    const key = new Uint32Array(1), value = new Float32Array(key.buffer)
    const decode = (k: number): number => {
      key[0] = k & 0x80000000 ? k & 0x7fffffff : ~k
      return value[0]
    }
    return () => void staging.mapAsync(GPUMapMode.READ).then(() => {
      const k = new Uint32Array(staging.getMappedRange().slice(0))
      staging.destroy()
      const count = k[6]
      req.resolve(count ? { max: [decode(k[0]), decode(k[1]), decode(k[2])], min: [-decode(k[3]), -decode(k[4]), -decode(k[5])], count } : { min: [0, 0, 0], max: [0, 0, 0], count })
    })
  }

  /**
   * The other meshes: their layout uniforms, a full refresh (bounds, normals) when they were just
   * put on the GPU, grid culling every frame, and their mesh id for the renderer.
   */
  private encodeOthers(enc: GPUCommandEncoder): void {
    const stale = this.others.filter((o) => o.mesh.fullRefresh)
    for (const { mesh, noise } of this.others) this.writeBrushUniform(mesh, null, undefined, 0, null, noise)
    if (stale.length) {
      const pass = enc.beginComputePass()
      for (const { mesh } of stale) {
        const k = this.kernels(pass, mesh)
        k.run('refitAll', mesh.numTiles)
        if (!mesh.grid) k.run('vertexNormalsPass', Math.ceil(mesh.vertexCount / 256))
        mesh.fullRefresh = false
      }
      pass.end()
    }
    for (const { mesh } of this.others) if (mesh.grid) this.encodeGridCull(enc, mesh)
  }

  private writeBrushUniform(m: GpuMesh, params: StrokeParams | null, rec: UndoRecord | undefined, dabCount: number, moveDelta: Vec3 | null, noise: NoiseSettings | null, move?: { center: Vec3; radius: number }, xform: Float32Array | null = null): void {
    const buf = new ArrayBuffer(BRUSH_UNIFORM_SIZE)
    const u = new Uint32Array(buf)
    const f = new Float32Array(buf)
    const p = params
    u[0] = p?.kind ?? 0
    u[1] = dabCount
    u[2] = p?.sym ? 1 : 0
    u[3] = m.vertexCount
    u[4] = m.grid ? m.grid.numGrids : m.quadCount
    u[5] = m.vfBase
    u[6] = m.quadBase
    u[7] = rec ? rec.serial % MAX_RECORDS : 0
    f[8] = p?.sign ?? 1
    f[9] = p?.intensity ?? 0
    f[10] = p?.falloff ?? 0
    f[11] = p?.calibration.depth ?? 0
    f[12] = p?.calibration.fill ?? 0
    f[13] = p?.calibration.clamp ?? 1
    f[14] = p?.calibration.shape ?? 2
    f[15] = this.currentId
    if (moveDelta) f.set([...moveDelta, 0], 16)
    if (move) f.set([...move.center, move.radius], 20)
    else if (this.lastMove && m === this.mesh) f.set([...this.lastMove.center, this.lastMove.radius], 20)
    if (move) this.lastMove = move
    u[24] = m.numTiles
    u[25] = m.orderBase
    u[26] = m.tileAdjBase
    u[27] = rec ? rec.serial + 1 : 0 // stroke id: tile stamps start at 0
    u[28] = m.arenaCap
    u[29] = m.listBase
    if (m.grid) u.set([m.grid.renderTiles, m.grid.lodStride, m.grid.S, m.grid.B, m.grid.T, m.grid.G, m.grid.closed ? 1 : 0, this.strokeDabs], 30)
    if (xform) f.set(xform, 40)
    if (this.preview && m === this.mesh) {
      u[52] = 1
      f.set(this.preview, 56)
    }
    f[68] = p?.alpha ? 1 : 0
    f[69] = p?.curve ?? 0
    f[70] = p?.stamp ? 1 : 0
    f[71] = p?.calibration.tilt ?? 0
    if (p?.plane) f.set([...p.plane.point, 1, ...p.plane.normal, 0], 72)
    f[79] = p?.calibration.round ?? 0
    f.set(noiseUniform(noise), 80)
    this.device.queue.writeBuffer(m.uniform, 0, buf)
  }

  /**
   * Explicit meshes: Laplacian rounds of one Smooth dab. A round reaches one edge away, so a brush
   * many edges wide needs more of them to melt what is as large as itself; the count grows with
   * (radius / edge)² up to a cap, shared among the dabs of a crowded frame.
   */
  private smoothRounds(mesh: GpuMesh, dab: DabSample, dabs: number, worldPerPx: number): number {
    const across = (dab.radiusPx * worldPerPx) / Math.max(mesh.edge, 1e-9)
    const cap = Math.max(1, Math.floor(SMOOTH_ROUNDS_PER_FRAME / dabs))
    return Math.min(cap, SMOOTH_ROUNDS_MAX, Math.max(1, Math.round(SMOOTH_ROUNDS_GAIN * across * across)))
  }

  private encodeDabs(k: ReturnType<Engine['kernels']>, params: StrokeParams, dabList: DabSample[], tileGroups: number, worldPerPx: number): void {
    const n = dabList.length
    k.run('resolveDabs', Math.ceil(n / 64))
    const smooth = params.kind === BrushKind.Smooth
    const maskPen = params.kind === BrushKind.Mask
    for (let j = 0; j < n; j++) {
      for (const slot of params.sym ? [j, j + n] : [j]) {
        k.run('cullDab', tileGroups, slot)
        k.list('saveTiles', slot)
        if (smooth) {
          if (this.mesh!.grid) {
            k.run('smoothPlan', 1, slot)
            k.list('smoothDab', slot)
            k.list('smoothDabB', slot)
            k.list('smoothDabC', slot)
          } else {
            k.list('smoothMean', slot)
            for (let r = this.smoothRounds(this.mesh!, dabList[j], n * (params.sym ? 2 : 1), worldPerPx); r > 0; r--) {
              k.list('smoothDab', slot)
              k.list('commitTemp', slot)
            }
          }
        } else {
          if (!maskPen) k.list('reduceDab', slot)
          k.list('applyDab', slot)
        }
        // Exact bounds before the next dab culls (normals wait for the end of the frame).
        if (!maskPen) k.list('refitTiles', slot)
      }
    }
  }

  private encodeCapture(enc: GPUCommandEncoder, texture: GPUTexture): { buffer: GPUBuffer; side: number; bytesPerRow: number } {
    const side = Math.min(this.width, this.height)
    const bytesPerRow = Math.ceil((side * 4) / 256) * 256
    const buffer = this.device.createBuffer({ size: bytesPerRow * side, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    enc.copyTextureToBuffer(
      { texture, origin: { x: Math.floor((this.width - side) / 2), y: Math.floor((this.height - side) / 2) } },
      { buffer, bytesPerRow },
      { width: side, height: side }
    )
    return { buffer, side, bytesPerRow }
  }

  private async finishCapture({ buffer, side, bytesPerRow }: { buffer: GPUBuffer; side: number; bytesPerRow: number }): Promise<void> {
    const pending = this.captures.splice(0)
    await buffer.mapAsync(GPUMapMode.READ)
    const src = new Uint8Array(buffer.getMappedRange())
    const img = new ImageData(side, side)
    const bgra = this.format === 'bgra8unorm'
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        const i = y * bytesPerRow + x * 4, o = (y * side + x) * 4
        img.data[o] = src[i + (bgra ? 2 : 0)]
        img.data[o + 1] = src[i + 1]
        img.data[o + 2] = src[i + (bgra ? 0 : 2)]
        img.data[o + 3] = 255
      }
    }
    buffer.unmap()
    buffer.destroy()
    const full = document.createElement('canvas')
    full.width = full.height = side
    full.getContext('2d')!.putImageData(img, 0, 0)
    for (const { size, withLogo, resolve } of pending) {
      const c = document.createElement('canvas')
      c.width = c.height = size
      const ctx = c.getContext('2d')!
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(full, 0, 0, size, size)
      if (withLogo) ctx.drawImage(logo, 8, 8, 48, 48)
      resolve(c.toDataURL('image/png'))
    }
  }

  private encodeRender(enc: GPUCommandEncoder, colorTexture: GPUTexture, ts: Timestamps | null): void {
    const drawn = [{ mesh: this.mesh!, id: this.currentId, active: true, noise: this.noise }, ...this.others.map((o) => ({ ...o, active: false }))]
    for (const d of drawn) this.prepareDraw(d.mesh, d.id, d.active, d.noise)
    const clear = (view: GPUTextureView): GPURenderPassColorAttachment => ({
      view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 }
    })
    const pass = enc.beginRenderPass({
      colorAttachments: [clear(colorTexture.createView()), clear(this.gpos.createView()), clear(this.gnrm.createView())],
      depthStencilAttachment: { view: this.depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      timestampWrites: ts ? { querySet: ts.set, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } : undefined
    })
    pass.setPipeline(this.background === 'neutral' ? this.bgNeutralPipeline : this.bgPipeline)
    pass.draw(3)
    for (const { mesh } of drawn) {
      const grid = mesh.grid
      if (grid) {
        pass.setPipeline(this.gridPipeline)
        for (let l = 0; l < grid.lods; l++) {
          pass.setBindGroup(0, grid.renderBindGroups[0], [l * grid.lodStride * 4])
          pass.setIndexBuffer(grid.indexBuffers[l], 'uint32')
          pass.drawIndexedIndirect(grid.drawArgs, l * 20)
        }
      } else {
        pass.setPipeline(this.meshPipeline)
        pass.setBindGroup(0, mesh.renderBindGroup)
        pass.draw(mesh.quadCount * 6)
      }
    }
    pass.end()
  }

  /** Render bind groups on first use, the mesh id / active flag the fragment shader writes, and the Surface Noise. */
  private prepareDraw(mesh: GpuMesh, id: number, active: boolean, noise: NoiseSettings | null): void {
    const grid = mesh.grid
    if (grid && !grid.renderBindGroups.length) {
      grid.renderBindGroups.push(this.device.createBindGroup({
        layout: this.gridRenderLayout,
        entries: [
          ...[this.cameraUniform, mesh.positions, mesh.topology, grid.renderUniform].map((buffer, binding) => ({ binding, resource: { buffer } })),
          { binding: 4, resource: { buffer: grid.visible, size: grid.lodStride * 4 } },
          { binding: 5, resource: { buffer: grid.visible } }
        ]
      }))
    }
    if (!grid && !mesh.renderBindGroup) {
      mesh.renderBindGroup = this.device.createBindGroup({
        layout: this.meshPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.cameraUniform } },
          { binding: 1, resource: { buffer: mesh.positions } },
          { binding: 2, resource: { buffer: mesh.normals } },
          { binding: 3, resource: { buffer: mesh.mask } },
          { binding: 4, resource: { buffer: mesh.topology, offset: mesh.quadBase * 4, size: mesh.quadCount * 16 } },
          { binding: 5, resource: { buffer: mesh.drawUniform! } }
        ]
      })
    }
    // id, active, preview flag, then the preview rows (grids: from byte 20 of their render uniform).
    const info = new ArrayBuffer(64)
    const preview = active ? this.preview : null
    new Uint32Array(info).set([id, active ? 1 : 0, preview ? 1 : 0])
    if (preview) new Float32Array(info).set(preview, 4)
    const surface = noiseUniform(noise) as GPUAllowSharedBufferSource
    if (grid) {
      this.device.queue.writeBuffer(grid.renderUniform, 20, info, 0, 12)
      this.device.queue.writeBuffer(grid.renderUniform, 32, info, 16, 48)
      this.device.queue.writeBuffer(grid.renderUniform, 80, surface)
    } else {
      this.device.queue.writeBuffer(mesh.drawUniform!, 0, info)
      this.device.queue.writeBuffer(mesh.drawUniform!, 64, surface)
    }
  }

  // ---------------------------------------------------------------- targets, bind groups, readback

  private ensureTargets(): void {
    const w = this.canvas.width, h = this.canvas.height
    if (w === this.width && h === this.height && this.depth) return
    this.width = w
    this.height = h
    this.depth?.destroy()
    this.gpos?.destroy()
    this.gnrm?.destroy()
    this.selTex?.destroy()
    const size = { width: w, height: h }
    this.depth = this.device.createTexture({ size, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT })
    const gUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC
    this.gpos = this.device.createTexture({ size, format: 'rgba32float', usage: gUsage })
    this.gnrm = this.device.createTexture({ size, format: 'rgba32float', usage: gUsage })
    const selUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
    this.selTex = this.device.createTexture({ size, format: 'r8unorm', usage: selUsage })
    for (const m of this.cache.values()) m.sculptBindGroup = null
  }

  /** Uploads a brush alpha unless it is the one already on the GPU. */
  private useAlpha(img: AlphaImage): void {
    if (img === this.alphaImage) return
    const { width, height } = img
    if (this.alphaTex.width !== width || this.alphaTex.height !== height) {
      this.alphaTex.destroy()
      this.alphaTex = this.device.createTexture({ size: [width, height], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST })
      for (const m of this.cache.values()) m.sculptBindGroup = null
    }
    this.device.queue.writeTexture({ texture: this.alphaTex }, img.data as GPUAllowSharedBufferSource, { bytesPerRow: width * 4 }, [width, height])
    this.alphaImage = img
  }

  private getSculptBindGroup(m: GpuMesh): GPUBindGroup {
    if (m.sculptBindGroup) return m.sculptBindGroup
    const buffers: GPUBuffer[] = [
      m.uniform, this.cameraUniform, this.dabIndex, this.dabsIn, this.dabs, m.positions, m.normals, m.mask,
      m.tiles, m.topology, m.temp, m.arena
    ]
    m.sculptBindGroup = this.device.createBindGroup({
      layout: this.sculptLayout,
      entries: [
        ...buffers.map((buffer, binding) => ({
          binding,
          resource: binding === 2 ? { buffer, size: 16 } : { buffer }
        })),
        { binding: 12, resource: this.gpos.createView() },
        { binding: 13, resource: this.selTex.createView() },
        { binding: 14, resource: this.alphaTex.createView() },
        { binding: 15, resource: { buffer: this.rbfIn } }
      ]
    })
    return m.sculptBindGroup
  }

  private finishHistoryReadback(slot: Readback, mesh: GpuMesh, cover: number): void {
    slot.busy = true
    void slot.buffer.mapAsync(GPUMapMode.READ).then(
      () => {
        const data = new Uint32Array(slot.buffer.getMappedRange())
        mesh.head = data[0]
        for (let r = 0; r < MAX_RECORDS; r++) mesh.starts[r] = data[ACC_BASE + DAB_SLOTS * ACC_STRIDE + r * 4]
        mesh.startsCover = cover
        slot.buffer.unmap()
        slot.busy = false
      },
      () => { slot.busy = false }
    )
  }

  private encodeHoverReadback(enc: GPUCommandEncoder): { slot: Readback; px: number; py: number } | null {
    const [px, py] = this.hoverPixel
    if (px < 0 || py < 0 || px >= this.width || py >= this.height) {
      this.hover = { ...this.hover, hit: false, id: -1, px, py }
      return null
    }
    const slot = this.readbacks.find((r) => !r.busy)
    if (!slot) return null
    const x = Math.floor(px), y = Math.floor(py)
    enc.copyTextureToBuffer({ texture: this.gpos, origin: { x, y } }, { buffer: slot.buffer, bytesPerRow: 256 }, { width: 1, height: 1 })
    enc.copyTextureToBuffer({ texture: this.gnrm, origin: { x, y } }, { buffer: slot.buffer, offset: 256, bytesPerRow: 256 }, { width: 1, height: 1 })
    slot.busy = true
    return { slot, px, py }
  }

  private finishHoverReadback({ slot, px, py }: { slot: Readback; px: number; py: number }): void {
    void slot.buffer.mapAsync(GPUMapMode.READ).then(
      () => {
        const data = new Float32Array(slot.buffer.getMappedRange())
        this.hover = {
          hit: data[3] > 0.5,
          id: data[3] > 0.5 ? Math.round(data[3] - 1) : -1,
          pos: [data[0], data[1], data[2]],
          normal: [data[64], data[65], data[66]],
          px,
          py
        }
        slot.buffer.unmap()
        slot.busy = false
      },
      () => { slot.busy = false }
    )
  }

  /** `sculpted`: the frame laid dabs or moved (counted as a sample); `timed`: the compute pass wrote timestamps. */
  private finishTimestamps(ts: Timestamps, sculpted: boolean, timed: boolean, dabs: number): void {
    ts.busy = true
    void ts.read.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigInt64Array(ts.read.getMappedRange())
        if (sculpted && timed) {
          this.stats.gpuSculptMs = Number(t[1] - t[0]) / 1e6
          this.sculptSamples.push({ ms: this.stats.gpuSculptMs, dabs })
        }
        this.stats.gpuRenderMs = Number(t[3] - t[2]) / 1e6
        ts.read.unmap()
        ts.busy = false
      },
      () => { ts.busy = false }
    )
  }

  /** Clears GPU timing and latency history (start of a bench run). */
  resetStats(): void {
    this.sculptSamples = []
    this.latencies = []
  }

  private recordLatency(ms: number): void {
    this.latencies.push(ms)
    if (this.latencies.length > 120) this.latencies.shift()
    const sorted = [...this.latencies].sort((a, b) => a - b)
    this.stats.latencyAvgMs = sorted.reduce((s, v) => s + v, 0) / sorted.length
    this.stats.latencyP95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]
  }
}
