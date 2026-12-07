// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { AGENT_BRUSHES, AGENT_VIEWS, GUIDE_COLORS, MM_PER_UNIT, REFERENCE_PLACEMENTS, type AgentContent, type AgentResult, type AgentView, type GuideColor, type ReferencePlacement } from '../../shared/agentTools'
import { BRUSHES, type BrushKind } from './brushes'
import type { Camera } from './camera'
import type { Bounds, Engine, RenderOptions } from './gpu/engine'
import { cross, dot, normalize, quatFromBasis, type Vec3 } from './math'
import { mirrorX, type QuadMesh } from './mesh'
import type { Reference, ReferenceMark } from './reference'
import { isGridLevel, type Tool, type ToolLibrary } from './tools'
import { solveRbf, type RbfCenter } from './rbf'
import { adjacency, changedRegion, roughness, silhouette, type Targets } from './score'
import { el } from './ui'

/**
 * The tools for LLM agents, in world coordinates converted to mm. Each call runs alone, while the
 * viewport ignores the user's pointer. It waits for a user stroke or a mesh operation to end first.
 */
export interface AgentHost {
  engine: Engine
  camera: Camera
  library: ToolLibrary
  canvas: HTMLCanvasElement
  viewport: HTMLElement
  /** The photo the user laid over the viewport. */
  reference: Reference
  /** The agent changed the reference photo: refreshes the buttons and tells the user. */
  referenceChanged(message: string): void
  /** Replaces the guide lines drawn over the viewport, and shows them. */
  setGuides(guides: Guide[]): void
  /** The look of the viewport, swapped while observing. */
  look: Pick<RenderOptions, 'wireframe' | 'matcap' | 'background'>
  /** The user is dragging (a stroke, the gizmo, the camera). */
  dragging(): boolean
  replaying(): boolean
  hold(on: boolean): void
  /** While on, edits and undo are not written to the session recording (variants being tried). */
  quietRecording(on: boolean): void
  moveRegion(center: Vec3, radius: number, delta: Vec3, sym: boolean): void
  scaleRegion(center: Vec3, radius: number, scale: Vec3, sym: boolean): void
  /** Moves the active mesh by a solved RBF field (rbf.ts): `data` as the GPU buffer, `sphere` holding every center's support. */
  rbfDeform(data: Float32Array, count: number, sphere: { center: Vec3; radius: number }): void
  worldStroke(stroke: { kind: BrushKind; path: Vec3[]; radius: number; strength: number; sign: 1 | -1; sym: boolean; repeat: number; back: Vec3; up: Vec3 }): Promise<{ dabs: number; hits: number; farthest: number }>
  worldHatch(hatch: { kind: BrushKind; passes: { points: Vec3[]; pressure: number[] }[][]; radius: number; strength: number; sign: 1 | -1; sym: boolean; back: Vec3; up: Vec3; probe: Vec3[]; flatten?: { rim: Vec3[]; midline: boolean } }): Promise<{ dabs: number; hits: number; rise: { mean: number; max: number; min: number; samples: number } | null; plane: { point: Vec3; normal: Vec3 } | null }>
  maskOp(op: 'maskInvert' | 'maskClear' | 'maskBlur'): void
  /** The brush selected in the interface. */
  brushInUse(): string
  bakeTransform(rows: Float32Array, time: number): void
  createPrimitive(kind: 'sphere' | 'cylinder', quads: number): QuadMesh
  /** Runs a slow operation with the app's "working" overlay. */
  working<T>(label: string, fn: () => Promise<T> | T): Promise<T>
  subdivide(): Promise<string | null>
  setLevel(level: number): Promise<void>
  undo(): Promise<void>
  nextFrame(): Promise<number>
}

/** A line an agent drew over the viewport, in world units. */
export interface Guide {
  points: Vec3[]
  color: string
  label: string
  /** The label goes at the last point, where the line ends growing, instead of the first. */
  labelAtEnd: boolean
  closed: boolean
  arrow: boolean
}

/** What the Electron preload offers for agents. */
export interface AgentBridge {
  onAgentCall(run: (name: string, args: unknown) => Promise<AgentResult>): void
  onAgentServer(changed: (on: boolean) => void): void
}

/** A problem the agent can fix: reported as a tool error with this text. */
class ToolError extends Error {}

/** Hidden copies kept at most: at high levels each one holds a lot of GPU memory. */
const MAX_CHECKPOINTS = 6

const mm = (units: number): number => Math.round(units * MM_PER_UNIT * 10) / 10
const toMm = (v: Vec3): Vec3 => [mm(v[0]), mm(v[1]), mm(v[2])]

function vec3Arg(value: unknown, name: string): Vec3 | undefined {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.length !== 3 || !value.every((n) => Number.isFinite(n))) {
    throw new ToolError(`${name} must be three numbers [x, y, z] in mm`)
  }
  return [value[0] / MM_PER_UNIT, value[1] / MM_PER_UNIT, value[2] / MM_PER_UNIT]
}

function positiveArg(value: unknown, name: string): number | undefined {
  if (value === undefined) return undefined
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) throw new ToolError(`${name} must be a positive number`)
  return value
}

function required<T>(value: T | undefined, name: string): T {
  if (value === undefined) throw new ToolError(`${name} is required`)
  return value
}

/** Three plain numbers, not converted to mm (scale factors, degrees). */
function numbersArg(value: unknown, name: string): Vec3 | undefined {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.length !== 3 || !value.every((n) => Number.isFinite(n))) throw new ToolError(`${name} must be three numbers [x, y, z]`)
  return [value[0], value[1], value[2]]
}

function scaleArg(value: unknown, name: string): Vec3 | undefined {
  const scale = numbersArg(value, name)
  if (scale?.some((n) => n <= 0)) throw new ToolError(`${name} must have three positive factors: a mirror or a collapse would turn the surface inside out`)
  return scale
}

function idArg(value: unknown, name = 'id'): number {
  if (!Number.isInteger(value)) throw new ToolError(`${name} must be an id from get_scene`)
  return value as number
}

/** Rows of the rotation around X, then Y, then Z. */
function rotationRows(deg: Vec3): [Vec3, Vec3, Vec3] {
  const [a, b, c] = deg.map((d) => (d * Math.PI) / 180)
  const [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)]
  return [
    [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
    [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
    [-sb, cb * sa, cb * ca]
  ]
}

const boundsCenter = (b: Bounds): Vec3 => [(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2]

/** The mesh plus its mirror image across x = 0, as a second shell. */
function mirrored(mesh: QuadMesh): QuadMesh {
  const n = mesh.vertexCount, q = mesh.quadCount * 4
  const image = mirrorX(mesh)
  const positions = new Float32Array(n * 8)
  positions.set(mesh.positions.subarray(0, n * 4))
  positions.set(image.positions, n * 4)
  const quads = new Uint32Array(q * 2)
  quads.set(mesh.quads.subarray(0, q))
  for (let f = 0; f < q; f++) quads[q + f] = image.quads[f] + n
  return { positions, quads, vertexCount: n * 2, quadCount: mesh.quadCount * 2 }
}

function boundsMm(b: Bounds): { min_mm: Vec3; max_mm: Vec3; size_mm: Vec3; center_mm: Vec3 } {
  return { min_mm: toMm(b.min), max_mm: toMm(b.max), size_mm: toMm([b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]]), center_mm: toMm(boundsCenter(b)) }
}

/** Where each view's camera looks from, and which way is up in the image. */
const VIEW_BASIS: Record<AgentView, { back: Vec3; up: Vec3 }> = {
  front: { back: [0, 0, 1], up: [0, 1, 0] },
  back: { back: [0, 0, -1], up: [0, 1, 0] },
  left: { back: [-1, 0, 0], up: [0, 1, 0] },
  right: { back: [1, 0, 0], up: [0, 1, 0] },
  top: { back: [0, 1, 0], up: [0, 0, -1] },
  bottom: { back: [0, -1, 0], up: [0, 0, 1] },
  three_quarter: { back: normalize([1, 0, 1]), up: [0, 1, 0] }
}

/** The world axis an image direction runs along, when it runs along one. */
function axisOf(v: Vec3): { index: number; sign: number; name: string } | null {
  const index = v.findIndex((c) => Math.abs(c) > 0.99)
  if (index < 0) return null
  const sign = Math.sign(v[index])
  return { index, sign, name: `${sign > 0 ? '+' : '-'}${'XYZ'[index]}` }
}

const GRID_STEPS_MM = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]

/** Paints the millimetre grid over a view. Lines carry world coordinates; along a diagonal image axis, the offset from the center. */
async function annotate(dataUrl: string, view: AgentView, right: Vec3, up: Vec3, center: Vec3, extentMm: number, overlay?: (g: CanvasRenderingContext2D, toPx: (p: Vec3) => [number, number]) => void): Promise<string> {
  const img = new Image()
  img.src = dataUrl
  await img.decode()
  const size = img.width
  const c = document.createElement('canvas')
  c.width = c.height = size
  const g = c.getContext('2d')!
  g.drawImage(img, 0, 0)
  const step = GRID_STEPS_MM.find((s) => extentMm / s <= 8) ?? 10000
  const pxPerMm = size / extentMm
  const font = Math.max(11, Math.round(size / 42))
  g.font = `${font}px Menlo, monospace`
  g.lineWidth = 1

  const label = (text: string, x: number, y: number): void => {
    g.lineWidth = 3
    g.strokeStyle = 'rgba(0,0,0,0.75)'
    g.strokeText(text, x, y)
    g.fillStyle = '#ffe9a8'
    g.fillText(text, x, y)
    g.lineWidth = 1
  }
  const lines = (dir: Vec3, horizontal: boolean): void => {
    const axis = axisOf(dir)
    // The world (or offset) coordinate of the image center along this direction.
    const mid = axis ? center[axis.index] * MM_PER_UNIT * axis.sign : 0
    const half = extentMm / 2
    for (let k = Math.ceil((mid - half) / step); k * step <= mid + half; k++) {
      const value = k * step
      const offset = (value - mid) * pxPerMm
      const pos = horizontal ? size / 2 - offset : size / 2 + offset
      g.strokeStyle = value === 0 ? 'rgba(255,233,168,0.65)' : 'rgba(255,233,168,0.22)'
      g.beginPath()
      if (horizontal) { g.moveTo(0, pos + 0.5); g.lineTo(size, pos + 0.5) } else { g.moveTo(pos + 0.5, 0); g.lineTo(pos + 0.5, size) }
      g.stroke()
      const shown = axis ? value * axis.sign : value
      if (horizontal) { if (pos > font * 2.5) label(String(shown), 4, pos - 3) } // not under the title
      else label(String(shown), pos + 3, size - 5)
    }
  }
  lines(right, false)
  lines(up, true)
  if (overlay) {
    const pxPerUnit = pxPerMm * MM_PER_UNIT
    overlay(g, (p) => {
      const d: Vec3 = [p[0] - center[0], p[1] - center[1], p[2] - center[2]]
      return [size / 2 + dot(d, right) * pxPerUnit, size / 2 - dot(d, up) * pxPerUnit]
    })
  }
  const name = (v: Vec3): string => axisOf(v)?.name ?? 'diagonal'
  label(`${view}  right:${name(right)}  up:${name(up)}  grid:${step} mm`, 4, font + 3)
  return c.toDataURL('image/png')
}

/** Corners reported by measure_sections: where a section's outline turns this much within CORNER_ARC_MM. */
const CORNER_TURN_DEG = 25
const CORNER_ARC_MM = 12

/**
 * How each cut is walked to find its corners: the outline in 2D (a, b), around a center, from angle 0
 * at `start` to 180 degrees over the kept half (`keep`: which of a, b stays at or above the center).
 * Vertical cuts: the front, top to bottom. Horizontal and frontal cuts: the +X side, front to back
 * or top to bottom. `facing` gives where the surface faces as an angle from `zero` toward `ninety`.
 */
const CORNER_WALK = [
  { a: 1, b: 2, keep: 1, start: [1, 0], zero: [0, 1], ninety: [1, 0], note: 'degrees from +Z toward +Y: 0 faces front, 90 up, -90 down', along: 'the front, top to bottom' },
  { a: 0, b: 2, keep: 0, start: [0, 1], zero: [0, 1], ninety: [1, 0], note: 'degrees from +Z toward +X: 0 faces front, 90 the side, 180 back', along: 'the +X side, front to back' },
  { a: 0, b: 1, keep: 0, start: [0, 1], zero: [1, 0], ninety: [0, 1], note: 'degrees from +X toward +Y: 0 faces the side, 90 up, -90 down', along: 'the +X side, top to bottom' }
] as const

interface SectionCorner { at: [number, number]; turn: number; convex: boolean; facing: [number, number] }

/** The corners of one cut, from its crossing points (a, b, in mm): the outer outline, walked as CORNER_WALK says. */
function sectionCorners(points: [number, number][], walk: (typeof CORNER_WALK)[number]): SectionCorner[] {
  if (points.length < 20) return []
  const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity]
  for (const p of points) for (let k = 0; k < 2; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]) }
  // The center sits on the symmetry plane (a = 0) for the halved cuts, in the middle otherwise.
  const center = walk.keep === 0 ? [0, (lo[1] + hi[1]) / 2] : [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
  const start = walk.start, perp = walk.keep === 0 ? [1, 0] : [0, 1]
  // The outer outline: the farthest crossing in each direction from the center.
  const BINS = 240
  const best: ([number, number] | null)[] = new Array(BINS).fill(null)
  const far = new Array<number>(BINS).fill(-1)
  for (const p of points) {
    const d = [p[0] - center[0], p[1] - center[1]]
    const ang = Math.atan2(d[0] * perp[0] + d[1] * perp[1], d[0] * start[0] + d[1] * start[1])
    if (ang < 0) continue
    const k = Math.min(BINS - 1, Math.floor((ang / Math.PI) * BINS))
    const r = Math.hypot(d[0], d[1])
    if (r > far[k]) { far[k] = r; best[k] = p }
  }
  const C = best.filter((p): p is [number, number] => p !== null)
  if (C.length < 20) return []
  const L = [0]
  for (let i = 1; i < C.length; i++) L.push(L[i - 1] + Math.hypot(C[i][0] - C[i - 1][0], C[i][1] - C[i - 1][1]))
  const at = (len: number): number => { let k = 0; while (k < L.length - 1 && L[k] < len) k++; return k }
  const turn = C.map((_, i) => {
    if (L[i] < CORNER_ARC_MM || L[i] > L[L.length - 1] - CORNER_ARC_MM) return 0
    const a = at(L[i] - CORNER_ARC_MM), b = at(L[i] + CORNER_ARC_MM)
    if (a >= i || b <= i) return 0
    const d1 = [C[i][0] - C[a][0], C[i][1] - C[a][1]], d2 = [C[b][0] - C[i][0], C[b][1] - C[i][1]]
    return (Math.atan2(d1[0] * d2[1] - d1[1] * d2[0], d1[0] * d2[0] + d1[1] * d2[1]) * 180) / Math.PI
  })
  // A circle walked the same way turns with this sign: so do ridges, hollows the other way.
  const circle = Math.sign(start[0] * perp[1] - start[1] * perp[0]) || 1
  const facing = (i0: number, i1: number): number => {
    let n = [C[i1][1] - C[i0][1], -(C[i1][0] - C[i0][0])]
    const mid = [(C[i0][0] + C[i1][0]) / 2 - center[0], (C[i0][1] + C[i1][1]) / 2 - center[1]]
    if (n[0] * mid[0] + n[1] * mid[1] < 0) n = [-n[0], -n[1]]
    return Math.round((Math.atan2(n[0] * walk.ninety[0] + n[1] * walk.ninety[1], n[0] * walk.zero[0] + n[1] * walk.zero[1]) * 180) / Math.PI)
  }
  const out: SectionCorner[] = []
  for (let i = 1; i < C.length - 1; i++) {
    const t = Math.abs(turn[i])
    if (t < CORNER_TURN_DEG) continue
    // The sharpest within half the arc along the outline (not a count of points: they thin out under an overhang).
    let peak = true
    for (let j = i - 1; j >= 0 && L[i] - L[j] <= CORNER_ARC_MM / 2; j--) if (Math.abs(turn[j]) >= t) peak = false
    for (let j = i + 1; j < C.length && L[j] - L[i] <= CORNER_ARC_MM / 2; j++) if (Math.abs(turn[j]) > t) peak = false
    if (!peak) continue
    out.push({ at: C[i], turn: Math.round(t), convex: Math.sign(turn[i]) === circle, facing: [facing(at(L[i] - CORNER_ARC_MM), i), facing(i, at(L[i] + CORNER_ARC_MM))] })
  }
  return out
}

export function bindAgent(host: AgentHost, bridge: AgentBridge): void {
  const { engine, camera, library, canvas } = host

  // ---------------------------------------------------------------- what the agent owns

  /** Hidden states to come back to. `keep`: a mesh replaced by a restore, possibly the user's, never dropped. */
  const checkpoints = new Map<Tool, { of: number; label: string; keep: boolean }>()
  /** Meshes the agent made: the only ones it may delete. */
  const created = new Set<Tool>()
  /** The guides last drawn with set_guides, also drawn on observe's images. */
  let guidesDrawn: Guide[] = []
  const sculptable = (): Tool[] => library.tools.filter((t) => !checkpoints.has(t))
  /** New Scene and the user's own deletions free meshes: forget them here too. */
  const forgetRemoved = (): void => {
    for (const t of checkpoints.keys()) if (!library.tools.includes(t)) checkpoints.delete(t)
    for (const t of created) if (!library.tools.includes(t)) created.delete(t)
  }

  const toolById = (id: number): Tool => {
    const tool = library.tools.find((t) => t.id === id)
    if (!tool) throw new ToolError(`No mesh with id ${id}: call get_scene`)
    return tool
  }
  const meshById = (id: number): Tool => {
    const tool = toolById(id)
    if (checkpoints.has(tool)) throw new ToolError(`${id} is a checkpoint, not a mesh: use restore_checkpoint`)
    return tool
  }

  const makeCheckpoint = async (tool: Tool, label: string): Promise<Tool> => {
    const back = library.current
    await library.duplicate(tool)
    const copy = library.current!
    library.rename(copy, `${tool.name} [${label}]`)
    library.setVisible(copy, false)
    // Last in the list, so the user's Merge Down never picks it up.
    library.tools.splice(library.tools.indexOf(copy), 1)
    library.tools.push(copy)
    if (back) await library.select(back)
    checkpoints.set(copy, { of: tool.id, label, keep: false })
    const droppable = [...checkpoints].filter(([, c]) => !c.keep).map(([t]) => t)
    for (const old of droppable.slice(0, Math.max(0, droppable.length - MAX_CHECKPOINTS))) {
      checkpoints.delete(old)
      await library.remove(old)
    }
    return copy
  }

  // ---------------------------------------------------------------- measuring

  /** Bounding box of any mesh's shown level (grid levels: from a sampling of the surface). */
  const boundsOf = async (tool: Tool): Promise<Bounds> => {
    if (tool === library.current) return activeBounds()
    const { positions, stride } = await library.surface(tool, 1)
    const min: Vec3 = [Infinity, Infinity, Infinity], max: Vec3 = [-Infinity, -Infinity, -Infinity]
    for (let i = 0; i < positions.length; i += stride) {
      for (let a = 0; a < 3; a++) {
        if (positions[i + a] < min[a]) min[a] = positions[i + a]
        if (positions[i + a] > max[a]) max[a] = positions[i + a]
      }
    }
    return { min, max, count: positions.length / stride }
  }

  /** Union of the visible meshes. */
  const sceneBounds = async (): Promise<Bounds> => {
    let all = await activeBounds()
    for (const t of sculptable()) {
      if (t === library.current || !t.visible) continue
      const b = await boundsOf(t)
      all = { min: [0, 1, 2].map((a) => Math.min(all.min[a], b.min[a])) as Vec3, max: [0, 1, 2].map((a) => Math.max(all.max[a], b.max[a])) as Vec3, count: all.count + b.count }
    }
    return all
  }

  const activeBounds = async (): Promise<Bounds> => {
    const b = await engine.measureBounds(false)
    if (!b?.count) throw new ToolError('The active mesh has no vertices')
    return b
  }

  const getScene = async (): Promise<AgentContent[]> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const describe = (t: Tool): Record<string, unknown> => ({
      id: t.id,
      name: t.name,
      level: t.active + 1,
      levels: t.levels.length,
      quads: library.quadCount(t, t.active),
      vertices: library.vertexCount(t, t.active)
    })
    const meshes = []
    for (const t of sculptable()) {
      meshes.push({ ...describe(t), active: t === current, visible: t === current || t.visible, deletable: created.has(t), bounds: boundsMm(await boundsOf(t)) })
    }
    const scene = {
      units: 'mm',
      axes: { x: "the viewer's right in the front view", y: 'up', z: 'toward the viewer in the front view' },
      symmetry_plane: 'x = 0',
      active_mesh: current.id,
      meshes,
      checkpoints: [...checkpoints].map(([t, c]) => ({ ...describe(t), saved_from: c.of, label: c.label })),
      undo_steps: current.history.length,
      user_brush: host.brushInUse()
    }
    return [{ type: 'text', text: JSON.stringify(scene) }]
  }

  const observe = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const views = (args['views'] ?? ['front', 'right', 'three_quarter', 'top']) as AgentView[]
    if (!Array.isArray(views) || !views.length || views.length > 4 || !views.every((v) => AGENT_VIEWS.includes(v))) {
      throw new ToolError(`views must list 1 to 4 of: ${AGENT_VIEWS.join(', ')}`)
    }
    const size = Math.round(Math.min(1024, Math.max(256, positiveArg(args['size'], 'size') ?? 512)))
    const bounds = await sceneBounds()
    const center = vec3Arg(args['center_mm'], 'center_mm') ?? boundsCenter(bounds)
    // Same scale in every view, wide enough for the diagonal of the three-quarter view.
    const fit = Math.max(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], bounds.max[2] - bounds.min[2]) * 1.45
    const extent = Math.max((positiveArg(args['extent_mm'], 'extent_mm') ?? fit * MM_PER_UNIT) / MM_PER_UNIT, 0.01)
    if (args['guides'] !== undefined && typeof args['guides'] !== 'boolean') throw new ToolError('guides must be true or false')
    const guides = args['guides'] === false ? [] : guidesDrawn
    /** The guides over a view, as the user sees them: on top of the sculpt, not hidden behind it. */
    const drawGuides = guides.length ? (g: CanvasRenderingContext2D, toPx: (p: Vec3) => [number, number]): void => {
      g.lineWidth = 2
      for (const guide of guides) {
        const px = guide.points.map(toPx)
        g.strokeStyle = g.fillStyle = guide.color
        g.beginPath()
        if (px.length === 1) {
          g.arc(px[0][0], px[0][1], 4, 0, Math.PI * 2)
          g.fill()
        } else {
          px.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)))
          if (guide.closed) g.closePath()
          g.stroke()
        }
        if (guide.arrow && px.length >= 2) {
          const [x1, y1] = px[px.length - 1], [x0, y0] = px[px.length - 2]
          const a = Math.atan2(y1 - y0, x1 - x0)
          g.beginPath()
          g.moveTo(x1, y1)
          g.lineTo(x1 - 10 * Math.cos(a - 0.4), y1 - 10 * Math.sin(a - 0.4))
          g.lineTo(x1 - 10 * Math.cos(a + 0.4), y1 - 10 * Math.sin(a + 0.4))
          g.closePath()
          g.fill()
        }
        if (guide.label) {
          const [lx, ly] = px[guide.labelAtEnd ? px.length - 1 : 0]
          g.lineWidth = 3
          g.strokeStyle = 'rgba(0,0,0,0.75)'
          g.strokeText(guide.label, lx + 4, ly - 4)
          g.fillText(guide.label, lx + 4, ly - 4)
          g.lineWidth = 2
        }
      }
    } : undefined

    const shot = camera.snapshot()
    const look = { ...host.look }
    const out: AgentContent[] = []
    try {
      Object.assign(host.look, { wireframe: false, matcap: 0, background: 'neutral' })
      camera.ortho = true
      camera.target = center
      for (const view of views) {
        const { back, up } = VIEW_BASIS[view]
        const right = cross(up, back)
        camera.orientation = quatFromBasis(right, up, back)
        // The capture is a centered square of the shorter canvas side: fit `extent` to it.
        const side = Math.min(canvas.width, canvas.height)
        camera.distance = (extent * canvas.height) / (side * 2 * Math.tan(camera.fovY / 2))
        const png = await annotate(await engine.captureThumbnail(size), view, right, up, center, extent * MM_PER_UNIT, drawGuides)
        out.push({ type: 'text', text: JSON.stringify({ view, mm_per_pixel: Math.round((extent * MM_PER_UNIT * 100) / size) / 100, image_center_mm: toMm(center), guides_drawn: guides.length || undefined }) })
        out.push({ type: 'image', data: png.slice(png.indexOf(',') + 1), mimeType: 'image/png' })
      }
    } finally {
      Object.assign(host.look, look)
      camera.restore(shot)
    }
    return out
  }

  const setGuides = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const list = args['guides']
    if (!Array.isArray(list) || list.length > 60) throw new ToolError('guides must be a list of at most 60 guides')
    const guides = list.map((raw: unknown, i): Guide => {
      const g = (raw ?? {}) as Record<string, unknown>
      const points = g['points_mm']
      if (!Array.isArray(points) || points.length < 1 || points.length > 2000) throw new ToolError(`guides[${i}].points_mm must list 1 to 2000 points`)
      const color = (g['color'] ?? 'red') as GuideColor
      if (!(color in GUIDE_COLORS)) throw new ToolError(`guides[${i}].color must be one of: ${Object.keys(GUIDE_COLORS).join(', ')}`)
      return {
        points: points.map((p, j) => vec3Arg(p, `guides[${i}].points_mm[${j}]`)!),
        color: GUIDE_COLORS[color],
        label: typeof g['label'] === 'string' ? g['label'].slice(0, 40) : '',
        labelAtEnd: g['label_at_end'] === true,
        closed: g['closed'] === true,
        arrow: g['arrow'] === true
      }
    })
    host.setGuides(guides)
    guidesDrawn = guides
    return [{ type: 'text', text: JSON.stringify({ guides: guides.length, points: guides.reduce((n, g) => n + g.points.length, 0), note: guides.length ? 'Shown over the viewport; the user can hide them with the Guides button.' : 'Guides removed.' }) }]
  }

  const setReferenceMarks = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const { reference } = host
    if (!reference.loaded) throw new ToolError('There is no reference photo: the user drops one on the viewport, or set_reference loads one.')
    const list = args['marks']
    if (!Array.isArray(list) || list.length > 60) throw new ToolError('marks must be a list of at most 60 marks')
    const { naturalWidth: pw, naturalHeight: ph } = reference.img
    let kx = 1, ky = 1
    if (args['image_px'] !== undefined) {
      const s = args['image_px']
      if (!Array.isArray(s) || s.length !== 2 || !s.every((v) => typeof v === 'number' && v > 0)) throw new ToolError('image_px must be [width, height], both above 0')
      kx = pw / s[0]
      ky = ph / s[1]
    }
    const marks = list.map((raw: unknown, i): ReferenceMark => {
      const m = (raw ?? {}) as Record<string, unknown>
      const points = m['points_px']
      if (!Array.isArray(points) || points.length < 1 || points.length > 500) throw new ToolError(`marks[${i}].points_px must list 1 to 500 points`)
      const color = (m['color'] ?? 'red') as GuideColor
      if (!(color in GUIDE_COLORS)) throw new ToolError(`marks[${i}].color must be one of: ${Object.keys(GUIDE_COLORS).join(', ')}`)
      return {
        points: points.map((p, j): [number, number] => {
          if (!Array.isArray(p) || p.length !== 2 || !p.every((v) => typeof v === 'number' && Number.isFinite(v))) throw new ToolError(`marks[${i}].points_px[${j}] must be [x, y]`)
          return [p[0] * kx, p[1] * ky]
        }),
        color: GUIDE_COLORS[color],
        label: typeof m['label'] === 'string' ? m['label'].slice(0, 40) : ''
      }
    })
    reference.marks = marks
    host.referenceChanged(marks.length ? 'Marks drawn on the reference by the agent' : 'Marks on the reference removed by the agent')
    const note = !marks.length ? 'Marks removed.' : !reference.shown ? 'The photo is hidden: the marks show when the user shows it.' : 'Drawn on the photo; the user can hide them with the Guides button.'
    return [{ type: 'text', text: JSON.stringify({ marks: marks.length, photo_px: [pw, ph], note }) }]
  }

  const setReference = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const { reference } = host
    const image = args['image'] as { data: string; mimeType: string; name: string } | undefined
    const placement = (args['placement'] ?? 'default') as ReferencePlacement
    if (!REFERENCE_PLACEMENTS.includes(placement)) throw new ToolError(`placement must be one of: ${REFERENCE_PLACEMENTS.join(', ')}`)
    const opacity = args['opacity']
    if (opacity !== undefined && (typeof opacity !== 'number' || !(opacity >= 0 && opacity <= 1))) throw new ToolError('opacity must be a number from 0 to 1')
    for (const flag of ['shown', 'locked', 'restore_previous', 'clear']) {
      if (args[flag] !== undefined && typeof args[flag] !== 'boolean') throw new ToolError(`${flag} must be true or false`)
    }
    const others = Object.keys(args).filter((k) => args[k] !== undefined && k !== 'clear')
    if (args['clear'] === true) {
      if (others.length) throw new ToolError(`clear takes nothing else (got ${others.join(', ')})`)
      if (!reference.loaded) return [{ type: 'text', text: JSON.stringify({ cleared: false, note: 'There was no reference photo.' }) }]
      reference.clear()
      host.referenceChanged('Reference removed by the agent')
      return [{ type: 'text', text: JSON.stringify({ cleared: true, note: 'restore_previous brings it back.' }) }]
    }
    if (args['restore_previous'] === true && image) throw new ToolError('restore_previous takes no path')

    let note: string | undefined
    if (image) {
      const bytes = Uint8Array.from(atob(image.data), (c) => c.charCodeAt(0))
      try {
        await reference.replace(new Blob([bytes], { type: image.mimeType }))
      } catch {
        throw new ToolError(`${image.name} could not be read as an image`)
      }
    } else if (args['restore_previous'] === true) {
      if (!(await reference.restorePrevious())) throw new ToolError('There is no earlier photo to restore')
    } else if (!reference.loaded) {
      throw new ToolError('There is no reference photo: give path to load one')
    }
    if (placement === 'center') reference.center()
    else if (placement !== 'default') reference.pin(placement)
    if (typeof opacity === 'number') reference.opacity = opacity
    if (typeof args['shown'] === 'boolean') reference.shown = args['shown']
    if (typeof args['locked'] === 'boolean') reference.locked = args['locked']
    if (reference.shown && reference.opacity <= 0) note = 'opacity is 0: the photo is loaded but cannot be seen'
    reference.layout()
    host.referenceChanged(image ? `Reference set by the agent: ${image.name}` : 'Reference changed by the agent')

    const { img } = reference, { viewport } = host
    const vw = viewport.clientWidth || 1, vh = viewport.clientHeight || 1
    const ih = reference.scale * vh, iw = ih * (img.naturalWidth / (img.naturalHeight || 1))
    const round = (v: number): number => Math.round(v * 1000) / 1000
    return [{
      type: 'text',
      text: JSON.stringify({
        file: image?.name,
        photo_px: [img.naturalWidth, img.naturalHeight],
        placement: reference.corner ?? (reference.x === 0 && reference.y === 0 ? 'center' : 'moved by the user'),
        shown_to_user: reference.shown,
        opacity: round(reference.opacity),
        locked: reference.locked,
        on_screen: {
          note: 'fractions of the viewport width and height, from its top left corner',
          left: round((vw / 2 + reference.x * vh - iw / 2) / vw),
          top: round((vh / 2 + reference.y * vh - ih / 2) / vh),
          width: round(iw / vw),
          height: round(ih / vh)
        },
        note
      })
    }]
  }

  const REFERENCE_IMAGES = ['photo', 'sculpt', 'placed', 'overlay']
  const getReference = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const { reference, viewport } = host
    if (!reference.loaded) throw new ToolError('There is no reference image: the user drops an image file on the viewport to set one.')
    const size = Math.round(Math.min(1024, Math.max(256, positiveArg(args['size'], 'size') ?? 768)))
    const wanted = (args['images'] ?? REFERENCE_IMAGES) as string[]
    if (!Array.isArray(wanted) || !wanted.length || !wanted.every((w) => REFERENCE_IMAGES.includes(w))) {
      throw new ToolError(`images must list some of: ${REFERENCE_IMAGES.join(', ')}`)
    }
    const photo = reference.img
    const sheet = (w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] => {
      const c = document.createElement('canvas')
      c.width = w
      c.height = h
      return [c, c.getContext('2d')!]
    }
    const out: AgentContent[] = []
    /** The marks of set_reference_marks, on a photo drawn at (left, top) with f output pixels per photo pixel. */
    const drawMarks = (g: CanvasRenderingContext2D, left: number, top: number, f: number): void => {
      g.lineWidth = 2
      g.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif'
      for (const m of reference.marks) {
        const pts = m.points.map(([x, y]) => [left + x * f, top + y * f])
        g.strokeStyle = g.fillStyle = m.color
        g.beginPath()
        if (pts.length === 1) g.arc(pts[0][0], pts[0][1], 3, 0, Math.PI * 2)
        else pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)))
        if (pts.length === 1) g.fill()
        else g.stroke()
        if (m.label) g.fillText(m.label, pts[0][0] + 5, pts[0][1] - 4)
      }
    }
    const push = (name: string, c: HTMLCanvasElement, type = 'image/png'): void => {
      const url = c.toDataURL(type, 0.9)
      out.push({ type: 'text', text: JSON.stringify({ image: name }) })
      out.push({ type: 'image', data: url.slice(url.indexOf(',') + 1), mimeType: type })
    }

    // The captured square is the centered square of the shorter viewport side; the photo's place in it, in output pixels.
    const w = viewport.clientWidth, h = viewport.clientHeight
    const side = Math.min(w, h), k = size / side
    const ih = reference.scale * h, iw = ih * (photo.naturalWidth / (photo.naturalHeight || 1))
    const left = (w / 2 + reference.x * h - iw / 2 - (w - side) / 2) * k
    const top = (h / 2 + reference.y * h - ih / 2 - (h - side) / 2) * k
    const back = camera.back
    const mmPerPixel = (camera.worldPerPixel(canvas.height) * Math.min(canvas.width, canvas.height) * MM_PER_UNIT) / size
    const round = (v: number, d = 100): number => Math.round(v * d) / d
    out.push({
      type: 'text',
      text: JSON.stringify({
        photo_px: [photo.naturalWidth, photo.naturalHeight],
        shown_to_user: reference.shown,
        opacity: round(reference.opacity),
        camera: {
          orthographic: camera.ortho,
          yaw_deg: round((Math.atan2(back[0], back[2]) * 180) / Math.PI, 10),
          pitch_deg: round((Math.asin(Math.max(-1, Math.min(1, back[1]))) * 180) / Math.PI, 10),
          note: 'yaw 0 is the front view, +90 looks from +X (the right view); pitch + looks from above'
        },
        view_images: {
          side_px: size,
          mm_per_pixel: round(mmPerPixel),
          mm_note: camera.ortho ? 'the same at every depth' : 'perspective camera: true only at the depth of the camera target',
          photo_rect_px: { left: round(left, 10), top: round(top, 10), width: round(iw * k, 10), height: round(ih * k, 10) },
          photo_px_to_view_px: round((ih * k) / (photo.naturalHeight || 1), 1000)
        }
      })
    })

    if (wanted.includes('photo')) {
      const f = Math.min(1, size / Math.max(photo.naturalWidth, photo.naturalHeight, 1))
      const [c, g] = sheet(Math.max(1, Math.round(photo.naturalWidth * f)), Math.max(1, Math.round(photo.naturalHeight * f)))
      g.drawImage(photo, 0, 0, c.width, c.height)
      drawMarks(g, 0, 0, c.height / (photo.naturalHeight || 1))
      push('photo', c, 'image/jpeg')
    }
    if (wanted.some((v) => v !== 'photo')) {
      const sculpt = new Image()
      sculpt.src = await engine.captureThumbnail(size)
      await sculpt.decode()
      const draw = (name: string, withSculpt: boolean, alpha: number): void => {
        if (!wanted.includes(name)) return
        const [c, g] = sheet(size, size)
        g.fillStyle = '#262626'
        g.fillRect(0, 0, size, size)
        if (withSculpt) g.drawImage(sculpt, 0, 0, size, size)
        g.globalAlpha = alpha
        if (alpha > 0) {
          g.drawImage(photo, left, top, iw * k, ih * k)
          drawMarks(g, left, top, (ih * k) / (photo.naturalHeight || 1))
        }
        push(name, c)
      }
      draw('sculpt', true, 0)
      draw('placed', false, 1)
      draw('overlay', true, 0.5)
    }
    return out
  }

  /**
   * The region of a soft edit. The two sides add up where the sphere and its mirror overlap. On the
   * midline they coincide, so one sphere centered on x = 0 is the symmetric result, at the size asked.
   * Fails when the region holds nothing to change.
   */
  const softRegion = async (args: Record<string, unknown>): Promise<{ center: Vec3; radius: number; sym: boolean; midline: boolean; overlap: boolean; vertices: number | null; before: Bounds; positions: Float32Array | null }> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const asked = required(vec3Arg(args['center_mm'], 'center_mm'), 'center_mm')
    const radius = required(positiveArg(args['radius_mm'], 'radius_mm'), 'radius_mm') / MM_PER_UNIT
    if (args['symmetric'] !== undefined && typeof args['symmetric'] !== 'boolean') throw new ToolError('symmetric must be true or false')
    const symmetric = args['symmetric'] !== false
    const midline = symmetric && Math.abs(asked[0]) < radius * 0.1
    const center: Vec3 = midline ? [0, asked[1], asked[2]] : asked
    const sym = symmetric && !midline
    const overlap = sym && Math.abs(center[0]) < radius

    const before = await activeBounds() // queued after any earlier edit: the positions read below include it
    const level = library.level
    let vertices: number | null = null
    let positions: Float32Array | null = null
    if (level && !isGridLevel(level)) {
      const pos = await engine.readPositions()
      positions = pos
      const mask = await engine.readMask()
      let nearest = Infinity
      vertices = 0
      for (let i = 0; i < pos.length; i += 4) {
        const dy = pos[i + 1] - center[1], dz = pos[i + 2] - center[2]
        const dx = sym ? Math.abs(pos[i]) - Math.abs(center[0]) : pos[i] - center[0]
        const d = Math.hypot(dx, dy, dz)
        if (d < nearest) nearest = d
        if (d < radius && mask[i / 4] < 1) vertices++
      }
      if (!vertices) {
        throw new ToolError(`No movable vertices in the region; nothing was moved. The nearest vertex is ${mm(nearest)} mm from center_mm (radius_mm is ${mm(radius)}). Use a larger radius, a center closer to the surface, or check the mask.`)
      }
    } else {
      // Grid levels stay on the GPU: only a region outside the bounding box can be told apart here.
      const outside = Math.hypot(...[0, 1, 2].map((a) => {
        const c = sym ? (a === 0 ? Math.abs(center[0]) : center[a]) : center[a]
        return Math.max(before.min[a] - c, 0, c - before.max[a])
      }))
      if (outside >= radius) throw new ToolError(`The region is ${mm(outside)} mm outside the bounding box of the active mesh; nothing was moved. radius_mm is ${mm(radius)}.`)
    }
    return { center, radius, sym, midline, overlap, vertices, before, positions }
  }

  /** Vertices moved by less than this count as unmoved. */
  const MOVED_MIN = 0.1 / MM_PER_UNIT
  const SURFACE_AT_MAX = 2000
  const DEPTH_MAP_MAX = 40_000

  /**
   * What a soft edit really did: how many vertices moved and how far, and how the bounding box
   * changed. A region can hold vertices and still leave the outline as it was (a center off the
   * widest part, a move along the surface): this tells it without an observe.
   */
  const gestureEffect = async (before: Bounds, positions: Float32Array | null): Promise<Record<string, unknown>> => {
    const after = await activeBounds()
    const change: Record<string, unknown> = {}
    'xyz'.split('').forEach((n, a) => {
      const lo = mm(after.min[a] - before.min[a]), hi = mm(after.max[a] - before.max[a])
      if (lo || hi) change[n] = { min_mm: lo, max_mm: hi }
    })
    const out: Record<string, unknown> = { bounds_change_mm: Object.keys(change).length ? change : 'none: the bounding box did not change, so the outline seen from front, side and top kept its extent' }
    if (!positions) {
      out['moved'] = 'not measured at this level: check the result with observe'
      return out
    }
    const now = await engine.readPositions()
    let moved = 0, max = 0, sum = 0
    const sumD: Vec3 = [0, 0, 0]
    for (let i = 0; i < positions.length; i += 4) {
      const d: Vec3 = [now[i] - positions[i], now[i + 1] - positions[i + 1], now[i + 2] - positions[i + 2]]
      const len = Math.hypot(d[0], d[1], d[2])
      if (len < MOVED_MIN) continue
      moved++
      sum += len
      if (len > max) max = len
      for (let a = 0; a < 3; a++) sumD[a] += Math.abs(d[a])
    }
    out['moved'] = moved
      ? { vertices: moved, max_mm: mm(max), mean_mm: mm(sum / moved), mean_abs_mm: toMm([sumD[0] / moved, sumD[1] / moved, sumD[2] / moved]) }
      : { vertices: 0, note: 'Nothing moved by 0.1 mm or more: the change is too small, or masked.' }
    return out
  }

  /** The state after an edit of the active mesh. */
  const edited = async (fields: Record<string, unknown> = {}): Promise<AgentContent[]> => {
    const bounds = boundsMm(await activeBounds())
    return [{ type: 'text', text: JSON.stringify({ ...fields, active_mesh: library.current?.id, active_bounds: bounds, undo_steps: library.current?.history.length }) }]
  }

  const moveRegion = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const askedDelta = required(vec3Arg(args['delta_mm'], 'delta_mm'), 'delta_mm')
    const { center, radius, sym, midline, overlap, vertices, before, positions } = await softRegion(args)
    const delta: Vec3 = midline ? [0, askedDelta[1], askedDelta[2]] : askedDelta
    host.moveRegion(center, radius, delta, sym)
    const fields: Record<string, unknown> = { vertices_in_region: vertices ?? 'not counted at this level', center_mm: toMm(center), delta_mm: toMm(delta), mirrored: sym, ...(await gestureEffect(before, positions)) }
    if (midline && askedDelta[0] !== 0) fields['note'] = 'The region is on the midline and symmetric: it was centered on x = 0 and its X move ignored. Pass symmetric: false to break symmetry.'
    if (overlap) fields['note'] = 'The region overlaps its mirror near x = 0: there the two moves add up, up to twice delta_mm.'
    return edited(fields)
  }

  const scaleRegion = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const scale = required(scaleArg(args['scale'], 'scale'), 'scale')
    const { center, radius, sym, overlap, vertices, before, positions } = await softRegion(args)
    host.scaleRegion(center, radius, scale, sym)
    const fields: Record<string, unknown> = { vertices_in_region: vertices ?? 'not counted at this level', center_mm: toMm(center), scale, mirrored: sym, ...(await gestureEffect(before, positions)) }
    if (overlap) fields['note'] = 'The region overlaps its mirror near x = 0: there the two changes add up. For a form on the midline, center the region on x = 0.'
    return edited(fields)
  }

  /** Default reach of deform, as a multiple of the largest move, and its floor in mm. */
  const DEFORM_REACH_GAIN = 2.5
  const DEFORM_REACH_MIN_MM = 15
  /** Default reach as a multiple of the gap from a handle to its nearest neighbor. */
  const DEFORM_SPACING_GAIN = 3
  /** Handles and pins closer to x = 0 than this share of the reach go on the midline, unmirrored. */
  const DEFORM_MIDLINE = 0.15
  /** Centers closer than this share of the reach would make the solve ill-conditioned. */
  const DEFORM_MIN_GAP = 0.05

  /** Index of the vertex nearest to p, and its distance. */
  const nearestVertex = (pos: Float32Array, stride: number, p: Vec3): { index: number; distance: number } => {
    let index = -1, best = Infinity
    for (let i = 0, v = 0; i < pos.length; i += stride, v++) {
      const d = (pos[i] - p[0]) ** 2 + (pos[i + 1] - p[1]) ** 2 + (pos[i + 2] - p[2]) ** 2
      if (d < best) { best = d; index = v }
    }
    return { index, distance: Math.sqrt(best) }
  }

  /** Faces whose normal turned by more than 90 degrees between two states of the same surface. */
  const foldedFaces = (quads: Uint32Array, a: Float32Array, b: Float32Array, stride: number): number => {
    const normal = (p: Float32Array, q: number): Vec3 => {
      const [i, j, k, l] = [quads[q], quads[q + 1], quads[q + 2], quads[q + 3]].map((v) => v * stride)
      const d1: Vec3 = [p[k] - p[i], p[k + 1] - p[i + 1], p[k + 2] - p[i + 2]]
      const d2: Vec3 = [p[l] - p[j], p[l + 1] - p[j + 1], p[l + 2] - p[j + 2]]
      return cross(d1, d2)
    }
    let folds = 0
    for (let q = 0; q < quads.length; q += 4) {
      const moved = [0, 1, 2, 3].some((c) => {
        const o = quads[q + c] * stride
        return a[o] !== b[o] || a[o + 1] !== b[o + 1] || a[o + 2] !== b[o + 2]
      })
      if (moved && dot(normal(a, q), normal(b, q)) < 0) folds++
    }
    return folds
  }

  const deform = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const rawHandles = args['handles']
    if (!Array.isArray(rawHandles) || !rawHandles.length || rawHandles.length > 48) throw new ToolError('handles must list 1 to 48 handles {from_mm, to_mm}')
    const handles = rawHandles.map((h, i) => {
      if (typeof h !== 'object' || h === null) throw new ToolError(`handles[${i}] must be {from_mm, to_mm}`)
      const o = h as Record<string, unknown>
      return { from: required(vec3Arg(o['from_mm'], `handles[${i}].from_mm`), `handles[${i}].from_mm`), to: required(vec3Arg(o['to_mm'], `handles[${i}].to_mm`), `handles[${i}].to_mm`) }
    })
    const rawPins = args['pins_mm'] ?? []
    if (!Array.isArray(rawPins) || rawPins.length > 96) throw new ToolError('pins_mm must list at most 96 points')
    const pins = rawPins.map((p, i) => required(vec3Arg(p, `pins_mm[${i}]`), `pins_mm[${i}]`))
    if (args['symmetric'] !== undefined && typeof args['symmetric'] !== 'boolean') throw new ToolError('symmetric must be true or false')
    const symmetric = args['symmetric'] !== false
    const largest = Math.max(...handles.map((h) => Math.hypot(h.to[0] - h.from[0], h.to[1] - h.from[1], h.to[2] - h.from[2])))
    if (largest <= 0) throw new ToolError('Every handle has to_mm equal to from_mm: nothing to move')
    // Handles closer together than about a third of the reach move as one form; farther apart, each
    // leaves its own dimple. The default keeps a row of handles smooth.
    const spacing = handles.length < 2 ? 0 : Math.max(...handles.map((h, i) => Math.min(...handles.filter((_, j) => j !== i).map((g) => Math.hypot(g.from[0] - h.from[0], g.from[1] - h.from[1], g.from[2] - h.from[2])))))
    const reach = positiveArg(args['reach_mm'], 'reach_mm') !== undefined
      ? (args['reach_mm'] as number) / MM_PER_UNIT
      : Math.max(DEFORM_REACH_GAIN * largest, DEFORM_SPACING_GAIN * spacing, DEFORM_REACH_MIN_MM / MM_PER_UNIT)

    // Centers: handles then pins, each mirrored across x = 0 unless it lies on the midline.
    const notes: string[] = []
    const centers: RbfCenter[] = []
    let snapped = 0
    // A center that lands on one already there (a pin given on both sides, a mirror) is merged when
    // both ask for the same move; asking two moves at one place is an error.
    const push = (at: Vec3, delta: Vec3): void => {
      const twin = centers.find((c) => Math.hypot(c.at[0] - at[0], c.at[1] - at[1], c.at[2] - at[2]) < DEFORM_MIN_GAP * reach)
      if (!twin) { centers.push({ at, delta }); return }
      if (Math.hypot(twin.delta[0] - delta[0], twin.delta[1] - delta[1], twin.delta[2] - delta[2]) < MOVED_MIN) return
      throw new ToolError(`Two handles or pins (or one and a mirror) closer than ${mm(DEFORM_MIN_GAP * reach)} mm ask for different moves, near [${toMm(at).join(', ')}]: keep them apart by more. Nothing was moved.`)
    }
    const add = (at: Vec3, delta: Vec3): void => {
      if (symmetric && Math.abs(at[0]) < DEFORM_MIDLINE * reach) {
        if (at[0] !== 0 || delta[0] !== 0) snapped++
        push([0, at[1], at[2]], [0, delta[1], delta[2]])
      } else {
        push(at, delta)
        if (symmetric) push([-at[0], at[1], at[2]], [-delta[0], delta[1], delta[2]])
      }
    }
    for (const h of handles) add(h.from, [h.to[0] - h.from[0], h.to[1] - h.from[1], h.to[2] - h.from[2]])
    for (const p of pins) add(p, [0, 0, 0])
    if (snapped) notes.push(`${snapped} handle(s) or pin(s) within ${mm(DEFORM_MIDLINE * reach)} mm of x = 0 were put on the midline, with no X move: pass symmetric: false to keep them off it.`)
    const solution = solveRbf(centers, reach)
    if (!solution) throw new ToolError('The handles and pins could not be solved together (too close to each other for this reach_mm). Spread them out or lower reach_mm. Nothing was moved.')

    const before = await activeBounds()
    const src = await library.surface(current, 500_000)
    const start = src.positions.slice()
    const { stride, quads } = src
    let inReach = 0
    for (let i = 0; i < start.length; i += stride) {
      const p: Vec3 = [start[i], start[i + 1], start[i + 2]]
      if (centers.some(({ at }) => Math.hypot(p[0] - at[0], p[1] - at[1], p[2] - at[2]) < reach)) inReach++
    }
    if (!inReach) throw new ToolError(`No vertex lies within reach_mm (${mm(reach)} mm) of the handles and pins: put from_mm on the surface (surface_at gives points on it). Nothing was moved.`)
    const handleVerts = handles.map((h) => nearestVertex(start, stride, h.from))
    const pinVerts = pins.map((p) => nearestVertex(start, stride, p))
    handleVerts.forEach((v, i) => {
      if (v.distance > reach / 3) notes.push(`handles[${i}].from_mm is ${mm(v.distance)} mm from the surface: the surface there moves much less than asked.`)
    })
    const level = library.level
    const gpuStart = level && !isGridLevel(level) ? await engine.readPositions() : null

    host.rbfDeform(solution.data, solution.count, solution.sphere)
    const effect = await gestureEffect(before, gpuStart)
    const now = (await library.surface(current, 500_000)).positions
    const moveOf = (v: number): Vec3 => [0, 1, 2].map((a) => now[v * stride + a] - start[v * stride + a]) as Vec3
    const folds = foldedFaces(quads, start, now, stride)
    if (spacing > reach / DEFORM_SPACING_GAIN * 1.01) notes.push(`Handles are up to ${mm(spacing)} mm apart with reach_mm ${mm(reach)}: the surface between them can be wavy. Use reach_mm of about ${mm(DEFORM_SPACING_GAIN * spacing)} or more handles.`)
    if (folds) notes.push(`${folds} face(s) turned over: the surface folded. Undo, then use a larger reach_mm, a smaller move, or pins farther from the handles.`)
    const fields: Record<string, unknown> = {
      reach_mm: mm(reach),
      centers: solution.count,
      handles: handles.map((h, i) => ({
        asked_mm: toMm([h.to[0] - h.from[0], h.to[1] - h.from[1], h.to[2] - h.from[2]]),
        moved_mm: toMm(moveOf(handleVerts[i].index)),
        surface_gap_mm: mm(handleVerts[i].distance)
      })),
      ...(pins.length ? { pins_moved_max_mm: mm(Math.max(...pinVerts.map((v) => Math.hypot(...moveOf(v.index))))) } : {}),
      folds,
      ...effect,
      ...(notes.length ? { notes } : {})
    }
    return edited(fields)
  }

  // ---------------------------------------------------------------- targets, score, variants

  /** Default tolerance of the targets: under this a difference is reading error (see reference.py). */
  const TARGET_TOLERANCE_MM = 3
  const TARGET_MAX_ROWS = 200
  /** Variants whose bumpiness grows by more than this share over the region they change are rejected. */
  const ROUGHER_LIMIT = 0.15
  const VARIANT_TOOLS = ['move_region', 'scale_region', 'deform', 'stroke', 'hatch', 'smooth_region'] as const

  let targets: Targets | null = null

  const numberField = (o: Record<string, unknown>, key: string, where: string, optional = false): number | undefined => {
    const v = o[key]
    if (v === undefined && optional) return undefined
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new ToolError(`${where}.${key} must be a number in mm`)
    return v / MM_PER_UNIT
  }
  const rowsArg = (value: unknown, name: string): Record<string, unknown>[] => {
    if (value === undefined) return []
    if (!Array.isArray(value) || value.length > TARGET_MAX_ROWS || !value.every((r) => typeof r === 'object' && r !== null)) throw new ToolError(`${name} must list at most ${TARGET_MAX_ROWS} rows`)
    return value as Record<string, unknown>[]
  }

  const targetsSummary = (t: Targets): Record<string, unknown> => ({
    front_rows: t.front.length, side_rows: t.side.length, top_rows: t.top.length, tolerance_mm: mm(t.tolerance)
  })

  const setTargets = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    if (args['clear'] === true) {
      targets = null
      return [{ type: 'text', text: JSON.stringify({ targets: 'cleared' }) }]
    }
    const front = rowsArg(args['front'], 'front').map((r, i) => {
      const half = numberField(r, 'half_width_mm', `front[${i}]`)!
      if (half <= 0) throw new ToolError(`front[${i}].half_width_mm must be positive`)
      return { y: numberField(r, 'y_mm', `front[${i}]`)!, half }
    })
    const side = rowsArg(args['side'], 'side').map((r, i) => {
      const row = { y: numberField(r, 'y_mm', `side[${i}]`)!, front: numberField(r, 'front_mm', `side[${i}]`, true), back: numberField(r, 'back_mm', `side[${i}]`, true) }
      if (row.front === undefined && row.back === undefined) throw new ToolError(`side[${i}] needs front_mm, back_mm or both`)
      return row
    })
    const top = rowsArg(args['top'], 'top').map((r, i) => {
      const half = numberField(r, 'half_width_mm', `top[${i}]`)!
      if (half <= 0) throw new ToolError(`top[${i}].half_width_mm must be positive`)
      return { z: numberField(r, 'z_mm', `top[${i}]`)!, half }
    })
    if (!front.length && !side.length && !top.length) throw new ToolError('Give rows in front, side or top, or clear: true')
    const tolerance = (positiveArg(args['tolerance_mm'], 'tolerance_mm') ?? TARGET_TOLERANCE_MM) / MM_PER_UNIT
    targets = { front, side, top, tolerance }
    const now = await scoreNow(null)
    return [{ type: 'text', text: JSON.stringify({ targets: targetsSummary(targets), ...now }) }]
  }

  /** The rows furthest from their targets, worst first, each with its view. */
  const worstRows = (sil: ReturnType<typeof silhouette>, worst: number): Record<string, unknown>[] =>
    [...sil.rows.front.map((r) => ({ ...r, view: 'front' })), ...sil.rows.side.map((r) => ({ ...r, view: 'side' })), ...sil.rows.top.map((r) => ({ ...r, view: 'top' }))]
      .sort((a, b) => b.excess - a.excess).slice(0, worst).filter((r) => r.excess > 0).map((r) => ({
        view: r.view, [r.view === 'top' ? 'z_mm' : 'y_mm']: mm(r.at), edge: r.edge, target_mm: mm(r.target),
        sculpt_mm: r.sculpt === null ? 'nothing there' : mm(r.sculpt), diff_mm: r.diff === null ? null : mm(r.diff)
      }))

  /** The score of the active mesh as it is now; `region` limits the roughness to some vertices. */
  const scoreOf = (pos: Float32Array, stride: number, quads: Uint32Array, region: Iterable<number> | null): Record<string, unknown> => {
    const adj = adjacency(quads, pos.length / stride)
    const rough = roughness(pos, stride, adj, region)
    const out: Record<string, unknown> = { roughness_mm: Math.round(rough.rms * MM_PER_UNIT * 1000) / 1000, roughness_p99_mm: Math.round(rough.p99 * MM_PER_UNIT * 1000) / 1000 }
    if (targets) {
      const sil = silhouette(pos, stride, targets)
      out['silhouette_mm'] = Math.round(sil.mean * MM_PER_UNIT * 100) / 100
      out['asymmetry_mm'] = mm(sil.asymmetry)
      out['worst_rows'] = worstRows(sil, 3)
    }
    return out
  }

  const scoreNow = async (region: { center: Vec3; radius: number } | null): Promise<Record<string, unknown>> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const { positions, stride, quads } = await library.surface(current, 500_000)
    let which: number[] | null = null
    if (region) {
      which = []
      for (let v = 0, o = 0; o < positions.length; v++, o += stride) {
        if (Math.hypot(positions[o] - region.center[0], positions[o + 1] - region.center[1], positions[o + 2] - region.center[2]) < region.radius) which.push(v)
      }
      if (!which.length) throw new ToolError('No vertex lies in the region: put center_mm on the surface or use a larger radius_mm')
    }
    return scoreOf(positions, stride, quads, which)
  }

  const score = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const center = vec3Arg(args['center_mm'], 'center_mm')
    const radius = positiveArg(args['radius_mm'], 'radius_mm')
    if ((center === undefined) !== (radius === undefined)) throw new ToolError('Give center_mm and radius_mm together, or neither')
    const fields = await scoreNow(center ? { center, radius: radius! / MM_PER_UNIT } : null)
    if (targets) {
      const { positions, stride } = await library.surface(library.current!, 500_000)
      const sil = silhouette(positions, stride, targets)
      fields['rows'] = {
        front: sil.rows.front.map((r) => [mm(r.at), r.sculpt === null ? null : mm(r.sculpt), mm(r.target)]),
        side: sil.rows.side.map((r) => [mm(r.at), r.edge, r.sculpt === null ? null : mm(r.sculpt), mm(r.target)]),
        top: sil.rows.top.map((r) => [mm(r.at), r.sculpt === null ? null : mm(r.sculpt), mm(r.target)])
      }
      fields['rows_note'] = 'Each row: [y (front, side) or z (top) in mm, the sculpt, the target]; side rows say which edge.'
    } else fields['note'] = 'No targets: only the roughness. set_targets gives the silhouette score.'
    return [{ type: 'text', text: JSON.stringify(fields) }]
  }

  /** The variants tried last, to apply one without trying again while nothing changed. */
  let tried: { mesh: number; history: number; ops: { tool: string; args: Record<string, unknown> }[] } | null = null

  /** Largest move of a vertex between two states of one surface (xyz only: the 4th float is not a coordinate). */
  const largestMove = (a: Float32Array, b: Float32Array, stride: number): number => {
    if (a.length !== b.length) return Infinity
    let worst = 0
    for (let o = 0; o < a.length; o += stride) worst = Math.max(worst, Math.abs(a[o] - b[o]), Math.abs(a[o + 1] - b[o + 1]), Math.abs(a[o + 2] - b[o + 2]))
    return worst
  }
  /** What an undo may leave behind from float rounding. */
  const RESTORE_TOLERANCE = 0.001 / MM_PER_UNIT

  /** Undo, then wait until the GPU has done it: the swap runs on a later frame, and a readback before it sees the old state. */
  const undoSettled = async (): Promise<void> => {
    await host.undo()
    await activeBounds() // queued after the swap: resolves once it has run
  }

  const tryVariants = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const raw = args['variants']
    if (!Array.isArray(raw) || raw.length < 2 || raw.length > 8) throw new ToolError('variants must list 2 to 8 {tool, args}')
    const ops = raw.map((v, i) => {
      if (typeof v !== 'object' || v === null) throw new ToolError(`variants[${i}] must be {tool, args}`)
      const o = v as Record<string, unknown>
      const tool = o['tool'] as string
      if (!VARIANT_TOOLS.includes(tool as (typeof VARIANT_TOOLS)[number])) throw new ToolError(`variants[${i}].tool must be one of: ${VARIANT_TOOLS.join(', ')}`)
      const a = { ...((o['args'] ?? {}) as Record<string, unknown>) }
      if (tool === 'hatch') {
        if (a['preview'] === true) throw new ToolError(`variants[${i}]: hatch with preview changes nothing; leave preview out`)
        if (a['seed'] === undefined) a['seed'] = Math.floor(Math.random() * 1e6) // so applying it later gives the same strokes
      }
      return { tool, args: a }
    })
    const viewArg = args['view']
    if (viewArg !== undefined && !AGENT_VIEWS.includes(viewArg as AgentView)) throw new ToolError(`view must be one of: ${AGENT_VIEWS.join(', ')}`)
    const thumbs = args['thumbnails'] !== false
    const rougherLimit = args['max_rougher_pct'] === undefined ? ROUGHER_LIMIT : (positiveArg(args['max_rougher_pct'], 'max_rougher_pct') as number) / 100

    const base = await library.surface(current, 500_000)
    const start = base.positions.slice()
    const { stride, quads } = base
    const adj = adjacency(quads, start.length / stride)
    const history = current.history.length
    const results: Record<string, unknown>[] = []
    const images: AgentContent[] = []
    host.quietRecording(true)
    try {
      for (let i = 0; i < ops.length; i++) {
        const { tool, args: a } = ops[i]
        let text = ''
        try {
          const out = await tools[tool]({ ...a })
          text = out.find((c) => c.type === 'text')?.type === 'text' ? (out.find((c) => c.type === 'text') as { text: string }).text : ''
        } catch (err) {
          if (current.history.length !== history) await undoSettled()
          results.push({ variant: i, error: (err as Error).message })
          continue
        }
        if (current.history.length !== history + 1) {
          if (current.history.length > history) await undoSettled()
          results.push({ variant: i, error: 'it did not make exactly one undo step: skipped' })
          continue
        }
        const now = (await library.surface(current, 500_000)).positions
        const region = changedRegion(start, now, stride, adj, 0.1 / MM_PER_UNIT)
        const before = roughness(start, stride, adj, region)
        const after = roughness(now, stride, adj, region)
        const folds = foldedFaces(quads, start, now, stride)
        const r: Record<string, unknown> = { variant: i, tool, changed_vertices: region.size, folds, roughness_change_pct: before.rms > 0 ? Math.round((after.rms / before.rms - 1) * 100) : 0 }
        if (targets) {
          const sil = silhouette(now, stride, targets)
          r['silhouette_mm'] = Math.round(sil.mean * MM_PER_UNIT * 100) / 100
          r['worst_rows'] = worstRows(sil, 2)
        }
        const reasons: string[] = []
        if (folds) reasons.push(`${folds} folded faces`)
        if (before.rms > 0 && after.rms > before.rms * (1 + rougherLimit)) reasons.push(`the surface it changes got ${Math.round((after.rms / before.rms - 1) * 100)}% bumpier`)
        if (!region.size) reasons.push('nothing moved')
        if (reasons.length) r['rejected'] = reasons.join('; ')
        try {
          const parsed = JSON.parse(text) as Record<string, unknown>
          for (const k of ['handles', 'notes', 'note', 'pins_moved_max_mm', 'surface_moved_toward_camera_mm']) if (parsed[k] !== undefined) r[k] = parsed[k]
        } catch { /* not JSON */ }
        if (thumbs) {
          let lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity]
          for (const v of region) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], now[v * stride + c]); hi[c] = Math.max(hi[c], now[v * stride + c]) }
          if (!region.size) { lo = [0, 0, 0]; hi = [0, 0, 0] }
          const center = toMm([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
          const extent = Math.max(40, Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * MM_PER_UNIT * 1.6)
          const shot = await observe({ views: [viewArg ?? 'three_quarter'], size: 256, center_mm: center, extent_mm: extent, guides: false })
          const img = shot.find((c) => c.type === 'image')
          if (img) { images.push({ type: 'text', text: `variant ${i}` }, img) }
        }
        await undoSettled()
        const back = (await library.surface(current, 500_000)).positions
        const left = largestMove(start, back, stride)
        if (current.history.length !== history || left > RESTORE_TOLERANCE) {
          throw new ToolError(`After variant ${i} the mesh could not be brought back exactly to where it was (a vertex is ${mm(left)} mm off, undo steps ${current.history.length} instead of ${history}): check it with observe. The variants tried so far: ${JSON.stringify(results)}`)
        }
        results.push(r)
      }
    } finally {
      host.quietRecording(false)
    }
    tried = { mesh: current.id, history, ops }
    const ok = results.filter((r) => !r['error'] && !r['rejected'])
    const key = (r: Record<string, unknown>): number => (targets ? (r['silhouette_mm'] as number) : 0) * 1000 + (r['roughness_change_pct'] as number)
    ok.sort((a, b) => key(a) - key(b))
    const best = ok.length ? (ok[0]['variant'] as number) : null
    const fields: Record<string, unknown> = {
      before: scoreOf(start, stride, quads, null),
      variants: results,
      ranking: ok.map((r) => r['variant']),
      best,
      note: (targets ? 'Ranked by silhouette_mm, then by roughness_change_pct; ' : 'No targets: ranked by roughness_change_pct only; ') + 'rejected variants are left out. Nothing was kept: apply_variant applies one.'
    }
    if (args['apply_best'] === true && best !== null) {
      const applied = await applyVariant({ variant: best })
      return [{ type: 'text', text: JSON.stringify({ ...fields, applied: best }) }, ...images, ...applied.filter((c) => c.type === 'text')]
    }
    return [{ type: 'text', text: JSON.stringify(fields) }, ...images]
  }

  const applyVariant = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const current = library.current
    if (!tried || !current) throw new ToolError('No variants were tried: call try_variants first')
    const i = args['variant']
    if (!Number.isInteger(i) || (i as number) < 0 || (i as number) >= tried.ops.length) throw new ToolError(`variant must be an index from 0 to ${tried.ops.length - 1}`)
    if (current.id !== tried.mesh || current.history.length !== tried.history) throw new ToolError('The mesh changed since try_variants: try the variants again')
    const { tool, args: a } = tried.ops[i as number]
    tried = null
    const out = await tools[tool]({ ...a })
    const now = await scoreNow(null)
    return [{ type: 'text', text: JSON.stringify({ applied: i, tool, args: a, score: now }) }, ...out]
  }

  /** The side of the bounding box nearest to a point, or the view asked for. */
  const viewFor = async (value: unknown, at: Vec3): Promise<AgentView> => {
    if (value !== undefined) {
      if (!AGENT_VIEWS.includes(value as AgentView)) throw new ToolError(`view must be one of: ${AGENT_VIEWS.join(', ')}`)
      return value as AgentView
    }
    const b = await activeBounds()
    const off = [0, 1, 2].map((a) => (at[a] - (b.min[a] + b.max[a]) / 2) / Math.max((b.max[a] - b.min[a]) / 2, 1e-6))
    const axis = off.reduce((best, v, a) => (Math.abs(v) > Math.abs(off[best]) ? a : best), 0)
    return ([['left', 'right'], ['bottom', 'top'], ['back', 'front']] as const)[axis][off[axis] > 0 ? 1 : 0]
  }

  const paint = async (brush: string, path: Vec3[], radius: number, strength: number, sign: 1 | -1, repeat: number, viewArg: unknown, symArg: unknown, fields: Record<string, unknown>): Promise<AgentContent[]> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const kind = BRUSHES.find((b) => b.name === brush)?.kind
    if (kind === undefined) throw new ToolError(`Unknown brush ${brush}`)
    if (symArg !== undefined && typeof symArg !== 'boolean') throw new ToolError('symmetric must be true or false')
    const mid = path.reduce<Vec3>((sum, p) => [sum[0] + p[0] / path.length, sum[1] + p[1] / path.length, sum[2] + p[2] / path.length], [0, 0, 0])
    const view = await viewFor(viewArg, mid)
    // A stroke on the midline is its own mirror: two copies of it would land twice as strong.
    const onMidline = symArg !== false && path.every((p) => Math.abs(p[0]) < radius * 0.1)
    const points: Vec3[] = onMidline ? path.map((p) => [0, p[1], p[2]]) : path
    const sym = symArg !== false && !onMidline
    const { back, up } = VIEW_BASIS[view]
    const { dabs, hits, farthest } = await host.worldStroke({ kind, path: points, radius, strength, sign, sym, repeat, back, up })
    if (!hits) throw new ToolError(`None of the ${dabs} dabs hit the active mesh from the ${view} view; nothing changed. Check the points against observe, or choose another view.`)
    const out: Record<string, unknown> = { ...fields, brush, view, dabs_hit: hits, dabs_missed: dabs - hits, farthest_from_path_mm: mm(farthest), mirrored: sym }
    if (farthest > radius * 2) out['note'] = `Some dabs landed ${mm(farthest)} mm from the path along the ${view} view: the points float in front of the surface, or another part covers them. Check with observe, and undo if it is wrong.`
    if (sym && points.some((p) => Math.abs(p[0]) < radius)) out['note'] = 'The stroke overlaps its mirror near x = 0: there the two sides add up.'
    return edited(out)
  }

  const stroke = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const brush = args['brush']
    if (typeof brush !== 'string' || !(AGENT_BRUSHES as readonly string[]).includes(brush)) throw new ToolError(`brush must be one of: ${AGENT_BRUSHES.join(', ')}`)
    const raw = args['points_mm']
    if (!Array.isArray(raw) || !raw.length || raw.length > 200) throw new ToolError('points_mm must list 1 to 200 points')
    const path = raw.map((p) => vec3Arg(p, 'points_mm')!)
    const radius = required(positiveArg(args['radius_mm'], 'radius_mm'), 'radius_mm') / MM_PER_UNIT
    const strength = positiveArg(args['strength'], 'strength') ?? 1
    if (strength > 4) throw new ToolError('strength must be at most 4')
    if (args['invert'] !== undefined && typeof args['invert'] !== 'boolean') throw new ToolError('invert must be true or false')
    return paint(brush, path, radius, strength, args['invert'] ? -1 : 1, 1, args['view'], args['symmetric'], {})
  }

  const smoothRegion = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const center = required(vec3Arg(args['center_mm'], 'center_mm'), 'center_mm')
    const radius = required(positiveArg(args['radius_mm'], 'radius_mm'), 'radius_mm') / MM_PER_UNIT
    const passes = args['passes'] ?? 8
    if (!Number.isInteger(passes) || (passes as number) < 1 || (passes as number) > 60) throw new ToolError('passes must be an integer from 1 to 60')
    return paint('Smooth', [center], radius, 1, 1, passes as number, args['view'], args['symmetric'], { passes })
  }

  /** A small deterministic random generator (mulberry32), so a seed gives the same strokes again. */
  const random = (seed: number): (() => number) => {
    let a = seed >>> 0
    return () => {
      a = (a + 0x6d2b79f5) >>> 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
  }

  /** Each pass crosses the one before: 0, +30, -30, 0, ... degrees from the asked angle. */
  const HATCH_TURNS = [0, 30, -30]
  /** Pressure is full inside this fraction of the ellipse, then fades to zero at its edge. */
  const HATCH_CORE = 0.35
  /** Rows this fraction of a stroke radius apart: wider leaves visible ridges. */
  const HATCH_GAP = 0.6

  const hatch = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const brush = args['brush']
    if (typeof brush !== 'string' || !(AGENT_BRUSHES as readonly string[]).includes(brush)) throw new ToolError(`brush must be one of: ${AGENT_BRUSHES.join(', ')}`)
    const kind = BRUSHES.find((b) => b.name === brush)!.kind
    const center = required(vec3Arg(args['center_mm'], 'center_mm'), 'center_mm')
    const sizeRaw = args['size_mm']
    if (!Array.isArray(sizeRaw) || sizeRaw.length !== 2 || !sizeRaw.every((v) => typeof v === 'number' && Number.isFinite(v) && v > 0)) throw new ToolError('size_mm must be [width, height], both above 0')
    const [halfW, halfH] = (sizeRaw as number[]).map((v) => v / 2 / MM_PER_UNIT)
    const angle = (typeof args['angle_deg'] === 'number' ? args['angle_deg'] : 0) as number
    const passes = args['passes'] ?? 3
    if (!Number.isInteger(passes) || (passes as number) < 1 || (passes as number) > 12) throw new ToolError('passes must be an integer from 1 to 12')
    const radius = (positiveArg(args['stroke_radius_mm'], 'stroke_radius_mm') ?? Math.min(25, Math.max(6, (Math.min(halfW, halfH) * 2 * MM_PER_UNIT) / 4))) / MM_PER_UNIT
    const strength = positiveArg(args['strength'], 'strength') ?? 1
    if (strength > 4) throw new ToolError('strength must be at most 4')
    const jitter = args['jitter'] ?? 0.3
    if (typeof jitter !== 'number' || jitter < 0 || jitter > 1) throw new ToolError('jitter must be from 0 to 1')
    if (args['seed'] !== undefined && !Number.isInteger(args['seed'])) throw new ToolError('seed must be an integer')
    const seed = (args['seed'] as number | undefined) ?? Math.floor(Math.random() * 1e6)
    for (const b of ['invert', 'preview', 'symmetric']) if (args[b] !== undefined && typeof args[b] !== 'boolean') throw new ToolError(`${b} must be true or false`)
    const view = await viewFor(args['view'], center)
    const { back, up } = VIEW_BASIS[view]
    const right = cross(up, back)
    const symAsked = args['symmetric'] !== false
    // With symmetry, an area across x = 0 is painted on one side only: the mirror lays the other half.
    const across = symAsked && Math.abs(right[0]) > 0.5 && Math.abs(center[0]) < halfW * Math.abs(right[0])
    const midlineOnly = symAsked && Math.abs(center[0]) < radius * 0.1 && halfW * Math.abs(right[0]) < radius * 0.1
    const sym = symAsked && !midlineOnly
    const keep = (p: Vec3): boolean => !across || p[0] >= 0

    const rand = random(seed)
    const at = (x: number, y: number): Vec3 => [center[0] + right[0] * x + up[0] * y, center[1] + right[1] * x + up[1] * y, center[2] + right[2] * x + up[2] * y]
    const plan: { points: Vec3[]; pressure: number[] }[][] = []
    for (let pass = 0; pass < (passes as number); pass++) {
      const a = ((angle + HATCH_TURNS[pass % 3] + (rand() - 0.5) * 20 * jitter) * Math.PI) / 180
      const u = [Math.cos(a), Math.sin(a)], v = [-u[1], u[0]]
      // Rows across the ellipse, a little closer than a stroke radius, from a random start so the rows of each pass fall elsewhere.
      const reachV = Math.hypot(halfW * v[0], halfH * v[1])
      const gap = radius * HATCH_GAP
      const lines: { points: Vec3[]; pressure: number[] }[] = []
      for (let off = -reachV + gap * rand(); off < reachV; off += gap * (1 + (rand() - 0.5) * jitter)) {
        // Where the row meets the ellipse (x/halfW)^2 + (y/halfH)^2 = 1, along u.
        const px = off * v[0], py = off * v[1]
        const A = (u[0] / halfW) ** 2 + (u[1] / halfH) ** 2
        const B = 2 * ((px * u[0]) / halfW ** 2 + (py * u[1]) / halfH ** 2)
        const C = (px / halfW) ** 2 + (py / halfH) ** 2 - 1
        const disc = B * B - 4 * A * C
        if (disc <= 0) continue
        const t0 = (-B - Math.sqrt(disc)) / (2 * A), t1 = (-B + Math.sqrt(disc)) / (2 * A)
        if (t1 - t0 < radius) continue
        const n = Math.max(2, Math.ceil((t1 - t0) / (radius * 0.5)))
        const press = 1 - jitter * 0.4 * rand()
        let line: { points: Vec3[]; pressure: number[] } = { points: [], pressure: [] }
        const flush = (): void => {
          if (line.points.length) lines.push(line)
          line = { points: [], pressure: [] }
        }
        for (let k = 0; k <= n; k++) {
          const t = t0 + ((t1 - t0) * k) / n
          const x = px + u[0] * t, y = py + u[1] * t
          const p = at(x, y)
          if (!keep(p)) { flush(); continue }
          const e = Math.hypot(x / halfW, y / halfH)
          const fade = e <= HATCH_CORE ? 1 : 0.5 + 0.5 * Math.cos((Math.PI * Math.min(1, (e - HATCH_CORE) / (1 - HATCH_CORE))))
          line.points.push(midlineOnly ? [0, p[1], p[2]] : p)
          line.pressure.push(Math.round(press * fade * 1000) / 1000)
        }
        flush()
      }
      // Alternate the direction of the rows, as a hand going back and forth.
      lines.forEach((l, i) => { if (i % 2) { l.points.reverse(); l.pressure.reverse() } })
      plan.push(lines)
    }
    const strokes = plan.reduce((n, p) => n + p.length, 0)
    if (!strokes) throw new ToolError('The ellipse is too small for strokes of this radius: enlarge size_mm or lower stroke_radius_mm')

    // Points where the rise is measured: a grid over the ellipse's core.
    const probe: Vec3[] = []
    for (let i = -3; i <= 3; i++) for (let j = -3; j <= 3; j++) {
      const x = (i / 3) * halfW * 0.8, y = (j / 3) * halfH * 0.8
      if (Math.hypot(x / halfW, y / halfH) <= 0.8 && keep(at(x, y))) probe.push(at(x, y))
    }
    const fields: Record<string, unknown> = { brush, view, passes, strokes, stroke_radius_mm: mm(radius), seed, mirrored: sym }
    if (across) fields['note'] = 'The area crosses x = 0: its +X half was hatched and the mirror laid the other half. Within one stroke radius of x = 0 the two sides add up.'

    if (args['preview']) {
      const bounds = await sceneBounds()
      const fit = Math.max(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], bounds.max[2] - bounds.min[2]) * 1.45
      const size = 640
      const shot = camera.snapshot()
      const look = { ...host.look }
      let png: string
      try {
        Object.assign(host.look, { wireframe: false, matcap: 0, background: 'neutral' })
        camera.ortho = true
        const target = boundsCenter(bounds)
        camera.target = target
        camera.orientation = quatFromBasis(right, up, back)
        camera.distance = (fit * canvas.height) / (Math.min(canvas.width, canvas.height) * 2 * Math.tan(camera.fovY / 2))
        const mirror = sym && Math.abs(right[0]) > 0.5
        png = await annotate(await engine.captureThumbnail(size), view, right, up, target, fit * MM_PER_UNIT, (g, toPx) => {
          const ellipse = (flip: boolean): void => {
            g.beginPath()
            for (let k = 0; k <= 64; k++) {
              const t = (k / 64) * Math.PI * 2
              const p = at(Math.cos(t) * halfW, Math.sin(t) * halfH)
              const [x, y] = toPx(flip ? [-p[0], p[1], p[2]] : p)
              if (k) g.lineTo(x, y); else g.moveTo(x, y)
            }
            g.stroke()
          }
          const colors = ['rgba(120,220,255,0.85)', 'rgba(255,150,120,0.85)', 'rgba(170,255,140,0.85)']
          for (const flip of mirror ? [false, true] : [false]) {
            g.setLineDash(flip ? [4, 4] : [])
            g.lineWidth = 1.5
            g.strokeStyle = 'rgba(255,233,168,0.9)'
            ellipse(flip)
            plan.forEach((lines, pass) => {
              g.strokeStyle = colors[pass % 3]
              for (const l of lines) {
                g.beginPath()
                l.points.forEach((p, k) => {
                  const [x, y] = toPx(flip ? [-p[0], p[1], p[2]] : p)
                  if (k) g.lineTo(x, y); else g.moveTo(x, y)
                })
                g.stroke()
              }
            })
          }
          g.setLineDash([])
        })
      } finally {
        Object.assign(host.look, look)
        camera.restore(shot)
      }
      return [
        { type: 'text', text: JSON.stringify({ ...fields, preview: true, note: `Nothing changed. Ellipse in yellow, strokes colored by pass${sym && Math.abs(right[0]) > 0.5 ? ', the mirror dashed' : ''}.${fields['note'] ? ' ' + fields['note'] : ''}` }) },
        { type: 'image', data: png.slice(png.indexOf(',') + 1), mimeType: 'image/png' }
      ]
    }

    // Polish: the edge of the ellipse, where the plane it cuts toward meets the surface.
    const rim: Vec3[] = []
    for (let k = 0; k < 32; k++) {
      const t = (k / 32) * Math.PI * 2
      const p = at(Math.cos(t) * halfW * 0.95, Math.sin(t) * halfH * 0.95)
      if (keep(p)) rim.push(p)
    }
    const flatten = brush === 'Polish' ? { rim, midline: across || midlineOnly } : undefined
    const { dabs, hits, rise, plane } = await host.worldHatch({ kind, passes: plan, radius, strength, sign: args['invert'] ? -1 : 1, sym, back, up, probe, flatten })
    if (!hits) throw new ToolError(`None of the ${dabs} dabs hit the active mesh from the ${view} view; nothing changed. Check the area with preview: true, or choose another view.`)
    fields['dabs_hit'] = hits
    fields['dabs_missed'] = dabs - hits
    if (plane) fields['plane'] = { point_mm: toMm(plane.point), normal: plane.normal.map((v) => Math.round(v * 1000) / 1000) }
    else if (flatten) fields['plane'] = 'not fitted: too little of the edge of the area was on the surface, so each dab used the plane under it'
    if (rise) fields['surface_moved_toward_camera_mm'] = { mean: mm(rise.mean), max: mm(rise.max), min: mm(rise.min), points: rise.samples }
    if (dabs - hits > dabs * 0.3) fields['note'] = `${dabs - hits} of ${dabs} dabs missed the surface from the ${view} view: part of the ellipse is off the mesh or hidden. ${fields['note'] ?? ''}`.trim()
    return edited(fields)
  }

  const maskOperation = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const op = ({ invert: 'maskInvert', clear: 'maskClear', blur: 'maskBlur' } as const)[args['op'] as 'invert']
    if (!op) throw new ToolError('op must be invert, clear or blur')
    if (!library.current) throw new ToolError('The scene is empty')
    host.maskOp(op)
    return edited({ op: args['op'] })
  }

  const transformMesh = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const translate = vec3Arg(args['translate_mm'], 'translate_mm') ?? [0, 0, 0]
    const rotate = numbersArg(args['rotate_deg'], 'rotate_deg') ?? [0, 0, 0]
    const scale = scaleArg(args['scale'], 'scale') ?? [1, 1, 1]
    if (args['translate_mm'] === undefined && args['rotate_deg'] === undefined && args['scale'] === undefined) throw new ToolError('Give at least one of translate_mm, rotate_deg, scale')
    const pivot = vec3Arg(args['pivot_mm'], 'pivot_mm') ?? boundsCenter(await activeBounds())
    const rows = new Float32Array(12)
    rotationRows(rotate).forEach((row, r) => {
      const scaled: Vec3 = [row[0] * scale[0], row[1] * scale[1], row[2] * scale[2]]
      rows.set(scaled, r * 4)
      rows[r * 4 + 3] = pivot[r] + translate[r] - dot(scaled, pivot)
    })
    host.bakeTransform(rows, performance.now())
    return edited({ pivot_mm: toMm(pivot) })
  }

  const measureSections = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const axisName = args['axis'] ?? 'y'
    const axis = ['x', 'y', 'z'].indexOf(axisName as string)
    if (axis < 0) throw new ToolError('axis must be x, y or z')
    const bounds = await activeBounds()
    const at = args['at_mm'] as number[] | undefined
    if (at !== undefined && (!Array.isArray(at) || !at.length || at.length > 30 || !at.every((n) => Number.isFinite(n)))) throw new ToolError('at_mm must list 1 to 30 numbers')
    const planes = at?.map((v) => v / MM_PER_UNIT) ?? Array.from({ length: 9 }, (_, i) => bounds.max[axis] - ((i + 0.5) / 9) * (bounds.max[axis] - bounds.min[axis]))
    const { positions, stride, quads } = await library.surface(current, 500_000)
    const [u, v] = [0, 1, 2].filter((a) => a !== axis)
    const names = 'xyz'
    const sections = planes.map((plane) => {
      const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity]
      /** The other axis where the cut crosses x = 0. */
      const midline = [Infinity, -Infinity]
      const crossing: [number, number][] = []
      for (let q = 0; q < quads.length; q += 4) {
        let first: Vec3 | null = null
        for (let e = 0; e < 4; e++) {
          const i = quads[q + e] * stride, j = quads[q + (e + 1) % 4] * stride
          const a = positions[i + axis], b = positions[j + axis]
          if ((a < plane) === (b < plane)) continue
          const t = (plane - a) / (b - a)
          const p: Vec3 = [0, 0, 0]
          for (let c = 0; c < 3; c++) p[c] = positions[i + c] + (positions[j + c] - positions[i + c]) * t
          crossing.push([p[CORNER_WALK[axis].a] * MM_PER_UNIT, p[CORNER_WALK[axis].b] * MM_PER_UNIT])
          lo[0] = Math.min(lo[0], p[u]); hi[0] = Math.max(hi[0], p[u])
          lo[1] = Math.min(lo[1], p[v]); hi[1] = Math.max(hi[1], p[v])
          if (first && axis !== 0 && (first[0] < 0) !== (p[0] < 0)) {
            const k = first[0] / (first[0] - p[0])
            const other = axis === 1 ? 2 : 1
            const value = first[other] + (p[other] - first[other]) * k
            midline[0] = Math.min(midline[0], value)
            midline[1] = Math.max(midline[1], value)
          }
          first = p
        }
      }
      if (lo[0] === Infinity) return { [`${names[axis]}_mm`]: mm(plane), empty: true }
      const walk = CORNER_WALK[axis]
      const cornerList = sectionCorners(crossing, walk).map((c) => ({
        [`${names[walk.a]}_mm`]: Math.round(c.at[0] * 10) / 10,
        [`${names[walk.b]}_mm`]: Math.round(c.at[1] * 10) / 10,
        turn_deg: c.turn,
        kind: c.convex ? 'edge' : 'hollow',
        facing_deg: c.facing
      }))
      const out: Record<string, unknown> = {
        [`${names[axis]}_mm`]: mm(plane),
        [`${names[u]}_range_mm`]: [mm(lo[0]), mm(hi[0])],
        [`${names[v]}_range_mm`]: [mm(lo[1]), mm(hi[1])]
      }
      if (axis !== 0 && midline[0] !== Infinity) out[`${names[axis === 1 ? 2 : 1]}_on_midline_mm`] = [mm(midline[0]), mm(midline[1])]
      if (axis !== 0) out['off_center_mm'] = mm(Math.abs(lo[0] + hi[0]) / 2)
      out['corners'] = cornerList
      return out
    })
    const walk = CORNER_WALK[axis]
    const corners = `corners: where the outline turns ${CORNER_TURN_DEG} degrees or more within ${CORNER_ARC_MM} mm, along ${walk.along}; edge = a ridge (a bony landmark, a plane break), hollow = a dip; facing_deg = where the surface faces before and after the corner, ${walk.note}`
    return [{ type: 'text', text: JSON.stringify({ mesh: current.id, corners, sections }) }]
  }

  type RayHit = { depth: number; pos: Vec3; normal: Vec3; tool: number }

  /**
   * The meshes rays may meet: those listed in `meshes` (visible or not), or every visible one
   * plus the active one.
   */
  const rayTools = (raw: unknown): Tool[] => {
    if (raw === undefined) return sculptable().filter((t) => t === library.current || t.visible)
    if (!Array.isArray(raw) || !raw.length || !raw.every((n) => Number.isInteger(n))) throw new ToolError('meshes must list mesh ids (from get_scene)')
    return (raw as number[]).map((id) => {
      const tool = sculptable().find((t) => t.id === id)
      if (!tool) throw new ToolError(`No mesh ${id}: get_scene lists them`)
      return tool
    })
  }

  /**
   * Where rays along a view meet the given meshes. Each point is projected along the view onto
   * the image plane (its depth is ignored); the ray through it is tested against every triangle,
   * in the view's 2D coordinates, so no camera moves. The points are binned in a grid over the
   * image plane, so each triangle is tested only against the points under it.
   */
  const castRays = async (view: AgentView, points: Vec3[], tools: Tool[]): Promise<{ near: (RayHit | null)[]; far: (RayHit | null)[]; crossings: number[] }> => {
    const { back, up } = VIEW_BASIS[view]
    const right = cross(up, back)
    const PU = new Float64Array(points.length), PV = new Float64Array(points.length)
    points.forEach((p, k) => { PU[k] = dot(p, right); PV[k] = dot(p, up) })
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity
    for (let k = 0; k < points.length; k++) {
      u0 = Math.min(u0, PU[k]); u1 = Math.max(u1, PU[k]); v0 = Math.min(v0, PV[k]); v1 = Math.max(v1, PV[k])
    }
    // About one point per cell.
    const cell = Math.max((u1 - u0 + v1 - v0) / (2 * Math.sqrt(points.length)), 1e-4)
    const cols = Math.floor((u1 - u0) / cell) + 1, rows = Math.floor((v1 - v0) / cell) + 1
    const start = new Int32Array(cols * rows + 1), order = new Int32Array(points.length)
    const cellOf = (k: number): number => Math.floor((PV[k] - v0) / cell) * cols + Math.floor((PU[k] - u0) / cell)
    for (let k = 0; k < points.length; k++) start[cellOf(k) + 1]++
    for (let c = 0; c < cols * rows; c++) start[c + 1] += start[c]
    const fill = start.slice(0, cols * rows)
    for (let k = 0; k < points.length; k++) order[fill[cellOf(k)]++] = k
    const near: (RayHit | null)[] = points.map(() => null), far: (RayHit | null)[] = points.map(() => null)
    /** Depth of every triangle a ray meets: a ray along an edge meets both of its triangles, so they are counted once below. */
    const depths: number[][] = points.map(() => [])
    for (const tool of tools) {
      const { positions, stride, quads } = await library.surface(tool, 500_000)
      const n = positions.length / stride
      const U = new Float32Array(n), V = new Float32Array(n), W = new Float32Array(n)
      for (let i = 0, o = 0; i < n; i++, o += stride) {
        const x = positions[o], y = positions[o + 1], z = positions[o + 2]
        U[i] = x * right[0] + y * right[1] + z * right[2]
        V[i] = x * up[0] + y * up[1] + z * up[2]
        W[i] = x * back[0] + y * back[1] + z * back[2]
      }
      const tri = (a: number, b: number, c: number): void => {
        const minU = Math.min(U[a], U[b], U[c]), maxU = Math.max(U[a], U[b], U[c])
        const minV = Math.min(V[a], V[b], V[c]), maxV = Math.max(V[a], V[b], V[c])
        if (maxU < u0 || minU > u1 || maxV < v0 || minV > v1) return
        const det = (V[b] - V[c]) * (U[a] - U[c]) + (U[c] - U[b]) * (V[a] - V[c])
        if (!det) return
        const c0 = Math.max(0, Math.floor((minU - u0) / cell)), c1 = Math.min(cols - 1, Math.floor((maxU - u0) / cell))
        const r0 = Math.max(0, Math.floor((minV - v0) / cell)), r1 = Math.min(rows - 1, Math.floor((maxV - v0) / cell))
        for (let r = r0; r <= r1; r++) {
          for (let cc = c0; cc <= c1; cc++) {
            const id = r * cols + cc
            for (let o = start[id]; o < start[id + 1]; o++) {
              const k = order[o]
              const pu = PU[k], pv = PV[k]
              if (pu < minU || pu > maxU || pv < minV || pv > maxV) continue
              const l1 = ((V[b] - V[c]) * (pu - U[c]) + (U[c] - U[b]) * (pv - V[c])) / det
              const l2 = ((V[c] - V[a]) * (pu - U[c]) + (U[a] - U[c]) * (pv - V[c])) / det
              const l3 = 1 - l1 - l2
              if (l1 < 0 || l2 < 0 || l3 < 0) continue
              const depth = l1 * W[a] + l2 * W[b] + l3 * W[c]
              depths[k].push(depth)
              const nearer = !near[k] || depth > near[k]!.depth, farther = !far[k] || depth < far[k]!.depth
              if (!nearer && !farther) continue
              const pa = a * stride, pb = b * stride, pc = c * stride
              const pos: Vec3 = [0, 1, 2].map((d) => l1 * positions[pa + d] + l2 * positions[pb + d] + l3 * positions[pc + d]) as Vec3
              const e1: Vec3 = [0, 1, 2].map((d) => positions[pb + d] - positions[pa + d]) as Vec3
              const e2: Vec3 = [0, 1, 2].map((d) => positions[pc + d] - positions[pa + d]) as Vec3
              const hit = { depth, pos, normal: normalize(cross(e1, e2)), tool: tool.id }
              if (nearer) near[k] = hit
              if (farther) far[k] = hit
            }
          }
        }
      }
      for (let q = 0; q < quads.length; q += 4) {
        const a = quads[q], b = quads[q + 1], c = quads[q + 2], d = quads[q + 3]
        tri(a, b, c)
        if (d !== c) tri(a, c, d)
      }
    }
    const crossings = depths.map((list) => {
      list.sort((a, b) => a - b)
      return list.filter((d, i) => !i || d - list[i - 1] > MOVED_MIN).length
    })
    return { near, far, crossings }
  }

  const round3 = (v: Vec3): Vec3 => v.map((c) => Math.round(c * 1000) / 1000) as Vec3

  const surfaceAt = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const view = args['view'] as AgentView
    if (!AGENT_VIEWS.includes(view)) throw new ToolError(`view must be one of: ${AGENT_VIEWS.join(', ')}`)
    const raw = args['points_mm']
    if (!Array.isArray(raw) || !raw.length || raw.length > SURFACE_AT_MAX) throw new ToolError(`points_mm must list 1 to ${SURFACE_AT_MAX} points`)
    const points = raw.map((p, i) => vec3Arg(p, `points_mm[${i}]`)!)
    const { near, far, crossings } = await castRays(view, points, rayTools(args['meshes']))
    const { back } = VIEW_BASIS[view]
    const results = points.map((p, k) => {
      const first = near[k], last = far[k]
      if (!first || !last) return { asked_mm: toMm(p), hit: false }
      return {
        asked_mm: toMm(p),
        hit: true,
        surface_mm: toMm(first.pos),
        normal: round3(first.normal),
        mesh: first.tool,
        far_side_mm: toMm(last.pos),
        depth_mm: mm(first.depth - last.depth),
        crossings: crossings[k] > 2 ? crossings[k] : undefined
      }
    })
    return [{
      type: 'text',
      text: JSON.stringify({
        view,
        looking_along: round3([-back[0], -back[1], -back[2]]),
        note: 'surface_mm: the first surface seen from the view; far_side_mm: the last one, where the ray leaves; depth_mm: the distance between them. crossings above 2: the ray passes through more than one form (or overlapping parts).',
        points: results
      })
    }]
  }

  /**
   * A regular grid of rays over the image plane of a view: the first surface each ray meets, as a
   * depth map with normals, in one call (for scripts that compare two heads point by point).
   */
  const depthMap = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    if (!library.current) throw new ToolError('The scene is empty')
    const view = args['view'] as AgentView
    if (!AGENT_VIEWS.includes(view)) throw new ToolError(`view must be one of: ${AGENT_VIEWS.join(', ')}`)
    const lo = required(vec3Arg(args['min_mm'], 'min_mm'), 'min_mm'), hi = required(vec3Arg(args['max_mm'], 'max_mm'), 'max_mm')
    if (lo.some((v, i) => v >= hi[i])) throw new ToolError('min_mm must be below max_mm on every axis')
    const step = (positiveArg(args['step_mm'], 'step_mm') ?? 2) / MM_PER_UNIT
    if (step < 0.2 / MM_PER_UNIT) throw new ToolError('step_mm must be at least 0.2')
    const minFacing = args['min_facing'] === undefined ? -1 : Number(args['min_facing'])
    if (!Number.isFinite(minFacing) || minFacing < -1 || minFacing > 1) throw new ToolError('min_facing must be between -1 and 1')
    const { back, up } = VIEW_BASIS[view]
    const right = cross(up, back)
    // The grid covers the box seen from the view: the projections of its eight corners.
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity
    for (let c = 0; c < 8; c++) {
      const p: Vec3 = [c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]]
      u0 = Math.min(u0, dot(p, right)); u1 = Math.max(u1, dot(p, right)); v0 = Math.min(v0, dot(p, up)); v1 = Math.max(v1, dot(p, up))
    }
    const cols = Math.floor((u1 - u0) / step + 1e-6) + 1, rows = Math.floor((v1 - v0) / step + 1e-6) + 1
    if (cols * rows > DEPTH_MAP_MAX) throw new ToolError(`${cols} x ${rows} points: at most ${DEPTH_MAP_MAX}. Use a larger step_mm or a smaller box.`)
    const points: Vec3[] = []
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const u = u0 + c * step, v = v1 - r * step
        points.push([0, 1, 2].map((d) => right[d] * u + up[d] * v) as Vec3)
      }
    }
    const { near, far } = await castRays(view, points, rayTools(args['meshes']))
    const inBox = (p: Vec3): boolean => p.every((v, i) => v >= lo[i] - 1e-6 && v <= hi[i] + 1e-6)
    let hits = 0
    const grid = near.map((h, k) => {
      if (!h || !inBox(h.pos) || dot(h.normal, back) < minFacing) return null
      hits++
      const p = toMm(h.pos)
      return [p[0], p[1], p[2], ...round3(h.normal), h.tool, mm(h.depth - far[k]!.depth)]
    })
    const t = (v: number): number => Math.round(v * MM_PER_UNIT * 1000) / 1000
    return [{
      type: 'text',
      text: JSON.stringify({
        view,
        looking_along: round3([-back[0], -back[1], -back[2]]),
        right: round3(right),
        up: round3(up),
        cols,
        rows,
        step_mm: t(step),
        first_mm: toMm(points[0]),
        hits,
        note: 'points: row by row from the top, left to right; ray (r, c) goes through first_mm + c * step_mm * right - r * step_mm * up. Each entry is [x, y, z, nx, ny, nz, mesh, depth_mm] of the first surface it meets, or null where it meets nothing, the hit is outside the box, or the surface faces away more than min_facing allows.',
        points: grid
      })
    }]
  }

  const addPrimitive = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const kind = args['kind']
    if (kind !== 'sphere' && kind !== 'cylinder' && kind !== 'box') throw new ToolError('kind must be sphere, cylinder or box')
    const center = required(vec3Arg(args['center_mm'], 'center_mm'), 'center_mm')
    const size = required(vec3Arg(args['size_mm'], 'size_mm'), 'size_mm')
    if (size.some((n) => n <= 0)) throw new ToolError('size_mm must be three positive sizes')
    const rotation = rotationRows(numbersArg(args['rotation_deg'], 'rotation_deg') ?? [0, 0, 0])
    const quads = Math.min(500_000, Math.max(kind === 'box' ? 24 : 100, positiveArg(args['quads'], 'quads') ?? (kind === 'box' ? 24 : 1000)))
    const mesh = host.createPrimitive(kind === 'box' ? 'sphere' : kind, quads)
    const p = mesh.positions
    // A box is the quad sphere pushed out onto its cube: the same even grid, flat faces.
    if (kind === 'box') {
      for (let i = 0; i < p.length; i += 4) {
        const m = Math.max(Math.abs(p[i]), Math.abs(p[i + 1]), Math.abs(p[i + 2]))
        for (let a = 0; a < 3; a++) p[i + a] /= m
      }
    }
    // The primitives come centered on the origin: from their own size to the size asked for.
    const half: Vec3 = kind === 'cylinder' ? [0.6, 0.8, 0.6] : [1, 1, 1]
    for (let i = 0; i < p.length; i += 4) {
      const s: Vec3 = [(p[i] / half[0]) * size[0] / 2, (p[i + 1] / half[1]) * size[1] / 2, (p[i + 2] / half[2]) * size[2] / 2]
      for (let a = 0; a < 3; a++) p[i + a] = dot(rotation[a], s) + center[a]
    }
    const mirror = args['mirror'] ?? false
    if (typeof mirror !== 'boolean') throw new ToolError('mirror must be true or false')
    const label = kind === 'sphere' ? 'Sphere' : kind === 'box' ? 'Box' : 'Cylinder'
    const name = typeof args['name'] === 'string' && args['name'].trim() ? args['name'].trim() : `${label} ${sculptable().length + 1}`
    const part = mirror ? mirrored(mesh) : mesh
    await host.working(`Creating ${name}…`, () => library.add(name, part))
    created.add(library.current!)
    return edited({ id: library.current?.id, name, quads: part.quadCount, mirrored: mirror || undefined })
  }

  const selectMesh = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const tool = meshById(idArg(args['id']))
    await library.select(tool)
    if (!tool.visible) library.setVisible(tool, true)
    return edited({ level: tool.active + 1, levels: tool.levels.length, quads: library.quadCount(tool, tool.active) })
  }

  const setVisible = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const raw = args['ids']
    if (!Array.isArray(raw) || !raw.length) throw new ToolError('ids must list mesh ids (from get_scene)')
    if (typeof args['visible'] !== 'boolean') throw new ToolError('visible must be true or false')
    const visible = args['visible']
    const tools = raw.map((id) => meshById(idArg(id)))
    if (!visible) {
      const active = tools.find((t) => t === library.current)
      if (active) throw new ToolError(`Mesh ${active.id} is active, and the active mesh is always shown: select another one first. Nothing was hidden.`)
    }
    for (const tool of tools) if (tool.visible !== visible) library.setVisible(tool, visible)
    const shown = sculptable().filter((t) => t === library.current || t.visible).map((t) => t.id)
    return [{ type: 'text', text: JSON.stringify({ [visible ? 'shown' : 'hidden']: tools.map((t) => t.id), visible_now: shown }) }]
  }

  const deleteMesh = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const tool = meshById(idArg(args['id']))
    if (!created.has(tool)) throw new ToolError(`Mesh ${tool.id} was not made by you, so it cannot be deleted. Ask the user.`)
    const others = sculptable().filter((t) => t !== tool && t.visible)
    if (!others.length) throw new ToolError('This is the only visible mesh: it cannot be deleted')
    if (tool === library.current) await library.select(others[0])
    created.delete(tool)
    await library.remove(tool)
    return edited({ deleted: tool.id })
  }

  const mergeMeshes = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const ids = args['ids']
    if (!Array.isArray(ids) || ids.length < 2) throw new ToolError('ids must list at least two meshes')
    const parts = ids.map((id) => meshById(idArg(id, 'ids')))
    if (new Set(parts).size !== parts.length) throw new ToolError('ids lists the same mesh twice')
    const [into, ...rest] = parts
    const saved: number[] = []
    for (const part of parts) saved.push((await makeCheckpoint(part, 'before merge')).id)
    await library.select(into)
    for (const part of rest) {
      // Merge Down takes the mesh right below.
      library.tools.splice(library.tools.indexOf(part), 1)
      library.tools.splice(library.tools.indexOf(into) + 1, 0, part)
      const err = await host.working('Merge Down…', () => library.mergeDown(into))
      if (err) throw new ToolError(err)
      created.delete(part)
      for (const c of checkpoints.values()) if (c.of === part.id) c.of = into.id
    }
    return edited({ id: into.id, quads: library.quadCount(into, into.active), checkpoints: saved, next: 'Call remesh to fuse the shells into one surface.' })
  }

  const remesh = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const tool = library.current
    if (!tool) throw new ToolError('The scene is empty')
    const target = Math.min(500_000, Math.max(100, required(positiveArg(args['target_quads'], 'target_quads'), 'target_quads')))
    const blendMm = args['blend_mm'] ?? 0
    if (typeof blendMm !== 'number' || blendMm < 0 || blendMm > 40) throw new ToolError('blend_mm must be from 0 to 40')
    const closeMm = args['close_mm'] ?? 0
    if (typeof closeMm !== 'number' || closeMm < 0 || closeMm > 30) throw new ToolError('close_mm must be from 0 to 30')
    const saved = await makeCheckpoint(tool, 'before remesh')
    const { error, aligned } = await host.working(`Remesh ≈ ${target} quads…`, () => library.remesh(target, () => {}, blendMm / MM_PER_UNIT, closeMm / MM_PER_UNIT))
    if (error) throw new ToolError(`Remesh failed: ${error}. The mesh is unchanged.`)
    return edited({ quads: library.quadCount(tool, 0), level: 1, levels: 1, flow_aligned: aligned, blend_mm: blendMm, close_mm: closeMm, checkpoint: saved.id })
  }

  const subdivide = async (): Promise<AgentContent[]> => {
    const tool = library.current
    if (!tool) throw new ToolError('The scene is empty')
    const err = await host.subdivide()
    if (err) throw new ToolError(err)
    return edited({ level: tool.active + 1, levels: tool.levels.length, quads: library.quadCount(tool, tool.active) })
  }

  const setLevel = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const tool = library.current
    if (!tool) throw new ToolError('The scene is empty')
    const level = args['level']
    if (!Number.isInteger(level) || (level as number) < 1 || (level as number) > tool.levels.length) throw new ToolError(`level must be from 1 to ${tool.levels.length}`)
    await host.setLevel((level as number) - 1)
    return edited({ level: tool.active + 1, levels: tool.levels.length, quads: library.quadCount(tool, tool.active) })
  }

  const checkpoint = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const tool = library.current
    if (!tool) throw new ToolError('The scene is empty')
    const label = typeof args['label'] === 'string' && args['label'].trim() ? args['label'].trim() : 'checkpoint'
    const copy = await makeCheckpoint(tool, label)
    return edited({ checkpoint: copy.id, label })
  }

  const restoreCheckpoint = async (args: Record<string, unknown>): Promise<AgentContent[]> => {
    const copy = toolById(idArg(args['id']))
    const saved = checkpoints.get(copy)
    if (!saved) throw new ToolError(`${copy.id} is not a checkpoint: call get_scene`)
    const source = library.tools.find((t) => t.id === saved.of)
    checkpoints.delete(copy)
    created.add(copy)
    library.setVisible(copy, true)
    if (source) library.rename(copy, source.name)
    await library.select(copy)
    // The replaced version stays, hidden, among the checkpoints.
    let replaced: number | undefined
    if (source && !checkpoints.has(source)) {
      library.setVisible(source, false)
      checkpoints.set(source, { of: copy.id, label: 'replaced by a restore', keep: true })
      replaced = source.id
    }
    return edited({ id: copy.id, replaced_checkpoint: replaced, level: copy.active + 1, levels: copy.levels.length, quads: library.quadCount(copy, copy.active) })
  }

  const undo = async (): Promise<AgentContent[]> => {
    const current = library.current
    if (!current) throw new ToolError('The scene is empty')
    const before = current.history.length
    await host.undo()
    const undone = current.history.length === before - 1
    return edited({ undone, note: undone ? undefined : before ? 'The older history expired, so nothing could be undone.' : 'Nothing to undo. After merge_meshes or remesh, use restore_checkpoint.' })
  }

  const tools: Record<string, (args: Record<string, unknown>) => Promise<AgentContent[]>> = {
    get_scene: getScene,
    observe,
    get_reference: getReference,
    set_reference: setReference,
    set_reference_marks: setReferenceMarks,
    set_guides: setGuides,
    measure_sections: measureSections,
    surface_at: surfaceAt,
    set_visible: setVisible,
    depth_map: depthMap,
    add_primitive: addPrimitive,
    select_mesh: selectMesh,
    delete_mesh: deleteMesh,
    transform_mesh: transformMesh,
    merge_meshes: mergeMeshes,
    remesh,
    subdivide,
    set_level: setLevel,
    move_region: moveRegion,
    scale_region: scaleRegion,
    deform,
    set_targets: setTargets,
    score,
    try_variants: tryVariants,
    apply_variant: applyVariant,
    stroke,
    smooth_region: smoothRegion,
    hatch,
    mask_op: maskOperation,
    undo,
    checkpoint,
    restore_checkpoint: restoreCheckpoint
  }

  // ---------------------------------------------------------------- the bar over the viewport

  /** Pressed Stop: every call fails, with a message for the agent, until Resume. */
  let stopped = false
  let serverOn = false
  let runningTool: string | null = null
  const status = el('span', {})
  const stopBtn = el('button', { className: 'btn' })
  const undoBtn = el('button', { className: 'btn', textContent: 'Undo', title: 'Undo the last step of the active mesh' })
  const bar = el('div', { id: 'agent-bar' }, [status, stopBtn, undoBtn])
  const refreshBar = (): void => {
    bar.hidden = !serverOn
    bar.classList.toggle('working', !!runningTool)
    bar.classList.toggle('stopped', stopped)
    status.textContent = stopped ? 'Agent stopped' : runningTool ? `Agent: ${runningTool.replaceAll('_', ' ')}` : 'Agent ready'
    stopBtn.textContent = stopped ? 'Resume' : 'Stop'
    stopBtn.title = stopped ? 'Let the agent work again' : 'Refuse every further call of the agent'
    undoBtn.disabled = !!runningTool
  }
  stopBtn.onclick = () => {
    stopped = !stopped
    refreshBar()
  }
  undoBtn.onclick = () => void host.undo()
  bar.addEventListener('pointerdown', (e) => e.stopPropagation()) // not a stroke on the viewport below
  host.viewport.append(bar)
  refreshBar()

  const run = async (name: string, args: unknown): Promise<AgentResult> => {
    try {
      if (stopped) throw new ToolError('The user pressed Stop. Do not call any more tools; tell the user and wait for them.')
      if (document.hidden) throw new ToolError('The Prassitele window is hidden, so it cannot render. Ask the user to show it.')
      if (host.replaying()) throw new ToolError('A recorded session is being replayed. Ask the user to stop it.')
      while (host.dragging() || library.busy) await host.nextFrame()
      host.hold(true)
      forgetRemoved()
      runningTool = name
      refreshBar()
      return { content: await tools[name](args as Record<string, unknown>) }
    } catch (err) {
      if (!(err instanceof ToolError)) console.error('[agent]', err)
      return { content: [{ type: 'text', text: (err as Error).message }], isError: true }
    } finally {
      host.hold(false)
      runningTool = null
      refreshBar()
    }
  }

  // Calls run one at a time: observe borrows the camera across frames.
  let queue: Promise<unknown> = Promise.resolve()
  bridge.onAgentCall((name, args) => {
    const result = queue.then(() => run(name, args))
    queue = result
    return result
  })
  bridge.onAgentServer((on) => {
    serverOn = on
    refreshBar()
  })
}
