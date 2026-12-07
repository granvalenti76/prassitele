// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { bindAgent, type Guide } from './agent'
import { MM_PER_UNIT } from '../../shared/agentTools'
import { loadAlpha, type AlphaImage } from './alpha'
import { BRUSHES, BrushKind, brushByKind, tilts, type BrushCalibration, type BrushDef } from './brushes'
import { Camera } from './camera'
import { Engine, SELECT_HIDE, SELECT_SHOW, type DabSample, type RenderOptions, type StrokeParams } from './gpu/engine'
import { Gizmo, type GizmoMode, type GizmoResult, type GizmoView } from './gizmo'
import { cross, dot, normalize, quatFromBasis, scale, sub, type Vec3 } from './math'
import { createQuadCylinder, createQuadSphere, type QuadMesh } from './mesh'
import { NOISE_SCALE_MAX, NOISE_SCALE_MIN, createNoise, curveValue, defaultNoiseCurve, updateNoiseLut, type CurvePoint, type NoiseSettings } from './noise'
import { parseObj, writeObj, type ObjSink } from './obj'
import { ALPHA_PRESETS, alphaImage, createRecipe, imprintDirection, loadAlphaLibrary, presetValues, saveAlphaLibrary, type AlphaMode, type AlphaPresetId, type AlphaRecipe } from './proceduralAlpha'
import { embedSession, extractSession } from './session'
import { ToolLibrary, type Tool } from './tools'
import { StrokeSampler, type StabilizerSettings, type PlacedDab, type StrokePoint } from './stroke'
import { CurveEditor, Slider, disclosure, el, section, toast, type SliderSpec } from './ui'
import { Reference } from './reference'
import { BRUSH_CODES, SHORTCUTS, keySymbol } from './shortcuts'
import type { HostBridge } from '../../preload'

declare global {
  interface Window {
    /** Set by the Electron preload; missing in the plain browser (dev preview). */
    host?: HostBridge
  }
}

// ------------------------------------------------------------------ state

const RESOLUTIONS = [
  { label: '1k quad', n: 13 },
  { label: '2k quad', n: 18 },
  { label: '5k quad', n: 29 },
  { label: '10k quad', n: 41 },
  { label: '25k quad', n: 64 },
  { label: '100k quad', n: 130 },
  { label: '500k quad', n: 289 },
  { label: '1M quad', n: 408 },
  { label: '2M quad', n: 577 }
]

const DEFAULT_CALIBRATION = new Map<BrushKind, BrushCalibration & { intensity: number; falloff: number; sizePressure: number }>(
  BRUSHES.map((b) => [b.kind, { ...b.calibration, intensity: b.intensity, falloff: b.falloff, sizePressure: b.sizePressure }])
)

function loadBackground(): RenderOptions['background'] {
  try {
    return localStorage.getItem('prassitele.background') === 'neutral' ? 'neutral' : 'studio'
  } catch {
    return 'studio'
  }
}

function setBackground(bg: RenderOptions['background']): void {
  state.background = bg
  try { localStorage.setItem('prassitele.background', bg) } catch { /* not remembered */ }
}

const state = {
  brush: BrushKind.ClayBuild,
  brushSize: 64, // radius in CSS px
  additive: true,
  sym: true,
  wireframe: false,
  matcap: 0,
  /** What "+ Sphere" adds (a long press on it picks another). */
  primitive: 'sphere' as Primitive,
  /** Viewport backdrop only (not the interface), remembered across launches. */
  background: loadBackground(),
  resolution: 0, // new spheres start low-poly: shape with Move, then Subdivide
  /** Edit mode: Draw (Q) sculpts, Move / Scale / Rotate (W / E / R) show the gizmo. */
  mode: 'draw' as 'draw' | GizmoMode,
  /** Remesh target, in thousands of quads. */
  remeshK: 20,
  /** Remesh Close: gaps and holes narrower than about twice this (mm) are filled first; 0 off. */
  remeshClose: 0,
  /** Remesh Blend: the creases where parts meet fill with a round of about this radius (mm); 0 off. */
  remeshBlend: 0,
  /** Cmd+drag from the empty canvas: Rect or Lasso. */
  maskShape: 'rect' as 'rect' | 'lasso',
  stabilizer: { enabled: true, radius: 20, step: 0.05, smooth: 0 } as StabilizerSettings
}

interface Mods { alt: boolean; shift: boolean; cmd: boolean }
const mods: Mods = { alt: false, shift: false, cmd: false }

type Drag =
  | { kind: 'nav'; mode: 'rotate' | 'pan' | 'zoom'; locked: boolean; x: number; y: number; free: Camera['orientation'] }
  | { kind: 'sculpt'; params: StrokeParams; sampler: StrokeSampler; pressure: number; recipe: AlphaRecipe | null; stamp?: StampDrag; move?: { depth: number; sx: number; sy: number; normal?: Vec3; worldPerPx: number } }
  /** Cmd+drag from the empty canvas: a click inverts the mask, a drag draws the Rect / Lasso selection (CSS px). */
  | { kind: 'maskEmpty'; x0: number; y0: number; moved: boolean; points: [number, number][] }
  /** Cmd+Shift+drag anywhere: Rect / Lasso that shows only what it holds (Alt: hides it); a click shows all. */
  | { kind: 'visSelect'; x0: number; y0: number; moved: boolean; points: [number, number][] }
  /** Gizmo handle drag, previewed on the GPU and baked on release (one undo step); with Alt only the gizmo moves. */
  | { kind: 'gizmo'; alt: boolean; result: GizmoResult | null }
  /** Cmd held down on the active mesh: a click blurs the mask, a drag paints it from the press point. */
  | { kind: 'maskPress'; x0: number; y0: number; pressure: number; time: number }
  /** Click on a surface: places the pivot (gizmo modes) or selects that mesh (`select`); dragging turns it into a rotation. */
  | { kind: 'pick'; x0: number; y0: number; pos: Vec3; select: number | null }
  /** Reference shown, Alt+drag: moves the reference image; releasing Alt while dragging scales it (like pan and zoom). */
  | { kind: 'reference'; mode: 'move' | 'scale'; x: number; y: number }

/** A stamp being placed (device px): the press is its center, the drag its radius and turn. */
interface StampDrag { x: number; y: number; radius: number; dirX: number; dirY: number; dragged: boolean; time: number }

let engine: Engine
const camera = new Camera()
let drag: Drag | null = null
let cursor = { x: -1, y: -1, inside: false }
let library: ToolLibrary
let dpr = window.devicePixelRatio || 1
const gizmo = new Gizmo()
/** Mesh the gizmo was last placed on: switching mesh re-centers it. */
let gizmoTool: Tool | null = null
let centering = false

const viewport = document.getElementById('viewport') as HTMLDivElement
const gpuCanvas = document.getElementById('gpu') as HTMLCanvasElement
const overlay = document.getElementById('overlay') as HTMLCanvasElement
const hud = document.getElementById('hud') as HTMLDivElement
const octx = overlay.getContext('2d')!
/** Reference image over the model, under the brush ring (drop an image file on the window). */
const reference = new Reference(viewport, overlay)

const refreshers: (() => void)[] = []
const refreshUI = (): void => refreshers.forEach((r) => r())

// ------------------------------------------------------------------ mesh

async function withLoading<T>(label: string, fn: () => Promise<T> | T): Promise<T> {
  const node = el('div', { id: 'loading', textContent: label })
  document.body.append(node)
  await new Promise((r) => setTimeout(r, 30))
  try {
    return await fn()
  } finally {
    node.remove()
  }
}

/** Primitives for "+ Sphere" (long press picks another): n is the sphere's, scaled to a similar quad count. */
const PRIMITIVES = {
  sphere: { name: 'Sphere', create: (n: number) => createQuadSphere(n) },
  // 6·n² quads for the sphere, about 8.8·n² for the cylinder.
  cylinder: { name: 'Cylinder', create: (n: number) => createQuadCylinder(Math.max(2, Math.round(n * Math.sqrt(6 / 8.8)))) }
} satisfies Record<string, { name: string; create: (n: number) => QuadMesh }>
type Primitive = keyof typeof PRIMITIVES

async function addPrimitive(kind: Primitive, index: number): Promise<void> {
  state.resolution = index
  state.primitive = kind
  const r = RESOLUTIONS[index]
  const { name, create } = PRIMITIVES[kind]
  const n = library.tools.filter((t) => t.name.startsWith(name)).length
  await withLoading(`Creating ${name.toLowerCase()} ${r.label}…`, () => library.add(n ? `${name} ${n + 1}` : name, create(r.n)))
  camera.frame([0, 0, 0], 1)
}

/** New Scene: starts over from one default sphere, whatever the "+ Sphere" settings had become. */
async function newScene(): Promise<void> {
  if (recording || replaying) return toast('Stop the recording or the replay before starting a new scene')
  if (library.busy) return
  if (!confirm('New Scene: all the meshes are discarded, with their levels and undo history. Continue?')) return
  state.primitive = 'sphere'
  state.resolution = 0
  const { name, create } = PRIMITIVES.sphere
  await withLoading('Creating new scene…', () => library.reset(name, create(RESOLUTIONS[0].n)))
  camera.frame([0, 0, 0], 1)
}

async function mergeDown(): Promise<void> {
  const tool = library.current
  if (!tool || library.busy) return
  const below = library.tools[library.tools.indexOf(tool) + 1]
  if (!below) return
  if ((tool.levels.length > 1 || below.levels.length > 1) &&
    !confirm(`Merge Down ${tool.name} + ${below.name}: they become one mesh at their current levels; the other levels, the mask and the undo history are lost. Continue?`)) return
  const err = await withLoading('Merge Down…', () => library.mergeDown(tool))
  if (err) toast(err)
}

async function mirrorActive(): Promise<void> {
  const tool = library.current
  if (!tool || library.busy) return
  const err = await withLoading('Mirror…', () => library.mirror(tool))
  if (err) toast(err)
}

async function subdivide(): Promise<string | null> {
  recordAction({ type: 'subdivide' })
  const err = await withLoading('Subdivide…', () => library.subdivide())
  if (err) toast(err)
  return err
}

async function remeshActive(): Promise<void> {
  const tool = library.current
  if (!tool || library.busy) return
  if (tool.levels.length > 1 && !confirm(`Remesh ${tool.name}: the levels, the mask and the undo history of this mesh are lost. Continue?`)) return
  const label = `Remesh ≈ ${state.remeshK}k quad…`
  const { error, aligned } = await withLoading(label, () =>
    library.remesh(state.remeshK * 1000, (f) => {
      const node = document.getElementById('loading')
      if (node) node.textContent = `${label} ${Math.round(f * 100)}%`
    }, state.remeshBlend / MM_PER_UNIT, state.remeshClose / MM_PER_UNIT)
  )
  const quads = `${library.quadCount(tool, 0).toLocaleString('en')} quad`
  toast(error ? `Remesh failed: ${error}` : aligned ? `Remesh: ${quads}` : `Voxel remesh (flow alignment failed): ${quads}`)
}

async function unsubdivide(): Promise<void> {
  recordAction({ type: 'unsubdivide' })
  const err = await withLoading('Unsubdivide…', () => library.unsubdivide())
  if (err) toast(err)
}

function deleteHigher(): void {
  recordAction({ type: 'deleteHigher' })
  library.deleteHigher()
}

async function setLevel(level: number): Promise<void> {
  recordAction({ type: 'level', level })
  await withLoading(`Level ${level + 1}…`, () => library.setLevel(level))
}

async function undo(): Promise<void> {
  recordAction({ type: 'undo' })
  await library.undo()
}

async function redo(): Promise<void> {
  recordAction({ type: 'redo' })
  await library.redo()
}

// ------------------------------------------------------------------ OBJ export

interface SaveFileHandle { createWritable(): Promise<{ write(data: string): Promise<void>; close(): Promise<void> }> }
type SavePicker = (options: { suggestedName: string; types: { description: string; accept: Record<string, string[]> }[] }) => Promise<SaveFileHandle>

/**
 * A place to write `name`: the system save dialog streaming to disk, or, where that API is
 * missing, a download of the text gathered in memory. Null when the user cancels.
 */
async function openSaveSink(name: string): Promise<(ObjSink & { close(): Promise<void> }) | null> {
  const picker = (window as unknown as { showSaveFilePicker?: SavePicker }).showSaveFilePicker
  if (picker) {
    try {
      const handle = await picker({ suggestedName: name, types: [{ description: 'Wavefront OBJ', accept: { 'model/obj': ['.obj'] } }] })
      const file = await handle.createWritable()
      return { write: (chunk) => file.write(chunk), close: () => file.close() }
    } catch (err) {
      if ((err as Error).name === 'AbortError') return null
    }
  }
  const parts: string[] = []
  return {
    write: async (chunk) => void parts.push(chunk),
    close: async () => {
      const a = el('a', { href: URL.createObjectURL(new Blob(parts, { type: 'model/obj' })), download: name })
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
    }
  }
}

/** Exports the visible meshes (or only the active one), each at its active level. */
async function exportObj(all: boolean): Promise<void> {
  const current = library.current
  if (!current || library.busy) return
  const tools = all ? library.tools.filter((t) => t === current || t.visible) : [current]
  const sink = await openSaveSink(`${(all ? 'prassitele' : current.name).replace(/[^\w\- ]+/g, '_')}.obj`)
  if (!sink) return
  const node = el('div', { id: 'loading', textContent: 'Export OBJ…' })
  document.body.append(node)
  try {
    await library.exportLevels(tools, async (sources) => {
      await writeObj(engine.device, sources, sink, (f) => (node.textContent = `Export OBJ… ${Math.round(f * 100)}%`))
      await sink.close()
    })
    const quads = tools.reduce((s, t) => s + library.quadCount(t, t.active), 0)
    toast(`Exported ${tools.length} ${tools.length === 1 ? 'mesh' : 'meshes'} · ${quads.toLocaleString('en')} quads`)
  } catch (err) {
    toast(`Export failed: ${(err as Error).message}`)
  } finally {
    node.remove()
  }
}

const toDevice = (x: number, y: number): [number, number] => [x * dpr, y * dpr]

// ------------------------------------------------------------------ alphas

/** Brush alphas loaded so far, by file name (a brush keeps its built-in shape until its alpha loads). */
const alphas = new Map<string, AlphaImage>()

/** Procedural alphas in the Alphas section, and the one each brush uses in place of its own. */
const alphaLibrary = loadAlphaLibrary()
const brushAlpha = new Map<BrushKind, AlphaRecipe>()
for (const [kind, id] of Object.entries(alphaLibrary.brushes)) {
  const recipe = alphaLibrary.recipes.find((r) => r.id === id)
  if (recipe) brushAlpha.set(+kind as BrushKind, recipe)
}
const PROCEDURAL_ALPHA_SIZE = 512
/** The full image of a recipe: an edit replaces it once the sliders stop (see alphaEdited). */
const recipeImages = new WeakMap<AlphaRecipe, AlphaImage>()

function recipeImage(r: AlphaRecipe): AlphaImage {
  let image = recipeImages.get(r)
  if (!image) recipeImages.set(r, (image = alphaImage(r, PROCEDURAL_ALPHA_SIZE)))
  return image
}

const recipeOf = (kind: BrushKind): AlphaRecipe | null => (kind === BrushKind.Move || kind === BrushKind.Smooth ? null : brushAlpha.get(kind) ?? null)

const alphaOf = (def: BrushDef): AlphaImage | null => {
  const recipe = recipeOf(def.kind)
  if (recipe) return recipeImage(recipe)
  return def.alpha ? alphas.get(def.alpha) ?? null : null
}

function loadBrushAlphas(): void {
  for (const name of new Set(BRUSHES.flatMap((b) => (b.alpha ? [b.alpha] : [])))) {
    loadAlpha(name).then(
      (img) => { alphas.set(name, img); refreshUI() },
      (err: Error) => toast(`Alpha ${name}: ${err.message}`)
    )
  }
}

/** Small preview of an alpha for the shelf thumbnail. */
function alphaThumbnail(img: AlphaImage): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = img.width
  c.height = img.height
  const ctx = c.getContext('2d')!
  const pixels = ctx.createImageData(img.width, img.height)
  img.data.forEach((v, i) => {
    const g = Math.round(v * 255)
    pixels.data.set([g, g, g, 255], i * 4)
  })
  ctx.putImageData(pixels, 0, 0)
  c.className = 'alpha-img'
  return c
}

// ------------------------------------------------------------------ sculpting

function strokeParams(kind: BrushKind, m: Mods): StrokeParams {
  const def = brushByKind(kind)
  const flip = m.alt ? -1 : 1
  const recipe = recipeOf(kind)
  const dig = recipe?.dig ? -1 : 1
  const sign = (kind === BrushKind.Mask ? flip : (state.additive ? 1 : -1) * flip * dig) as 1 | -1
  return { kind, sign, intensity: def.intensity * (recipe?.height ?? 1), falloff: def.falloff, calibration: def.calibration, sym: state.sym, alpha: alphaOf(def), curve: recipe ? undefined : def.curve, stamp: !!recipe && recipe.mode !== 'stroke' }
}

function activeKind(m: Mods): BrushKind {
  if (m.cmd) return BrushKind.Mask
  if (m.shift) return BrushKind.Smooth
  return state.brush
}

/** Dab radius in device px at a pen pressure; the brush size is the radius at full pressure. */
const radiusAt = (kind: BrushKind, pressure: number): number => state.brushSize * dpr * (1 - brushByKind(kind).sizePressure * (1 - pressure))

const toSamples = (dabs: PlacedDab[], kind: BrushKind, recipe: AlphaRecipe | null): DabSample[] =>
  dabs.map((d) => {
    const imprints = recipe?.mode === 'imprints'
    const [dirX, dirY] = imprints && recipe.randomRotation ? imprintDirection(d.x, d.y, recipe.seed) : [d.dirX, d.dirY]
    return { x: d.x, y: d.y, dirX, dirY, pressure: d.pressure, radiusPx: radiusAt(kind, d.pressure), baseRadiusPx: state.brushSize * dpr, spacing: imprints ? recipe.spacing : state.stabilizer.step, time: d.time }
  })

/** The cursor is over the active mesh (other meshes count as empty canvas for strokes). */
const onActive = (): boolean => engine.hover.hit && engine.hover.id === engine.currentId

/** Starts a stroke at CSS coords if the model is under the cursor. Returns false on empty canvas. */
function sculptBegin(x: number, y: number, pressure: number, time: number, m: Mods, force = false): boolean {
  const hover = engine.hover
  if (!force && !onActive()) return false
  const kind = activeKind(m)
  flushAlphaEdit()
  const params = strokeParams(kind, m)
  const recipe = recipeOf(kind)
  // Move follows the cursor directly (no string); imprints keep their own spacing.
  const sampler = new StrokeSampler(kind === BrushKind.Move ? { ...state.stabilizer, enabled: false } : recipe?.mode === 'imprints' ? { ...state.stabilizer, step: recipe.spacing } : state.stabilizer, dpr)
  const [px, py] = toDevice(x, y)
  const first: StrokePoint = { x: px, y: py, pressure, time }
  if (kind === BrushKind.Move) {
    if (!hover.hit) return false
    const depth = camera.depthOf(hover.pos)
    const radius = state.brushSize * dpr * camera.worldPerPixel(gpuCanvas.height, depth)
    library.pushEdit(engine.beginStroke(params, { center: hover.pos, radius }))
    sampler.begin(first)
    // Alt: move along the surface normal at the grab point, by the horizontal drag
    // (right = out, left = in).
    const normal = m.alt ? normalize(hover.normal) : undefined
    drag = { kind: 'sculpt', params, sampler, pressure, recipe, move: { depth, sx: px, sy: py, normal, worldPerPx: camera.worldPerPixel(gpuCanvas.height, depth) } }
  } else {
    library.pushEdit(engine.beginStroke(params), kind === BrushKind.Mask)
    if (recipe?.mode === 'stamp') {
      sampler.begin(first)
      drag = { kind: 'sculpt', params, sampler, pressure, recipe, stamp: { x: px, y: py, radius: state.brushSize * dpr, dirX: 1, dirY: 0, dragged: false, time } }
      return true
    }
    engine.addDabs(params, toSamples(sampler.begin(first), kind, recipe))
    drag = { kind: 'sculpt', params, sampler, pressure, recipe }
  }
  return true
}

/** Device-independent drag (CSS px) before a press becomes a stamp sized by hand; less is a click. */
const STAMP_MIN_DRAG = 4

/** The stamp at its current size and turn. It is one imprint, its depth set by Intensity and Height: pressure plays no part. */
function placeStamp(params: StrokeParams, s: StampDrag): void {
  engine.setStamp(params, { x: s.x, y: s.y, dirX: s.dirX, dirY: s.dirY, pressure: 1, radiusPx: s.radius, baseRadiusPx: s.radius, spacing: state.stabilizer.step, time: s.time })
}

/** Release: a press that never dragged stamps at the brush size. */
function finishStamp(): void {
  if (drag?.kind === 'sculpt' && drag.stamp && !drag.stamp.dragged) placeStamp(drag.params, drag.stamp)
}

function sculptMove(points: StrokePoint[]): void {
  if (drag?.kind !== 'sculpt') return
  const { sampler, params, move, recipe, stamp } = drag
  if (stamp) {
    const p = points[points.length - 1]
    const dx = p.x - stamp.x, dy = p.y - stamp.y
    const reach = Math.hypot(dx, dy)
    if (!stamp.dragged && reach < STAMP_MIN_DRAG * dpr) return
    stamp.dragged = true
    stamp.radius = Math.max(reach, STAMP_MIN_DRAG * dpr)
    if (reach > 0) {
      stamp.dirX = dx / reach
      stamp.dirY = dy / reach
    }
    stamp.time = p.time
    placeStamp(params, stamp)
    return
  }
  for (const p of points) {
    const dabs = sampler.move(p, radiusAt(params.kind, p.pressure))
    drag.pressure = p.pressure
    if (move) {
      // Update every input sample, not only when a dab is laid, so the drag stays continuous.
      const w = gpuCanvas.width, h = gpuCanvas.height
      const delta = move.normal
        ? scale(move.normal, (sampler.bx - move.sx) * move.worldPerPx)
        : sub(camera.unproject(sampler.bx, sampler.by, move.depth, w, h), camera.unproject(move.sx, move.sy, move.depth, w, h))
      engine.setMoveDelta(params, delta, p.time)
    } else {
      engine.addDabs(params, toSamples(dabs, params.kind, recipe))
    }
  }
}

// ------------------------------------------------------------------ recording / benchmark (calibration bench seed)

/** The view and brush settings in force when a stroke or a selection starts: replay restores them first. */
interface RecSetup {
  camera: ReturnType<Camera['snapshot']>
  viewport: [number, number]
  brush: BrushKind
  brushSize: number
  /** Size Pressure of the brush the stroke used. Missing in sessions recorded when pressure didn't change the size. */
  sizePressure?: number
  additive: boolean
  sym: boolean
  stabilizer: StabilizerSettings
  maskShape: typeof state.maskShape
  /** The brush the stroke actually used (Smooth with Shift, Mask with Cmd) and its live settings. */
  kind: BrushKind
  intensity: number
  falloff: number
  calibration: BrushCalibration
  /** The procedural alpha of the brush the stroke used, if any. */
  alpha?: AlphaRecipe
  /** The names of brushSize, additive, stabilizer and falloff in sessions recorded before December 2026. */
  drawSize?: number
  zAdd?: boolean
  lazy?: StabilizerSettings
  focal?: number
}
/**
 * Pointer samples of a stroke (CSS px). `f` is the frame the sample reached the engine in: replay hands
 * the engine the same samples per frame, so the dabs batch exactly as they did live. Synthetic bench
 * strokes carry neither `f` nor a setup and play by time.
 */
interface PointerRec { t: number; type: 'down' | 'move' | 'up'; x: number; y: number; p: number; mods: Mods; f?: number; setup?: RecSetup }
/** A stroke an agent asked for, in world coordinates (see worldStroke). */
interface WorldStroke { kind: BrushKind; path: Vec3[]; radius: number; strength: number; sign: 1 | -1; sym: boolean; repeat: number; back: Vec3; up: Vec3 }
/** Many short strokes an agent laid over an area, pass after pass (see worldHatch). `probe`: points where the surface's rise is measured. */
/** `flatten`: Polish toward the plane through the surface under `rim`, the area's edge; `midline`: the plane is kept symmetric across x = 0. */
interface WorldHatch { kind: BrushKind; passes: { points: Vec3[]; pressure: number[] }[][]; radius: number; strength: number; sign: 1 | -1; sym: boolean; back: Vec3; up: Vec3; probe: Vec3[]; flatten?: { rim: Vec3[]; midline: boolean } }
/** Everything else that changes the shape: gizmo drags (W / E / R), masks, levels, undo. */
type ActionRec = { t: number } & (
  | { type: 'transform'; rows: number[] }
  | { type: 'moveRegion'; center: Vec3; radius: number; delta: Vec3; sym: boolean }
  | { type: 'scaleRegion'; center: Vec3; radius: number; scale: Vec3; sym: boolean }
  | { type: 'rbfDeform'; data: number[]; count: number; center: Vec3; radius: number }
  | ({ type: 'worldStroke' } & WorldStroke)
  | ({ type: 'worldHatch' } & WorldHatch)
  | { type: 'noiseApply'; scale: number; strength: number; curve: CurvePoint[] }
  | { type: 'maskSelect'; points: [number, number][]; value: number; setup: RecSetup }
  | { type: 'visSelect'; points: [number, number][]; mode: typeof SELECT_SHOW | typeof SELECT_HIDE; setup: RecSetup }
  | { type: 'showAll' }
  | { type: 'maskInvert' | 'maskClear' | 'maskBlur' | 'subdivide' | 'unsubdivide' | 'deleteHigher' | 'undo' | 'redo' }
  | { type: 'level'; level: number }
)
type RecEvent = PointerRec | ActionRec
type Untimed<E> = E extends ActionRec ? Omit<E, 't'> : never
interface Recording {
  version: 2
  events: RecEvent[]
  /** Quads of the active mesh when recording started: replay gives the same shape only from the same start. */
  startQuads?: number
}
let recording: Recording | null = null
let recStart = 0
let replaying = false
/** An agent's tool is running: the viewport ignores the pointer, like during a replay. */
let agentHolds = false
/** Pause waits for the stroke in progress to end; until Resume the view can be moved but nothing sculpted. */
let replayPaused = false
let replayStopped = false
/** Strokes and actions of the running replay not finished yet. */
let replayStepsLeft = 0
/** Frames rendered so far, for PointerRec.f. */
let frameNo = 0
let lastRecording: Recording | null = null
let benchResult = ''

/** A long session is tens of MB of samples: it goes to a file in the app's private storage, not to localStorage. */
const REC_FILE = 'recording.json'

async function loadRecording(): Promise<Recording | null> {
  localStorage.removeItem('prassitele.recording') // the stroke-only format kept there before
  try {
    const dir = await navigator.storage.getDirectory()
    const r = JSON.parse(await (await (await dir.getFileHandle(REC_FILE)).getFile()).text()) as Recording
    return r.version === 2 ? r : null
  } catch {
    return null
  }
}

async function saveRecording(json: string): Promise<void> {
  try {
    const dir = await navigator.storage.getDirectory()
    const file = await (await dir.getFileHandle(REC_FILE, { create: true })).createWritable()
    await file.write(json)
    await file.close()
  } catch (err) {
    toast(`Recording not saved to disk: ${(err as Error).message}`)
  }
}

function recSetup(kind: BrushKind): RecSetup {
  const def = brushByKind(kind)
  return {
    camera: camera.snapshot(), viewport: [viewport.clientWidth, viewport.clientHeight], brush: state.brush, brushSize: state.brushSize, sizePressure: def.sizePressure,
    additive: state.additive, sym: state.sym, stabilizer: { ...state.stabilizer }, maskShape: state.maskShape,
    kind, intensity: def.intensity, falloff: def.falloff, calibration: { ...def.calibration }, alpha: recipeOf(kind) ?? undefined
  }
}

function applySetup(s: RecSetup): void {
  camera.restore(s.camera)
  Object.assign(state, { brush: s.brush, brushSize: s.brushSize ?? s.drawSize, additive: s.additive ?? s.zAdd ?? true, sym: s.sym, maskShape: s.maskShape })
  Object.assign(state.stabilizer, s.stabilizer ?? s.lazy)
  const def = brushByKind(s.kind)
  def.intensity = s.intensity
  def.falloff = s.falloff ?? s.focal ?? 0
  def.sizePressure = s.sizePressure ?? 0
  if (s.alpha) brushAlpha.set(s.kind, s.alpha)
  else brushAlpha.delete(s.kind)
  Object.assign(def.calibration, { tilt: 0, round: 0 }, s.calibration) // sessions from before Tilt and Round have neither
  refreshUI()
}

function record(type: PointerRec['type'], x: number, y: number, p: number, setup?: RecSetup): void {
  if (recording && !replaying) recording.events.push({ t: performance.now() - recStart, type, x, y, p, mods: { ...mods }, f: frameNo, setup })
}

/** An agent is trying variants: what it does and undoes stays out of the recording. */
let recordQuiet = false

function recordAction(a: Untimed<ActionRec>): void {
  if (recording && !replaying && !recordQuiet) recording.events.push({ ...a, t: performance.now() - recStart } as ActionRec)
}

const nextFrame = (): Promise<number> => new Promise((r) => requestAnimationFrame(r))

async function waitForHover(x: number, y: number): Promise<boolean> {
  engine.hoverPixel = toDevice(x, y)
  for (let i = 0; i < 6; i++) {
    await nextFrame()
    const h = engine.hover
    if (h.px === engine.hoverPixel[0] && h.py === engine.hoverPixel[1]) return h.hit
  }
  return engine.hover.hit
}

const isPointer = (e: RecEvent): e is PointerRec => e.type === 'down' || e.type === 'move' || e.type === 'up'

/** One step of a replay ends with this event: a stroke's release or an action. */
const endsStep = (e: RecEvent): boolean => !isPointer(e) || e.type === 'up'

function replayStepDone(): void {
  if (!replaying) return
  replayStepsLeft--
  refreshUI()
}

/**
 * A running replay owns the strokes, the hover pixel and the view: the real pointer over the viewport
 * would feed its strokes, end them, or make it read the hover of the wrong pixel and skip them.
 * While paused the view is free again, once the stroke in progress has ended.
 */
const replayHoldsViewport = (): boolean => agentHolds || (replaying && (!replayPaused || drag?.kind === 'sculpt'))

/** Plays a timeline of synthetic or recorded events through the real stroke pipeline. */
async function playEvents(events: RecEvent[]): Promise<{ frames: number; ms: number }> {
  let i = 0
  let frames = 0
  let t0 = 0
  const started = performance.now()
  while (i < events.length && !replayStopped) {
    if (replayPaused && drag?.kind !== 'sculpt') {
      const pausedAt = performance.now()
      while (replayPaused && !replayStopped) await nextFrame()
      t0 += performance.now() - pausedAt
      continue
    }
    const e = events[i]
    if (!isPointer(e)) {
      await playAction(e)
      i++
      replayStepDone()
      continue
    }
    if (e.type === 'down') {
      if (e.setup) {
        applySetup(e.setup)
        // Let hover readbacks issued under the previous view land before reading the new one.
        engine.hoverPixel = [-1, -1]
        for (let k = 0; k < 3; k++) await nextFrame()
      }
      if (await waitForHover(e.x, e.y)) sculptBegin(e.x, e.y, e.p, performance.now(), e.mods)
      t0 = performance.now() - e.t
      i++
      continue
    }
    const now = performance.now()
    const batch: StrokePoint[] = []
    const due = (ev: PointerRec): boolean => (e.f !== undefined ? ev.f === e.f : ev.t + t0 <= now)
    let up = false
    for (let ev = events[i]; !up && i < events.length && isPointer(ev) && ev.type !== 'down' && due(ev); ev = events[++i]) {
      if (ev.type === 'move') batch.push({ x: ev.x * dpr, y: ev.y * dpr, pressure: ev.p, time: now })
      else up = true
    }
    // The stroke's last samples land before the release that ends it.
    if (batch.length) sculptMove(batch)
    if (up) {
      finishStamp()
      drag = null
      replayStepDone()
    }
    await nextFrame()
    frames++
  }
  drag = null
  return { frames, ms: performance.now() - started }
}

async function playAction(a: ActionRec): Promise<void> {
  switch (a.type) {
    case 'transform': bakeTransform(new Float32Array(a.rows), performance.now()); break
    case 'moveRegion': moveRegion(a.center, a.radius, a.delta, a.sym); break
    case 'scaleRegion': scaleRegion(a.center, a.radius, a.scale, a.sym); break
    case 'rbfDeform': rbfDeform(new Float32Array(a.data), a.count, { center: a.center, radius: a.radius }); break
    case 'worldStroke': await worldStroke(a); break
    case 'worldHatch': await worldHatch(a); break
    case 'noiseApply': bakeNoise(createNoise(a)); break
    case 'maskSelect':
      applySetup(a.setup)
      library.pushEdit(engine.maskSelect(selectionBitmap(a.points), a.value), true)
      break
    case 'visSelect':
      applySetup(a.setup)
      library.pushEdit(engine.visibilitySelect(selectionBitmap(a.points), a.mode), true)
      break
    case 'showAll': library.pushEdit(engine.showAll(), true); break
    case 'maskInvert': library.pushEdit(engine.maskInvert(), true); break
    case 'maskClear': library.pushEdit(engine.maskClear(), true); break
    case 'maskBlur': library.pushEdit(engine.maskBlur(), true); break
    case 'subdivide': await subdivide(); break
    case 'unsubdivide': await unsubdivide(); break
    case 'level': await setLevel(a.level); break
    case 'deleteHigher': deleteHigher(); break
    case 'undo': await undo(); break
    case 'redo': await redo(); break
  }
}

/** Figure-eight stroke over the viewport center at 120 Hz input. */
function benchEvents(duration: number, m: Mods = { alt: false, shift: false, cmd: false }): RecEvent[] {
  const w = viewport.clientWidth, h = viewport.clientHeight
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.22
  const events: RecEvent[] = []
  for (let t = 0; t <= duration; t += 1000 / 120) {
    const a = (t / duration) * Math.PI * 4
    events.push({ t, type: t === 0 ? 'down' : 'move', x: cx + Math.sin(a) * r, y: cy + Math.sin(2 * a) * r * 0.45, p: 1, mods: m })
  }
  events.push({ t: duration + 10, type: 'up', x: 0, y: 0, p: 0, mods: m })
  return events
}

interface StrokeStats {
  fps: number
  sculptMs: number
  sculptP95: number
  /** GPU ms per input dab (symmetry included): independent of the frame rate. */
  msPerDab: number
  latency: number
  latencyP95: number
}

async function measureStroke(events: RecEvent[]): Promise<StrokeStats> {
  engine.resetStats()
  const { frames, ms } = await playEvents(events)
  for (let i = 0; i < 4; i++) await nextFrame() // let the last timestamps / latencies land
  const s = engine.stats
  const samples = engine.sculptSamples
  const sorted = samples.map((x) => x.ms).sort((a, b) => a - b)
  const total = sorted.reduce((a, b) => a + b, 0)
  const dabs = samples.reduce((a, x) => a + x.dabs, 0)
  return {
    fps: (frames / ms) * 1000,
    sculptMs: total / Math.max(1, sorted.length),
    sculptP95: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0,
    msPerDab: dabs ? total / dabs : 0,
    latency: s.latencyAvgMs,
    latencyP95: s.latencyP95Ms
  }
}

const formatStats = (s: StrokeStats): string =>
  `GPU sculpt ${s.sculptMs.toFixed(2)} ms/frame (p95 ${s.sculptP95.toFixed(2)})` +
  (s.msPerDab ? `, ${s.msPerDab.toFixed(3)} ms/dab` : '') +
  ` · latency ${s.latency.toFixed(1)} ms (p95 ${s.latencyP95.toFixed(1)}) · ${s.fps.toFixed(0)} fps`

async function runBenchmark(): Promise<void> {
  benchResult = 'Running…'
  refreshUI()
  const s = await measureStroke(benchEvents(3000))
  benchResult = `${engine.quadCount.toLocaleString('en')} quad · ${brushByKind(state.brush).name}\n${formatStats(s).replaceAll(' · ', '\n')}`
  refreshUI()
}

/**
 * GPU bench: the same automatic stroke on spheres of 100k / 1M / 4M quads
 * (explicit meshes) and 16M / 66M quads (grids),
 * for Clay Build, Smooth and Move. Each sphere is a temporary Tool, removed afterwards.
 */
async function runGpuBench(): Promise<string> {
  const sizes = [
    { label: '100k', n: 130, divide: 0 },
    { label: '1M', n: 408, divide: 0 },
    { label: '4M', n: 408, divide: 1 },
    // Grid levels of a 1k sphere.
    { label: '16M', n: 13, divide: 7 },
    { label: '66M', n: 13, divide: 8 }
  ]
  const brushes: [string, BrushKind, Mods][] = [
    ['Clay Build', BrushKind.ClayBuild, { alt: false, shift: false, cmd: false }],
    ['Smooth', BrushKind.ClayBuild, { alt: false, shift: true, cmd: false }],
    ['Move', BrushKind.Move, { alt: false, shift: false, cmd: false }]
  ]
  const saved = { brush: state.brush, sym: state.sym, brushSize: state.brushSize, camera: camera.snapshot() }
  const original = library.current
  const lines: string[] = []
  library.setSolo(true)
  benchResult = 'GPU benchmark running…'
  refreshUI()
  for (const size of sizes) {
    await withLoading(`Benchmark: ${size.label} sphere…`, () => library.add(`Benchmark ${size.label}`, createQuadSphere(size.n)))
    const tool = library.current!
    for (let i = 0; i < size.divide; i++) await library.subdivide()
    camera.frame([0, 0, 0], 1)
    state.sym = true
    state.brushSize = 64
    for (const [name, kind, m] of brushes) {
      state.brush = kind
      refreshUI()
      const s = await measureStroke(benchEvents(2000, m))
      lines.push(`${engine.quadCount.toLocaleString('en')} quad · ${name}: ${formatStats(s)}`)
      benchResult = lines.join('\n')
      refreshUI()
    }
    await library.remove(tool)
  }
  Object.assign(state, { brush: saved.brush, sym: saved.sym, brushSize: saved.brushSize })
  camera.restore(saved.camera)
  if (original) await library.select(original)
  library.setSolo(false)
  refreshUI()
  console.log(`[gpu bench]\n${benchResult}`)
  return benchResult
}

/** Replays the last recording on the active mesh: strokes, gizmo drags, masks, levels and undo, in order. */
async function replayRecording(): Promise<void> {
  const r = lastRecording
  if (!r || replaying) return toast(r ? 'Replay already running' : 'No recording')
  const sizes = r.events.flatMap((e) => ('setup' in e && e.setup ? [e.setup.viewport.join('×')] : []))
  if (r.startQuads !== undefined && r.startQuads !== engine.quadCount) {
    toast(`The session starts from ${r.startQuads.toLocaleString('en')} quads, the active mesh has ${engine.quadCount.toLocaleString('en')}: the result will differ`)
  } else if (sizes.some((s) => s !== `${viewport.clientWidth}×${viewport.clientHeight}`)) {
    toast('Different viewport size: the replay is approximate')
  }
  replaying = true
  replayPaused = replayStopped = false
  replayStepsLeft = r.events.filter(endsStep).length
  refreshUI()
  try {
    await playEvents(r.events)
  } finally {
    replaying = false
    replayPaused = false
    refreshUI()
  }
  toast(replayStopped ? 'Replay stopped' : 'Replay finished')
}

/** Keeps a finished recording as the last one and saves it as a session PNG in record/, pictured as it ends. */
async function storeSession(r: Recording): Promise<void> {
  lastRecording = r
  const json = JSON.stringify(r)
  void saveRecording(json)
  try {
    const png = Uint8Array.from(atob((await engine.captureThumbnail(512, true)).split(',')[1]), (c) => c.charCodeAt(0))
    const bytes = await embedSession(png, json)
    const name = window.host ? await window.host.saveSession(bytes) : downloadSession(bytes)
    toast(`Session saved: record/${name} · ${r.events.length} events`)
  } catch (err) {
    toast(`Session not saved: ${(err as Error).message}`)
  }
}

/** Browser fallback (no Electron host): the session PNG goes to Downloads. */
function downloadSession(bytes: Uint8Array<ArrayBuffer>): string {
  const name = `session-${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '')}.png`
  const a = el('a', { href: URL.createObjectURL(new Blob([bytes], { type: 'image/png' })), download: name })
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000)
  return name
}

/** Browser fallback: a plain file input. */
function pickSessionFile(): Promise<{ name: string; bytes: Uint8Array<ArrayBuffer> } | null> {
  return new Promise((resolve) => {
    const input = el('input', { type: 'file', accept: '.png' })
    input.onchange = async () => {
      const file = input.files?.[0]
      resolve(file ? { name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) } : null)
    }
    input.oncancel = () => resolve(null)
    input.click()
  })
}

/** Load Sculpting Session: a session PNG from record/ becomes the recording that Riproduci plays. */
async function loadSession(): Promise<void> {
  if (recording || replaying) return toast('Stop the recording or the replay before loading a session')
  const file = window.host ? await window.host.openSession() : await pickSessionFile()
  if (!file) return
  try {
    const json = await extractSession(file.bytes)
    const r = json ? (JSON.parse(json) as Recording) : null
    if (r?.version !== 2) return toast(`${file.name} is not a Prassitele session`)
    lastRecording = r
    void saveRecording(json!)
    const start = r.startQuads !== undefined ? ` · starts from ${r.startQuads.toLocaleString('en')} quads` : ''
    toast(`Loaded ${file.name}: ${r.events.length} events${start} · Play to replay it`)
  } catch (err) {
    toast(`${file.name}: ${(err as Error).message}`)
  }
  refreshUI()
}

// ------------------------------------------------------------------ gizmo (W / E / R)

const gizmoView = (): GizmoView => ({ camera, project, width: viewport.clientWidth, height: viewport.clientHeight, dpr })

function setMode(mode: typeof state.mode): void {
  state.mode = mode
  if (mode !== 'draw') {
    gizmo.mode = mode
    if (gizmoTool !== library.current) void centerGizmo(true)
  }
  refreshUI()
}

/** Pivot at the bounds center of the active mesh's unmasked part (all of it when nothing is free, or with freeOnly off). */
async function centerGizmo(freeOnly: boolean): Promise<void> {
  if (centering) return
  centering = true
  try {
    const tool = library.current
    let b = await engine.measureBounds(freeOnly)
    if (b && !b.count && freeOnly) b = await engine.measureBounds(false)
    if (b?.count && tool === library.current) {
      gizmo.pivot = [0, 1, 2].map((c) => (b.min[c] + b.max[c]) / 2) as Vec3
      gizmoTool = tool
    }
  } finally {
    centering = false
  }
}

const gizmoParams = (): StrokeParams => ({ kind: BrushKind.Move, sign: 1, intensity: 1, falloff: 0, calibration: { depth: 0, fill: 1, clamp: 1, shape: 2 }, sym: false })

/** Bakes a gizmo transform into the active mesh's samples (one undo step). */
function bakeTransform(rows: Float32Array, time: number): void {
  recordAction({ type: 'transform', rows: [...rows] })
  const params = gizmoParams()
  library.pushEdit(engine.beginTransform(params))
  engine.setTransform(params, rows, time)
  library.scheduleThumb()
}

/** A Move of a sphere given in world coordinates, as an LLM agent asks for it (one undo step). */
function moveRegion(center: Vec3, radius: number, delta: Vec3, sym: boolean): void {
  recordAction({ type: 'moveRegion', center, radius, delta, sym })
  const params = { ...gizmoParams(), sym }
  library.pushEdit(engine.beginStroke(params, { center, radius }))
  engine.setMoveDelta(params, delta, performance.now())
  library.scheduleThumb()
}

/** A soft scale of a sphere around its center, as an LLM agent asks for it (one undo step). */
function scaleRegion(center: Vec3, radius: number, factors: Vec3, sym: boolean): void {
  recordAction({ type: 'scaleRegion', center, radius, scale: factors, sym })
  const params = { ...gizmoParams(), sym }
  const rows = new Float32Array(12)
  for (let r = 0; r < 3; r++) {
    rows[r * 5] = factors[r]
    rows[r * 4 + 3] = center[r] * (1 - factors[r])
  }
  library.pushEdit(engine.beginStroke(params, { center, radius }))
  engine.setSoftTransform(params, rows, performance.now())
  library.scheduleThumb()
}

/**
 * A deformation an agent solved from handles and pins (see rbf.ts), mirrors already among the centers:
 * the tiles inside `sphere` are saved for undo, then moved by the field (one undo step).
 */
function rbfDeform(data: Float32Array, count: number, sphere: { center: Vec3; radius: number }): void {
  recordAction({ type: 'rbfDeform', data: [...data], count, center: sphere.center, radius: sphere.radius })
  const params = gizmoParams()
  library.pushEdit(engine.beginStroke(params, sphere))
  engine.setRbfDeform(params, data, count, performance.now())
  library.scheduleThumb()
}

/** Dab spacing of a world stroke, as a fraction of the diameter: the stabilizer's default. */
const WORLD_STROKE_SPACING = 0.05
const WORLD_STROKE_MAX_DABS = 2000

/**
 * A brush stroke along a path in world coordinates, as an LLM agent asks for it (one undo step). Dabs
 * land on what the last frame shows at their pixel, so the camera looks along the view, orthographic
 * and fitted to the path, for at least one frame first, and until the last dab is applied.
 */
async function worldStroke(s: WorldStroke): Promise<{ dabs: number; hits: number; farthest: number }> {
  const mid: Vec3 = [0, 1, 2].map((a) => {
    const values = s.path.map((p) => p[a])
    return (Math.min(...values) + Math.max(...values)) / 2
  }) as Vec3
  const reach = Math.max(...s.path.map((p) => Math.hypot(p[0] - mid[0], p[1] - mid[1], p[2] - mid[2])))
  const extent = 2 * (reach + s.radius * 1.5)
  const shot = camera.snapshot()
  try {
    const w = gpuCanvas.width, h = gpuCanvas.height
    const right = cross(s.up, s.back)
    camera.ortho = true
    camera.target = mid
    camera.orientation = quatFromBasis(right, s.up, s.back)
    camera.distance = (extent * h) / (Math.min(w, h) * 2 * Math.tan(camera.fovY / 2))
    await nextFrame()
    await nextFrame()
    const perPx = camera.worldPerPixel(h)

    // The path walked at the dab spacing; a single point is one press.
    let length = 0
    for (let i = 1; i < s.path.length; i++) length += Math.hypot(...sub(s.path[i], s.path[i - 1]))
    const step = Math.max(s.radius * 2 * WORLD_STROKE_SPACING, length / WORLD_STROKE_MAX_DABS)
    const samples: { p: Vec3; dir: Vec3 }[] = []
    for (let i = 0; i + 1 < s.path.length; i++) {
      const edge = sub(s.path[i + 1], s.path[i])
      const n = Math.max(1, Math.round(Math.hypot(...edge) / step))
      for (let k = 0; k < n; k++) samples.push({ p: [s.path[i][0] + (edge[0] * k) / n, s.path[i][1] + (edge[1] * k) / n, s.path[i][2] + (edge[2] * k) / n], dir: edge })
    }
    samples.push({ p: s.path[s.path.length - 1], dir: s.path.length > 1 ? sub(s.path[s.path.length - 1], s.path[s.path.length - 2]) : right })

    const pixels = samples.map(({ p }): [number, number] => {
      const d = sub(p, mid)
      return [w / 2 + dot(d, right) / perPx, h / 2 - dot(d, s.up) / perPx]
    })
    const picks = await engine.pickPixels(pixels)
    const def = brushByKind(s.kind)
    const radiusPx = s.radius / perPx
    const dabs: DabSample[] = []
    let farthest = 0
    samples.forEach(({ p, dir }, i) => {
      const pick = picks[i]
      if (!pick.hit || pick.id !== engine.currentId) return
      farthest = Math.max(farthest, Math.hypot(...sub(pick.pos, p)))
      const dx = dot(dir, right), dy = -dot(dir, s.up), n = Math.hypot(dx, dy) || 1
      dabs.push({ x: pixels[i][0], y: pixels[i][1], dirX: n > 1e-6 ? dx / n : 1, dirY: dy / n, pressure: 1, radiusPx, baseRadiusPx: radiusPx, spacing: WORLD_STROKE_SPACING, time: performance.now() })
    })
    if (dabs.length) {
      recordAction({ type: 'worldStroke', ...s })
      // The brush as it comes, not the alpha, the size, the Tilt or the Round the user chose for it.
      const params: StrokeParams = { kind: s.kind, sign: s.sign, intensity: def.intensity * s.strength, falloff: def.falloff, calibration: { ...def.calibration, tilt: 0, round: 0 }, sym: s.sym, alpha: def.alpha ? alphas.get(def.alpha) ?? null : null, curve: def.curve, stamp: false }
      library.pushEdit(engine.beginStroke(params), s.kind === BrushKind.Mask)
      for (let r = 0; r < s.repeat; r++) engine.addDabs(params, dabs)
      await engine.measureBounds(false) // queued after the dabs: they are all applied when it answers
      library.scheduleThumb()
    }
    return { dabs: samples.length * s.repeat, hits: dabs.length * s.repeat, farthest }
  } finally {
    camera.restore(shot)
  }
}

/**
 * Hatching as an LLM agent asks for it (one undo step): every pass is a set of short strokes, laid on
 * what the last frame shows like worldStroke. Two frames go by between passes, so each one builds on the
 * surface the one before left. The camera stays put for the whole call.
 */
/** The plane through points that fits them best (least squares), its normal turned toward `toward`. */
function fitPlane(points: Vec3[], toward: Vec3): { point: Vec3; normal: Vec3 } {
  const c: Vec3 = [0, 1, 2].map((a) => points.reduce((sum, p) => sum + p[a], 0) / points.length) as Vec3
  const m = [0, 0, 0, 0, 0, 0, 0, 0, 0]
  for (const p of points) {
    const d = sub(p, c)
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) m[r * 3 + k] += d[r] * d[k]
  }
  // The smallest eigenvector of the covariance is the largest of (trace - covariance): power iteration.
  const tr = m[0] + m[4] + m[8]
  let n: Vec3 = [...toward]
  for (let it = 0; it < 64; it++) {
    const next: Vec3 = [0, 1, 2].map((r) => tr * n[r] - (m[r * 3] * n[0] + m[r * 3 + 1] * n[1] + m[r * 3 + 2] * n[2])) as Vec3
    const len = Math.hypot(...next)
    if (len < 1e-12) break
    n = [next[0] / len, next[1] / len, next[2] / len]
  }
  if (dot(n, toward) < 0) n = [-n[0], -n[1], -n[2]]
  return { point: c, normal: n }
}

async function worldHatch(s: WorldHatch): Promise<{ dabs: number; hits: number; rise: { mean: number; max: number; min: number; samples: number } | null; plane: { point: Vec3; normal: Vec3 } | null }> {
  const all = s.passes.flat().flatMap((l) => l.points).concat(s.probe, s.flatten?.rim ?? [])
  const lo: Vec3 = [0, 1, 2].map((a) => Math.min(...all.map((p) => p[a]))) as Vec3
  const hi: Vec3 = [0, 1, 2].map((a) => Math.max(...all.map((p) => p[a]))) as Vec3
  const mid: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]
  const reach = Math.max(...all.map((p) => Math.hypot(p[0] - mid[0], p[1] - mid[1], p[2] - mid[2])))
  const extent = 2 * (reach + s.radius * 1.5)
  const shot = camera.snapshot()
  try {
    const w = gpuCanvas.width, h = gpuCanvas.height
    const right = cross(s.up, s.back)
    camera.ortho = true
    camera.target = mid
    camera.orientation = quatFromBasis(right, s.up, s.back)
    camera.distance = (extent * h) / (Math.min(w, h) * 2 * Math.tan(camera.fovY / 2))
    await nextFrame()
    await nextFrame()
    const perPx = camera.worldPerPixel(h)
    const toPx = (p: Vec3): [number, number] => {
      const d = sub(p, mid)
      return [w / 2 + dot(d, right) / perPx, h / 2 - dot(d, s.up) / perPx]
    }
    const probePx = s.probe.map(toPx)
    const before = probePx.length ? await engine.pickPixels(probePx) : []

    const def = brushByKind(s.kind)
    // The plane spans the edge of the area: it cuts what bulges inside and reaches the surface at the
    // edge, so it leaves a facet rather than a crater.
    let plane: { point: Vec3; normal: Vec3 } | null = null
    if (s.flatten) {
      const picks = await engine.pickPixels(s.flatten.rim.map(toPx))
      const seen = picks.filter((b) => b.hit && b.id === engine.currentId).map((b) => b.pos)
      if (seen.length >= 6) {
        const fit = fitPlane(seen, s.back)
        if (s.flatten.midline) {
          // An area across x = 0 was probed on one side: its plane must be its own mirror.
          fit.point[0] = 0
          fit.normal = normalize([0, fit.normal[1], fit.normal[2]])
        }
        plane = fit
      }
    }
    const params: StrokeParams = { kind: s.kind, sign: s.sign, intensity: def.intensity * s.strength, falloff: def.falloff, calibration: { ...def.calibration, tilt: 0, round: 0 }, sym: s.sym, alpha: def.alpha ? alphas.get(def.alpha) ?? null : null, curve: def.curve, stamp: false, plane: plane ?? undefined }
    const radiusPx = s.radius / perPx
    const step = s.radius * 2 * WORLD_STROKE_SPACING
    let total = 0, hits = 0, begun = false
    for (const pass of s.passes) {
      // Each line walked at the dab spacing, its pressure interpolated between its points.
      const lines = pass.map((line) => {
        const out: { p: Vec3; pressure: number; dir: Vec3 }[] = []
        for (let i = 0; i + 1 < line.points.length; i++) {
          const a = line.points[i], edge = sub(line.points[i + 1], a)
          const n = Math.max(1, Math.round(Math.hypot(...edge) / step))
          for (let k = 0; k < n; k++) {
            const t = k / n
            out.push({ p: [a[0] + edge[0] * t, a[1] + edge[1] * t, a[2] + edge[2] * t], pressure: line.pressure[i] + (line.pressure[i + 1] - line.pressure[i]) * t, dir: edge })
          }
        }
        const last = line.points.length - 1
        out.push({ p: line.points[last], pressure: line.pressure[last], dir: last ? sub(line.points[last], line.points[last - 1]) : right })
        return out
      })
      const flat = lines.flat()
      const picks = await engine.pickPixels(flat.map(({ p }) => toPx(p)))
      let at = 0
      for (const line of lines) {
        const dabs: DabSample[] = []
        for (const { p, pressure, dir } of line) {
          const pick = picks[at++]
          total++
          if (!pick.hit || pick.id !== engine.currentId || pressure <= 0) continue
          const [x, y] = toPx(p)
          const dx = dot(dir, right), dy = -dot(dir, s.up), n = Math.hypot(dx, dy) || 1
          dabs.push({ x, y, dirX: n > 1e-6 ? dx / n : 1, dirY: dy / n, pressure, radiusPx, baseRadiusPx: radiusPx, spacing: WORLD_STROKE_SPACING, time: performance.now() })
        }
        if (!dabs.length) continue
        if (!begun) {
          recordAction({ type: 'worldHatch', ...s })
          library.pushEdit(engine.beginStroke(params), s.kind === BrushKind.Mask)
          begun = true
        }
        engine.addDabs(params, dabs)
        hits += dabs.length
      }
      if (begun) {
        await nextFrame()
        await nextFrame()
      }
    }
    if (!begun) return { dabs: total, hits: 0, rise: null, plane }
    await engine.measureBounds(false) // queued after the dabs: they are all applied when it answers
    library.scheduleThumb()
    await nextFrame()
    await nextFrame()
    let rise: { mean: number; max: number; min: number; samples: number } | null = null
    if (probePx.length) {
      const after = await engine.pickPixels(probePx)
      const d: number[] = []
      before.forEach((b, i) => {
        const a = after[i]
        if (b.hit && a.hit && b.id === engine.currentId && a.id === engine.currentId) d.push(dot(sub(a.pos, b.pos), s.back))
      })
      if (d.length) rise = { mean: d.reduce((x, y) => x + y, 0) / d.length, max: Math.max(...d), min: Math.min(...d), samples: d.length }
    }
    return { dabs: total, hits, rise, plane }
  } finally {
    camera.restore(shot)
  }
}

function maskOp(op: 'maskInvert' | 'maskClear' | 'maskBlur'): void {
  recordAction({ type: op })
  library.pushEdit(engine[op](), true)
}

/** Apply to Mesh: the noise becomes geometry of the shown level (one undo step), masked parts excluded. */
function bakeNoise(noise: NoiseSettings): void {
  recordAction({ type: 'noiseApply', scale: noise.scale, strength: noise.strength, curve: noise.curve })
  const params = gizmoParams()
  library.pushEdit(engine.beginTransform(params))
  engine.applyNoise(params, noise)
  library.scheduleThumb()
}

async function selectMesh(id: number): Promise<void> {
  const tool = library.tools.find((t) => t.id === id)
  if (!tool || tool === library.current) return
  await library.select(tool)
  if (state.mode !== 'draw') await centerGizmo(true)
}

// ------------------------------------------------------------------ input

function startNav(mode: 'rotate' | 'pan' | 'zoom', x: number, y: number, locked = false): void {
  drag = { kind: 'nav', mode, locked, x, y, free: [...camera.orientation] }
}

function navMove(d: Extract<Drag, { kind: 'nav' }>, x: number, y: number, e: PointerEvent): void {
  const dx = x - d.x, dy = y - d.y
  d.x = x
  d.y = y
  if (!d.locked) {
    // Alt+drag = move; releasing Alt while dragging = zoom.
    if (d.mode === 'rotate' && e.altKey) d.mode = 'pan'
    else if (d.mode === 'pan' && !e.altKey) d.mode = 'zoom'
  }
  if (d.mode === 'rotate') {
    camera.orientation = d.free
    camera.rotate(dx, dy)
    d.free = [...camera.orientation]
    if (e.shiftKey) camera.snapToAxis()
  } else if (d.mode === 'pan') {
    camera.pan(dx * dpr, dy * dpr, gpuCanvas.height)
  } else {
    camera.zoom(dy)
  }
}

function bindViewport(): void {
  const local = (e: PointerEvent | WheelEvent | MouseEvent): [number, number] => {
    const r = gpuCanvas.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }
  const pressureOf = (e: PointerEvent): number => (e.pointerType === 'pen' ? Math.max(0.02, e.pressure) : 1)

  viewport.addEventListener('contextmenu', (e) => e.preventDefault())
  viewport.addEventListener('pointerenter', () => (cursor.inside = true))
  viewport.addEventListener('pointerleave', () => {
    cursor.inside = false
    if (!drag && !replayHoldsViewport()) engine.hoverPixel = [-1, -1]
  })

  viewport.addEventListener('pointerdown', (e) => {
    if (replayHoldsViewport()) return
    closePopup()
    if (adjust) {
      endAdjust()
      return
    }
    const [x, y] = local(e)
    viewport.setPointerCapture(e.pointerId)
    syncMods(e)
    if (e.button === 2 || e.button === 1) {
      startNav(e.altKey ? 'pan' : 'rotate', x, y)
      return
    }
    if (e.button !== 0) return
    if (reference.shown && reference.loaded && !reference.locked && e.altKey && !mods.cmd && !mods.shift) {
      drag = { kind: 'reference', mode: 'move', x, y }
      return
    }
    const hover = engine.hover
    const gizmoMode = state.mode !== 'draw' && !mods.cmd
    if (replayPaused) {
      startNav(e.altKey ? 'pan' : 'rotate', x, y)
      return
    }
    const handle = gizmoMode ? gizmo.pick(gizmoView(), x, y) : null
    if (handle) {
      gizmo.beginDrag(gizmoView(), handle, x, y)
      drag = { kind: 'gizmo', alt: mods.alt, result: null }
      return
    }
    // Cmd+Shift: show / hide with a Rect / Lasso, from anywhere.
    if (mods.cmd && mods.shift) {
      if (library.current) drag = { kind: 'visSelect', x0: x, y0: y, moved: false, points: [[x, y]] }
      return
    }
    // Option+Shift+click selects the mesh under the cursor (before Shift's Smooth and Alt's Subtract);
    // in gizmo modes a click on a surface places the pivot.
    const pickMesh = mods.alt && mods.shift
    if (hover.hit && !mods.cmd && (pickMesh || gizmoMode)) {
      drag = { kind: 'pick', x0: x, y0: y, pos: hover.pos, select: pickMesh && hover.id !== engine.currentId ? hover.id : null }
      return
    }
    if (gizmoMode) {
      startNav(e.altKey ? 'pan' : 'rotate', x, y)
      return
    }
    if (mods.cmd && !mods.alt && onActive()) {
      drag = { kind: 'maskPress', x0: x, y0: y, pressure: pressureOf(e), time: e.timeStamp }
      return
    }
    if (sculptBegin(x, y, pressureOf(e), e.timeStamp, mods)) {
      record('down', x, y, pressureOf(e), recSetup(activeKind(mods)))
      return
    }
    if (mods.cmd) drag = { kind: 'maskEmpty', x0: x, y0: y, moved: false, points: [[x, y]] }
    else startNav(e.altKey ? 'pan' : 'rotate', x, y)
  })

  viewport.addEventListener('pointermove', (e) => {
    const [x, y] = local(e)
    cursor = { x, y, inside: true }
    if (replayHoldsViewport()) return
    if (adjust) {
      updateAdjust(x)
      return
    }
    engine.hoverPixel = toDevice(x, y)
    if (!drag) {
      gizmo.hover = state.mode !== 'draw' && !mods.cmd ? gizmo.pick(gizmoView(), x, y) : null
      return
    }
    if (drag.kind === 'maskPress') {
      if (Math.hypot(x - drag.x0, y - drag.y0) <= 4 || !mods.cmd) return
      const { x0, y0, pressure, time } = drag
      sculptBegin(x0, y0, pressure, time, mods, true)
      record('down', x0, y0, pressure, recSetup(activeKind(mods)))
    }
    if (drag.kind === 'reference') {
      if (!e.altKey) drag.mode = 'scale'
      if (drag.mode === 'move') reference.moveBy(x - drag.x, y - drag.y)
      else reference.scaleBy(Math.exp((drag.y - y) / REFERENCE_SCALE_PX))
      drag.x = x
      drag.y = y
    } else if (drag.kind === 'nav') navMove(drag, x, y, e)
    else if (drag.kind === 'gizmo') {
      const result = gizmo.update(gizmoView(), x, y, e.shiftKey)
      if (!result) return
      drag.result = result
      if (!drag.alt) engine.setPreview(result.rows)
    } else if (drag.kind === 'pick') {
      if (Math.hypot(x - drag.x0, y - drag.y0) > 4) startNav(e.altKey ? 'pan' : 'rotate', x, y)
    }
    else if (drag.kind === 'maskEmpty' || drag.kind === 'visSelect') {
      if (Math.hypot(x - drag.x0, y - drag.y0) > 4) drag.moved = true
      drag.points.push([x, y])
    } else {
      const events = e.getCoalescedEvents?.() ?? [e]
      const r = gpuCanvas.getBoundingClientRect()
      const points = (events.length ? events : [e]).map((ev) => ({
        x: (ev.clientX - r.left) * dpr,
        y: (ev.clientY - r.top) * dpr,
        pressure: pressureOf(ev),
        time: ev.timeStamp
      }))
      if (recording) for (const p of points) record('move', p.x / dpr, p.y / dpr, p.pressure)
      sculptMove(points)
    }
  })

  const end = (e: PointerEvent): void => {
    if (replayHoldsViewport()) return
    if (drag?.kind === 'maskPress') {
      // A mesh that was never masked has nothing to blur: no empty undo step.
      if (library.current?.maskEpoch) {
        recordAction({ type: 'maskBlur' })
        library.pushEdit(engine.maskBlur(), true)
        library.scheduleThumb()
        if (state.mode !== 'draw') void centerGizmo(true)
      }
    }
    if (drag?.kind === 'maskEmpty') {
      const value = mods.alt ? 0 : 1
      if (drag.moved) recordAction({ type: 'maskSelect', points: drag.points, value, setup: recSetup(BrushKind.Mask) })
      else recordAction({ type: 'maskInvert' })
      library.pushEdit(drag.moved ? engine.maskSelect(selectionBitmap(drag.points), value) : engine.maskInvert(), true)
      if (state.mode !== 'draw') void centerGizmo(true)
    }
    if (drag?.kind === 'visSelect') {
      if (drag.moved) {
        const mode = mods.alt ? SELECT_HIDE : SELECT_SHOW
        recordAction({ type: 'visSelect', points: drag.points, mode, setup: recSetup(BrushKind.Mask) })
        library.pushEdit(engine.visibilitySelect(selectionBitmap(drag.points), mode), true)
      } else {
        recordAction({ type: 'showAll' })
        library.pushEdit(engine.showAll(), true)
      }
      library.scheduleThumb()
      if (state.mode !== 'draw') void centerGizmo(true)
    }
    if (drag?.kind === 'sculpt') {
      finishStamp()
      record('up', 0, 0, 0)
      library.scheduleThumb()
      if (state.mode !== 'draw' && drag.params.kind === BrushKind.Mask) void centerGizmo(true)
    }
    if (drag?.kind === 'gizmo') {
      // Bake the previewed transform into the samples, in the same frame the preview ends.
      engine.setPreview(null)
      if (drag.result && !drag.alt) bakeTransform(drag.result.rows, e.timeStamp)
      gizmo.endDrag(drag.result)
    }
    if (drag?.kind === 'pick') {
      if (drag.select !== null) void selectMesh(drag.select)
      else {
        gizmo.pivot = drag.pos
        gizmoTool = library.current
      }
    }
    drag = null
    if (viewport.hasPointerCapture(e.pointerId)) viewport.releasePointerCapture(e.pointerId)
  }
  viewport.addEventListener('pointerup', end)
  viewport.addEventListener('pointercancel', end)

  viewport.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault()
      if (replayHoldsViewport()) return
      camera.zoom(e.deltaY * (e.ctrlKey ? 2.5 : 0.5))
    },
    { passive: false }
  )
}

function syncMods(e: KeyboardEvent | PointerEvent): void {
  mods.alt = e.altKey
  mods.shift = e.shiftKey
  mods.cmd = e.metaKey || e.ctrlKey
}

let bBuffer: string | null = null
let spaceHeld = false

function bindKeys(): void {
  window.addEventListener('keyup', (e) => {
    syncMods(e)
    if (adjust && e.key.toLowerCase() === adjust.key && adjust.moved) endAdjust()
    if (e.code === 'Space') {
      spaceHeld = false
      if (popupKind === 'space') closePopup()
    }
  })
  window.addEventListener('blur', () => Object.assign(mods, { alt: false, shift: false, cmd: false }))

  window.addEventListener('keydown', (e) => {
    syncMods(e)
    if ((e.target as HTMLElement).tagName === 'INPUT') return
    const key = e.key.toLowerCase()

    // The shortcuts window sits over the app: its keys mustn't act on the scene behind it.
    if (popupKind === 'shortcuts') {
      if (key === 'escape') closePopup()
      if (!mods.cmd) e.preventDefault()
      return
    }

    if (bBuffer !== null && /^[a-z]$/.test(key) && !mods.cmd) {
      bBuffer += key.toUpperCase()
      const match = BRUSHES.filter((b) => b.code.startsWith(bBuffer!))
      if (match.length === 1 && match[0].code === bBuffer) {
        selectBrush(match[0].kind)
        closePopup()
      } else if (!match.length) closePopup()
      else highlightBrushCodes(bBuffer)
      e.preventDefault()
      return
    }

    // Undo, redo and level changes in the middle of a stroke or gizmo drag would swap or replace
    // the mesh under an edit that is still writing its undo record: wait for the release.
    if ((drag?.kind === 'sculpt' || drag?.kind === 'gizmo') && (key === 'z' || key === 'd')) {
      e.preventDefault()
      return
    }

    if (mods.cmd && key === 'z') {
      e.preventDefault()
      void (e.shiftKey ? redo() : undo())
      return
    }
    if (mods.cmd && key === 'd') {
      e.preventDefault()
      void subdivide()
      return
    }
    if (mods.cmd) return

    switch (key) {
      case ' ':
        e.preventDefault()
        if (!spaceHeld) {
          spaceHeld = true
          openSpaceMenu()
        }
        break
      case 's':
      case 'u':
      case 'o':
        if (e.repeat) break
        if (adjust?.key === key) endAdjust()
        else startAdjust(key)
        break
      case 'enter': if (adjust) endAdjust(); break
      case 'b': openBrushMenu(); break
      case 'q': setMode('draw'); break
      case 'w': setMode('move'); break
      case 'e': setMode('scale'); break
      case 'r': setMode('rotate'); break
      case 'x': state.sym = !state.sym; toast(`Symmetry X ${state.sym ? 'on' : 'off'}`); refreshUI(); break
      case 'p': camera.ortho = !camera.ortho; toast(`Perspective ${camera.ortho ? 'off' : 'on'}`); refreshUI(); break
      case 'l': state.stabilizer.enabled = !state.stabilizer.enabled; toast(`Stabilizer ${state.stabilizer.enabled ? 'on' : 'off'}`); refreshUI(); break
      case 'f':
        if (e.shiftKey) { state.wireframe = !state.wireframe; refreshUI() } else camera.frame([0, 0, 0], 1)
        break
      case 'd':
        if (e.shiftKey) void unsubdivide()
        else if (library.current && library.current.active < library.current.levels.length - 1) void setLevel(library.current.active + 1)
        else toast('No higher level: Cmd+D to subdivide')
        break
      case 'escape':
        if (adjust) endAdjust(true)
        closePopup()
        break
    }
  })
}

function selectBrush(kind: BrushKind): void {
  state.brush = kind
  if (state.mode !== 'draw') setMode('draw')
  refreshUI()
}

// ------------------------------------------------------------------ popups

let popup: HTMLElement | null = null
let popupKind: 'value' | 'brush' | 'space' | 'file' | 'scene' | 'session' | 'help' | 'shortcuts' | 'primitive' | null = null

function closePopup(): void {
  popup?.remove()
  popup = null
  popupKind = null
  bBuffer = null
}

function placePopup(node: HTMLElement, kind: NonNullable<typeof popupKind>, closeOnLeave: boolean): void {
  closePopup()
  const layer = document.getElementById('popup-layer')!
  layer.append(node)
  const r = gpuCanvas.getBoundingClientRect()
  const cx = cursor.inside ? r.left + cursor.x : window.innerWidth / 2
  const cy = cursor.inside ? r.top + cursor.y : window.innerHeight / 2
  const w = node.offsetWidth, h = node.offsetHeight
  node.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, cx - w / 2))}px`
  node.style.top = `${Math.max(8, Math.min(window.innerHeight - h - 8, cy - h / 2))}px`
  if (closeOnLeave) node.addEventListener('pointerleave', () => closePopup())
  popup = node
  popupKind = kind
}

// ------------------------------------------------------------------ S / U / O: adjust on the brush cursor

/**
 * Tap S/U/O and move the mouse horizontally: the brush ring stays where it was, so you size it
 * against the form under it. Click / Enter / tapping the key again confirms, Esc cancels.
 * Holding the key while moving confirms on release.
 */
interface Adjust { key: 's' | 'u' | 'o'; cx: number; cy: number; x0: number; start: number; moved: boolean }
let adjust: Adjust | null = null

const adjustSpec = (key: Adjust['key']): SliderSpec => ({ s: sizeSpec, u: intensitySpec, o: falloffSpec })[key]()
/** Value change per CSS pixel of horizontal mouse movement. */
const ADJUST_RATE = { s: 1, u: 1 / 250, o: 1 / 150 } as const

function startAdjust(key: Adjust['key']): void {
  if (!cursor.inside || drag) return
  closePopup()
  adjust = { key, cx: cursor.x, cy: cursor.y, x0: cursor.x, start: adjustSpec(key).get(), moved: false }
}

function updateAdjust(x: number): void {
  const a = adjust!
  const spec = adjustSpec(a.key)
  if (Math.abs(x - a.x0) > 2) a.moved = true
  let v = Math.min(spec.max, Math.max(spec.min, a.start + (x - a.x0) * ADJUST_RATE[a.key]))
  if (spec.step) v = Math.round(v / spec.step) * spec.step
  spec.set(v)
  refreshUI()
}

function endAdjust(cancel = false): void {
  if (adjust && cancel) adjustSpec(adjust.key).set(adjust.start)
  adjust = null
  refreshUI()
}

function brushGrid(onPick: () => void): HTMLDivElement {
  return el(
    'div',
    { className: 'brush-grid' },
    BRUSHES.map((b) => {
      const tile = el('div', { className: `brush-tile${b.kind === state.brush ? ' on' : ''}` }, [
        el('b', { textContent: b.code }),
        el('span', { textContent: b.name })
      ])
      tile.dataset.code = b.code
      tile.onclick = () => {
        selectBrush(b.kind)
        onPick()
      }
      return tile
    })
  )
}

function openBrushMenu(): void {
  placePopup(el('div', { className: 'popup' }, [el('h4', { textContent: 'Brushes — type two letters (e.g. C B)' }), brushGrid(closePopup)]), 'brush', false)
  bBuffer = ''
}

function highlightBrushCodes(prefix: string): void {
  popup?.querySelectorAll<HTMLElement>('.brush-tile').forEach((t) => t.classList.toggle('dim', !t.dataset.code!.startsWith(prefix)))
}

function openSpaceMenu(): void {
  const sliders = [sizeSpec(), intensitySpec(), falloffSpec()].map((s) => new Slider(s).root)
  const signRow = el('div', { className: 'row' }, [signButton(true), signButton(false)])
  placePopup(
    el('div', { className: 'popup' }, [el('h4', { textContent: 'Quick menu (hold Space)' }), brushGrid(() => openSpaceMenu()), ...sliders, signRow]),
    'space',
    false
  )
}

// ------------------------------------------------------------------ UI

const sizeSpec = (): ConstructorParameters<typeof Slider>[0] => ({
  label: 'Size', min: 1, max: 400, step: 1, get: () => state.brushSize, set: (v) => (state.brushSize = v)
})
const intensitySpec = (): ConstructorParameters<typeof Slider>[0] => ({
  label: 'Intensity', min: 0, max: 1, get: () => brushByKind(state.brush).intensity,
  set: (v) => (brushByKind(state.brush).intensity = v), display: (v) => v * 100, parse: (v) => v / 100
})
const falloffSpec = (): ConstructorParameters<typeof Slider>[0] => ({
  label: 'Falloff', min: -1, max: 1, get: () => brushByKind(state.brush).falloff,
  set: (v) => (brushByKind(state.brush).falloff = v), display: (v) => v * 100, parse: (v) => v / 100
})

/** Pixels of vertical drag that scale the reference image by e: down shrinks it, as zooming moves the model away. */
const REFERENCE_SCALE_PX = 250
/** Guides: shows and hides the lines an agent drew over the model. */
function guidesButton(): HTMLButtonElement {
  const b = el('button', { className: 'toggle', textContent: 'Guides', title: 'Guide lines drawn by an agent over the model (set_guides): show or hide them' })
  const any = (): boolean => guides.length > 0 || reference.marks.length > 0
  b.onclick = () => {
    if (!any()) return toast('No guides: an agent draws them')
    guidesShown = !guidesShown
    if (guidesShown) guidesShownAt = performance.now()
    refreshUI()
  }
  refreshers.push(() => {
    b.hidden = !any()
    b.classList.toggle('on', any() && guidesShown)
  })
  return b
}

const referenceOpacitySpec = (): ConstructorParameters<typeof Slider>[0] => ({
  label: 'Opacity', min: 0, max: 1, get: () => reference.opacity,
  set: (v) => { reference.opacity = v; reference.layout() }, display: (v) => v * 100, parse: (v) => v / 100
})

/** Reference: shows and hides the image, which keeps its place and size. While shown, Alt+drag moves it and releasing Alt while dragging scales it. */
function referenceButton(): HTMLButtonElement {
  const b = el('button', { className: 'toggle', textContent: 'Reference', title: 'Reference image: drop an image file on the canvas.\nWhile shown: Alt + drag moves it; release Alt while dragging to scale it.' })
  b.onclick = () => {
    if (!reference.loaded) return toast('Drop an image on the canvas first')
    reference.shown = !reference.shown
    reference.layout()
    refreshUI()
  }
  refreshers.push(() => b.classList.toggle('on', reference.loaded && reference.shown))
  return b
}

/** Lock beside Reference: closed, Alt+drag pans and zooms the model under the image instead of moving the image. */
function referenceLockButton(): HTMLButtonElement {
  const b = el('button', { className: 'toggle icon' })
  b.onclick = () => {
    reference.locked = !reference.locked
    refreshUI()
  }
  refreshers.push(() => {
    b.classList.toggle('on', reference.locked)
    b.innerHTML = reference.locked ? ICON_LOCK_CLOSED : ICON_LOCK_OPEN
    b.title = reference.locked
      ? 'Reference locked: Alt + drag navigates the model. Click to unlock and move the image'
      : 'Reference unlocked: Alt + drag moves the image. Click to lock it and navigate the model'
  })
  return b
}

/** Lock and opacity of the reference, shown only once an image is loaded. */
function referenceTools(): HTMLDivElement {
  const box = el('div', { className: 'shelf-group' }, [referenceLockButton(), slider(referenceOpacitySpec())])
  refreshers.push(() => (box.hidden = !reference.loaded))
  return box
}

/** An image file dropped anywhere on the window becomes the reference, shown, in place of the one before. */
function bindReferenceDrop(): void {
  const hasFiles = (e: DragEvent): boolean => !!e.dataTransfer?.types.includes('Files')
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    e.dataTransfer!.dropEffect = 'copy'
  })
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return
    e.preventDefault()
    const file = [...e.dataTransfer!.files].find((f) => f.type.startsWith('image/'))
    if (!file) return toast('Not an image file')
    reference.load(file).then(
      () => {
        refreshUI()
        toast('Reference: Alt + drag to move, release Alt to scale')
      },
      () => toast(`Could not read ${file.name}`)
    )
  })
}

function signButton(add: boolean): HTMLButtonElement {
  const b = el('button', { className: `toggle ${add ? 'add' : 'subtract'}`, textContent: add ? 'Add' : 'Subtract' })
  b.onclick = () => {
    state.additive = add
    refreshUI()
  }
  refreshers.push(() => b.classList.toggle('on', state.additive === add))
  b.classList.toggle('on', state.additive === add)
  return b
}

function slider(spec: ConstructorParameters<typeof Slider>[0]): HTMLDivElement {
  const s = new Slider(spec)
  refreshers.push(() => s.refresh())
  return s.root
}

const menuItem = (label: string, title: string, run: () => void): HTMLButtonElement => {
  const b = el('button', { className: 'menu-item', textContent: label, title })
  b.onclick = () => {
    closePopup()
    run()
  }
  return b
}

/** Shows a menu dropped under its anchor; it closes when the pointer leaves it. */
function dropMenu(node: HTMLElement, anchor: HTMLElement, kind: NonNullable<typeof popupKind>): void {
  document.getElementById('popup-layer')!.append(node)
  const r = anchor.getBoundingClientRect()
  node.style.left = `${r.left}px`
  node.style.top = `${r.bottom + 2}px`
  node.addEventListener('pointerleave', () => closePopup())
  popup = node
  popupKind = kind
}

/** File menu, dropped under its button: OBJ import and export. */
function openFileMenu(anchor: HTMLElement): void {
  if (popupKind === 'file') return closePopup()
  closePopup()
  const node = el('div', { className: 'popup menu' }, [
    menuItem('Import OBJ…', 'One mesh per object', () => document.getElementById('obj-input')?.click()),
    menuItem('Export OBJ…', 'All visible meshes, each at its active level', () => void exportObj(true)),
    menuItem('Export Active…', 'Only the active mesh, at its active level', () => void exportObj(false))
  ])
  dropMenu(node, anchor, 'file')
}

/** Scene menu: New Scene, and the viewport backdrop behind the model (the interface keeps its theme). */
function openSceneMenu(anchor: HTMLElement): void {
  if (popupKind === 'scene') return closePopup()
  closePopup()
  const choice = (label: string, title: string, bg: RenderOptions['background']): HTMLButtonElement => {
    const b = el('button', { className: 'menu-item', textContent: `${state.background === bg ? '✓' : '\u2003'} ${label}`, title })
    b.onclick = () => {
      closePopup()
      setBackground(bg)
    }
    return b
  }
  const node = el('div', { className: 'popup menu' }, [
    menuItem('New Scene', 'Start over from a single sphere', () => void newScene()),
    el('div', { className: 'menu-sep' }),
    el('h4', { textContent: 'Background' }),
    choice('Studio', 'Vignetted grey backdrop', 'studio'),
    choice('Neutral', 'Flat grey backdrop', 'neutral')
  ])
  dropMenu(node, anchor, 'scene')
}

/** Starts a recording of strokes, gizmo, masks, levels and undo, or ends it and keeps it as a session. */
function toggleRecording(): void {
  if (recording) {
    void storeSession(recording)
    recording = null
  } else {
    recStart = performance.now()
    recording = { version: 2, events: [], startQuads: engine.quadCount }
    toast('Recording: strokes, gizmo, masks, levels and undo')
  }
  refreshUI()
}

/** Session menu: recording and replay of sculpting sessions, and the benchmarks. The viewport stats show their state and results. */
function openSessionMenu(anchor: HTMLElement): void {
  if (popupKind === 'session') return closePopup()
  closePopup()
  const items: HTMLElement[] = [
    menuItem(recording ? 'Stop Recording' : 'Record', 'Strokes, gizmo, masks, levels and undo, saved as a session in record/', toggleRecording),
    menuItem('Play', 'Replay the last recording on the active mesh', () => void replayRecording())
  ]
  if (replaying) {
    items.push(
      menuItem(replayPaused ? 'Resume Replay' : 'Pause Replay', '', () => {
        replayPaused = !replayPaused
        refreshUI()
      }),
      menuItem('Stop Replay', '', () => {
        replayStopped = true
        refreshUI()
      })
    )
  }
  items.push(
    menuItem('Load Sculpting Session…', 'A session saved in record/: then Play it on a new mesh', () => void loadSession()),
    el('div', { className: 'menu-sep' }),
    el('h4', { textContent: 'Benchmarks' }),
    menuItem('Auto Stroke (3 s)', 'The result shows in the viewport stats', () => void runBenchmark()),
    menuItem('GPU Benchmark 100k → 66M', 'Clay Build, Smooth and Move on three temporary spheres', () => void runGpuBench())
  )
  dropMenu(el('div', { className: 'popup menu' }, items), anchor, 'session')
}

/** Help menu. */
function openHelpMenu(anchor: HTMLElement): void {
  if (popupKind === 'help') return closePopup()
  closePopup()
  dropMenu(el('div', { className: 'popup menu' }, [menuItem('Shortcuts', 'Keyboard and pen shortcuts', openShortcuts)]), anchor, 'help')
}

/** Shortcuts window: grouped keys, the brush codes and a filter; Esc, × or a click outside close it. */
function openShortcuts(): void {
  closePopup()
  const close = el('button', { className: 'modal-close', textContent: '×', title: 'Close (Esc)' })
  close.onclick = () => closePopup()
  const caps = (keys: string[]): HTMLElement[] => keys.map((key) => el('kbd', { textContent: keySymbol(key), title: key }))
  const rows: { row: HTMLElement; text: string }[] = []
  const groups = SHORTCUTS.map(({ title, note, rows: list }) => {
    const items = list.map((s) => {
      const row = el('div', { className: 'shortcut' }, [
        el('span', { className: 'shortcut-keys' }, [...caps(s.keys), ...(s.gesture ? [el('span', { className: 'shortcut-gesture', textContent: s.gesture })] : [])]),
        el('span', { className: 'shortcut-action', textContent: s.action })
      ])
      rows.push({ row, text: `${title} ${s.keys.join(' ')} ${s.gesture ?? ''} ${s.action}`.toLowerCase() })
      return row
    })
    return el('section', { className: 'shortcut-group' }, [el('h3', { textContent: title }), ...(note ? [el('p', { className: 'shortcut-note', textContent: note })] : []), ...items])
  })
  const codes = BRUSH_CODES.map(({ code, name }) => {
    const tile = el('div', { className: 'brush-code' }, [el('span', {}, caps(['B', code[0], code[1]])), el('span', { textContent: name })])
    rows.push({ row: tile, text: `brush b ${code[0]} ${code[1]} ${code} ${name}`.toLowerCase() })
    return tile
  })
  const brushes = el('section', { className: 'shortcut-group brush-codes' }, [el('h3', { textContent: 'Brushes: B, then two letters' }), el('div', { className: 'brush-code-grid' }, codes)])
  const empty = el('p', { className: 'shortcut-empty', textContent: 'No shortcut matches.', hidden: true })
  const search = el('input', { className: 'shortcut-search', type: 'search', placeholder: 'Filter: mask, cmd, level…', spellcheck: false })
  search.oninput = () => {
    const words = search.value.toLowerCase().split(/\s+/).filter(Boolean)
    let shown = 0
    for (const { row, text } of rows) {
      row.hidden = !words.every((w) => text.includes(w))
      if (!row.hidden) shown++
    }
    for (const section of [...groups, brushes]) section.hidden = ![...section.querySelectorAll('.shortcut, .brush-code')].some((r) => !(r as HTMLElement).hidden)
    empty.hidden = shown > 0
  }
  search.onkeydown = (e) => {
    if (e.key === 'Escape') {
      e.stopPropagation()
      if (search.value) { search.value = ''; search.dispatchEvent(new Event('input')) } else closePopup()
    }
  }
  const modal = el('div', { className: 'modal shortcuts-modal' }, [
    el('header', {}, [el('h2', { textContent: 'Shortcuts' }), search, close]),
    el('div', { className: 'modal-body' }, [el('div', { className: 'shortcut-columns' }, groups), brushes, empty])
  ])
  const backdrop = el('div', { className: 'modal-backdrop' }, [modal])
  backdrop.onpointerdown = (e) => {
    if (e.target === backdrop) closePopup()
  }
  document.getElementById('popup-layer')!.append(backdrop)
  popup = backdrop
  popupKind = 'shortcuts'
  search.focus()
}

function buildPalettes(): void {
  const bar = document.getElementById('palettes')!
  // The window has no title bar on macOS (see createWindow): leave room for the traffic lights.
  if (navigator.userAgent.includes('Macintosh')) document.documentElement.classList.add('inset-titlebar')
  bar.append(el('span', { className: 'brand', textContent: 'PRASSITELE' }))
  const file = el('button', { textContent: 'File' })
  file.onclick = () => openFileMenu(file)
  const scene = el('button', { textContent: 'Scene' })
  scene.onclick = () => openSceneMenu(scene)
  const session = el('button', { textContent: 'Session' })
  session.onclick = () => openSessionMenu(session)
  const help = el('button', { textContent: 'Help' })
  help.onclick = () => openHelpMenu(help)
  bar.append(file, scene, session, help)
}

function buildTopShelf(): void {
  const shelf = document.getElementById('topshelf')!
  const brushThumb = el('div', { className: 'thumb', title: 'Brush (B)' })
  const strokeThumb = el('div', { className: 'thumb', title: 'Stabilizer (L)' })
  const alphaThumb = el('div', { className: 'thumb', title: 'Brush alpha' })
  const thumbs = new WeakMap<AlphaImage, HTMLCanvasElement>()
  brushThumb.onclick = openBrushMenu
  strokeThumb.onclick = () => { state.stabilizer.enabled = !state.stabilizer.enabled; refreshUI() }
  alphaThumb.onclick = () => {
    const s = document.getElementById('sec-Alphas')!
    s.classList.remove('closed')
    s.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }
  refreshers.push(() => {
    const b = brushByKind(state.brush)
    brushThumb.replaceChildren(b.code, el('small', { textContent: b.name }))
    strokeThumb.replaceChildren(state.stabilizer.enabled ? 'St' : '—', el('small', { textContent: 'Stabilizer' }))
    strokeThumb.classList.toggle('on', state.stabilizer.enabled)
    const alpha = alphaOf(b)
    const square = b.kind <= BrushKind.ClayStrips || b.kind === BrushKind.Polish
    alphaThumb.title = alpha ? `Brush alpha: ${recipeOf(b.kind)?.name ?? alpha.name}` : 'Brush alpha'
    alphaThumb.replaceChildren(alpha ? (thumbs.get(alpha) ?? thumbs.set(alpha, alphaThumbnail(alpha)).get(alpha)!) : square ? '■' : '●', el('small', { textContent: 'Alpha' }))
  })
  const modes = ([['draw', 'Draw', 'Q'], ['move', 'Move', 'W'], ['scale', 'Scale', 'E'], ['rotate', 'Rotate', 'R']] as const).map(([mode, label, key]) => {
    const b = el('button', { className: 'mode-btn', title: `${label} (${key})` }, [label, el('small', { textContent: key })])
    b.onclick = () => setMode(mode)
    refreshers.push(() => b.classList.toggle('on', state.mode === mode))
    return b
  })
  shelf.append(
    ...modes, el('div', { className: 'shelf-sep' }),
    brushThumb, strokeThumb, alphaThumb, el('div', { className: 'shelf-sep' }),
    el('div', { className: 'segmented' }, [signButton(true), signButton(false)]), el('div', { className: 'shelf-sep' }),
    slider(falloffSpec()), slider(sizeSpec()), slider(intensitySpec()), el('div', { className: 'shelf-sep' }),
    referenceButton(), referenceTools(), guidesButton()
  )
}

// Every file dropped in assets/brush-icons/ is bundled and found by its file name.
const icon12 = (shapes: string): string => `<svg viewBox="0 0 12 12" width="12" height="12" fill="currentColor" aria-hidden="true">${shapes}</svg>`
const ICON_LOCK_CLOSED = icon12('<rect x="1.5" y="5.5" width="9" height="6" rx="1"/><path d="M3.5 5.5V4a2.5 2.5 0 0 1 5 0v1.5" fill="none" stroke="currentColor" stroke-width="1.4"/>')
const ICON_LOCK_OPEN = icon12('<rect x="1.5" y="5.5" width="9" height="6" rx="1"/><path d="M3.5 5.5V4a2.5 2.5 0 0 1 5 0" fill="none" stroke="currentColor" stroke-width="1.4"/>')

const BRUSH_ICONS = import.meta.glob('./assets/brush-icons/*.png', { query: '?url', import: 'default', eager: true }) as Record<string, string>

function buildLeftShelf(): void {
  const shelf = document.getElementById('leftshelf')!
  // Hovering a brush shows its stroke larger, beside the shelf at the button's height, with the name below.
  const previewImg = el('img', { alt: '' })
  const previewName = el('div', { className: 'brush-preview-name' })
  const preview = el('div', { className: 'brush-preview' }, [previewImg, previewName])
  document.body.append(preview)
  const showPreview = (btn: HTMLElement, icon: string, name: string): void => {
    previewImg.src = icon
    previewName.textContent = name
    preview.classList.add('on')
    const r = btn.getBoundingClientRect()
    const top = r.top + r.height / 2 - preview.offsetHeight / 2
    preview.style.left = `${shelf.getBoundingClientRect().right + 8}px`
    preview.style.top = `${Math.max(8, Math.min(top, window.innerHeight - preview.offsetHeight - 8))}px`
  }
  for (const b of BRUSHES.filter((x) => x.kind !== BrushKind.Smooth && x.kind !== BrushKind.Mask)) {
    const title = `${b.name} (B ${b.code.split('').join(' ')})`
    const icon = b.icon && BRUSH_ICONS[`./assets/brush-icons/${b.icon}`]
    const btn = icon
      ? el('button', { className: 'shelf-btn brush-icon' }, [el('img', { src: icon, alt: '' }), el('small', { textContent: b.short })])
      : el('button', { className: 'shelf-btn', textContent: b.short, title })
    if (icon) {
      btn.setAttribute('aria-label', title)
      btn.onmouseenter = () => showPreview(btn, icon, b.name)
      btn.onmouseleave = () => preview.classList.remove('on')
    }
    btn.onclick = () => selectBrush(b.kind)
    refreshers.push(() => btn.classList.toggle('on', state.brush === b.kind))
    shelf.append(btn)
  }
}

function buildRightShelf(): void {
  const shelf = document.getElementById('rightshelf')!
  const frame = el('button', { className: 'shelf-btn', textContent: 'Frame', title: 'Frame the model (F)' })
  frame.onclick = () => camera.frame([0, 0, 0], 1)
  shelf.append(frame)
  for (const [label, mode] of [['Move', 'pan'], ['Zoom', 'zoom'], ['Rotate', 'rotate']] as const) {
    const b = el('button', { className: 'shelf-btn drag', textContent: label, title: 'Drag' })
    b.addEventListener('pointerdown', (e) => {
      b.setPointerCapture(e.pointerId)
      startNav(mode, e.clientX, e.clientY, true)
      const move = (ev: PointerEvent): void => { if (drag?.kind === 'nav') navMove(drag, ev.clientX, ev.clientY, ev) }
      const up = (): void => {
        drag = null
        b.removeEventListener('pointermove', move)
        b.removeEventListener('pointerup', up)
      }
      b.addEventListener('pointermove', move)
      b.addEventListener('pointerup', up)
    })
    shelf.append(b)
  }
  const toggles: [string, string, () => boolean, () => void][] = [
    ['Persp', 'Perspective (P)', () => !camera.ortho, () => (camera.ortho = !camera.ortho)],
    ['Sym X', 'Symmetry (X)', () => state.sym, () => (state.sym = !state.sym)],
    ['Wire', 'Wireframe (Shift+F)', () => state.wireframe, () => (state.wireframe = !state.wireframe)]
  ]
  const sep = (): HTMLDivElement => el('div', { className: 'shelf-sep-h' })
  shelf.append(sep())
  for (const [label, title, get, flip] of toggles) {
    const b = el('button', { className: 'shelf-btn', textContent: label, title })
    b.onclick = () => { flip(); refreshUI() }
    refreshers.push(() => b.classList.toggle('on', get()))
    shelf.append(b)
  }
  const swatches = ['radial-gradient(circle at 45% 30%, #c0c0c0, #6e6e6e 55%, #1a1a1a 95%)', 'radial-gradient(circle at 42% 30%, #e6c39a, #9c7a5a 55%, #2a1c14 95%)', 'radial-gradient(circle at 55% 30%, #a8a8a5, #6a6a68 55%, #161616 95%)', 'radial-gradient(circle at 42% 30%, #e07a5c, #9a4026 55%, #2e0b05 95%)']
  swatches.forEach((bg, i) => {
    const s = el('div', { className: 'matcap-swatch', title: 'MatCap: ' + ['Gray', 'Studio Clay', 'Clay Ball', 'Wax'][i] })
    s.style.background = bg
    s.onclick = () => { state.matcap = i; refreshUI() }
    refreshers.push(() => s.classList.toggle('on', state.matcap === i))
    shelf.append(s)
  })

  shelf.append(sep())
  const maskShape = el('button', { className: 'shelf-btn', title: 'Cmd+drag from empty canvas: mask · Cmd+Alt: unmask · click: Rect / Lasso' })
  maskShape.onclick = () => { state.maskShape = state.maskShape === 'rect' ? 'lasso' : 'rect'; refreshUI() }
  refreshers.push(() => maskShape.replaceChildren(state.maskShape === 'rect' ? 'Rect' : 'Lasso', el('small', { textContent: 'Mask' })))
  shelf.append(maskShape)
  const maskButton = (label: string, title: string, run: () => void): void => {
    const b = el('button', { className: 'shelf-btn', title }, [label, el('small', { textContent: 'Mask' })])
    b.onclick = run
    shelf.append(b)
  }
  maskButton('Invert', 'Invert the mask (Cmd+click on empty canvas)', () => {
    recordAction({ type: 'maskInvert' })
    library.pushEdit(engine.maskInvert(), true)
  })
  maskButton('Clear', 'Clear the mask.\nCmd+click on the mesh blurs it: each click blurs more', () => {
    recordAction({ type: 'maskClear' })
    library.pushEdit(engine.maskClear(), true)
  })
}

function toolRow(t: Tool): HTMLDivElement {
  const thumb = el('div', { className: 'tool-thumb' })
  if (t.thumb) thumb.style.backgroundImage = `url(${t.thumb})`
  const name = el('div', { className: 'tool-name', textContent: t.name, title: 'Double-click to rename' })
  name.ondblclick = (e) => {
    e.stopPropagation()
    const input = el('input', { className: 'tool-rename', value: t.name })
    name.replaceChildren(input)
    input.select()
    const done = (): void => library.rename(t, input.value)
    input.onkeydown = (ev) => {
      ev.stopPropagation()
      if (ev.key === 'Enter') input.blur()
      if (ev.key === 'Escape') { input.value = t.name; input.blur() }
    }
    input.onblur = done
  }
  const meta = el('div', { className: 'tool-meta' }, [
    `${library.quadCount(t, t.active).toLocaleString('en')} quad`,
    el('span', { className: 'level-badge', textContent: `Level ${t.active + 1}/${t.levels.length}` })
  ])
  const eye = el('button', { className: `eye${t.visible || t === library.current ? ' on' : ''}`, title: t === library.current ? 'Active mesh: always visible' : 'Show / hide' })
  eye.disabled = t === library.current
  eye.onclick = (e) => {
    e.stopPropagation()
    library.setVisible(t, !t.visible)
  }
  const row = el('div', { className: `tool-item${t === library.current ? ' on' : ''}` }, [thumb, el('div', { className: 'tool-text' }, [name, meta]), eye])
  row.onclick = () => void selectMesh(t.id)
  return row
}

/** Primitive menu, dropped under "+ Sphere" on a long press: picks the primitive and adds it. */
function openPrimitiveMenu(anchor: HTMLElement, resolution: number): void {
  closePopup()
  const node = el('div', { className: 'popup menu' }, (Object.keys(PRIMITIVES) as Primitive[]).map((kind) => {
    const b = el('button', { className: 'menu-item', textContent: `${state.primitive === kind ? '✓' : '\u2003'} ${PRIMITIVES[kind].name}` })
    b.onclick = () => {
      closePopup()
      void addPrimitive(kind, resolution)
    }
    return b
  }))
  document.getElementById('popup-layer')!.append(node)
  const r = anchor.getBoundingClientRect()
  node.style.left = `${r.left}px`
  node.style.top = `${r.bottom + 2}px`
  node.addEventListener('pointerleave', () => closePopup())
  popup = node
  popupKind = 'primitive'
}

function buildToolSections(): { meshes: HTMLElement; geometry: HTMLElement; remesh: HTMLElement } {
  const list = el('div', { className: 'tool-list', title: 'Click: make active · double-click the name: rename\nOption+Shift+click a mesh in the viewport to make it active' })
  const objInput = el('input', { id: 'obj-input', type: 'file', accept: '.obj', style: 'display:none' })
  objInput.onchange = async () => {
    const file = objInput.files?.[0]
    if (!file) return
    const text = await file.text()
    try {
      // One mesh per OBJ object; a single unnamed object takes the file name.
      const objects = parseObj(text)
      const base = file.name.replace(/\.obj$/i, '')
      await withLoading(`Import ${file.name}…`, async () => {
        for (const o of objects) await library.add(o.name || base, o.mesh)
      })
      // Frame everything imported: a saved scene keeps its layout, which may reach past the unit sphere.
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
      for (const { mesh } of objects) {
        for (let i = 0; i < mesh.vertexCount; i++) {
          for (let c = 0; c < 3; c++) {
            lo[c] = Math.min(lo[c], mesh.positions[i * 4 + c])
            hi[c] = Math.max(hi[c], mesh.positions[i * 4 + c])
          }
        }
      }
      const center = [0, 1, 2].map((c) => (lo[c] + hi[c]) / 2) as Vec3
      camera.frame(center, Math.max(1e-3, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2))
    } catch (err) {
      toast(`Invalid OBJ: ${(err as Error).message}`)
    }
    objInput.value = ''
  }

  const resSelect = el('select', { className: 'btn', title: 'Resolution of the new sphere' }, RESOLUTIONS.map((r, i) => el('option', { value: String(i), textContent: r.label })))
  resSelect.onchange = () => (state.resolution = +resSelect.value)
  const addBtn = el('button', { className: 'btn', title: 'Append a new mesh · hold to pick the primitive' })
  // Click: add the current primitive. Hold: a menu of primitives drops under the button.
  let holdTimer = 0, held = false
  addBtn.onpointerdown = () => {
    held = false
    holdTimer = window.setTimeout(() => {
      held = true
      openPrimitiveMenu(addBtn, +resSelect.value)
    }, 350)
  }
  addBtn.onpointerup = addBtn.onpointerleave = () => clearTimeout(holdTimer)
  addBtn.onclick = () => {
    if (held) held = false // the click that ends a hold only closes it
    else void addPrimitive(state.primitive, +resSelect.value)
  }
  const mirrorBtn = el('button', { className: 'btn', textContent: 'Mirror', title: 'A copy of this mesh mirrored across the center (x = 0), as a new mesh below it, from its current level' })
  mirrorBtn.onclick = () => void mirrorActive()
  const mergeBtn = el('button', { className: 'btn', textContent: 'Merge Down', title: 'Merge this mesh with the one below it into one mesh (Remesh afterwards to fuse them)' })
  mergeBtn.onclick = () => void mergeDown()
  const dupBtn = el('button', { className: 'btn', textContent: 'Duplicate', title: 'A copy of the active mesh, as a new mesh' })
  dupBtn.onclick = () => library.current && void library.duplicate(library.current)
  const delBtn = el('button', { className: 'btn danger', textContent: 'Delete', title: 'Delete the active mesh' })
  delBtn.onclick = () => library.current && void library.remove(library.current)

  // Geometry: subdivision levels
  const pips = el('div', { className: 'level-pips' })
  const levelInfo = el('div', { className: 'note' })
  const subBtn = el('button', { className: 'btn primary', textContent: 'Subdivide', title: 'Cmd+D (D: next higher level)' })
  subBtn.onclick = () => void subdivide()
  const unsubBtn = el('button', { className: 'btn', textContent: 'Unsubdivide', title: 'Shift+D' })
  unsubBtn.onclick = () => void unsubdivide()
  const delHigher = el('button', { className: 'btn link', textContent: 'Delete Higher Levels' })
  delHigher.onclick = () => deleteHigher()
  const remeshBtn = el('button', { className: 'btn', textContent: 'Remesh', title: 'Rebuilds the mesh with regular quads that follow the form, from the active level; the levels are lost' })
  remeshBtn.onclick = () => void remeshActive()
  const remeshTarget = slider({ label: 'Quad (k)', min: 1, max: 300, step: 1, get: () => state.remeshK, set: (v) => (state.remeshK = v) })
  const remeshClose = slider({ label: 'Close (mm)', min: 0, max: 30, step: 1, get: () => state.remeshClose, set: (v) => (state.remeshClose = v) })
  remeshClose.title = 'Fills the gaps and holes between parts narrower than about twice this before rebuilding; convex forms stay. 5-10 mm for a skull of blocks, 0 off'
  const remeshBlend = slider({ label: 'Blend (mm)', min: 0, max: 40, step: 1, get: () => state.remeshBlend, set: (v) => (state.remeshBlend = v) })
  remeshBlend.title = 'Fuses the parts like clay pressed together: the creases where they meet fill with a round of about this radius. 4-10 mm, 0 keeps the joins sharp'

  refreshers.push(() => {
    resSelect.value = String(state.resolution)
    list.replaceChildren(...library.tools.map(toolRow))
    const t = library.current
    if (!t) return
    pips.replaceChildren(
      el('span', { className: 'note', textContent: 'Level' }),
      ...t.levels.map((_, i) => {
        const pip = el('button', { className: `pip${i === t.active ? ' on' : ''}`, textContent: String(i + 1), title: `${library.quadCount(t, i).toLocaleString('en')} quad` })
        pip.onclick = () => void setLevel(i)
        return pip
      })
    )
    const grid = t.active >= 2
    levelInfo.textContent = `${library.quadCount(t, t.active).toLocaleString('en')} quad · ` +
      `${library.vertexCount(t, t.active).toLocaleString('en')} ${grid ? 'samples (grids)' : 'vertices'}`
    unsubBtn.disabled = t.active === 0
    delHigher.style.display = t.active < t.levels.length - 1 ? '' : 'none'
    addBtn.textContent = `+ ${PRIMITIVES[state.primitive].name}`
    mergeBtn.disabled = library.tools.indexOf(t) === library.tools.length - 1
    for (const b of [subBtn, unsubBtn, addBtn, dupBtn, delBtn, mirrorBtn, mergeBtn, remeshBtn]) b.classList.toggle('busy', library.busy)
    delBtn.disabled = library.tools.length <= 1
  })

  const meshes = section('Meshes', [
    list,
    el('div', { className: 'row' }, [addBtn, resSelect]),
    el('div', { className: 'row' }, [dupBtn, mirrorBtn]),
    el('div', { className: 'row' }, [mergeBtn, delBtn]),
    objInput
  ])
  meshes.id = 'sec-Tool'
  const geometry = section('Geometry', [pips, el('div', { className: 'row' }, [unsubBtn, subBtn]), levelInfo, delHigher])
  const remesh = section('Remesh', [
    el('div', { className: 'row' }, [remeshBtn, remeshTarget]),
    disclosure('Close and Blend', [remeshClose, remeshBlend])
  ], true)
  return { meshes, geometry, remesh }
}

/** Surface Noise of the active mesh; before the first mesh exists, idle settings for the controls to read. */
const IDLE_NOISE = createNoise()
const activeNoise = (): NoiseSettings => library?.current?.noise ?? IDLE_NOISE

function buildNoiseSection(): HTMLElement {
  const preview = el('button', { className: 'btn', textContent: 'Preview', title: 'Show the noise on the active mesh without changing its geometry' })
  preview.onclick = () => {
    activeNoise().on = !activeNoise().on
    refreshUI()
  }
  const curve = new CurveEditor({
    points: () => activeNoise().curve,
    value: (x) => curveValue(activeNoise().curve, x),
    changed: () => updateNoiseLut(activeNoise())
  })
  curve.root.title = 'Noise value (left to right) → height (the middle line is the surface). Click to add a point, drag it out of the box to remove it.'
  refreshers.push(() => curve.refresh())
  const resetCurve = el('button', { className: 'btn', textContent: 'Reset Curve' })
  resetCurve.onclick = () => {
    const n = activeNoise()
    n.curve = defaultNoiseCurve()
    updateNoiseLut(n)
    refreshUI()
  }
  const apply = el('button', { className: 'btn primary', textContent: 'Apply to Mesh', title: 'Turn the noise into geometry at the current level: what the preview shows is what gets baked, so the mesh needs enough polygons to hold it. Masked parts are left out. Cmd+Z undoes it.' })
  apply.onclick = () => {
    const n = activeNoise()
    if (!n.on || library.busy) return
    bakeNoise(createNoise(n))
    n.on = false
    refreshUI()
  }
  refreshers.push(() => {
    preview.classList.toggle('on', activeNoise().on)
    apply.disabled = !activeNoise().on
  })
  const s = section('Surface Noise', [
    preview,
    slider({
      label: 'Scale', min: Math.log(NOISE_SCALE_MIN), max: Math.log(NOISE_SCALE_MAX), digits: 1,
      get: () => Math.log(activeNoise().scale), set: (v) => (activeNoise().scale = Math.exp(v)),
      display: (v) => Math.exp(v) * 100, parse: (v) => Math.log(v / 100)
    }),
    slider({ label: 'Intensity', min: 0, max: 1, get: () => activeNoise().strength, set: (v) => (activeNoise().strength = v), display: (v) => v * 100, parse: (v) => v / 100 }),
    curve.root,
    resetCurve,
    apply
  ], true)
  s.id = 'sec-Noise'
  return s
}

// ------------------------------------------------------------------ procedural alphas

let alphaEditTimer = 0
let alphaEditPending: AlphaRecipe | null = null
/** Redraws the open alpha in the section (set by buildAlphaSection). */
let drawAlphaPreview = (): void => {}

/** A value of the alpha changed: the small preview follows at once, the brush's full image when the slider stops. */
function alphaEdited(r: AlphaRecipe): void {
  rememberAlphas()
  drawAlphaPreview()
  alphaEditPending = r
  clearTimeout(alphaEditTimer)
  alphaEditTimer = window.setTimeout(flushAlphaEdit, 150)
}

function flushAlphaEdit(): void {
  if (!alphaEditPending) return
  clearTimeout(alphaEditTimer)
  recipeImages.set(alphaEditPending, alphaImage(alphaEditPending, PROCEDURAL_ALPHA_SIZE))
  alphaEditPending = null
  refreshUI()
}

function rememberAlphas(): void {
  const brushes: Record<number, string> = {}
  for (const [kind, r] of brushAlpha) if (alphaLibrary.recipes.includes(r)) brushes[kind] = r.id
  alphaLibrary.brushes = brushes
  saveAlphaLibrary(alphaLibrary)
}

function paintAlpha(canvas: HTMLCanvasElement, r: AlphaRecipe): void {
  const img = alphaImage(r, canvas.width)
  const g = canvas.getContext('2d')!
  const pixels = g.createImageData(img.width, img.height)
  img.data.forEach((v, i) => {
    const c = Math.round(v * 255)
    pixels.data.set([c, c, c, 255], i * 4)
  })
  g.putImageData(pixels, 0, 0)
}

/**
 * Alphas: a list of saved procedural alphas, each from a preset. A click gives the alpha to the current
 * brush and opens its values here; every change is kept at once.
 */
function buildAlphaSection(): HTMLElement {
  const current = (): AlphaRecipe | null => recipeOf(state.brush)
  const grid = el('div', { className: 'alpha-grid' })
  const presetSelect = el('select', { className: 'btn', title: 'Preset' }, ALPHA_PRESETS.map((p) => el('option', { value: p.id, textContent: p.label })))
  const addBtn = el('button', { className: 'btn', textContent: '+ New Alpha', title: 'A new alpha from this preset, for the current brush' })
  const give = (r: AlphaRecipe | null): void => {
    if (r) brushAlpha.set(state.brush, r)
    else brushAlpha.delete(state.brush)
    rememberAlphas()
    refreshUI()
  }
  addBtn.onclick = () => {
    const r = createRecipe(presetSelect.value as AlphaPresetId, alphaLibrary.recipes.map((x) => x.name))
    alphaLibrary.recipes.push(r)
    give(r)
  }
  // On an open alpha the select changes its preset, values included.
  presetSelect.onchange = () => {
    presetSelect.blur()
    const r = current()
    if (!r) return
    Object.assign(r, { preset: presetSelect.value as AlphaPresetId }, presetValues(presetSelect.value as AlphaPresetId))
    gridKey = ''
    alphaEdited(r)
    refreshUI()
  }

  const preview = el('canvas', { className: 'alpha-preview', width: 128, height: 128, title: 'Small detail needs polygons: a pore needs several samples across it.\nOn Standard it stays crisp; the clay brushes level it toward their plane.' })
  drawAlphaPreview = () => {
    const r = current()
    if (r) paintAlpha(preview, r)
    gridKey = ''
    refreshGrid()
  }
  const nameInput = el('input', { className: 'alpha-name', type: 'text', placeholder: 'Name' })
  nameInput.oninput = () => {
    const r = current()
    if (!r) return
    r.name = nameInput.value
    rememberAlphas()
    gridKey = ''
    refreshUI()
  }
  nameInput.onfocus = () => nameInput.select()
  nameInput.onkeydown = (e) => {
    e.stopPropagation()
    if (e.key === 'Enter' || e.key === 'Escape') nameInput.blur()
  }
  const seedBtn = el('button', { className: 'btn', textContent: 'New Seed', title: 'Same values, another pattern' })
  seedBtn.onclick = () => {
    const r = current()
    if (!r) return
    r.seed = Math.floor(Math.random() * 100000)
    alphaEdited(r)
  }
  const deleteBtn = el('button', { className: 'btn', textContent: 'Delete' })
  deleteBtn.onclick = () => {
    const r = current()
    if (!r) return
    alphaLibrary.recipes.splice(alphaLibrary.recipes.indexOf(r), 1)
    for (const [kind, used] of brushAlpha) if (used === r) brushAlpha.delete(kind)
    rememberAlphas()
    gridKey = ''
    refreshUI()
  }

  const valueSlider = (label: string, key: 'scale' | 'irregular' | 'sharp' | 'edge' | 'height' | 'spacing', min: number, max: number, digits: number): HTMLDivElement =>
    slider({
      label, min, max, digits,
      get: () => current()?.[key] ?? min,
      set: (v) => {
        const r = current()
        if (!r) return
        r[key] = v
        alphaEdited(r)
      }
    })
  const percent = (label: string, key: 'irregular' | 'sharp' | 'edge'): HTMLDivElement =>
    slider({
      label, min: 0, max: 1, get: () => current()?.[key] ?? 0, display: (v) => v * 100, parse: (v) => v / 100,
      set: (v) => {
        const r = current()
        if (!r) return
        r[key] = v
        alphaEdited(r)
      }
    })
  const choice = (off: string, on: string, title: string, key: 'dig' | 'randomRotation'): HTMLDivElement => {
    const make = (label: string, value: boolean): HTMLButtonElement => {
      const b = el('button', { className: 'btn', textContent: label, title })
      b.onclick = () => {
        const r = current()
        if (!r) return
        r[key] = value
        rememberAlphas()
        refreshUI()
      }
      refreshers.push(() => b.classList.toggle('on', current()?.[key] === value))
      return b
    }
    return el('div', { className: 'row' }, [make(off, false), make(on, true)])
  }
  const modeButton = (mode: AlphaMode, label: string, title: string): HTMLButtonElement => {
    const b = el('button', { className: 'btn', textContent: label, title })
    b.onclick = () => {
      const r = current()
      if (!r) return
      r.mode = mode
      rememberAlphas()
      refreshUI()
    }
    refreshers.push(() => b.classList.toggle('on', current()?.mode === mode))
    return b
  }
  const invertBtn = el('button', { className: 'btn', textContent: 'Invert', title: 'Swap the features and the gaps between them' })
  invertBtn.onclick = () => {
    const r = current()
    if (!r) return
    r.invert = !r.invert
    alphaEdited(r)
    refreshUI()
  }
  const spacingSlider = valueSlider('Spacing', 'spacing', 0.2, 1.5, 2)
  const rotationRow = choice('Follow Stroke', 'Random Turn', 'How each imprint is turned', 'randomRotation')
  const editor = el('div', { className: 'alpha-editor' }, [
    el('div', { className: 'alpha-head' }, [preview, el('div', { className: 'alpha-head-side' }, [nameInput, seedBtn, invertBtn, deleteBtn])]),
    valueSlider('Scale', 'scale', 2, 64, 0),
    percent('Irregular', 'irregular'),
    percent('Sharpness', 'sharp'),
    percent('Edge Fade', 'edge'),
    valueSlider('Height', 'height', 0.25, 12, 2),
    choice('Raise', 'Dig', 'Dig goes the other way from Add / Subtract: pits and creases are cut', 'dig'),
    el('div', { className: 'row' }, [
      modeButton('stamp', 'Stamp', 'Press and drag: one imprint, sized and turned by the drag. A click stamps at the brush size'),
      modeButton('imprints', 'Imprints', 'Separate imprints along the stroke'),
      modeButton('stroke', 'Stroke', 'A continuous stroke')
    ]),
    spacingSlider,
    rotationRow
  ])

  // The list is rebuilt only when it changes: it can come here on every refresh.
  let gridKey = ''
  const refreshGrid = (): void => {
    const open = current()
    const key = [open?.id ?? '', ...alphaLibrary.recipes.map((r) => r.id + r.name)].join('|')
    if (key === gridKey) return
    gridKey = key
    const none = el('div', { className: `alpha-tile${open ? '' : ' on'}`, title: 'The brush\'s own alpha' }, [el('div', { className: 'alpha-none', textContent: '–' }), el('span', { textContent: 'Own' })])
    none.onclick = () => give(null)
    grid.replaceChildren(none, ...alphaLibrary.recipes.map((r) => {
      const c = el('canvas', { width: 64, height: 64 })
      paintAlpha(c, r)
      const tile = el('div', { className: `alpha-tile${r === open ? ' on' : ''}`, title: r.name }, [c, el('span', { textContent: r.name })])
      tile.onclick = () => give(r)
      return tile
    }))
  }
  let opened: AlphaRecipe | null = null
  const unusable = el('div', { className: 'note', textContent: 'This brush doesn\'t use alphas.' })
  refreshers.push(() => {
    const r = current()
    const usable = state.brush !== BrushKind.Move && state.brush !== BrushKind.Smooth
    unusable.style.display = usable ? 'none' : ''
    grid.style.display = usable ? '' : 'none'
    addBtn.disabled = !usable
    editor.style.display = r ? '' : 'none'
    if (r !== opened) {
      opened = r
      if (r) paintAlpha(preview, r)
    }
    if (r) {
      presetSelect.value = r.preset
      if (document.activeElement !== nameInput) nameInput.value = r.name
      invertBtn.classList.toggle('on', r.invert)
      spacingSlider.style.display = rotationRow.style.display = r.mode === 'imprints' ? '' : 'none'
    }
    refreshGrid()
  })
  const s = section('Alphas', [
    el('div', { className: 'row' }, [addBtn, presetSelect]),
    unusable,
    grid,
    editor
  ])
  s.id = 'sec-Alphas'
  return s
}

function buildTray(): void {
  const tray = document.getElementById('tray')!

  const { meshes, geometry, remesh } = buildToolSections()
  const calib = el('div', { className: 'body', style: 'padding:0' })
  const calibTitle = el('div', { className: 'note' })
  const calibSpec = (label: string, key: 'depth' | 'fill' | 'clamp' | 'shape', min: number, max: number, digits = 2): HTMLDivElement => {
    const root = slider({ label, min, max, digits, get: () => brushByKind(state.brush).calibration[key], set: (v) => (brushByKind(state.brush).calibration[key] = v) })
    const name = root.querySelector('.label')!
    refreshers.push(() => {
      const b = brushByKind(state.brush)
      name.textContent = b.labels?.[key] ?? label
      // An alpha replaces the super-ellipse.
      root.hidden = key === 'shape' && !!alphaOf(b)
    })
    return root
  }
  const modifier = (label: string, key: 'tilt' | 'round', min: number, title: string, applies: (b: BrushDef) => boolean): HTMLDivElement => {
    const root = slider({ label, min, max: 1, digits: 2, get: () => brushByKind(state.brush).calibration[key] ?? 0, set: (v) => (brushByKind(state.brush).calibration[key] = v) })
    root.title = title
    refreshers.push(() => (root.hidden = !applies(brushByKind(state.brush))))
    return root
  }
  const resetCal = el('button', { className: 'btn', textContent: 'Reset Calibration' })
  resetCal.onclick = () => {
    const b = brushByKind(state.brush)
    const d = DEFAULT_CALIBRATION.get(b.kind)!
    Object.assign(b.calibration, { depth: d.depth, fill: d.fill, clamp: d.clamp, shape: d.shape, tilt: 0, round: 0 })
    b.intensity = d.intensity
    b.falloff = d.falloff
    b.sizePressure = d.sizePressure
    refreshUI()
  }
  calib.append(
    calibTitle,
    calibSpec('Depth (× radius)', 'depth', 0, 0.5, 3),
    calibSpec('Fill', 'fill', 0, 1),
    calibSpec('Clamp', 'clamp', 0.2, 3),
    calibSpec('Alpha shape', 'shape', 1.5, 12, 1),
    modifier('Tilt', 'tilt', -1, 'Leans the brush toward the top of the screen (negative: the bottom).\nClay brushes lay a wedge, thick on that side; DamStandard cuts steep on that side and gentle on the other.\nFor strokes across the screen: a stroke going up or down is not affected.', (b) => tilts(b.kind)),
    modifier('Round', 'round', 0, 'Bottom of the cut: 0 a sharp V, 1 a wide U', (b) => b.kind === BrushKind.DamStandard),
    resetCal
  )
  refreshers.push(() => (calibTitle.textContent = `Live settings of ${brushByKind(state.brush).name}`))

  const strokeSliders = [
    slider({ label: 'Size Pressure', min: 0, max: 1, get: () => brushByKind(state.brush).sizePressure, set: (v) => (brushByKind(state.brush).sizePressure = v), display: (v) => v * 100, parse: (v) => v / 100 }),
    slider({ label: 'Stabilizer', min: 0, max: 1, step: 1, get: () => (state.stabilizer.enabled ? 1 : 0), set: (v) => (state.stabilizer.enabled = v > 0.5), display: (v) => v }),
    slider({ label: 'Radius', min: 0, max: 120, step: 1, get: () => state.stabilizer.radius, set: (v) => (state.stabilizer.radius = v) }),
    slider({ label: 'Spacing', min: 0.01, max: 1, digits: 2, get: () => state.stabilizer.step, set: (v) => (state.stabilizer.step = v) }),
    slider({ label: 'Smoothing', min: 0, max: 0.9, digits: 2, get: () => state.stabilizer.smooth, set: (v) => (state.stabilizer.smooth = v) })
  ]
  const brush = section('Brush', [calib, el('div', { className: 'subhead', textContent: 'Stroke · Stabilizer' }), ...strokeSliders])
  brush.id = 'sec-Brush'
  const freeCenter = el('button', { className: 'btn', textContent: 'Center on Unmasked', title: 'Pivot at the center of the unmasked part' })
  freeCenter.onclick = () => void centerGizmo(true)
  const allCenter = el('button', { className: 'btn', textContent: 'Center on Mesh' })
  allCenter.onclick = () => void centerGizmo(false)
  const resetFrame = el('button', { className: 'btn', textContent: 'Reset Orientation', title: 'Align the gizmo axes to the world.\nClick a surface: pivot there · Alt+drag a handle: move only the gizmo\nShift: rotate in 5° steps · Cmd: mask, the gizmo re-centers on the unmasked part' })
  resetFrame.onclick = () => (gizmo.orientation = [0, 0, 0, 1])
  const gizmoSection = section('Gizmo', [
    el('div', { className: 'row' }, [freeCenter, allCenter]),
    resetFrame
  ])
  // The gizmo's own controls come up only while a gizmo is on screen.
  refreshers.push(() => (gizmoSection.hidden = state.mode === 'draw'))
  tray.append(meshes, geometry, remesh, gizmoSection, brush, buildAlphaSection(), buildNoiseSection())
}

// ------------------------------------------------------------------ overlay + HUD

function project(p: Vec3, m = camera.matrices(gpuCanvas.width, gpuCanvas.height).viewProj): [number, number] | null {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]
  if (w <= 0) return null
  return [((x / w + 1) / 2) * viewport.clientWidth, ((1 - y / w) / 2) * viewport.clientHeight]
}

/** Lines an agent drew for the sculptor (set_guides): fixed to the scene, never part of it. */
let guides: Guide[] = []
let guidesShown = true
/** When the guides last appeared (set_guides, or the Guides button turning them on): they draw themselves in from then. */
let guidesShownAt = -Infinity

/** The guides' entrance: dots pop in one after the other, then each line grows from its first point. */
const GUIDE_DOT_MS = 160
const GUIDE_DOT_STEP_MS = 45
const GUIDE_LINE_MS = 450
const GUIDE_LINE_STEP_MS = 100
const GUIDE_DOT_RADIUS = 3.5

const clamp01 = (v: number): number => Math.min(1, Math.max(0, v))

function drawGuides(): void {
  octx.save()
  octx.lineWidth = 1.5
  octx.lineJoin = 'round'
  octx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif'
  const { viewProj } = camera.matrices(gpuCanvas.width, gpuCanvas.height)
  const t = performance.now() - guidesShownAt
  const dots = guides.filter((g) => g.points.length === 1).length
  const linesFrom = dots ? (dots - 1) * GUIDE_DOT_STEP_MS + GUIDE_DOT_MS / 2 : 0
  let dot = 0, line = 0
  for (const g of guides) {
    const pts = g.points.map((p) => project(p, viewProj))
    if (g.closed) pts.push(pts[0])
    octx.strokeStyle = octx.fillStyle = g.color
    if (pts.length === 1) {
      const p = clamp01((t - dot++ * GUIDE_DOT_STEP_MS) / GUIDE_DOT_MS)
      if (!pts[0] || p <= 0) continue
      // Ease out with a small overshoot, so the dot pops.
      const r = GUIDE_DOT_RADIUS * (1 + 2.7 * (p - 1) ** 3 + 1.7 * (p - 1) ** 2)
      octx.globalAlpha = 0.95 * p
      octx.beginPath()
      octx.arc(pts[0][0], pts[0][1], Math.max(0, r), 0, Math.PI * 2)
      octx.fill()
      if (g.label) octx.fillText(g.label, pts[0][0] + 6, pts[0][1] - 5)
      continue
    }
    const p = 1 - (1 - clamp01((t - linesFrom - line++ * GUIDE_LINE_STEP_MS) / GUIDE_LINE_MS)) ** 3
    if (p <= 0) continue
    // Grows from its first point: draw the part of the screen length reached so far.
    let total = 0
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i]
      if (a && b) total += Math.hypot(b[0] - a[0], b[1] - a[1])
    }
    let left = total * p
    octx.globalAlpha = 0.9
    octx.beginPath()
    let pen = false
    for (let i = 0; i < pts.length && left > 0; i++) {
      const q = pts[i]
      if (!q) { pen = false; continue } // behind the camera
      const prev = pts[i - 1]
      if (pen && prev) {
        const d = Math.hypot(q[0] - prev[0], q[1] - prev[1])
        if (d > left) {
          const f = left / d
          octx.lineTo(prev[0] + (q[0] - prev[0]) * f, prev[1] + (q[1] - prev[1]) * f)
          left = 0
          break
        }
        left -= d
        octx.lineTo(q[0], q[1])
      } else octx.moveTo(q[0], q[1])
      pen = true
    }
    octx.stroke()
    octx.globalAlpha = 0.9 * p
    const a = pts[pts.length - 2], b = pts[pts.length - 1]
    if (g.arrow && a && b && p >= 1) {
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0])
      octx.beginPath()
      octx.moveTo(b[0], b[1])
      octx.lineTo(b[0] - 9 * Math.cos(ang - 0.4), b[1] - 9 * Math.sin(ang - 0.4))
      octx.lineTo(b[0] - 9 * Math.cos(ang + 0.4), b[1] - 9 * Math.sin(ang + 0.4))
      octx.closePath()
      octx.fill()
    }
    const at = g.labelAtEnd ? pts[pts.length - 1] : pts[0]
    if (g.label && at) {
      // At the end, the label waits for the line to get there.
      octx.globalAlpha = g.labelAtEnd ? clamp01((p - 0.8) / 0.2) : p
      octx.fillText(g.label, at[0] + 5, at[1] - 4)
    }
  }
  octx.restore()
}

/** Lines an agent drew on the reference photo (set_reference_marks): they follow the photo when it moves or scales. */
function drawReferenceMarks(): void {
  const r = reference.rect()
  const k = r.height / (reference.img.naturalHeight || 1)
  octx.save()
  octx.beginPath()
  octx.rect(r.left, r.top, r.width, r.height)
  octx.clip()
  octx.lineWidth = 1.5
  octx.lineJoin = 'round'
  octx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif'
  for (const m of reference.marks) {
    const pts = m.points.map(([x, y]) => [r.left + x * k, r.top + y * k])
    octx.strokeStyle = octx.fillStyle = m.color
    if (pts.length === 1) {
      octx.beginPath()
      octx.arc(pts[0][0], pts[0][1], 3, 0, Math.PI * 2)
      octx.fill()
    } else {
      octx.beginPath()
      pts.forEach(([x, y], i) => (i ? octx.lineTo(x, y) : octx.moveTo(x, y)))
      octx.stroke()
    }
    if (m.label) {
      // A dark edge keeps the text readable on a light photo.
      const [x, y] = [pts[0][0] + 5, pts[0][1] - 4]
      octx.lineWidth = 3
      octx.strokeStyle = 'rgba(0, 0, 0, 0.6)'
      octx.strokeText(m.label, x, y)
      octx.fillText(m.label, x, y)
      octx.lineWidth = 1.5
    }
  }
  octx.restore()
}

function drawOverlay(): void {
  octx.setTransform(dpr, 0, 0, dpr, 0, 0)
  octx.clearRect(0, 0, overlay.width, overlay.height)
  if (guidesShown && guides.length) drawGuides()
  if (guidesShown && reference.marks.length && !reference.img.hidden) drawReferenceMarks()
  // Gizmo modes: the gizmo replaces the brush ring (and the system cursor shows), except while masking (Cmd).
  const gizmoShown = state.mode !== 'draw' && drag?.kind !== 'sculpt' && !(mods.cmd && cursor.inside) && !adjust
  viewport.classList.toggle('gizmo-mode', gizmoShown)
  viewport.classList.toggle('gizmo-hover', gizmoShown && !!gizmo.hover && !gizmo.dragging)
  viewport.classList.toggle('gizmo-drag', gizmoShown && gizmo.dragging)
  if (adjust) return drawAdjust(adjust)
  if (gizmoShown) {
    if (library.current && !library.busy) gizmo.draw(octx, gizmoView(), drag?.kind === 'gizmo' ? drag.result : null)
    return
  }
  if (drag?.kind === 'maskEmpty' && drag.moved) return drawSelection(drag.points)
  if (drag?.kind === 'visSelect' && drag.moved) return drawSelection(drag.points, true)
  if (!cursor.inside && drag?.kind !== 'sculpt') return

  const kind = drag?.kind === 'sculpt' ? drag.params.kind : activeKind(mods)
  const sign = drag?.kind === 'sculpt' ? drag.params.sign : (state.additive ? 1 : -1) * (mods.alt ? -1 : 1)
  const color = kind === BrushKind.Mask ? '#b5b5b5' : kind === BrushKind.Smooth ? '#7fd1c7' : sign > 0 ? '#ff6a50' : '#57a3ff'
  const onModel = onActive() || drag?.kind === 'sculpt'

  let bx = cursor.x, by = cursor.y
  if (drag?.kind === 'sculpt') {
    bx = drag.sampler.bx / dpr
    by = drag.sampler.by / dpr
    if (state.stabilizer.enabled || drag.stamp?.dragged) {
      octx.strokeStyle = 'rgba(255,255,255,0.55)'
      octx.lineWidth = 1
      octx.beginPath()
      octx.moveTo(bx, by)
      octx.lineTo(cursor.x, cursor.y)
      octx.stroke()
      octx.fillStyle = '#fff'
      octx.beginPath()
      octx.arc(cursor.x, cursor.y, 2.5, 0, Math.PI * 2)
      octx.fill()
    }
  }

  const ring = (x: number, y: number, alpha: number, radius: number): void => {
    octx.globalAlpha = alpha
    octx.strokeStyle = color
    octx.lineWidth = 1.5
    octx.beginPath()
    octx.arc(x, y, radius, 0, Math.PI * 2)
    octx.stroke()
    const inner = Math.min(0.95, Math.max(0, 0.5 - 0.5 * brushByKind(kind === BrushKind.Smooth || kind === BrushKind.Mask ? state.brush : kind).falloff))
    octx.setLineDash([3, 4])
    octx.lineWidth = 1
    octx.beginPath()
    octx.arc(x, y, radius * inner, 0, Math.PI * 2)
    octx.stroke()
    octx.setLineDash([])
    octx.globalAlpha = 1
  }
  // During a stroke the ring is the dab's real radius at this pressure; the full size stays faint around it.
  const stamp = drag?.kind === 'sculpt' ? drag.stamp : undefined
  const radius = stamp ? stamp.radius / dpr : drag?.kind === 'sculpt' && !drag.move ? radiusAt(kind, drag.pressure) / dpr : state.brushSize
  if (!stamp && radius < state.brushSize - 0.5) {
    octx.globalAlpha = 0.25
    octx.strokeStyle = color
    octx.lineWidth = 1
    octx.beginPath()
    octx.arc(bx, by, state.brushSize, 0, Math.PI * 2)
    octx.stroke()
    octx.globalAlpha = 1
  }
  ring(bx, by, onModel ? 1 : 0.35, radius)
  octx.fillStyle = color
  octx.beginPath()
  octx.arc(bx, by, 1.8, 0, Math.PI * 2)
  octx.fill()

  if (state.sym && onActive() && drag?.kind !== 'nav') {
    const h = engine.hover.pos
    const s = project([-h[0], h[1], h[2]])
    if (s) {
      octx.globalAlpha = 0.6
      octx.fillStyle = color
      octx.beginPath()
      octx.arc(s[0], s[1], 3, 0, Math.PI * 2)
      octx.fill()
      octx.globalAlpha = 1
    }
  }
}

/** Rect from the first to the last point, or the lasso through all of them (CSS px). */
function selectionPath(g: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D, points: [number, number][]): void {
  g.beginPath()
  if (state.maskShape === 'rect') {
    const [x0, y0] = points[0], [x1, y1] = points[points.length - 1]
    g.rect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0))
  } else {
    points.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)))
    g.closePath()
  }
}

/** The selection while dragging: light = mask, dark and dashed = unmask (Alt). */
/** The Rect / Lasso being drawn: mask (white, Alt blue dashed) or visibility (green keeps, Alt red hides). */
function drawSelection(points: [number, number][], visibility = false): void {
  selectionPath(octx, points)
  octx.fillStyle = visibility ? (mods.alt ? 'rgba(255,80,70,0.16)' : 'rgba(110,220,122,0.14)') : mods.alt ? 'rgba(0,0,0,0.25)' : 'rgba(255,255,255,0.12)'
  octx.fill()
  octx.strokeStyle = visibility ? (mods.alt ? '#ff5046' : '#6fdc7a') : mods.alt ? '#57a3ff' : '#e8e8e8'
  octx.lineWidth = 1.5
  if (mods.alt) octx.setLineDash([5, 4])
  octx.stroke()
  octx.setLineDash([])
}

/** The selection in white at canvas resolution, for engine.maskSelect. */
function selectionBitmap(points: [number, number][]): OffscreenCanvas {
  const c = new OffscreenCanvas(gpuCanvas.width, gpuCanvas.height)
  const g = c.getContext('2d')!
  g.setTransform(gpuCanvas.width / viewport.clientWidth, 0, 0, gpuCanvas.height / viewport.clientHeight, 0, 0)
  selectionPath(g, points)
  g.fillStyle = '#fff'
  g.fill()
  return c
}

function drawAdjust(a: Adjust): void {
  const def = brushByKind(state.brush)
  const inner = Math.min(0.95, Math.max(0, 0.5 - 0.5 * def.falloff))
  octx.strokeStyle = '#ffb36b'
  octx.lineWidth = 2
  octx.beginPath()
  octx.arc(a.cx, a.cy, state.brushSize, 0, Math.PI * 2)
  octx.stroke()
  octx.setLineDash([3, 4])
  octx.lineWidth = 1
  octx.beginPath()
  octx.arc(a.cx, a.cy, state.brushSize * inner, 0, Math.PI * 2)
  octx.stroke()
  octx.setLineDash([])
  octx.fillStyle = '#ffb36b'
  octx.beginPath()
  octx.arc(a.cx, a.cy, 2, 0, Math.PI * 2)
  octx.fill()

  const spec = adjustSpec(a.key)
  const v = spec.get()
  const shown = spec.display ? spec.display(v) : v
  const text = `${spec.label}  ${Math.round(shown)}`
  octx.font = '600 12px -apple-system, BlinkMacSystemFont, sans-serif'
  const w = octx.measureText(text).width + 18
  const t = (v - spec.min) / (spec.max - spec.min)
  const lx = Math.min(viewport.clientWidth - w - 6, cursor.x + 14), ly = Math.max(6, cursor.y - 30)
  octx.fillStyle = 'rgba(18,18,18,0.85)'
  octx.beginPath()
  octx.roundRect(lx, ly, w, 22, 11)
  octx.fill()
  octx.fillStyle = 'rgba(232,131,58,0.45)'
  octx.beginPath()
  octx.roundRect(lx, ly + 19, w * t, 3, 1.5)
  octx.fill()
  octx.fillStyle = '#fff'
  octx.fillText(text, lx + 9, ly + 15)
}

const frameTimes: number[] = []
let lastHud = 0

/** View > Show Stats: on unless the user turned it off, remembered between launches. */
function setStatsShown(on: boolean): void {
  hud.style.display = on ? '' : 'none'
  try { localStorage.setItem('prassitele.stats', on ? 'on' : 'off') } catch { /* not remembered */ }
}
{
  let on = true
  try { on = localStorage.getItem('prassitele.stats') !== 'off' } catch { /* default */ }
  setStatsShown(on)
  window.host?.statsShown(on)
  window.host?.onShowStats(setStatsShown)
}

function updateHud(now: number): void {
  frameTimes.push(now)
  while (frameTimes.length && now - frameTimes[0] > 1000) frameTimes.shift()
  if (now - lastHud < 250 || hud.style.display === 'none') return
  lastHud = now
  const s = engine.stats
  const lat = s.latencyAvgMs
  hud.innerHTML =
    `fps         ${frameTimes.length}\n` +
    `mesh        ${engine.quadCount.toLocaleString('en')} quad\n` +
    `dab/frame   ${s.dabsLastFrame}\n` +
    `GPU sculpt  ${s.gpuSculptMs.toFixed(2)} ms\n` +
    `GPU render  ${s.gpuRenderMs.toFixed(2)} ms\n` +
    `latency     <span class="${lat > 16 ? 'warn' : ''}">${lat.toFixed(1)} ms</span> (p95 ${s.latencyP95Ms.toFixed(1)})\n` +
    `undo        ${library.current?.history.length ?? 0}` +
    (recording ? `\n<span class="warn">● REC ${recording.events.length}</span>` : '') +
    (replaying ? `\n<span class="warn">${replayPaused ? 'Paused' : 'Playing'} · ${replayStepsLeft.toLocaleString('en')} ${replayStepsLeft === 1 ? 'step' : 'steps'} left</span>` : '') +
    (benchResult ? `\n\n${benchResult}` : '')
}

// ------------------------------------------------------------------ boot

function resize(): void {
  dpr = window.devicePixelRatio || 1
  const w = Math.max(1, Math.round(viewport.clientWidth * dpr))
  const h = Math.max(1, Math.round(viewport.clientHeight * dpr))
  for (const c of [gpuCanvas, overlay]) {
    if (c.width !== w || c.height !== h) {
      c.width = w
      c.height = h
    }
  }
}

function loop(now: number): void {
  resize()
  if (state.mode !== 'draw' && gizmoTool !== library.current && library.current && !library.busy && !drag) void centerGizmo(true)
  engine.render(camera, { wireframe: state.wireframe, matcap: state.matcap, background: state.background })
  frameNo++
  drawOverlay()
  updateHud(now)
  requestAnimationFrame(loop)
}

async function boot(): Promise<void> {
  try {
    engine = await Engine.create(gpuCanvas)
  } catch (err) {
    document.body.replaceChildren(el('div', { className: 'fatal', textContent: `Could not initialize WebGPU:\n${(err as Error).message}` }))
    return
  }
  resize()
  buildPalettes()
  buildTopShelf()
  buildLeftShelf()
  buildRightShelf()
  buildTray()
  bindViewport()
  bindKeys()
  bindReferenceDrop()
  library = new ToolLibrary(engine, refreshUI)
  loadBrushAlphas()
  void loadRecording().then((r) => (lastRecording ??= r))
  await addPrimitive('sphere', state.resolution)
  // Dev-only handle for automated checks from the devtools console.
  if (import.meta.env.DEV) Object.assign(window, { __prassitele: { engine, camera, state, gizmo, get mesh() { const l = library.level; return l && 'mesh' in l ? l.mesh : null }, library, runGpuBench } })
  if (window.host) {
    bindAgent({
      engine, camera, library, canvas: gpuCanvas, viewport, reference, look: state, nextFrame,
      setGuides: (g) => { guides = g; guidesShown = true; guidesShownAt = performance.now(); refreshUI() },
      referenceChanged: (message) => { refreshUI(); toast(message) },
      dragging: () => drag !== null,
      replaying: () => replaying,
      hold: (on) => { agentHolds = on },
      quietRecording: (on) => { recordQuiet = on },
      moveRegion,
      scaleRegion,
      rbfDeform,
      worldStroke,
      worldHatch,
      maskOp,
      brushInUse: () => brushByKind(state.brush).name,
      bakeTransform,
      createPrimitive: (kind, quads) => PRIMITIVES[kind].create(Math.max(2, Math.round(Math.sqrt(quads / 6)))),
      working: withLoading,
      subdivide,
      setLevel,
      undo
    }, window.host)
  }
  requestAnimationFrame(loop)
}

void boot()
