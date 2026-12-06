// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { AlphaImage } from './alpha'

/**
 * Procedural brush alphas: a recipe (a preset and its values) makes the image, so a saved alpha is a
 * few numbers and the same recipe always gives the same image, in a replay too. The image x axis
 * runs along the stroke. Value 1 is where the feature is: pits for pores, domes for scales.
 */
export interface AlphaRecipe {
  id: string
  name: string
  preset: AlphaPresetId
  seed: number
  /** Features across the brush diameter. */
  scale: number
  /** 0..1: from a regular pattern to a wild one. */
  irregular: number
  /** 0..1: from soft features to crisp ones. */
  sharp: number
  /** 0..1: width of the fade toward the brush edge. */
  edge: number
  /** Multiplies the brush Intensity. */
  height: number
  invert: boolean
  /** Goes the other way from the brush's Add / Subtract: pits and creases are cut, not raised. */
  dig: boolean
  mode: AlphaMode
  /** Imprints: the gap between them, as a fraction of the brush diameter. */
  spacing: number
  /** Imprints: each one turned at random instead of following the stroke. */
  randomRotation: boolean
}

/** Stamp: one imprint, sized and turned by dragging. Imprints: separate ones along the stroke. Stroke: a continuous one. */
export type AlphaMode = 'stamp' | 'imprints' | 'stroke'

export type AlphaPresetId = 'pores' | 'skin' | 'wrinkles' | 'scales' | 'warts' | 'cracks' | 'bark' | 'veins' | 'coral' | 'speckle' | 'grain' | 'rake'

type RecipeValues = Omit<AlphaRecipe, 'id' | 'name' | 'preset' | 'seed'>
type Shape = (x: number, y: number, r: AlphaRecipe) => number

const smoothstep = (a: number, b: number, x: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

function hash(x: number, y: number, seed: number): number {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(seed, 0x9e3779b1)
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}

function valueNoise(x: number, y: number, seed: number): number {
  const ix = Math.floor(x), iy = Math.floor(y)
  const fx = x - ix, fy = y - iy
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
  const a = hash(ix, iy, seed), b = hash(ix + 1, iy, seed), c = hash(ix, iy + 1, seed), d = hash(ix + 1, iy + 1, seed)
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

function fbm(x: number, y: number, seed: number, octaves: number): number {
  let sum = 0, amp = 1, total = 0
  for (let o = 0; o < octaves; o++) {
    sum += valueNoise(x, y, seed + o * 17) * amp
    total += amp
    amp *= 0.5
    x = x * 2.03 + 11.3
    y = y * 2.03 + 7.7
  }
  return sum / total
}

// Cellular noise: distances to the two nearest points and the cell of the nearest (results of the last call).
let f1 = 0, f2 = 0, cellX = 0, cellY = 0

function worley(x: number, y: number, seed: number, jitter: number, stagger = false): void {
  f1 = f2 = 1e9
  const iy = Math.floor(y)
  for (let cy = iy - 1; cy <= iy + 1; cy++) {
    const shift = stagger && cy & 1 ? 0.5 : 0
    const ix = Math.floor(x - shift)
    for (let cx = ix - 1; cx <= ix + 1; cx++) {
      const px = cx + shift + 0.5 + (hash(cx, cy, seed) - 0.5) * jitter
      const py = cy + 0.5 + (hash(cx, cy, seed + 1) - 0.5) * jitter
      const d = Math.hypot(px - x, py - y)
      if (d < f1) {
        f2 = f1
        f1 = d
        cellX = cx
        cellY = cy
      } else if (d < f2) f2 = d
    }
  }
}

/** Round features scattered in cells: 1 inside, down to 0 at a radius that varies from cell to cell. */
function spots(x: number, y: number, r: AlphaRecipe, seed: number, density: number, size: number): { inside: number; at: number } {
  worley(x, y, seed, 0.5 + 0.5 * r.irregular)
  const present = hash(cellX, cellY, seed + 2) < density
  const radius = size * (1 - 0.65 * r.irregular * hash(cellX, cellY, seed + 3))
  return { inside: present && f1 < radius ? 1 : 0, at: present ? f1 / radius : 2 }
}

const SHAPES: Record<AlphaPresetId, Shape> = {
  pores(x, y, r) {
    const f = r.scale / 2
    const w = r.irregular * 0.35
    const s = spots(x * f + (fbm(x * f * 0.5, y * f * 0.5, r.seed + 9, 2) - 0.5) * w * 2, y * f, r, r.seed, 0.92, 0.3)
    return 1 - smoothstep(0.15 + 0.75 * r.sharp, 1, s.at)
  },
  skin(x, y, r) {
    const f = r.scale / 2
    const w = 0.2 + r.irregular * 0.9
    const wx = x * f + (fbm(x * f * 0.4, y * f * 0.4, r.seed + 5, 3) - 0.5) * w
    const wy = y * f * 1.35 + (fbm(x * f * 0.4 + 9, y * f * 0.4 + 3, r.seed + 6, 3) - 0.5) * w
    worley(wx, wy, r.seed, 0.9)
    const crease = 1 - smoothstep(0, 0.04 + 0.34 * (1 - r.sharp), f2 - f1)
    const pore = spots(x * f * 2.3, y * f * 2.3, r, r.seed + 20, 0.3, 0.2)
    return Math.max(crease, 0.65 * (1 - smoothstep(0.3, 1, pore.at)))
  },
  wrinkles(x, y, r) {
    const f = r.scale / 2
    const v = y * f + (fbm(x * 1.4, y * 1.4, r.seed, 3) - 0.5) * (0.5 + r.irregular * 4.5)
    const row = Math.floor(v)
    const line = Math.abs(v - row - 0.5) * 2
    const depth = 0.45 + 0.55 * hash(row, 7, r.seed)
    const broken = smoothstep(0.28, 0.5, fbm(x * 2.2 + row * 3.1, row * 1.7, r.seed + 4, 2) + (1 - r.irregular) * 0.25)
    return Math.pow(1 - line, 1.5 + r.sharp * 9) * depth * broken
  },
  scales(x, y, r) {
    const f = r.scale / 2
    worley(x * f, y * f * 1.15, r.seed, r.irregular * 0.7, true)
    const d = Math.min(1, f1 / 0.72)
    const dome = Math.sqrt(1 - d * d)
    return Math.pow(dome, 0.45 + (1 - r.sharp) * 1.4) * (0.72 + 0.28 * hash(cellX, cellY, r.seed + 3))
  },
  warts(x, y, r) {
    const f = r.scale / 2
    const s = spots(x * f, y * f, r, r.seed, 0.72, 0.48)
    const d = Math.min(1, s.at)
    return Math.pow(Math.sqrt(1 - d * d), 0.5 + (1 - r.sharp) * 1.6) * (0.5 + 0.5 * hash(cellX, cellY, r.seed + 7))
  },
  cracks(x, y, r) {
    const f = r.scale / 2
    const w = 0.3 + r.irregular * 1.6
    const wx = x * f + (fbm(x * f * 0.8, y * f * 0.8, r.seed + 5, 4) - 0.5) * w
    const wy = y * f + (fbm(x * f * 0.8 + 5, y * f * 0.8 + 9, r.seed + 6, 4) - 0.5) * w
    worley(wx, wy, r.seed, 1)
    const big = 1 - smoothstep(0, 0.02 + 0.16 * (1 - r.sharp), f2 - f1)
    worley(wx * 2.4 + 3, wy * 2.4 + 8, r.seed + 3, 1)
    return Math.max(big, 0.45 * (1 - smoothstep(0, 0.02 + 0.14 * (1 - r.sharp), f2 - f1)))
  },
  bark(x, y, r) {
    const f = r.scale / 2
    const n = fbm(x * f * 0.14, y * f + (fbm(x * 1.2, y * 1.2, r.seed + 3, 2) - 0.5) * r.irregular * 5, r.seed, 4)
    return Math.pow(1 - Math.abs(2 * n - 1), 1.2 + r.sharp * 5)
  },
  veins(x, y, r) {
    const f = r.scale / 4
    const w = 0.5 + r.irregular * 2.5
    const wx = x * f + (fbm(x * f, y * f, r.seed + 5, 3) - 0.5) * w
    const wy = y * f + (fbm(x * f + 7, y * f + 2, r.seed + 6, 3) - 0.5) * w
    const n = fbm(wx, wy, r.seed, 3)
    return Math.pow(1 - Math.abs(2 * n - 1), 3 + r.sharp * 16)
  },
  coral(x, y, r) {
    const f = r.scale / 2
    const n = fbm(x * f * 0.28, y * f * 0.28, r.seed, 3) * (3 + r.irregular * 3)
    const band = Math.abs(Math.sin(n * f * 0.9))
    return smoothstep(0.12 + 0.3 * r.sharp, 0.88 - 0.3 * r.sharp, band)
  },
  speckle(x, y, r) {
    const f = r.scale / 2
    const s = spots(x * f, y * f, r, r.seed, 0.35 + 0.4 * r.irregular, 0.34)
    return (1 - smoothstep(0.2 + 0.75 * r.sharp, 1, s.at)) * (0.4 + 0.6 * hash(cellX, cellY, r.seed + 7))
  },
  grain(x, y, r) {
    const f = r.scale / 2
    const n = fbm(x * f + (fbm(x, y, r.seed + 3, 2) - 0.5) * r.irregular * f * 0.4, y * f, r.seed, 4)
    return smoothstep(0.5 - (1 - r.sharp) * 0.32 - 0.04, 0.5 + (1 - r.sharp) * 0.32 + 0.04, n)
  },
  rake(x, y, r) {
    const f = r.scale / 2
    const v = y * f + (fbm(x * 1.1, y * 0.4, r.seed + 3, 2) - 0.5) * r.irregular * 1.6
    const row = Math.floor(v)
    const width = 0.55 + 0.45 * (1 - r.irregular * hash(row, 3, r.seed))
    const line = Math.abs(v - row - 0.5) * 2 / width
    return (1 - smoothstep(0.2 + 0.7 * r.sharp, 1, line)) * (0.55 + 0.45 * hash(row, 5, r.seed))
  }
}

const value = (scale: number, irregular: number, sharp: number, edge: number, height: number, dig: boolean, spacing = 0.7, randomRotation = true): RecipeValues =>
  ({ scale, irregular, sharp, edge, height, invert: false, dig, mode: 'stamp', spacing, randomRotation })

export const ALPHA_PRESETS: { id: AlphaPresetId; label: string; values: RecipeValues }[] = [
  { id: 'pores', label: 'Pores', values: value(26, 0.55, 0.45, 0.35, 5, true, 0.6) },
  { id: 'skin', label: 'Skin', values: value(14, 0.5, 0.45, 0.35, 4, true, 0.65) },
  { id: 'wrinkles', label: 'Wrinkles', values: value(9, 0.45, 0.45, 0.4, 4, true, 0.3, false) },
  { id: 'scales', label: 'Scales', values: value(9, 0.2, 0.55, 0.2, 5, false, 0.85) },
  { id: 'warts', label: 'Warts', values: value(9, 0.75, 0.4, 0.35, 5, false, 0.7) },
  { id: 'cracks', label: 'Cracks', values: value(7, 0.55, 0.65, 0.3, 5, true, 0.8) },
  { id: 'bark', label: 'Bark', values: value(8, 0.5, 0.5, 0.4, 4, false, 0.3, false) },
  { id: 'veins', label: 'Veins', values: value(7, 0.6, 0.45, 0.35, 5, false, 0.75) },
  { id: 'coral', label: 'Coral', values: value(10, 0.5, 0.35, 0.3, 5, false, 0.8) },
  { id: 'speckle', label: 'Speckle', values: value(36, 0.4, 0.35, 0.35, 4, true, 0.55) },
  { id: 'grain', label: 'Clay Grain', values: value(22, 0.4, 0.2, 0.4, 3, false, 0.6) },
  { id: 'rake', label: 'Rake', values: value(10, 0.35, 0.5, 0.35, 4, true, 0.3, false) }
]

export const presetValues = (id: AlphaPresetId): RecipeValues => ALPHA_PRESETS.find((p) => p.id === id)!.values

export function createRecipe(preset: AlphaPresetId, taken: string[]): AlphaRecipe {
  const label = ALPHA_PRESETS.find((p) => p.id === preset)!.label
  let name = label
  for (let n = 2; taken.includes(name); n++) name = `${label} ${n}`
  return { id: `${Date.now().toString(36)}${Math.floor(Math.random() * 1e6).toString(36)}`, name, preset, seed: Math.floor(Math.random() * 100000), ...presetValues(preset) }
}

const CACHE_SIZE = 32
const cache = new Map<string, AlphaImage>()

/** The image of a recipe at `size` × `size`, from a small cache (a drag on a slider asks for many). */
export function alphaImage(r: AlphaRecipe, size: number): AlphaImage {
  const key = [r.preset, r.seed, r.scale, r.irregular, r.sharp, r.edge, r.invert, size].join()
  const hit = cache.get(key)
  if (hit) return hit
  const shape = SHAPES[r.preset]
  const data = new Float32Array(size * size)
  const inner = 1 - Math.max(0.02, r.edge)
  let max = 1e-6
  for (let py = 0, i = 0; py < size; py++) {
    const y = ((py + 0.5) / size) * 2 - 1
    for (let px = 0; px < size; px++, i++) {
      const x = ((px + 0.5) / size) * 2 - 1
      const h = Math.min(1, Math.max(0, shape(x, y, r)))
      if (h > max) max = h
      data[i] = h
    }
  }
  for (let py = 0, i = 0; py < size; py++) {
    const y = ((py + 0.5) / size) * 2 - 1
    for (let px = 0; px < size; px++, i++) {
      const x = ((px + 0.5) / size) * 2 - 1
      const h = data[i] / max
      data[i] = (r.invert ? 1 - h : h) * (1 - smoothstep(inner, 1, Math.hypot(x, y)))
    }
  }
  const image: AlphaImage = { name: r.name, width: size, height: size, data }
  cache.set(key, image)
  if (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value!)
  return image
}

const STORAGE_KEY = 'prassitele.alphas'

export interface AlphaLibrary {
  recipes: AlphaRecipe[]
  /** Which recipe each brush uses, by brush kind. */
  brushes: Record<number, string>
}

/** Saved alphas, remembered across launches. A saved value missing or unknown falls back on the preset's. */
export function loadAlphaLibrary(): AlphaLibrary {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null') as AlphaLibrary | null
    if (!saved) return { recipes: [], brushes: {} }
    const recipes = saved.recipes.filter((r) => r.preset in SHAPES).map((r) => {
      // Saved before the modes: separate imprints or a stroke.
      const old = r as AlphaRecipe & { stamp?: boolean }
      return { ...presetValues(r.preset), ...r, mode: r.mode ?? (old.stamp ? 'imprints' : 'stroke') }
    })
    return { recipes, brushes: saved.brushes ?? {} }
  } catch {
    return { recipes: [], brushes: {} }
  }
}

export function saveAlphaLibrary(library: AlphaLibrary): void {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(library)) } catch { /* not remembered */ }
}

/** A repeatable turn for an imprint at this spot: replaying the stroke gives the same imprints. */
export function imprintDirection(x: number, y: number, seed: number): [number, number] {
  const a = hash(Math.round(x * 16), Math.round(y * 16), seed + 31) * Math.PI * 2
  return [Math.cos(a), Math.sin(a)]
}
