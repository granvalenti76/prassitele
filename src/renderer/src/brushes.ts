// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/** Brush ids shared with the WGSL kernels (keep in sync with `BRUSH_*` constants in shaders.ts). */
export enum BrushKind {
  ClayBuild = 0,
  Clay = 1,
  ClayStrips = 2,
  Standard = 3,
  Nudge = 4,
  Smooth = 5,
  Mask = 6,
  DamStandard = 7,
  Polish = 8,
  Move = 9,
  Inflate = 10,
  Rake = 11
}

/**
 * Calibration knobs per brush, all expressed relative to the brush radius so the
 * same stroke gives the same shape at any mesh density.
 *  - depth:    how far the clay plane sits above the mean surface (× radius)
 *  - fill:     fraction of the gap to the plane closed by one dab
 *  - clamp:    max displacement of one dab (× depth)
 *  - shape:    super-ellipse exponent of the alpha (2 = round, 4+ = square); Rake: how many tines
 *  - tilt:     -1..1, leans the dab toward the top of the screen (negative: the bottom). Clay brushes
 *              lay a wedge, thick on that side and thinning to nothing on the other; DamStandard moves
 *              its cut that way, so that wall is steep and the other one long and gentle. Strokes
 *              that run up or down the screen are not affected.
 *  - round:    0..1, DamStandard: the bottom of the cut goes from a V to a wide U
 */
export interface BrushCalibration {
  depth: number
  fill: number
  clamp: number
  shape: number
  tilt?: number
  round?: number
}

/** Brushes whose dab can lean (see BrushCalibration.tilt). */
export const tilts = (kind: BrushKind): boolean => kind === BrushKind.ClayBuild || kind === BrushKind.Clay || kind === BrushKind.ClayStrips || kind === BrushKind.DamStandard

export interface BrushDef {
  kind: BrushKind
  name: string
  /** Code in the B menu (B + one or two letters; no code may start another). */
  code: string
  short: string
  /**
   * How much a light pen touch narrows the stroke: 0 = always full size, 1 = radius proportional to
   * pressure. Low on the flat clay stamps: their steep edge would leave a step wherever the radius changes.
   */
  sizePressure: number
  intensity: number
  falloff: number
  calibration: BrushCalibration
  /** Brush-specific names of the calibration sliders (e.g. DamStandard's fill is its pinch). */
  labels?: Partial<Record<keyof BrushCalibration, string>>
  /** Alpha image in alpha/ (file name): replaces the super-ellipse shape once loaded. */
  alpha?: string
  /** With an alpha: radial curve (1 − d)^curve (0 = flat up to the edge). */
  curve?: number
  /** Thumbnail in assets/brush-icons/ (file name), shown on the left shelf button. */
  icon?: string
}

export const BRUSHES: BrushDef[] = [
  { kind: BrushKind.ClayBuild, name: 'Clay Build', code: 'CB', short: 'CB', sizePressure: 0.15, intensity: 0.25, falloff: 0.5, calibration: { depth: 0.13, fill: 0.08, clamp: 2, shape: 5 }, alpha: 'claybuild.psd', icon: 'claybuild.png' },
  { kind: BrushKind.Clay, name: 'Clay', code: 'CL', short: 'Cl', sizePressure: 0.15, intensity: 0.25, falloff: 0, calibration: { depth: 0.12, fill: 0.4, clamp: 1.2, shape: 2 }, icon: 'clay.png' },
  { kind: BrushKind.ClayStrips, name: 'Clay Strips', code: 'CT', short: 'CT', sizePressure: 0.15, intensity: 0.3, falloff: 0, calibration: { depth: 0.19, fill: 0.6, clamp: 1.2, shape: 8 }, icon: 'claystrips.png' },
  { kind: BrushKind.Rake, name: 'Rake', code: 'R', short: 'Rk', sizePressure: 0.15, intensity: 0.5, falloff: 0, calibration: { depth: 0.15, fill: 0.15, clamp: 2, shape: 7 }, labels: { depth: 'Groove depth (× radius)', shape: 'Tines' }, icon: 'rake.png' },
  { kind: BrushKind.Standard, name: 'Standard', code: 'ST', short: 'St', sizePressure: 0.8, intensity: 0.25, falloff: 0, calibration: { depth: 0.08, fill: 1, clamp: 1, shape: 2 }, icon: 'standard.png' },
  { kind: BrushKind.Move, name: 'Move', code: 'MV', short: 'Mv', sizePressure: 0.8, intensity: 1, falloff: 0, calibration: { depth: 0, fill: 1, clamp: 1, shape: 2 }, icon: 'move.png' },
  { kind: BrushKind.DamStandard, name: 'DamStandard', code: 'DS', short: 'Dm', sizePressure: 0.8, intensity: 0.25, falloff: 0, calibration: { depth: 0.42, fill: 0.12, clamp: 1, shape: 4 }, labels: { fill: 'Pinch', shape: 'V Sharpness' }, alpha: 'damstandard.psd', curve: 1.5, icon: 'damstandard.png' },
  { kind: BrushKind.Polish, name: 'Polish', code: 'HP', short: 'HP', sizePressure: 0.8, intensity: 0.35, falloff: -0.5, calibration: { depth: 0, fill: 0.5, clamp: 1, shape: 4 }, icon: 'polish.png' },
  { kind: BrushKind.Nudge, name: 'Nudge', code: 'NU', short: 'Nu', sizePressure: 0.8, intensity: 0.25, falloff: 0, calibration: { depth: 0.06, fill: 1, clamp: 1, shape: 2 }, icon: 'nudge.png' },
  { kind: BrushKind.Inflate, name: 'Inflate', code: 'IN', short: 'In', sizePressure: 0.8, intensity: 0.25, falloff: 0, calibration: { depth: 0.06, fill: 0.5, clamp: 1, shape: 2 }, labels: { fill: 'Relax' }, icon: 'inflate.png' },
  { kind: BrushKind.Smooth, name: 'Smooth', code: 'SM', short: 'Sm', sizePressure: 0.3, intensity: 1, falloff: 0, calibration: { depth: 0, fill: 0.9, clamp: 1, shape: 2 } },
  { kind: BrushKind.Mask, name: 'Mask', code: 'MP', short: 'Mk', sizePressure: 0.8, intensity: 1, falloff: 0, calibration: { depth: 0, fill: 0.6, clamp: 1, shape: 2 } }
]

export const brushByKind = (kind: BrushKind): BrushDef => BRUSHES.find((b) => b.kind === kind)!
