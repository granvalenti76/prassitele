// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Surface Noise of a mesh: a 3D fractal noise displacing the surface
 * along its normal. While on it is only a render preview (see noiseWgsl in gpu/shaders.ts); Apply to
 * Mesh bakes the same displacement into the samples.
 */

/** A curve point: noise value (x, 0..1) → height (y, 0..1, where 0.5 is no displacement). */
export type CurvePoint = [number, number]

export interface NoiseSettings {
  on: boolean
  /** Size of the largest features, in world units (the default sphere has radius 1). */
  scale: number
  /** 0..1; the height grows with its square (see noiseAmplitude), for fine control over shallow noise. */
  strength: number
  /** Control points sorted by x, the first at x = 0 and the last at x = 1. */
  curve: CurvePoint[]
  /** The curve sampled for the shaders (see updateNoiseLut). */
  lut: Float32Array
}

export const NOISE_SCALE_MIN = 0.002
export const NOISE_SCALE_MAX = 0.5
/** Curve samples in the noise uniform (a multiple of 4: they pack in vec4f). */
export const NOISE_LUT_SIZE = 32
/** Bytes of the noise uniform: frequency, amplitude, on, 0, then the curve samples. */
export const NOISE_UNIFORM_BYTES = 16 + NOISE_LUT_SIZE * 4
const MAX_AMPLITUDE = 0.05

export const noiseAmplitude = (strength: number): number => MAX_AMPLITUDE * strength * strength

export const defaultNoiseCurve = (): CurvePoint[] => [[0, 0], [1, 1]]

export function createNoise(from?: Pick<NoiseSettings, 'scale' | 'strength' | 'curve'>): NoiseSettings {
  const n: NoiseSettings = {
    on: false,
    scale: from?.scale ?? 0.03,
    strength: from?.strength ?? 0.2,
    curve: from?.curve.map(([x, y]): CurvePoint => [x, y]) ?? defaultNoiseCurve(),
    lut: new Float32Array(NOISE_LUT_SIZE)
  }
  updateNoiseLut(n)
  return n
}

/** Monotone cubic through the points (Fritsch-Carlson): it never overshoots them, so it stays within 0..1. */
export function curveValue(points: CurvePoint[], x: number): number {
  const n = points.length
  const slopes = points.slice(1).map(([x1, y1], i) => (y1 - points[i][1]) / Math.max(x1 - points[i][0], 1e-6))
  const tangent = (i: number): number => {
    if (i === 0) return slopes[0]
    if (i === n - 1) return slopes[n - 2]
    const a = slopes[i - 1], b = slopes[i]
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b)
  }
  let i = 0
  while (i < n - 2 && x > points[i + 1][0]) i++
  const [x0, y0] = points[i], [x1, y1] = points[i + 1]
  const h = Math.max(x1 - x0, 1e-6)
  const t = Math.min(1, Math.max(0, (x - x0) / h))
  const t2 = t * t, t3 = t2 * t
  const y = (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * tangent(i) + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * tangent(i + 1)
  return Math.min(1, Math.max(0, y))
}

export function updateNoiseLut(n: NoiseSettings): void {
  for (let i = 0; i < NOISE_LUT_SIZE; i++) n.lut[i] = curveValue(n.curve, i / (NOISE_LUT_SIZE - 1))
}

/** The uniform read by noiseWgsl; all zeros (off) without settings. */
export function noiseUniform(n: NoiseSettings | null): Float32Array {
  const u = new Float32Array(NOISE_UNIFORM_BYTES / 4)
  if (!n) return u
  u.set([1 / n.scale, noiseAmplitude(n.strength), n.on ? 1 : 0, 0])
  u.set(n.lut, 4)
  return u
}
