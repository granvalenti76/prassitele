/**
 * Smooth deformations from a few handles and pins, as an agent asks for them: every handle moves by
 * its own displacement, every pin stays put, and the surface between follows a sum of Wendland C2
 * bumps (positive definite in 3D, compact support). The weights are solved here; the GPU kernel
 * rbfDeformApply evaluates the sum at each vertex.
 */
import type { Vec3 } from './math'

/** Wendland C2 on r = distance / support radius. Must match `wendland` in shaders.ts. */
export function wendland(r: number): number {
  if (r >= 1) return 0
  const a = 1 - r
  return a * a * a * a * (4 * r + 1)
}

export interface RbfCenter {
  at: Vec3
  /** Displacement asked for at this center: zero for a pin. */
  delta: Vec3
}

export interface RbfSolution {
  /** Per center: x, y, z, support radius, then weight x, y, z, 0 (the layout of the GPU buffer). */
  data: Float32Array
  count: number
  /** A sphere that holds every center's support: the tiles outside it are not touched. */
  sphere: { center: Vec3; radius: number }
}

/** Ridge added to the diagonal, relative to φ(0) = 1: keeps near-duplicate centers solvable. */
const RIDGE = 1e-6

/**
 * Solves Φ w = Δ for the weights, Φ_ij = φ(|c_i − c_j| / R). Φ is symmetric positive definite for
 * distinct centers, so a Cholesky factorization does it. Returns null when it is numerically singular.
 */
export function solveRbf(centers: RbfCenter[], radius: number): RbfSolution | null {
  const n = centers.length
  const L = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      const a = centers[i].at, b = centers[j].at
      L[i * n + j] = wendland(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / radius) + (i === j ? RIDGE : 0)
    }
  }
  // In-place Cholesky: lower triangle of L.
  for (let j = 0; j < n; j++) {
    let d = L[j * n + j]
    for (let k = 0; k < j; k++) d -= L[j * n + k] * L[j * n + k]
    if (!(d > RIDGE * 1e-3)) return null
    d = Math.sqrt(d)
    L[j * n + j] = d
    for (let i = j + 1; i < n; i++) {
      let s = L[i * n + j]
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k]
      L[i * n + j] = s / d
    }
  }
  const w = new Float64Array(n * 3)
  for (let c = 0; c < 3; c++) {
    const y = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      let s = centers[i].delta[c]
      for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]
      y[i] = s / L[i * n + i]
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i]
      for (let k = i + 1; k < n; k++) s -= L[k * n + i] * w[k * 3 + c]
      w[i * 3 + c] = s / L[i * n + i]
    }
  }
  const data = new Float32Array(n * 8)
  const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity]
  centers.forEach(({ at }, i) => {
    data.set([at[0], at[1], at[2], radius, w[i * 3], w[i * 3 + 1], w[i * 3 + 2], 0], i * 8)
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], at[a])
      hi[a] = Math.max(hi[a], at[a])
    }
  })
  const mid: Vec3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]
  const reach = Math.max(...centers.map(({ at }) => Math.hypot(at[0] - mid[0], at[1] - mid[1], at[2] - mid[2])))
  return { data, count: n, sphere: { center: mid, radius: reach + radius } }
}

/** The displacement of the solved field at a point: what the GPU kernel computes. */
export function rbfAt(s: RbfSolution, p: Vec3): Vec3 {
  const d: Vec3 = [0, 0, 0]
  for (let k = 0; k < s.count; k++) {
    const o = k * 8
    const phi = wendland(Math.hypot(p[0] - s.data[o], p[1] - s.data[o + 1], p[2] - s.data[o + 2]) / s.data[o + 3])
    if (phi > 0) for (let a = 0; a < 3; a++) d[a] += s.data[o + 4 + a] * phi
  }
  return d
}
