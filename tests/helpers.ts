// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { QuadMesh } from '../src/renderer/src/mesh'

/** Directed edges of every face; a triangle is stored as a quad with d == c. */
export function directedEdges(quads: Uint32Array): [number, number][] {
  const out: [number, number][] = []
  for (let f = 0; f < quads.length; f += 4) {
    const c = [quads[f], quads[f + 1], quads[f + 2], quads[f + 3]]
    const corners = c[3] === c[2] ? c.slice(0, 3) : c
    for (let k = 0; k < corners.length; k++) out.push([corners[k], corners[(k + 1) % corners.length]])
  }
  return out
}

/**
 * Closed and consistently wound: every directed edge appears once and its reverse appears once.
 * Returns the problems found (empty when the surface is a closed, oriented manifold).
 */
export function manifoldProblems(quads: Uint32Array): string[] {
  const seen = new Map<string, number>()
  for (const [a, b] of directedEdges(quads)) seen.set(`${a},${b}`, (seen.get(`${a},${b}`) ?? 0) + 1)
  const problems: string[] = []
  for (const [key, n] of seen) {
    const [a, b] = key.split(',')
    if (n > 1) problems.push(`edge ${key} used ${n} times`)
    if (!seen.has(`${b},${a}`)) problems.push(`edge ${key} has no twin`)
    if (problems.length > 10) break
  }
  return problems
}

export const vertex = (m: QuadMesh, v: number): [number, number, number] => [m.positions[v * 4], m.positions[v * 4 + 1], m.positions[v * 4 + 2]]

/** Signed volume (divergence theorem over the faces split into triangles): positive when faces point out. */
export function signedVolume(m: QuadMesh): number {
  let vol = 0
  const tri = (a: number, b: number, c: number): void => {
    const [ax, ay, az] = vertex(m, a), [bx, by, bz] = vertex(m, b), [cx, cy, cz] = vertex(m, c)
    vol += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6
  }
  for (let f = 0; f < m.quadCount * 4; f += 4) {
    const [a, b, c, d] = m.quads.subarray(f, f + 4)
    tri(a, b, c)
    if (d !== c) tri(a, c, d)
  }
  return vol
}

/** Min and max distance of the vertices from the origin. */
export function radiusRange(m: QuadMesh): [number, number] {
  let lo = Infinity, hi = 0
  for (let v = 0; v < m.vertexCount; v++) {
    const r = Math.hypot(...vertex(m, v))
    lo = Math.min(lo, r)
    hi = Math.max(hi, r)
  }
  return [lo, hi]
}
