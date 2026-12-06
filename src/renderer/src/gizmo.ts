// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import type { Camera } from './camera'
import { add, cross, dot, normalize, quatAxisAngle, quatMul, quatNormalize, quatRotate, scale, sub, type Quat, type Vec3 } from './math'

/** Gizmo modes: W / E / R (Q goes back to Draw). */
export type GizmoMode = 'move' | 'scale' | 'rotate'

/**
 * A grabbable part of the gizmo. `axis` is the gizmo axis (0 = X, 1 = Y, 2 = Z): the arrow or
 * scale bar along it, the plane square perpendicular to it, the rotation ring around it.
 */
export type Handle =
  | { kind: 'axis' | 'plane' | 'ring'; axis: 0 | 1 | 2 }
  | { kind: 'center' | 'viewRing' }

/** What a drag changes: the model transform (affine rows) and where the gizmo ends up. */
export interface GizmoResult {
  /** p' = rows · (p, 1), three rows of four. */
  rows: Float32Array
  pivot: Vec3
  orientation: Quat
}

/** Screen projection in CSS pixels (null behind the camera). */
export type Project = (p: Vec3) => [number, number] | null

export interface GizmoView {
  camera: Camera
  project: Project
  /** Viewport size in CSS pixels and the device pixel ratio. */
  width: number
  height: number
  dpr: number
}

const SIZE_PX = 96
const PICK_PX = 8
const SNAP_DEG = 5
const COLORS = ['#e5484d', '#46a758', '#3e8ed0']
const HOVER = '#ffd60a'

interface DragState {
  handle: Handle
  x0: number
  y0: number
  pivot: Vec3
  orientation: Quat
  /** World size of the gizmo at drag start. */
  size: number
  /** Axis / plane: the world point grabbed on its line or plane. */
  grab: Vec3 | null
  /** Ring: screen pixels per radian along the ring at the grabbed point. */
  tangent: [number, number]
  /** Screen position of the pivot and the grab distance from it along the axis (scale). */
  center: [number, number]
  along: number
}

export class Gizmo {
  mode: GizmoMode = 'move'
  pivot: Vec3 = [0, 0, 0]
  /** Gizmo frame: its axes are the world axes rotated by this. */
  orientation: Quat = [0, 0, 0, 1]
  hover: Handle | null = null
  private drag: DragState | null = null

  axes(q: Quat = this.orientation): [Vec3, Vec3, Vec3] {
    return [quatRotate(q, [1, 0, 0]), quatRotate(q, [0, 1, 0]), quatRotate(q, [0, 0, 1])]
  }

  /** World length of the gizmo arms: constant on screen. */
  worldSize(v: GizmoView, pivot = this.pivot): number {
    const depth = Math.max(1e-4, v.camera.depthOf(pivot))
    return SIZE_PX * v.dpr * v.camera.worldPerPixel(v.height * v.dpr, depth)
  }

  get dragging(): boolean {
    return this.drag !== null
  }

  // ---------------------------------------------------------------- picking

  pick(v: GizmoView, x: number, y: number): Handle | null {
    const c = v.project(this.pivot)
    if (!c) return null
    const size = this.worldSize(v)
    const axes = this.axes()
    const back = v.camera.back
    if (Math.hypot(x - c[0], y - c[1]) < 11) return { kind: 'center' }

    let best: Handle | null = null
    let bestD = PICK_PX
    const consider = (h: Handle, d: number): void => {
      if (d < bestD) { bestD = d; best = h }
    }
    if (this.mode === 'move') {
      for (const a of [0, 1, 2] as const) {
        const quad = this.planeQuad(v, a, size)
        if (quad && inPolygon(x, y, quad)) return { kind: 'plane', axis: a }
      }
    }
    if (this.mode !== 'rotate') {
      for (const a of [0, 1, 2] as const) {
        const p0 = v.project(add(this.pivot, scale(axes[a], size * 0.2)))
        const p1 = v.project(add(this.pivot, scale(axes[a], size * 1.12)))
        if (p0 && p1) consider({ kind: 'axis', axis: a }, segmentDistance(x, y, p0, p1))
      }
      return best
    }
    for (const a of [0, 1, 2] as const) {
      // Rings: the half facing the camera wins over the hidden half, a ring seen face-on over one seen edge-on.
      const pts = this.ring(axes[a], size)
      const edgeOn = Math.abs(dot(axes[a], back)) < 0.2 ? 3 : 0
      for (let k = 0; k < pts.length - 1; k++) {
        const p0 = v.project(pts[k]), p1 = v.project(pts[k + 1])
        if (!p0 || !p1) continue
        const hidden = dot(sub(pts[k], this.pivot), back) < -size * 0.15
        consider({ kind: 'ring', axis: a }, segmentDistance(x, y, p0, p1) + (hidden ? 4 : 0) + edgeOn)
      }
    }
    const viewR = this.viewRingRadius(v, c)
    consider({ kind: 'viewRing' }, Math.abs(Math.hypot(x - c[0], y - c[1]) - viewR))
    return best
  }

  // ---------------------------------------------------------------- dragging

  beginDrag(v: GizmoView, handle: Handle, x: number, y: number): void {
    const size = this.worldSize(v)
    const c = v.project(this.pivot) ?? [x, y]
    const d: DragState = { handle, x0: x, y0: y, pivot: [...this.pivot], orientation: [...this.orientation], size, grab: null, tangent: [0, 0], center: c, along: 1 }
    const axes = this.axes()
    if (handle.kind === 'axis' && this.mode === 'move') d.grab = this.onAxis(v, axes[handle.axis], x, y)
    if (handle.kind === 'plane') d.grab = this.onPlane(v, axes[handle.axis], x, y)
    if (handle.kind === 'center' && this.mode === 'move') d.grab = this.onPlane(v, v.camera.back, x, y)
    if (handle.kind === 'axis' && this.mode === 'scale') {
      const dir = this.screenDir(v, axes[handle.axis], size)
      d.along = Math.max(8, (x - c[0]) * dir[0] + (y - c[1]) * dir[1])
    }
    if (handle.kind === 'ring') {
      // Tangent of the ring on screen at the point closest to the grab: pixels per radian.
      const a = axes[handle.axis]
      const pts = this.ring(a, size)
      let bestK = 0, bestD = Infinity
      pts.forEach((p, k) => {
        const s = v.project(p)
        if (s && Math.hypot(s[0] - x, s[1] - y) < bestD) { bestD = Math.hypot(s[0] - x, s[1] - y); bestK = k }
      })
      const step = (2 * Math.PI) / (pts.length - 1)
      const s0 = v.project(pts[bestK]), s1 = v.project(pts[(bestK + 1) % (pts.length - 1)])
      if (s0 && s1) d.tangent = [(s1[0] - s0[0]) / step, (s1[1] - s0[1]) / step]
      if (Math.hypot(...d.tangent) < 20) d.tangent = scale2(d.tangent, 20 / Math.max(1e-6, Math.hypot(...d.tangent)))
    }
    this.drag = d
  }

  /** The transform for the cursor at (x, y). `snap` (Shift) rounds rotations to 5°. Null until it moves. */
  update(v: GizmoView, x: number, y: number, snap: boolean): GizmoResult | null {
    const d = this.drag
    if (!d) return null
    const axes = this.axes(d.orientation)
    const h = d.handle
    let linear: Vec3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    let move: Vec3 = [0, 0, 0]
    let orientation = d.orientation

    if (this.mode === 'move') {
      let p: Vec3 | null = null
      if (h.kind === 'axis') p = this.onAxis(v, axes[h.axis], x, y, d.pivot)
      else if (h.kind === 'plane') p = this.onPlane(v, axes[h.axis], x, y, d.pivot)
      else if (h.kind === 'center') p = this.onPlane(v, v.camera.back, x, y, d.pivot)
      if (!p || !d.grab) return null
      move = sub(p, d.grab)
    } else if (this.mode === 'scale') {
      const s = [1, 1, 1]
      if (h.kind === 'axis') {
        const dir = this.screenDir(v, axes[h.axis], d.size)
        const now = (x - d.center[0]) * dir[0] + (y - d.center[1]) * dir[1]
        s[h.axis] = Math.max(0.02, now / d.along)
      } else if (h.kind === 'center') {
        const k = Math.max(0.02, Math.exp((x - d.x0 - (y - d.y0)) / 150))
        s.fill(k)
      } else return null
      // F · diag(s) · Fᵀ applied to the world basis vectors.
      linear = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e) => {
        let r: Vec3 = [0, 0, 0]
        for (let k = 0; k < 3; k++) r = add(r, scale(axes[k], s[k] * dot(axes[k], e as Vec3)))
        return r
      })
    } else {
      let axis: Vec3
      let angle: number
      if (h.kind === 'ring') {
        axis = axes[h.axis]
        const t = d.tangent
        angle = ((x - d.x0) * t[0] + (y - d.y0) * t[1]) / (t[0] * t[0] + t[1] * t[1])
      } else if (h.kind === 'viewRing') {
        // Around the view axis: counterclockwise on screen (y down) is a positive turn about `back`.
        axis = v.camera.back
        angle = -(Math.atan2(y - d.center[1], x - d.center[0]) - Math.atan2(d.y0 - d.center[1], d.x0 - d.center[0]))
        angle = Math.atan2(Math.sin(angle), Math.cos(angle))
      } else return null
      if (snap) angle = Math.round(angle / ((SNAP_DEG * Math.PI) / 180)) * ((SNAP_DEG * Math.PI) / 180)
      const q = quatAxisAngle(axis, angle)
      linear = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e) => quatRotate(q, e as Vec3))
      orientation = quatNormalize(quatMul(q, d.orientation))
    }

    // p' = pivot + move + L (p − pivot), with L given by the images of the basis vectors (columns).
    const rows = new Float32Array(12)
    for (let r = 0; r < 3; r++) {
      const row: Vec3 = [linear[0][r], linear[1][r], linear[2][r]]
      rows.set(row, r * 4)
      rows[r * 4 + 3] = d.pivot[r] + move[r] - dot(row, d.pivot)
    }
    return { rows, pivot: add(d.pivot, move), orientation }
  }

  /** Ends the drag; the gizmo moves with what it did. */
  endDrag(result: GizmoResult | null): void {
    if (result) {
      this.pivot = result.pivot
      this.orientation = result.orientation
    }
    this.drag = null
  }

  // ---------------------------------------------------------------- drawing

  draw(ctx: CanvasRenderingContext2D, v: GizmoView, preview: GizmoResult | null): void {
    const pivot = preview?.pivot ?? this.pivot
    const orientation = preview?.orientation ?? this.orientation
    const c = v.project(pivot)
    if (!c) return
    const size = this.drag?.size ?? this.worldSize(v, pivot)
    const axes = this.axes(orientation)
    const active = this.drag?.handle ?? this.hover
    const isActive = (h: Handle): boolean => !!active && active.kind === h.kind && ('axis' in active ? active.axis === (h as { axis: number }).axis : true)
    ctx.save()
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'

    if (this.mode === 'rotate') {
      const back = v.camera.back
      for (const a of [0, 1, 2] as const) {
        const pts = this.ring(axes[a], size, pivot)
        const on = isActive({ kind: 'ring', axis: a })
        for (let k = 0; k < pts.length - 1; k++) {
          const p0 = v.project(pts[k]), p1 = v.project(pts[k + 1])
          if (!p0 || !p1) continue
          const hidden = dot(sub(pts[k], pivot), back) < -size * 0.02
          ctx.globalAlpha = hidden ? 0.22 : 1
          ctx.strokeStyle = on ? HOVER : COLORS[a]
          ctx.lineWidth = on ? 3 : 2
          line(ctx, p0, p1)
        }
      }
      ctx.globalAlpha = 1
      ctx.strokeStyle = isActive({ kind: 'viewRing' }) ? HOVER : '#e8833a'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(c[0], c[1], this.viewRingRadius(v, c, pivot), 0, Math.PI * 2)
      ctx.stroke()
      if (this.drag && preview) {
        ctx.strokeStyle = 'rgba(255,255,255,0.5)'
        ctx.setLineDash([4, 4])
        line(ctx, c, [this.drag.x0, this.drag.y0])
        ctx.setLineDash([])
      }
    } else {
      // Far arms first so the near ones draw on top.
      const order = ([0, 1, 2] as const).slice().sort((i, j) => dot(axes[i], v.camera.back) - dot(axes[j], v.camera.back))
      if (this.mode === 'move') {
        for (const a of order) {
          const quad = this.planeQuad(v, a, size, pivot, axes)
          if (!quad) continue
          ctx.globalAlpha = isActive({ kind: 'plane', axis: a }) ? 0.85 : 0.35
          ctx.fillStyle = isActive({ kind: 'plane', axis: a }) ? HOVER : COLORS[a]
          ctx.beginPath()
          quad.forEach(([px, py], k) => (k ? ctx.lineTo(px, py) : ctx.moveTo(px, py)))
          ctx.closePath()
          ctx.fill()
        }
        ctx.globalAlpha = 1
      }
      for (const a of order) {
        const p0 = v.project(add(pivot, scale(axes[a], size * 0.2)))
        const p1 = v.project(add(pivot, scale(axes[a], size)))
        if (!p0 || !p1) continue
        const on = isActive({ kind: 'axis', axis: a })
        ctx.strokeStyle = ctx.fillStyle = on ? HOVER : COLORS[a]
        ctx.lineWidth = on ? 3.5 : 2.5
        line(ctx, p0, p1)
        const dir = [p1[0] - p0[0], p1[1] - p0[1]]
        const l = Math.hypot(dir[0], dir[1])
        if (l < 1) continue
        const ux = dir[0] / l, uy = dir[1] / l
        if (this.mode === 'move') {
          ctx.beginPath()
          ctx.moveTo(p1[0] + ux * 14, p1[1] + uy * 14)
          ctx.lineTo(p1[0] - uy * 6, p1[1] + ux * 6)
          ctx.lineTo(p1[0] + uy * 6, p1[1] - ux * 6)
          ctx.closePath()
          ctx.fill()
        } else {
          ctx.fillRect(p1[0] + ux * 5 - 5, p1[1] + uy * 5 - 5, 10, 10)
        }
      }
    }

    // Center: free move on the view plane (W), uniform scale (E), pivot marker (R).
    const centerOn = isActive({ kind: 'center' })
    ctx.lineWidth = 2
    ctx.strokeStyle = centerOn ? HOVER : '#f2f2f2'
    ctx.fillStyle = centerOn ? HOVER : 'rgba(242,242,242,0.25)'
    ctx.beginPath()
    if (this.mode === 'scale') ctx.rect(c[0] - 7, c[1] - 7, 14, 14)
    else ctx.arc(c[0], c[1], this.mode === 'rotate' ? 3 : 8, 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.restore()
  }

  // ---------------------------------------------------------------- geometry helpers

  private ring(axis: Vec3, size: number, pivot = this.pivot): Vec3[] {
    const helper: Vec3 = Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]
    const u = normalize(cross(axis, helper))
    const w = cross(axis, u)
    const pts: Vec3[] = []
    for (let k = 0; k <= 64; k++) {
      const t = (k / 64) * Math.PI * 2
      pts.push(add(pivot, add(scale(u, Math.cos(t) * size), scale(w, Math.sin(t) * size))))
    }
    return pts
  }

  private viewRingRadius(v: GizmoView, c: [number, number], pivot = this.pivot): number {
    const size = this.drag?.size ?? this.worldSize(v, pivot)
    const p = v.project(add(pivot, scale(v.camera.right, size * 1.22)))
    return p ? Math.hypot(p[0] - c[0], p[1] - c[1]) : SIZE_PX * 1.22
  }

  /** Screen square of the plane handle perpendicular to `axis`, between the other two arms. */
  private planeQuad(v: GizmoView, axis: 0 | 1 | 2, size: number, pivot = this.pivot, axes = this.axes()): [number, number][] | null {
    const a = axes[(axis + 1) % 3], b = axes[(axis + 2) % 3]
    const corners = [[0.28, 0.28], [0.5, 0.28], [0.5, 0.5], [0.28, 0.5]].map(([i, j]) => v.project(add(pivot, add(scale(a, i * size), scale(b, j * size)))))
    if (corners.some((p) => !p)) return null
    const quad = corners as [number, number][]
    // Planes seen edge-on are not grabbable.
    return polygonArea(quad) < 20 ? null : quad
  }

  /** Unit screen direction of a world axis drawn from the pivot. */
  private screenDir(v: GizmoView, axis: Vec3, size: number): [number, number] {
    const c = v.project(this.drag?.pivot ?? this.pivot), p = v.project(add(this.drag?.pivot ?? this.pivot, scale(axis, size)))
    if (!c || !p) return [1, 0]
    const l = Math.hypot(p[0] - c[0], p[1] - c[1])
    return l < 1e-6 ? [1, 0] : [(p[0] - c[0]) / l, (p[1] - c[1]) / l]
  }

  private ray(v: GizmoView, x: number, y: number): { o: Vec3; d: Vec3 } {
    return v.camera.ray(x * v.dpr, y * v.dpr, v.width * v.dpr, v.height * v.dpr)
  }

  /** Point of the line (pivot, axis) closest to the cursor ray; null when the axis points at the camera. */
  private onAxis(v: GizmoView, axis: Vec3, x: number, y: number, pivot = this.pivot): Vec3 | null {
    const { o, d } = this.ray(v, x, y)
    const w = sub(pivot, o)
    const b = dot(axis, d)
    const denom = 1 - b * b
    if (denom < 1e-4) return null
    const t = (b * dot(d, w) - dot(axis, w)) / denom
    return add(pivot, scale(axis, t))
  }

  /** Cursor ray hit on the plane through the pivot with this normal; null when seen edge-on. */
  private onPlane(v: GizmoView, normal: Vec3, x: number, y: number, pivot = this.pivot): Vec3 | null {
    const { o, d } = this.ray(v, x, y)
    const nd = dot(normal, d)
    if (Math.abs(nd) < 1e-3) return null
    const s = dot(normal, sub(pivot, o)) / nd
    return s > 0 ? add(o, scale(d, s)) : null
  }
}

const scale2 = (v: [number, number], s: number): [number, number] => [v[0] * s, v[1] * s]

function line(ctx: CanvasRenderingContext2D, a: [number, number], b: [number, number]): void {
  ctx.beginPath()
  ctx.moveTo(a[0], a[1])
  ctx.lineTo(b[0], b[1])
  ctx.stroke()
}

function segmentDistance(x: number, y: number, a: [number, number], b: [number, number]): number {
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const l2 = dx * dx + dy * dy
  const t = l2 ? Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / l2)) : 0
  return Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
}

function inPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j]
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

function polygonArea(poly: [number, number][]): number {
  let a = 0
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) a += (poly[j][0] + poly[i][0]) * (poly[j][1] - poly[i][1])
  return Math.abs(a / 2)
}

