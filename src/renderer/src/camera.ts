// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import {
  Quat, Vec3, add, cross, dot, mat4Mul, mat4Ortho, mat4Perspective, mat4View, normalize, quatAxisAngle,
  quatFromBasis, quatMul, quatNormalize, quatRotate, scale, sub
} from './math'

const AXES: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]

function nearestAxis(v: Vec3, exclude?: Vec3): Vec3 {
  let best = AXES[0], bestDot = -Infinity
  for (const a of AXES) {
    if (exclude && Math.abs(dot(a, exclude)) > 0.5) continue
    const d = dot(a, v)
    if (d > bestDot) { bestDot = d; best = a }
  }
  return best
}

/**
 * Free trackball camera orbiting a target.
 * `orientation` maps camera space (right = +X, up = +Y, back = +Z) to world space.
 */
export class Camera {
  target: Vec3 = [0, 0, 0]
  distance = 6.8
  orientation: Quat = [0, 0, 0, 1]
  /** Narrow, a mild perspective: framing keeps the camera far, so forms barely distort. */
  fovY = (22 * Math.PI) / 180
  /**
   * Persp off (P / shelf): orthographic, at the perspective scale of the target depth, so switching
   * doesn't change the model's size on screen.
   */
  ortho = false

  get right(): Vec3 { return quatRotate(this.orientation, [1, 0, 0]) }
  get up(): Vec3 { return quatRotate(this.orientation, [0, 1, 0]) }
  get back(): Vec3 { return quatRotate(this.orientation, [0, 0, 1]) }
  get forward(): Vec3 { return scale(this.back, -1) }
  get position(): Vec3 { return add(this.target, scale(this.back, this.distance)) }

  /** World units per device pixel at the given depth (orthographic: the same at every depth). */
  worldPerPixel(viewportHeight: number, depth = this.distance): number {
    return (2 * (this.ortho ? this.distance : depth) * Math.tan(this.fovY / 2)) / viewportHeight
  }

  rotate(dx: number, dy: number): void {
    const k = 0.0055
    const yaw = quatAxisAngle(this.up, -dx * k)
    const pitch = quatAxisAngle(this.right, -dy * k)
    this.orientation = quatNormalize(quatMul(pitch, quatMul(yaw, this.orientation)))
  }

  /** Shift while rotating: snap to the closest of the 24 axis-aligned views. */
  snapToAxis(): void {
    const up = nearestAxis(this.up)
    const right = nearestAxis(this.right, up)
    this.orientation = quatFromBasis(right, up, cross(right, up))
  }

  pan(dx: number, dy: number, viewportHeight: number): void {
    const s = this.worldPerPixel(viewportHeight)
    this.target = add(this.target, add(scale(this.right, -dx * s), scale(this.up, dy * s)))
  }

  zoom(dy: number): void {
    this.distance = Math.min(200, Math.max(0.02, this.distance * Math.exp(dy * 0.004)))
  }

  frame(center: Vec3, radius: number): void {
    this.target = center
    this.distance = (radius / Math.sin(this.fovY / 2)) * 1.3
  }

  /** World point under a device-pixel coordinate at the given view depth. */
  unproject(px: number, py: number, depth: number, width: number, height: number): Vec3 {
    const s = this.worldPerPixel(height, depth)
    const center = add(this.position, scale(this.forward, depth))
    return add(center, add(scale(this.right, (px - width / 2) * s), scale(this.up, -(py - height / 2) * s)))
  }

  depthOf(p: Vec3): number {
    return dot(sub(p, this.position), this.forward)
  }

  /** Cursor ray through a device pixel (orthographic: parallel to the view, from well behind the camera). */
  ray(px: number, py: number, width: number, height: number): { o: Vec3; d: Vec3 } {
    if (this.ortho) return { o: this.unproject(px, py, -this.far, width, height), d: this.forward }
    const o = this.position
    return { o, d: normalize(sub(this.unproject(px, py, this.distance, width, height), o)) }
  }

  private get far(): number { return this.distance * 4 + 10 }

  matrices(width: number, height: number): { view: Float32Array; viewProj: Float32Array } {
    const view = mat4View(this.position, this.right, this.up, this.back)
    const halfH = this.distance * Math.tan(this.fovY / 2)
    // Ortho: the depth slab also reaches behind the camera, which can sit inside a zoomed-in mesh.
    const proj = this.ortho
      ? mat4Ortho(halfH * (width / height), halfH, -this.far, this.far)
      : mat4Perspective(this.fovY, width / height, Math.max(0.001, this.distance * 0.02), this.far)
    return { view, viewProj: mat4Mul(proj, view) }
  }

  snapshot(): { target: Vec3; distance: number; orientation: Quat; ortho: boolean } {
    return { target: [...this.target], distance: this.distance, orientation: [...this.orientation], ortho: this.ortho }
  }

  restore(s: { target: Vec3; distance: number; orientation: Quat; ortho?: boolean }): void {
    this.target = [...s.target]
    this.distance = s.distance
    this.orientation = [...s.orientation]
    this.ortho = s.ortho ?? false
  }
}
