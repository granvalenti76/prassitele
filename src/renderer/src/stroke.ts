// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Stroke stabilizer ("string" model) and dab spacing, in device pixels.
 *
 * The brush hangs on a string of length `radius` behind the cursor: while the cursor
 * stays inside the string the brush doesn't move, then it is dragged along. Dabs are
 * laid every `step × diameter` along the brush path, independent of input speed.
 */
export interface StabilizerSettings {
  enabled: boolean
  /** String length in CSS px. */
  radius: number
  /** Dab spacing as a fraction of the brush diameter. */
  step: number
  /** 0..1 exponential smoothing of the cursor target. */
  smooth: number
}

export interface StrokePoint {
  x: number
  y: number
  pressure: number
  time: number
}

export interface PlacedDab {
  x: number
  y: number
  dirX: number
  dirY: number
  pressure: number
  time: number
}

export class StrokeSampler {
  /** Brush position (what the string drags). */
  bx = 0
  by = 0
  /** Smoothed cursor target. */
  tx = 0
  ty = 0
  private dirX = 1
  private dirY = 0
  private carry = 0
  private pressure = 1

  constructor(private readonly settings: StabilizerSettings, private readonly dpr: number) {}

  begin(p: StrokePoint): PlacedDab[] {
    this.bx = this.tx = p.x
    this.by = this.ty = p.y
    this.carry = 0
    this.pressure = p.pressure
    return [{ x: p.x, y: p.y, dirX: this.dirX, dirY: this.dirY, pressure: p.pressure, time: p.time }]
  }

  move(p: StrokePoint, radiusPx: number): PlacedDab[] {
    const s = this.settings
    const k = s.enabled ? 1 - Math.min(0.95, s.smooth) : 1
    this.tx += (p.x - this.tx) * k
    this.ty += (p.y - this.ty) * k

    let nx = this.tx, ny = this.ty
    if (s.enabled) {
      const string = s.radius * this.dpr
      const dx = this.tx - this.bx, dy = this.ty - this.by
      const d = Math.hypot(dx, dy)
      if (d <= string) return []
      nx = this.tx - (dx / d) * string
      ny = this.ty - (dy / d) * string
    }
    return this.travel(nx, ny, p, radiusPx)
  }

  private travel(nx: number, ny: number, p: StrokePoint, radiusPx: number): PlacedDab[] {
    const dx = nx - this.bx, dy = ny - this.by
    const len = Math.hypot(dx, dy)
    if (len < 1e-3) return []
    const ux = dx / len, uy = dy / len
    this.dirX = ux
    this.dirY = uy
    const spacing = Math.max(1, this.settings.step * 2 * radiusPx)
    const out: PlacedDab[] = []
    const p0 = this.pressure
    let t = spacing - this.carry
    while (t <= len) {
      const a = t / len
      out.push({ x: this.bx + ux * t, y: this.by + uy * t, dirX: ux, dirY: uy, pressure: p0 + (p.pressure - p0) * a, time: p.time })
      t += spacing
    }
    this.carry = len - (t - spacing)
    this.bx = nx
    this.by = ny
    this.pressure = p.pressure
    return out
  }
}
