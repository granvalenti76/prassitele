// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

type Props<K extends keyof HTMLElementTagNameMap> = Omit<Partial<HTMLElementTagNameMap[K]>, 'style'> & { style?: string }

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Props<K> = {} as Props<K>,
  children: (Node | string)[] = []
): HTMLElementTagNameMap[K] {
  const { style, ...rest } = props
  const node = Object.assign(document.createElement(tag), rest)
  if (style) node.style.cssText = style
  for (const c of children) node.append(c)
  return node
}

export interface SliderSpec {
  label: string
  min: number
  max: number
  step?: number
  get: () => number
  set: (v: number) => void
  /** Display transform (stored value → shown value), e.g. 0..1 → 0..100. */
  display?: (v: number) => number
  parse?: (shown: number) => number
  digits?: number
}

/** Slider: drag anywhere to set, double click to type a value. */
export class Slider {
  readonly root: HTMLDivElement
  private readonly fill: HTMLDivElement
  private readonly value: HTMLSpanElement

  constructor(private readonly spec: SliderSpec) {
    this.fill = el('div', { className: 'fill' })
    this.value = el('span', { className: 'value' })
    this.root = el('div', { className: 'slider' }, [this.fill, el('span', { className: 'label', textContent: spec.label }), this.value])

    const setFromX = (clientX: number): void => {
      const r = this.root.getBoundingClientRect()
      const t = Math.min(1, Math.max(0, (clientX - r.left) / r.width))
      this.commit(spec.min + t * (spec.max - spec.min))
    }
    this.root.addEventListener('pointerdown', (e) => {
      if (e.detail > 1) return
      this.root.setPointerCapture(e.pointerId)
      setFromX(e.clientX)
      const move = (ev: PointerEvent): void => setFromX(ev.clientX)
      const up = (): void => {
        this.root.removeEventListener('pointermove', move)
        this.root.removeEventListener('pointerup', up)
      }
      this.root.addEventListener('pointermove', move)
      this.root.addEventListener('pointerup', up)
    })
    this.root.addEventListener('dblclick', () => this.edit())
    this.refresh()
  }

  private commit(v: number): void {
    const step = this.spec.step ?? 0
    let x = Math.min(this.spec.max, Math.max(this.spec.min, v))
    if (step) x = Math.round(x / step) * step
    this.spec.set(x)
    this.refresh()
  }

  private edit(): void {
    const shown = this.spec.display ? this.spec.display(this.spec.get()) : this.spec.get()
    const input = el('input', { type: 'text', value: String(+shown.toFixed(this.spec.digits ?? 0)) })
    this.root.append(input)
    input.select()
    const done = (apply: boolean): void => {
      if (apply && input.value.trim() !== '' && !Number.isNaN(+input.value)) {
        const n = +input.value
        this.commit(this.spec.parse ? this.spec.parse(n) : n)
      }
      input.remove()
    }
    input.addEventListener('keydown', (e) => {
      e.stopPropagation()
      if (e.key === 'Enter') done(true)
      if (e.key === 'Escape') done(false)
    })
    input.addEventListener('blur', () => done(true))
  }

  refresh(): void {
    const v = this.spec.get()
    const t = (v - this.spec.min) / (this.spec.max - this.spec.min)
    this.fill.style.width = `${Math.min(1, Math.max(0, t)) * 100}%`
    const shown = this.spec.display ? this.spec.display(v) : v
    this.value.textContent = shown.toFixed(this.spec.digits ?? 0)
  }
}

export interface CurveSpec {
  /** Control points sorted by x, 0..1 on both axes; the first and the last stay at x = 0 and x = 1. */
  points: () => [number, number][]
  value: (x: number) => number
  changed: () => void
}

/** Pointer distance outside the curve box that removes a point on release. */
const CURVE_REMOVE_PX = 16
const CURVE_GRAB_PX = 12
const CURVE_MIN_GAP = 0.01

/** Curve: click to add a point, drag to move it, drag it out of the box to remove it. */
export class CurveEditor {
  readonly root: HTMLCanvasElement
  /** The point being dragged out of the box: drawn without it, removed on release. */
  private off: [number, number] | null = null

  constructor(private readonly spec: CurveSpec) {
    this.root = el('canvas', { className: 'curve' })
    new ResizeObserver(() => this.refresh()).observe(this.root)
    this.root.addEventListener('pointerdown', (e) => this.grab(e))
  }

  /** Pointer position in curve space: y up, not clamped. */
  private toCurve(e: PointerEvent): [number, number] {
    const r = this.root.getBoundingClientRect()
    return [(e.clientX - r.left) / r.width, 1 - (e.clientY - r.top) / r.height]
  }

  private grab(e: PointerEvent): void {
    const r = this.root.getBoundingClientRect()
    const pts = this.spec.points()
    const [x, y] = this.toCurve(e)
    const reach = (p: [number, number]): number => Math.hypot((p[0] - x) * r.width, (p[1] - y) * r.height)
    let point = pts.reduce((best, p) => (reach(p) < reach(best) ? p : best))
    if (reach(point) > CURVE_GRAB_PX) {
      point = [Math.min(1 - CURVE_MIN_GAP, Math.max(CURVE_MIN_GAP, x)), Math.min(1, Math.max(0, y))]
      pts.splice(pts.findIndex((p) => p[0] > point[0]), 0, point)
    }
    this.root.setPointerCapture(e.pointerId)
    const move = (ev: PointerEvent): void => {
      const [mx, my] = this.toCurve(ev)
      const i = pts.indexOf(point)
      const inner = i > 0 && i < pts.length - 1
      const out = Math.max(-mx, mx - 1) * r.width > CURVE_REMOVE_PX || Math.max(-my, my - 1) * r.height > CURVE_REMOVE_PX
      this.off = inner && out ? point : null
      if (inner) point[0] = Math.min(pts[i + 1][0] - CURVE_MIN_GAP, Math.max(pts[i - 1][0] + CURVE_MIN_GAP, mx))
      point[1] = Math.min(1, Math.max(0, my))
      this.commit()
    }
    const up = (): void => {
      this.root.removeEventListener('pointermove', move)
      this.root.removeEventListener('pointerup', up)
      this.root.removeEventListener('pointercancel', up)
      if (this.off) pts.splice(pts.indexOf(this.off), 1)
      this.off = null
      this.commit()
    }
    this.root.addEventListener('pointermove', move)
    this.root.addEventListener('pointerup', up)
    this.root.addEventListener('pointercancel', up)
    this.commit()
  }

  /** While a point is off the box the curve runs without it; it stays in the list until the release. */
  private commit(): void {
    if (!this.off) {
      this.spec.changed()
      this.refresh()
      return
    }
    const pts = this.spec.points()
    const at = pts.indexOf(this.off)
    pts.splice(at, 1)
    this.spec.changed()
    this.refresh()
    pts.splice(at, 0, this.off)
  }

  refresh(): void {
    const c = this.root
    const scale = window.devicePixelRatio || 1
    const w = Math.round(c.clientWidth * scale), h = Math.round(c.clientHeight * scale)
    if (!w || !h) return
    if (c.width !== w || c.height !== h) {
      c.width = w
      c.height = h
    }
    const g = c.getContext('2d')!
    g.setTransform(1, 0, 0, 1, 0, 0)
    g.fillStyle = '#1d1d1d'
    g.fillRect(0, 0, w, h)
    g.lineWidth = scale
    g.strokeStyle = '#333'
    g.beginPath()
    for (const t of [0.25, 0.75]) {
      g.moveTo(t * w, 0)
      g.lineTo(t * w, h)
      g.moveTo(0, t * h)
      g.lineTo(w, t * h)
    }
    g.stroke()
    // y = 0.5: no displacement.
    g.strokeStyle = '#5a5a5a'
    g.beginPath()
    g.moveTo(0, h / 2)
    g.lineTo(w, h / 2)
    g.stroke()
    g.strokeStyle = '#e8833a'
    g.lineWidth = 1.5 * scale
    g.beginPath()
    for (let px = 0; px <= w; px += 2) g.lineTo(px, (1 - this.spec.value(px / w)) * h)
    g.stroke()
    g.fillStyle = '#fff'
    for (const [x, y] of this.spec.points()) {
      g.beginPath()
      g.arc(Math.min(w - 4 * scale, Math.max(4 * scale, x * w)), Math.min(h - 4 * scale, Math.max(4 * scale, (1 - y) * h)), 3.5 * scale, 0, Math.PI * 2)
      g.fill()
    }
  }
}

const SECTIONS_KEY = 'prassitele.sections'

/** Sections and disclosures the user opened or closed, by title: true is closed. */
function savedSections(): Record<string, boolean> {
  try {
    return (JSON.parse(localStorage.getItem(SECTIONS_KEY) ?? '{}') as Record<string, boolean> | null) ?? {}
  } catch {
    return {}
  }
}

/** Opens and closes `root` from `head`, starting as the user left it last time. */
function collapsible(root: HTMLElement, head: HTMLElement, title: string, closed: boolean): void {
  root.classList.toggle('closed', savedSections()[title] ?? closed)
  head.addEventListener('click', () => {
    const saved = savedSections()
    saved[title] = root.classList.toggle('closed')
    try { localStorage.setItem(SECTIONS_KEY, JSON.stringify(saved)) } catch { /* not remembered */ }
  })
}

export function section(title: string, body: Node[], closed = false): HTMLElement {
  const head = el('h3', { textContent: title })
  const s = el('div', { className: 'section' }, [head, el('div', { className: 'body' }, body)])
  collapsible(s, head, title, closed)
  return s
}

/** Less used controls inside a section, behind a line that opens them. */
export function disclosure(title: string, body: Node[], closed = true): HTMLElement {
  const head = el('button', { className: 'btn link', textContent: title })
  const d = el('div', { className: 'disclosure' }, [head, el('div', { className: 'body' }, body)])
  collapsible(d, head, title, closed)
  return d
}

export function toggleButton(label: string, className: string, onClick: () => void): HTMLButtonElement {
  return el('button', { className, textContent: label, onclick: onClick })
}

let toastTimer = 0
export function toast(message: string): void {
  const t = document.getElementById('toast')!
  t.textContent = message
  t.classList.add('show')
  clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => t.classList.remove('show'), 1800)
}
