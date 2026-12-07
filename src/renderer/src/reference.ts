// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Reference image laid over the viewport: a plain <img> fixed to the screen, not part of the scene
 * (it is not rendered or exported; agents read it with get_reference). Position and size are in viewport
 * heights, like the camera's projection, so it keeps its place against the model when the window resizes.
 */

/** A corner of the viewport the image can sit in, small, as a study sheet beside the model. */
export type ReferenceCorner = 'top_left' | 'top_right' | 'bottom_left' | 'bottom_right'

/** Image height in a corner, in viewport heights, and its widest, in viewport widths. */
const CORNER_HEIGHT = 0.4
const CORNER_MAX_WIDTH = 0.45

/** A line (or, with one point, a dot) an agent drew on the image, in the image's own pixels. */
export interface ReferenceMark {
  points: [number, number][]
  color: string
  label: string
}

/** Where the image sits on the screen, in CSS px from the viewport's top left corner. */
export interface ReferenceRect {
  left: number
  top: number
  width: number
  height: number
}

/** What the image was before it was replaced or removed. */
interface Snapshot {
  src: string
  x: number
  y: number
  scale: number
  corner: ReferenceCorner | null
  opacity: number
  shown: boolean
  marks: ReferenceMark[]
}

export class Reference {
  readonly img = document.createElement('img')
  /** Image center, from the viewport center, in viewport heights. */
  x = 0
  y = 0
  /** Image height, in viewport heights. */
  scale = 0.8
  opacity = 0.5
  /** Shown, and then Alt+drag moves it and releasing Alt while dragging scales it. Hidden, it keeps its place and size. */
  shown = false
  /** Locked, Alt+drag navigates the camera as usual and the image stays where it is on the screen. */
  locked = false
  loaded = false
  /** Pinned to a corner: x, y and scale follow the viewport size until the user moves or scales the image. */
  corner: ReferenceCorner | null = null
  /** Lines an agent drew on this image (set_reference_marks); they go with it when it is replaced or removed. */
  marks: ReferenceMark[] = []
  /** The image replaced or removed last, for restorePrevious. */
  private previous: Snapshot | null = null

  constructor(private readonly viewport: HTMLElement, before: Element) {
    this.img.id = 'reference'
    this.img.draggable = false
    this.img.hidden = true
    viewport.insertBefore(this.img, before)
    new ResizeObserver(() => this.layout()).observe(viewport)
  }

  /** Shows the image centered, at 80% of the viewport height. Rejects when the file is not an image the browser reads. */
  async load(file: Blob): Promise<void> {
    await this.replace(file)
    this.center()
  }

  /**
   * Shows the image in place of the current one, keeping the current place (centered when there was none).
   * The image before is kept for restorePrevious. Rejects, changing nothing, when the browser cannot read it.
   */
  async replace(file: Blob): Promise<void> {
    const url = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(reader.result as string)
      reader.onerror = () => reject(reader.error)
      reader.readAsDataURL(file)
    })
    const probe = new Image()
    probe.src = url
    await probe.decode()
    const had = this.loaded
    this.previous = this.snapshot() ?? this.previous
    this.img.src = url
    await this.img.decode()
    this.loaded = true
    this.shown = true
    this.marks = []
    if (!had) this.center()
    else this.layout()
  }

  /** Removes the image; restorePrevious brings it back. */
  clear(): void {
    if (!this.loaded) return
    this.previous = this.snapshot()
    this.img.removeAttribute('src')
    this.loaded = false
    this.shown = false
    this.corner = null
    this.marks = []
    this.layout()
  }

  /** Swaps the current image with the one replaced or removed last. False when there is none. */
  async restorePrevious(): Promise<boolean> {
    const back = this.previous
    if (!back) return false
    this.previous = this.snapshot()
    this.img.src = back.src
    await this.img.decode()
    Object.assign(this, { x: back.x, y: back.y, scale: back.scale, corner: back.corner, opacity: back.opacity, shown: back.shown, marks: back.marks })
    this.loaded = true
    this.layout()
    return true
  }

  /** Centered, at 80% of the viewport height, as a dropped image. */
  center(): void {
    this.corner = null
    this.x = 0
    this.y = 0
    this.scale = 0.8
    this.layout()
  }

  /** Small and flush to a corner; it stays there when the viewport resizes. */
  pin(corner: ReferenceCorner): void {
    this.corner = corner
    this.layout()
  }

  /** Moves the image by a pointer delta in CSS px. */
  moveBy(dx: number, dy: number): void {
    const h = this.viewport.clientHeight || 1
    this.corner = null
    this.x += dx / h
    this.y += dy / h
    this.layout()
  }

  /** Scales the image about its center. */
  scaleBy(factor: number): void {
    this.corner = null
    this.scale = Math.min(8, Math.max(0.05, this.scale * factor))
    this.layout()
  }

  layout(): void {
    const { img } = this
    img.hidden = !this.loaded || !this.shown || this.opacity <= 0
    if (img.hidden) return
    const w = this.viewport.clientWidth, h = this.viewport.clientHeight
    if (this.corner && h > 0) this.fitCorner(this.corner, w, h, img.naturalWidth / (img.naturalHeight || 1))
    const r = this.rect()
    img.style.height = `${r.height}px`
    img.style.width = `${r.width}px`
    img.style.left = `${r.left}px`
    img.style.top = `${r.top}px`
    img.style.opacity = String(this.opacity)
  }

  /** Where the image sits on the screen now, shown or not. */
  rect(): ReferenceRect {
    const w = this.viewport.clientWidth, h = this.viewport.clientHeight
    const height = this.scale * h
    const width = height * (this.img.naturalWidth / (this.img.naturalHeight || 1))
    return { left: w / 2 + this.x * h - width / 2, top: h / 2 + this.y * h - height / 2, width, height }
  }

  /** Sets x, y and scale so the image sits flush to the corner, so get_reference reads where it is. */
  private fitCorner(corner: ReferenceCorner, w: number, h: number, aspect: number): void {
    const ih = Math.min(CORNER_HEIGHT * h, (CORNER_MAX_WIDTH * w) / aspect)
    const iw = ih * aspect
    const left = corner.endsWith('left') ? 0 : w - iw
    const top = corner.startsWith('top') ? 0 : h - ih
    this.scale = ih / h
    this.x = (left + iw / 2 - w / 2) / h
    this.y = (top + ih / 2 - h / 2) / h
  }

  private snapshot(): Snapshot | null {
    if (!this.loaded) return null
    const { x, y, scale, corner, opacity, shown, marks } = this
    return { src: this.img.src, x, y, scale, corner, opacity, shown, marks }
  }
}
