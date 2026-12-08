// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { BRUSHES } from './brushes'

/** A key on the keyboard, as shown on its keycap. */
export type Key = 'Cmd' | 'Alt' | 'Shift' | 'Space' | 'Enter' | 'Esc' | string

/** One shortcut: keys held or pressed, then an optional pointer gesture. */
export interface Shortcut {
  keys: Key[]
  /** What the pointer does, if anything: "drag on the model", "click on empty canvas". */
  gesture?: string
  action: string
}

export interface ShortcutGroup {
  title: string
  /** One line under the title: context that holds for every row. */
  note?: string
  rows: Shortcut[]
}

const k = (keys: Key[], action: string, gesture?: string): Shortcut => ({ keys, gesture, action })

/**
 * The single list of shortcuts: the Help window and the README table are both built from it
 * (tests/shortcuts.test.ts checks that the README is in step and that every key is handled).
 * Grouped by what you are doing, each key named once in the group where it acts.
 */
export const SHORTCUTS: ShortcutGroup[] = [
  {
    title: 'View',
    rows: [
      k([], 'Rotate', 'drag on empty canvas'),
      k([], 'Rotate', 'right or middle button drag'),
      k(['Shift'], 'Snap to the nearest axis', 'while rotating the view'),
      k(['Alt'], 'Pan', 'drag on empty canvas'),
      k(['Alt'], 'Zoom', 'released while panning'),
      k([], 'Zoom', 'scroll'),
      k(['F'], 'Frame the view'),
      k(['P'], 'Toggle perspective')
    ]
  },
  {
    title: 'Sculpt',
    rows: [
      k([], 'Sculpt with the current brush', 'drag on the model'),
      k(['Alt'], 'Invert Add / Subtract', 'during the stroke'),
      k(['Shift'], 'Smooth', 'during the stroke'),
      k(['Alt'], 'Move along the normal (right: out, left: in)', 'drag with the Move brush'),
      k(['X'], 'Toggle X symmetry'),
      k(['L'], 'Toggle Stabilizer')
    ]
  },
  {
    title: 'Brush',
    note: 'S, U, O: move the pointer, then click, press Enter or the same key to confirm, Esc to cancel.',
    rows: [
      k(['B'], 'Brush menu, then two letters (below)'),
      k(['S'], 'Size'),
      k(['U'], 'Intensity'),
      k(['O'], 'Falloff'),
      k(['Space'], 'Quick menu', 'held')
    ]
  },
  {
    title: 'Mask',
    note: 'Rect or Lasso: the Mask button on the left shelf switches between them.',
    rows: [
      k(['Cmd'], 'Paint the mask', 'drag on the model'),
      k(['Cmd', 'Alt'], 'Erase the mask', 'drag on the model'),
      k(['Cmd'], 'Blur the mask (each click blurs more)', 'click on the model'),
      k(['Cmd'], 'Mask inside a Rect / Lasso', 'drag on empty canvas'),
      k(['Cmd', 'Alt'], 'Unmask inside a Rect / Lasso', 'drag on empty canvas'),
      k(['Cmd'], 'Invert the mask', 'click on empty canvas')
    ]
  },
  {
    title: 'Hide',
    note: 'Same Rect or Lasso as the mask, from anywhere. Undo brings hidden parts back.',
    rows: [
      k(['Cmd', 'Shift'], 'Show only what is inside', 'drag'),
      k(['Cmd', 'Shift', 'Alt'], 'Hide what is inside', 'drag'),
      k(['Cmd', 'Shift'], 'Invert what is shown', 'drag around nothing visible'),
      k(['Cmd', 'Shift'], 'Show all', 'click')
    ]
  },
  {
    title: 'Gizmo',
    rows: [
      k(['Q'], 'Draw (no gizmo)'),
      k(['W'], 'Move'),
      k(['E'], 'Scale'),
      k(['R'], 'Rotate'),
      k([], 'Put the pivot there', 'click on a surface'),
      k(['Alt'], 'Move only the gizmo', 'drag a handle'),
      k(['Shift'], 'Rotate in 5° steps', 'while rotating with the gizmo')
    ]
  },
  {
    title: 'Meshes, levels and history',
    rows: [
      k(['Alt', 'Shift'], 'Make that mesh active', 'click on a mesh'),
      k(['Cmd', 'D'], 'Subdivide'),
      k(['D'], 'Next higher level'),
      k(['Shift', 'D'], 'Next lower level'),
      k(['Shift', 'F'], 'Toggle Wireframe'),
      k(['Cmd', 'Z'], 'Undo'),
      k(['Cmd', 'Shift', 'Z'], 'Redo'),
      k(['Esc'], 'Close a menu or this window')
    ]
  },
  {
    title: 'Reference image',
    note: 'The Reference button shows or hides it; with the lock on, Alt + drag moves the view instead.',
    rows: [
      k([], 'Set the reference', 'drop an image file on the canvas'),
      k(['Alt'], 'Move the image', 'drag while it is shown'),
      k(['Alt'], 'Scale the image', 'released while moving it')
    ]
  }
]

/** B, then the two letters: the brush codes, in the order of the brush menu. */
export const BRUSH_CODES: { code: string; name: string }[] = BRUSHES.map((b) => ({ code: b.code, name: b.name }))

const SYMBOLS: Record<string, string> = { Cmd: '⌘', Alt: '⌥', Shift: '⇧', Esc: 'esc', Enter: '↩', Space: 'space' }

/** The keycap label of a key: macOS symbols for the modifiers. */
export const keySymbol = (key: Key): string => SYMBOLS[key] ?? key

/** Plain-text form of a shortcut for the README: "Cmd + Alt + drag on the model". */
export function shortcutText(s: Shortcut): string {
  // A pointer action joins the keys with "+"; a state ("while rotating", "held") just follows them.
  const keys = s.keys.join(' + ')
  const pointer = !!s.gesture && /^(drag|click|right|scroll|drop)/.test(s.gesture)
  const text = !s.gesture ? keys : !keys ? s.gesture : `${keys}${pointer ? ' + ' : ' '}${s.gesture}`
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** The README section: one table per group, then the brush codes. */
export function shortcutsMarkdown(): string {
  const out: string[] = []
  for (const g of SHORTCUTS) {
    out.push(`### ${g.title}`, '')
    if (g.note) out.push(g.note, '')
    out.push('| Shortcut | Action |', '|---|---|')
    for (const s of g.rows) out.push(`| ${shortcutText(s)} | ${s.action} |`)
    out.push('')
  }
  out.push('### Brushes (B, then one or two letters)', '', '| Keys | Brush |', '|---|---|')
  for (const b of BRUSH_CODES) out.push(`| B ${b.code.split('').join(' ')} | ${b.name} |`)
  return out.join('\n')
}
