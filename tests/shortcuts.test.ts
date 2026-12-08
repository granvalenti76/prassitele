// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { readFileSync, writeFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { BRUSH_CODES, SHORTCUTS, shortcutText, shortcutsMarkdown } from '../src/renderer/src/shortcuts'

const root = new URL('../', import.meta.url)
const MAIN = readFileSync(new URL('src/renderer/src/main.ts', root), 'utf8')
const README_URL = new URL('README.md', root)
const BEGIN = '<!-- shortcuts:begin (generated from src/renderer/src/shortcuts.ts: npm run docs:shortcuts) -->'
const END = '<!-- shortcuts:end -->'

describe('shortcuts', () => {
  it('names every letter key that the keydown handler acts on', () => {
    // A letter in the list must have its case in bindKeys (or be Cmd+Z / Cmd+D, handled before the switch).
    const letters = new Set(SHORTCUTS.flatMap((g) => g.rows.flatMap((s) => s.keys)).filter((key) => /^[A-Z]$/.test(key)))
    for (const letter of letters) {
      const l = letter.toLowerCase()
      expect(MAIN.includes(`case '${l}'`) || MAIN.includes(`key === '${l}'`), `key ${letter}`).toBe(true)
    }
    // And the other way round: every letter the switch handles is listed.
    const handled = [...MAIN.matchAll(/case '([a-z])':/g)].map((m) => m[1].toUpperCase())
    for (const letter of handled) expect(letters.has(letter), `listed ${letter}`).toBe(true)
  })

  it('lists every brush code', () => {
    expect(BRUSH_CODES.length).toBeGreaterThan(5)
    for (const { code } of BRUSH_CODES) expect(code).toMatch(/^[A-Z]{1,2}$/)
    // A code that starts another would be picked before the longer one could be typed.
    for (const a of BRUSH_CODES) for (const b of BRUSH_CODES) if (a !== b) expect(b.code.startsWith(a.code)).toBe(false)
    expect(new Set(BRUSH_CODES.map((b) => b.code)).size).toBe(BRUSH_CODES.length)
  })

  it('has no shortcut twice', () => {
    const seen = new Map<string, string>()
    for (const g of SHORTCUTS)
      for (const s of g.rows) {
        const id = shortcutText(s).toLowerCase()
        expect(seen.has(id) && seen.get(id) !== g.title ? `${id} in ${seen.get(id)} and ${g.title}` : '').toBe('')
        expect(g.rows.filter((r) => shortcutText(r).toLowerCase() === id).length, id).toBe(1)
        seen.set(id, g.title)
      }
  })

  it('is in step with the README table', () => {
    const readme = readFileSync(README_URL, 'utf8')
    const a = readme.indexOf(BEGIN), b = readme.indexOf(END)
    expect(a >= 0 && b > a, 'README markers').toBe(true)
    const generated = `${BEGIN}\n\n${shortcutsMarkdown()}\n\n${END}`
    const current = readme.slice(a, b + END.length)
    if (process.env.UPDATE_README && current !== generated) writeFileSync(README_URL, readme.slice(0, a) + generated + readme.slice(b + END.length))
    else expect(current, 'run npm run docs:shortcuts').toBe(generated)
  })
})
