# Prassitele

A digital sculpting app, and only that. Prassitele has no rendering, rigging or animation: it is not a Blender replacement. It does one thing, sculpting, with a strong focus on creative work.

![A bust sculpted in Prassitele](manual/img/bust.png)

## Two pillars

**64 million polygons, no lag, on an ordinary computer.** Sculpting runs on the GPU, so a mesh of up to 64 million polygons responds as you draw, without a workstation. It is tested on a MacBook with an M4 chip and 16 GB of memory.

**An MCP server for AI agents, built in.** Turn it on from the Agent menu and any agent that speaks the [Model Context Protocol](https://modelcontextprotocol.io) can work on the scene while you watch: Claude, OpenAI's agents, TurboCode, or a local model through LM Studio. The agent does not move the mouse; it calls tools with measurements in millimetres (views with a grid, sections, depth maps, primitives, remesh, handle-based deformation, real brush strokes). That makes complex jobs possible on request, such as rebuilding a mesh from another one point by point, mirrored, the way a sculptor uses a pointing machine. See [the agent server](manual/agents.md).

<p>
  <img src="manual/img/head.png" alt="A stylized head" width="49%">
  <img src="manual/img/blockout.png" alt="A head blockout" width="49%">
</p>

## Also

- **Brushes that feel like clay.** The brushes are calibrated against the strokes you get when working with real clay.
- **Familiar shortcuts.** Navigation and shortcuts match ZBrush's, so ZBrush users can start working right away (ZBrush is a trademark of its owner; Prassitele is independent and not affiliated with it).
- **Session recording.** Record a sculpting session and it is saved when you stop, as a PNG of the finished sculpture with the recording inside it, ready to load and replay.

The [manual](manual/README.md) explains each part of the app.

## Requirements

- A GPU with WebGPU support
- macOS: Apple Silicon recommended; this is where Prassitele is developed and tested
- Linux: runs from source (`npm run dev`), tried on Ubuntu; no ready-made package yet
- Windows: Prassitele is written in TypeScript on Electron and has no Mac-only code, so it should run from source too, but it has not been tried yet
- Node.js and npm to run from source

## Installing the app

> **No packaged release yet.** For now, run Prassitele from source: see [Running from source](#running-from-source) below.

Download the `.dmg` for your Mac from the Releases page (`arm64` for Apple Silicon, `x64` for Intel) and drag Prassitele into Applications.

The app is not signed with an Apple Developer ID, so the first time macOS refuses to open it. To allow it, either:

- open it once, then go to **System Settings > Privacy & Security** and click **Open Anyway** next to the message about Prassitele; or
- run this in Terminal:

  ```bash
  xattr -dr com.apple.quarantine /Applications/Prassitele.app
  ```

After that it opens normally.

## Running from source

```bash
npm install
node node_modules/electron/install.js   # only if npm blocked the Electron binary download
npm run dev
```

To build the app yourself:

```bash
npm run app       # dist/mac-<arch>/Prassitele.app, for this Mac
npm run release   # .dmg and .zip for Apple Silicon and Intel, in dist/
```

## Features

**Sculpting**
- GPU brushes: Clay Build, Clay, Clay Strips, Rake, Standard, Move, DamStandard, Polish, Nudge, Inflate, Smooth (Shift), Mask (Cmd)
- Stroke stabilizer (Radius, Spacing, Smoothing), pen pressure on size, X symmetry, undo and redo
- Mask by painting or with a Rect / Lasso, blur and invert it; hide parts of a mesh with the same Rect / Lasso
- Procedural alphas: start from a preset (pores, skin, wrinkles, scales, cracks and more), adjust it with a live preview, name it and give it to any brush: as a stamp you size and turn by dragging, as separate imprints or as a stroke
- Surface Noise per mesh: preview it without touching the geometry, then bake it with Apply to Mesh

**Meshes**
- Several meshes visible together, with thumbnails: new sphere from 1k to 2M quads, duplicate, mirror, rename, Merge Down, New Scene
- Catmull-Clark subdivision levels: the detail of higher levels follows edits made on lower ones
- Remesh into regular quads that follow the form, with Close and Blend to fuse merged parts into one surface
- Gizmo (W / E / R): move, scale and rotate the active mesh or only its unmasked part
- OBJ import and export

**Sessions**
- Record strokes, gizmo moves, masks, levels and undo
- Replay with pause, stop and a live count of the steps left
- From source, sessions are saved in `record/` in the project; a packaged app saves them in `Documents/Prassitele/record`

**Display**
- MatCap materials (Gray, Studio Clay, Clay Ball, Wax) and wireframe
- Reference image over the viewport: move, scale, opacity and lock
- HUD with fps, GPU sculpt and render time, and input latency

**Agents**
- MCP server inside the app (**Agent > Agent Server (MCP)**), on `127.0.0.1` only, with Stop and Undo always in view
- 31 tools: views with a millimetre grid, sections and depth maps, primitives, merge and remesh, soft moves and handle-based deformation, real brush strokes, scores against target outlines, checkpoints
- A stdio bridge (`scripts/mcp-stdio.mjs`) for clients that only start local commands; see [the agent server](manual/agents.md)

## Shortcuts

**Help > Shortcuts** in the app shows the same list, with a filter.

<!-- shortcuts:begin (generated from src/renderer/src/shortcuts.ts: npm run docs:shortcuts) -->

### View

| Shortcut | Action |
|---|---|
| Drag on empty canvas | Rotate |
| Right or middle button drag | Rotate |
| Shift while rotating the view | Snap to the nearest axis |
| Alt + drag on empty canvas | Pan |
| Alt released while panning | Zoom |
| Scroll | Zoom |
| F | Frame the view |
| P | Toggle perspective |

### Sculpt

| Shortcut | Action |
|---|---|
| Drag on the model | Sculpt with the current brush |
| Alt during the stroke | Invert Add / Subtract |
| Shift during the stroke | Smooth |
| Alt + drag with the Move brush | Move along the normal (right: out, left: in) |
| X | Toggle X symmetry |
| L | Toggle Stabilizer |

### Brush

S, U, O: move the pointer, then click, press Enter or the same key to confirm, Esc to cancel.

| Shortcut | Action |
|---|---|
| B | Brush menu, then two letters (below) |
| S | Size |
| U | Intensity |
| O | Falloff |
| Space held | Quick menu |

### Mask

Rect or Lasso: the Mask button on the left shelf switches between them.

| Shortcut | Action |
|---|---|
| Cmd + drag on the model | Paint the mask |
| Cmd + Alt + drag on the model | Erase the mask |
| Cmd + click on the model | Blur the mask (each click blurs more) |
| Cmd + drag on empty canvas | Mask inside a Rect / Lasso |
| Cmd + Alt + drag on empty canvas | Unmask inside a Rect / Lasso |
| Cmd + click on empty canvas | Invert the mask |

### Hide

Same Rect or Lasso as the mask, from anywhere. Undo brings hidden parts back.

| Shortcut | Action |
|---|---|
| Cmd + Shift + drag | Show only what is inside |
| Cmd + Shift + Alt + drag | Hide what is inside |
| Cmd + Shift + drag around nothing visible | Invert what is shown |
| Cmd + Shift + click | Show all |

### Gizmo

| Shortcut | Action |
|---|---|
| Q | Draw (no gizmo) |
| W | Move |
| E | Scale |
| R | Rotate |
| Click on a surface | Put the pivot there |
| Alt + drag a handle | Move only the gizmo |
| Shift while rotating with the gizmo | Rotate in 5° steps |

### Meshes, levels and history

| Shortcut | Action |
|---|---|
| Alt + Shift + click on a mesh | Make that mesh active |
| Cmd + D | Subdivide |
| D | Next higher level |
| Shift + D | Next lower level |
| Shift + F | Toggle Wireframe |
| Cmd + Z | Undo |
| Cmd + Shift + Z | Redo |
| Esc | Close a menu or this window |

### Reference image

The Reference button shows or hides it; with the lock on, Alt + drag moves the view instead.

| Shortcut | Action |
|---|---|
| Drop an image file on the canvas | Set the reference |
| Alt + drag while it is shown | Move the image |
| Alt released while moving it | Scale the image |

### Brushes (B, then one or two letters)

| Keys | Brush |
|---|---|
| B C B | Clay Build |
| B C L | Clay |
| B C T | Clay Strips |
| B R | Rake |
| B S T | Standard |
| B M V | Move |
| B D S | DamStandard |
| B H P | Polish |
| B N U | Nudge |
| B I N | Inflate |
| B S M | Smooth |
| B M P | Mask |

<!-- shortcuts:end -->

## License

Copyright (C) 2026 Luca T

Prassitele is free software, released under the [GNU General Public License v3.0 or later](LICENSE).
