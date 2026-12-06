# Getting started

## The window

![The Prassitele window with a new scene](img/window.png)

- **Top row**: the File, Scene, Session and Help menus.
- **Toolbar**: Draw / Move / Scale / Rotate (Q W E R), the current brush and the Stabilizer, Add / Subtract, then Falloff, Size and Intensity, and the Reference button.
- **Left shelf**: the brushes, one click each.
- **Viewport** in the middle, with a small HUD (fps, polygon count, GPU times, undo steps). **View > Show Stats** turns it on or off.
- **Right column**: view buttons (Frame, Move, Zoom, Rotate, perspective, symmetry), the mask buttons, the MatCap materials, then the panels: Meshes, Geometry, Remesh, Surface Noise, Alphas, Brush and Gizmo.

A new scene starts with one sphere of about 1,000 quads: enough for the large forms. Add polygons with Subdivide (Cmd+D) as the forms get smaller.

## Moving around

| Do this | To |
|---|---|
| Drag on the empty canvas, or drag with the right or middle button | Rotate |
| Hold Shift while rotating | Snap to the nearest axis |
| Alt + drag on the empty canvas | Pan |
| Release Alt while panning | Zoom |
| Scroll | Zoom |
| F | Frame the model |
| P | Perspective on or off |

The view buttons in the right column do the same with a drag, for a pen or a trackpad.

## The first strokes

1. Pick a brush on the left shelf, or press **B** and its two letters (B C B for Clay Build).
2. Drag on the model. **Alt** during the stroke inverts Add and Subtract, **Shift** smooths.
3. Change the brush with **S** (Size), **U** (Intensity) and **O** (Falloff): press the key, move the pointer, then click, press Enter or the same key again. Esc cancels.
4. **X** turns X symmetry on or off, **L** the Stabilizer.
5. **Cmd+Z** undoes, **Cmd+Shift+Z** redoes.

Hold **Space** for a quick menu with the brushes and their settings under the pointer.

Pen pressure changes the size of the stroke. How much is set per brush (Size Pressure, in the Stroke · Stabilizer panel).

## Saving your work

**File > Export OBJ…** writes all the visible meshes at their active level. **Export Active…** writes only the active mesh. **Import OBJ…** brings in one mesh per object in the file.

Recorded sessions are saved on their own, see [Recorded sessions](sessions.md).
