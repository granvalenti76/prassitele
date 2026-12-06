# Meshes and levels

## Several meshes

A scene can hold several meshes, all visible at once. Only the **active** mesh is sculpted; **Alt+Shift+click** on a mesh in the viewport makes it active, or click it in the **Meshes** panel. Double-click a name to rename it.

| Button | Does |
|---|---|
| + Sphere | A new sphere, from 1k to 2M quads |
| Duplicate | A copy of the active mesh |
| Mirror | A copy mirrored across the center (x = 0), as a new mesh |
| Merge Down | Joins the active mesh with the one below it; Remesh afterwards to fuse them |
| Delete | Deletes the active mesh |

**Scene > New Scene** starts over from a single sphere.

## Subdivision levels

**Subdivide** (Cmd+D) adds a level with four times the polygons, smoothed with Catmull-Clark. **D** goes to the next higher level, **Shift+D** to the next lower one. Work the large forms on a low level and the details on a high one: an edit on a lower level carries the detail of the higher levels with it.

**Delete Higher Levels** drops the levels above the active one.

## Remesh

**Remesh** rebuilds the active mesh as even quads that follow the form, from the active level. The levels are lost. Set the number of quads with **Quad (k)**.

Under **Close and Blend**:

- **Close (mm)** fills gaps and holes narrower than about twice this distance before the new surface is built, so parts that nearly touch become one.
- **Blend (mm)** rounds the creases where parts meet.

Use them after Merge Down, to fuse separate parts into one surface. Start small (a few millimetres): large values melt the details.

## Gizmo

Press **W** (move), **E** (scale) or **R** (rotate) to show the gizmo on the active mesh, **Q** to go back to drawing.

- Click on a surface to put the pivot there.
- Alt + drag a handle moves only the gizmo, not the mesh.
- Shift while rotating turns in 5° steps.
- With a mask, the gizmo moves only the unmasked part.

## OBJ files

**File > Import OBJ…** reads one mesh per object. **Export OBJ…** writes all visible meshes, each at its active level; **Export Active…** only the active one.

## Display

The MatCap swatches in the right column switch the material: Gray, Studio Clay, Clay Ball and Wax. **Shift+F** shows the wireframe. **Scene > Background** chooses a vignetted (Studio) or a flat (Neutral) backdrop.
