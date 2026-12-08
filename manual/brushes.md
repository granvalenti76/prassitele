# Brushes

The brushes are calibrated against real clay: a stroke should feel like what the same gesture does with a tool on a lump of clay.

| Keys | Brush | Use it for |
|---|---|---|
| B C B | Clay Build | Building up form in layers, the workhorse of the blockout |
| B C L | Clay | Softer build-up with a rounder edge |
| B C T | Clay Strips | Flat strips with a hard edge, for planes |
| B R | Rake | Raking the surface over into parallel grooves, as with a toothed tool (Groove depth, Tines) |
| B S T | Standard | Raising or carving a soft ridge |
| B M V | Move | Pulling and pushing large areas; Alt moves along the normal |
| B D S | DamStandard | Sharp creases and folds (Pinch, V Sharpness) |
| B H P | Polish | Flattening and sharpening planes |
| B N U | Nudge | Sliding the surface sideways under the stroke |
| B I N | Inflate | Swelling the surface along its normals (Relax) |
| B S M | Smooth | Relaxing bumps; also Shift with any brush |
| B M P | Mask | Painting the mask; also Cmd with any brush |

## Size, Intensity, Falloff

- **Size** (S) is the radius of the brush on the screen.
- **Intensity** (U) is how much each stroke moves the surface.
- **Falloff** (O) shapes the edge: negative values give a harder brush, positive a softer one.

Each brush keeps its own settings. The **Brush** panel shows the calibration of the current brush (depth, fill, clamp, shape and others, depending on the brush); **Reset Calibration** brings back the factory values.

## Stabilizer

The Stabilizer (L) smooths the path of the stroke: the brush follows the pointer at a distance (**Radius**), places a dab every **Spacing**, and rounds the path by **Smoothing**. Useful for long, clean lines.

## Alphas

An alpha gives the brush a shape or a texture. The **Alphas** panel starts from a preset (pores, skin, wrinkles, scales, cracks and more): adjust it with the live preview, name it with **+ New Alpha** and give it to any brush. It can be used:

- as a **stamp** that you size and turn by dragging,
- as separate **imprints** along the stroke,
- or as a continuous **stroke**.

## Surface Noise

**Surface Noise** adds a procedural texture to the whole active mesh. **Preview** shows it without touching the geometry, so you can change scale and strength freely; **Apply to Mesh** bakes it into the surface.
