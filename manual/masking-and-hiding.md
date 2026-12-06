# Masking and hiding

## Mask

A masked area is protected: brushes and the gizmo leave it alone. It shows darker on the model.

| Do this | To |
|---|---|
| Cmd + drag on the model | Paint the mask |
| Cmd + Alt + drag on the model | Erase the mask |
| Cmd + click on the model | Blur the edge of the mask (each click blurs more) |
| Cmd + drag on the empty canvas | Mask inside a Rect or Lasso |
| Cmd + Alt + drag on the empty canvas | Unmask inside a Rect or Lasso |
| Cmd + click on the empty canvas | Invert the mask |

The **Rect / Lasso** button in the right column switches the selection shape. **Invert** and **Clear** do the same as the clicks above.

The Mask brush (B M P) paints the mask with the brush settings: size, falloff, alpha.

## Hide

Hiding sets part of a mesh aside: hidden faces are not drawn and no brush or gizmo reaches them. It uses the same Rect or Lasso as the mask, from anywhere on the canvas.

| Do this | To |
|---|---|
| Cmd + Shift + drag | Show only what is inside |
| Cmd + Shift + Alt + drag | Hide what is inside |
| Cmd + Shift + drag around nothing visible | Invert what is shown |
| Cmd + Shift + click | Show all |

While you drag, the selection is green when it keeps what is inside and red when it hides it. Hiding follows the levels and can be undone like a stroke.
