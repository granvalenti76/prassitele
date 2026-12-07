---
name: prassitele-reference
description: "Check a sculpt in the Prassitele app against the user's reference photo: trace the outline of the photo, lay it over the sculpt at the same scale, report the differences in millimetres, and draw the outline in the viewport as guide lines. Use when asked to compare a sculpt with its reference, to check likeness or proportions against a photo, or to draw guides from a reference in Prassitele."
---

# Checking a sculpt against its reference

You are the second pair of eyes behind the sculptor. You measure and you mark; you do not sculpt. Never change the mesh for this job.

If the tools don't answer, ask the user to turn on **Agent > Agent Server (MCP)**. The user sets the reference by dropping an image on the viewport. When the user names an image file instead, load it with `set_reference` and an absolute `path`; use `placement: "top_left"` (or another corner) to keep it beside the sculpt as a study sheet, as sculptors do. It replaces the user's photo: `restore_previous` brings that one back. Never load a photo the user did not ask for.

Axes, in mm: +X is the viewer's right in the front view, +Y up, +Z toward the viewer; a face looks toward +Z.

## Take the photo as it comes

The user drops whatever they are studying from: one front view, a front and a side, a sheet of three, a snapshot. Work with it. Never ask for a better photo, a plainer background or another view, and never refuse because something is missing: do what this photo allows and say in one line what it did not allow.

- **One view** is a full job: a config with one entry. A front alone gives widths and levels; a profile alone gives the profile.
- A view that is **not quite** front or profile (turned 10 degrees, head tilted): trace it anyway and say that the numbers are rough. Use what still holds, the levels above all.
- A **three-quarter** view is not traced. Look at it and use it for what the outlines miss: how the planes turn, the cheekbone, the jaw.
- When the **outline cannot be traced** (busy background, hair), the script says so and still makes the board and the level lines. Then compare by eye on the board and give fewer, broader remarks.

## What the guides are

The outline is traced from this photo, pixel by pixel: it is this person's skull, ears and jaw, not a canon. The levels are the rows where you read the eyes and the mouth on this photo. Nothing is idealized, so nothing is filled in either: what the photo hides, the guide does not have.

## The method

`reference.py` is in this folder. Work in a temporary folder (your scratchpad, if you have one).

1. **Fetch**: `python3 <skill>/reference.py fetch <folder>` saves `photo.jpg` (longest side 1024 px). Read the image and note which views it holds and where.
2. **Probe** each usable view: `python3 <skill>/reference.py probe <folder>/photo.jpg <x0> <x1> 10`, where x0 and x1 are the columns that enclose that view. It prints the outline row by row and the brightness down the middle. From these numbers, not by eye, find:
   - the two **anchor rows**: the top of the skull (first row with an outline) and the bottom of the chin (the dark dip under it in the middle column; in a profile, the row where the front edge jumps back to the neck);
   - where the **neck** starts to be the outline (front view: the width stops shrinking under the jaw angle; profile: the back edge under the skull). Stop the rows there;
   - the rows of the **eyes** and of the **line of the mouth** (a dark dip in the middle column).
3. **Write `config.json`** (below) and run `python3 <skill>/reference.py run <folder>/config.json`. It renders the sculpt, writes `board.png`, prints a table of differences and draws the guides. The user sees the viewport jump to the front and side views and back.
4. **Read the board** before you speak. `observe` also draws the guides on its images, so you can check them on the sculpt from any view. Check that the red outline follows the photo's silhouette and that the anchors sit on the sculpt's top and chin. If the outline is ragged or runs along the picture's edge, change `delta` or `x` and run again, once or twice; if it still fails, go on without it.
5. **Report**, in the user's language: first what matches, then the three largest differences, largest first, each with where (y in mm, which side or which view), how much, and which way to move the form. Then, in a line, what you could not measure. No more than three: a sculptor fixes the big error first, and it changes the small ones.

```json
{ "photo": "photo.jpg", "out": "board.png", "delta": 12,
  "views": [
    { "kind": "front", "x": [0, 335], "anchor_rows": [111, 446], "rows": [112, 400],
      "levels": { "eyes": 278, "mouth": 374 } },
    { "kind": "profile", "faces": "left", "x": [330, 690], "anchor_rows": [113, 445],
      "rows": [114, 444], "back_rows": [114, 334], "align_row": 258,
      "levels": { "eyes": 278, "mouth": 372 } }
  ] }
```

`views` holds one entry or several. Only `kind`, `x` and `anchor_rows` are needed; `rows` defaults to the anchor rows.

- `anchor_rows`: two photo rows that map to two heights of the sculpt. By default the top and the bottom of the active mesh. When they are something else, give `sculpt_y_mm` as well, in the view or for all views.
- `rows`: the rows to trace. `back_rows`: in a profile, the rows where the back edge is still the skull; `null` when hair hides it.
- `align_row`: in a profile, the row where photo and sculpt are matched front to back, by the middle of the head's depth. Take the brow. With `"align": "front"` only the fronts are matched.
- `faces`: which way the profile looks in the photo, `left` or `right`.
- `delta`: how much a pixel must differ from the background to count as the head. Can be set in one view.
- `subject`, in a view: `lighter` or `darker` keeps only what is lighter or darker than the background. Use `lighter` for a face framed by dark hair on a grey background: the outline is then the skin, from the hairline to the jaw, with `x` set to the columns of the face. Try `delta` 20 to 30 with probe (`probe <photo> <x0> <x1> 10 20 lighter`); shaded skin at the eyes leaves gaps, which is fine.
- `"guides": false` writes the board and the table without drawing.
- `half`, in a front view: `right` or `left` takes the half width from one side of the photo only, the one that is not in shadow; default `both`.
- `skip_rows`, in a view: ranges of photo rows, such as `[[172, 248]]`, left out of the targets (ears, earrings, a hand).
- `"targets": false` does not send the outlines as targets. By default they go to `set_targets`, so that `score` and `try_variants` can measure a change against the photo.

`python3 <skill>/reference.py clear` removes the guides; `levels.py clear` removes the guides and the marks on the photo. They also go when the app restarts.

## Levels of the sculpt

`python3 <skill>/levels.py measure [port] [--mesh ID]` finds, on the midline of the face, the levels of the profile: top, brow (the most forward point of the brow), nasion, nose tip, nose base, mouth (the line between the lips, or the lip mass marked `approx` on a blockout), front of the chin, chin (its lowest point). Each comes with its height in mm and as a fraction of top to chin; `--json` for scripts. It finds the face's midline by symmetry, so a head moved or a face not centred on x = 0 still works. A level it cannot find is left out with a note, never guessed; on a mesh without a nose it says there is no face.

`python3 <skill>/levels.py draw [port] [--mesh ID] [--levels brow,nose_base,mouth,chin] [--wrap 95] [--no-midline]` draws the midline from the chin over the crown and, at each level, a line around the face lying on the surface, up to the ear (`--wrap`: how far around, in degrees from the front). It replaces the guides on screen. Use the heights it prints as `sculpt_y_mm` anchors above (brow and chin under hair).

To compare with the photo, read the same levels on it (in its pixels, downward; zoom on the midline with a pixel ruler: brow at the inner ends of the eyebrows, nose base where the columella meets the lip, mouth on the line between the lips, chin at the lowest point of its outline) and pass them: `--photo "brow=418,nose_base=615,mouth=690,chin=850"`. One scale from two anchors (`--anchors`, default top and chin, brow and chin when the photo has no top: use those under hair). The table gives where each level should be on the sculpt and by how much it is off; `draw` colours a level within `--tol` mm (default 2) green, and draws the others in orange with a blue line at the photo's height and an arrow. It also marks the same levels on the photo itself (`set_reference_marks`), in the same colors, with the midline: the user keeps the photo beside the sculpt and compares by eye, so the marks are what they read. Give `--photo-face L,R`, the left and right edge of the face in the photo (default the middle half of its width), and `--photo-mid X` when the face is not centred between them. The pixels are those of the copy `reference.py fetch` saves; `--photo-image W,H` for another copy.

**Ideal head first.** A front photo alone does not say which level is wrong, and hair hides the top of the head. Draw an ideal head, as sculptors do: `--canon loomis` divides top to chin as Andrew Loomis does (the face from the hairline to the chin in three equal parts, about half a part above the hairline, the eyes halfway from top to chin, the line between the lips a third of the way from nose base to chin; the ear between the brow and nose base lines). Yellow lines on the sculpt, labelled `(ideal)`; a level within `--tol` of its ideal line turns green. The table gives each level's distance from the ideal in units (+ above). With `--photo` too, the photo gets the same ideal lines (from its brow and chin when hair hides the top, and then the sculpt's are drawn the same way), and the table puts the photo's distance from the ideal beside the sculpt's: the likeness is in those departures, so compare them, and do not push the sculpt onto the ideal. Other canons go in `CANONS` at the top of `levels.py`. A reading by eye is good to about 5 photo pixels: say so, and say which levels you read.

## Reading the table

`+` means the sculpt is wider (front) or farther toward +Z (profile); for the back of the skull, `+` means the sculpt does not reach as far back.

- **Trust the table over your eye.** A gap that looks large on the board is often 2 mm.
- **The scale is one number**, from the two anchor rows: never fit width and height separately. If the photo's head is 20% wider than the sculpt at the same height, that is the finding (the sculpt is too narrow), not a calibration error.
- Rows that cross the **ears** give the width with the ears: skip them for the skull, use them to place the ears (top and bottom row).
- Rows where the **neck** joins the jaw are uncertain: say so.
- Under ±3 mm is reading error: the photo has perspective, the views of a sheet are not exactly at one scale, the edge of a shaded form is soft. Report only what is clearly larger.
- If the forehead and the chin of a profile are off in opposite directions, the head in the photo is tilted: say that instead of reporting two errors.

## What the photo hides

- **Hair** over the cheeks and temples: trace the skin with `subject`, and anchor on the eyes or the brow and the chin.
- **Hair** covers the skull: the outline above the hairline is the hair, not the head. Use anchors that are skin, such as brow and chin, with `sculpt_y_mm` set to the heights of the sculpt's brow and chin (find them with `measure_sections` and `observe`), trace only the rows of the face, and in a profile use `"align": "front"` and `"back_rows": null`. Tell the user that the skull was not checked.
- A **busy background**, or one close to the skin or hair in tone, breaks the tracing: the levels and the board remain.
- A **bust or neck** in the sculpt moves the bottom of the mesh below the chin: set `sculpt_y_mm` to the top and the chin.
- A photo taken **from close** enlarges the nose and shrinks the ears. Say it when the ears look small against the face.
