// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * The tools an LLM agent can call, as plain JSON Schema: served over MCP by the main process and
 * usable as they are for direct function calling. The renderer implements them (renderer/src/agent.ts).
 */

export type AgentContent = { type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string }

export type AgentResult = {
  content: AgentContent[]
  isError?: boolean
}

/** Colors of the guide lines an agent draws over the viewport. */
export const GUIDE_COLORS = { red: '#ff5046', orange: '#ffaa3c', yellow: '#ffe14d', green: '#6fdc7a', blue: '#5ac8ff', white: '#f0f0f0' } as const
export type GuideColor = keyof typeof GUIDE_COLORS

export interface AgentToolDef {
  name: string
  description: string
  inputSchema: { type: 'object'; properties: Record<string, unknown>; required?: string[]; additionalProperties: false }
}

/** Fixed scale of the agent interface: the default sphere (radius 1) is 200 mm across, about a head. */
export const MM_PER_UNIT = 100

export const AGENT_VIEWS = ['front', 'back', 'left', 'right', 'top', 'bottom', 'three_quarter'] as const
export type AgentView = (typeof AGENT_VIEWS)[number]

/** The brushes an agent can stroke with. Move is left out: move_region does its job. */
export const AGENT_BRUSHES = ['Clay Build', 'Clay', 'Clay Strips', 'Rake', 'Standard', 'Inflate', 'Nudge', 'DamStandard', 'Polish', 'Smooth', 'Mask'] as const

/** Where set_reference puts the photo on the screen: default keeps the current place. */
export const REFERENCE_PLACEMENTS = ['default', 'center', 'top_left', 'top_right', 'bottom_left', 'bottom_right'] as const
export type ReferencePlacement = (typeof REFERENCE_PLACEMENTS)[number]

/** Largest image file set_reference reads. */
export const REFERENCE_MAX_BYTES = 20 * 1024 * 1024

/** Which meshes rays may meet, for surface_at and depth_map. */
const MESHES_FILTER = {
  type: 'array',
  minItems: 1,
  items: { type: 'integer' },
  description: 'Only these meshes (ids from get_scene), visible or not: anything else in the way is ignored. Default: every visible mesh.'
}

const vec3 = (description: string): Record<string, unknown> => ({
  type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3, description
})
const NO_ARGS: AgentToolDef['inputSchema'] = { type: 'object', properties: {}, additionalProperties: false }
const SYMMETRIC = { type: 'boolean', description: 'Also applies the mirrored change across the plane x = 0. Default: true.' }

export const AGENT_TOOLS: AgentToolDef[] = [
  // ---------------------------------------------------------------- perception
  {
    name: 'get_scene',
    description:
      'Reads the scene as text: axes and units, the meshes with their levels, polygon counts and bounding boxes, the checkpoints, the undo steps left, the brush the user has selected. Call it first. It does not change anything.',
    inputSchema: NO_ARGS
  },
  {
    name: 'observe',
    description:
      'Renders orthographic views of the scene with a millimetre grid drawn on them, and returns each image with its scale and axes. All visible meshes are drawn. Masked areas look darker. The guides of set_guides are drawn on top, in their colors, never hidden by the sculpt. The user sees the viewport jump to each view and back. It does not change the sculpt.',
    inputSchema: {
      type: 'object',
      properties: {
        views: {
          type: 'array',
          items: { type: 'string', enum: AGENT_VIEWS },
          minItems: 1,
          maxItems: 4,
          description: 'Default: front, right, three_quarter, top. Where the camera sits: front +Z, back -Z, left -X, right +X, top +Y, bottom -Y, three_quarter +X+Z at eye level.'
        },
        size: { type: 'integer', minimum: 256, maximum: 1024, description: 'Image side in pixels. Default 512.' },
        center_mm: vec3('Point at the center of the images. Default: the center of all visible meshes.'),
        extent_mm: { type: 'number', exclusiveMinimum: 0, description: 'Width and height of the area shown, in mm: smaller zooms in. Default: all visible meshes with a margin.' },
        guides: { type: 'boolean', description: 'Draws the guides of set_guides on the images. Default: true.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'get_reference',
    description:
      'Shows the reference photo the user laid over the viewport, and the sculpt as the user sees it right now, from their camera. Returns the photo; then three images of the same square of the viewport, pixel for pixel: the sculpt alone, the photo alone where the user placed it, and the two overlaid. The text gives the camera (orthographic or not, its yaw and pitch, millimetres per pixel at the sculpt) and where the photo sits. Use it to compare proportions, levels, angles and outlines of the sculpt against the photo. The comparison is only meaningful when the user has aligned photo and sculpt. It moves nothing and changes nothing. Fails when the user has not dropped a reference image on the viewport.',
    inputSchema: {
      type: 'object',
      properties: {
        size: { type: 'integer', minimum: 256, maximum: 1024, description: 'Image side in pixels. Default 768.' },
        images: {
          type: 'array',
          items: { type: 'string', enum: ['photo', 'sculpt', 'placed', 'overlay'] },
          minItems: 1,
          description: 'Which images to return. Default: all four.'
        }
      },
      additionalProperties: false
    }
  },
  {
    name: 'set_reference',
    description:
      'Sets, places or removes the reference photo laid over the viewport, as when the user drops an image file on it. With path, loads that image in place of the current one (the one before is kept: restore_previous brings it back). placement puts it on the screen: a corner (top_left, top_right, bottom_left, bottom_right) shows it small and flush to that corner, as a study sheet beside the sculpt, and it stays there when the window is resized; center shows it large over the sculpt, as a drop does; default keeps the place of the current photo (center when there is none). The photo is only a picture over the viewport: it is not part of the sculpt, not seen by observe, and the user can move, hide or lock it. Returns the photo size and where it sits, as get_reference does.',
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'Absolute path of a PNG, JPEG or WebP file on this computer, at most 20 MB. Leave it out to keep the current image.' },
        placement: { type: 'string', enum: REFERENCE_PLACEMENTS, description: 'Where the photo sits on the screen. Default: default.' },
        opacity: { type: 'number', minimum: 0, maximum: 1, description: 'Default: unchanged (0.5 for the first photo).' },
        shown: { type: 'boolean', description: 'Shows or hides the photo, which keeps its place. Default: true when an image is loaded, else unchanged.' },
        locked: { type: 'boolean', description: "Locked, the user's Alt+drag navigates the sculpt and the photo stays put on the screen. Default: unchanged." },
        restore_previous: { type: 'boolean', description: 'Swaps back the photo replaced or removed last, with its place. Not with path.' },
        clear: { type: 'boolean', description: 'Removes the photo (restore_previous brings it back). Nothing else may be given.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'set_reference_marks',
    description:
      'Draws lines and dots on the reference photo, in its own pixels, so they stay on it when the user moves or scales it: the levels of a face (brow, nose base, mouth, chin) marked on the photo with the same names and colors as the guide lines of set_guides on the sculpt, so the sculptor compares the two by eye with the photo beside the sculpt. Each call replaces all the marks; an empty list removes them. They go when the photo is replaced or removed, the Guides button hides them with the guides, and get_reference draws them on its photo images.',
    inputSchema: {
      type: 'object',
      properties: {
        marks: {
          type: 'array',
          maxItems: 60,
          items: {
            type: 'object',
            properties: {
              points_px: { type: 'array', minItems: 1, maxItems: 500, items: { type: 'array', items: { type: 'number' }, minItems: 2, maxItems: 2 }, description: 'A polyline of [x, y] in photo pixels, from the top left corner, y downward; one point draws a dot.' },
              color: { type: 'string', enum: Object.keys(GUIDE_COLORS), description: 'Default: red.' },
              label: { type: 'string', maxLength: 40, description: 'Short text drawn at the first point.' }
            },
            required: ['points_px'],
            additionalProperties: false
          }
        },
        image_px: { type: 'array', items: { type: 'number', exclusiveMinimum: 0 }, minItems: 2, maxItems: 2, description: 'Width and height of the copy of the photo the points were measured on (such as the photo image of get_reference). Default: the photo\'s own size.' }
      },
      required: ['marks'],
      additionalProperties: false
    }
  },
  {
    name: 'set_guides',
    description:
      'Draws guide lines over the viewport for the user: polylines through points in millimetres, fixed to the scene, so they stay on the model while the user turns the view. Use them to show the sculptor where forms go: the level lines of an ideal head across the face, the midline, a dot where a level meets the midline, the outline of the photo traced in the plane z = 0 (seen from the front) or x = 0 (seen from the side), an arrow from where a form is to where it should be. Each call replaces all the guides; an empty list removes them. They draw themselves in on screen, dots first, then the lines in the order given. Guides are not part of the sculpt: they are not exported, not seen by observe, and the user can hide them with the Guides button.',
    inputSchema: {
      type: 'object',
      properties: {
        guides: {
          type: 'array',
          maxItems: 60,
          items: {
            type: 'object',
            properties: {
              points_mm: { type: 'array', minItems: 1, maxItems: 2000, items: vec3('A point [x, y, z] in mm.'), description: 'The polyline, in order; one point draws a dot.' },
              color: { type: 'string', enum: Object.keys(GUIDE_COLORS), description: 'Default: red.' },
              label: { type: 'string', maxLength: 40, description: 'Short text drawn at the first point.' },
              label_at_end: { type: 'boolean', description: 'Draws the label at the last point instead, where the line ends growing. Default: false.' },
              closed: { type: 'boolean', description: 'Joins the last point to the first. Default: false.' },
              arrow: { type: 'boolean', description: 'Draws an arrowhead at the last point. Default: false.' }
            },
            required: ['points_mm'],
            additionalProperties: false
          }
        }
      },
      required: ['guides'],
      additionalProperties: false
    }
  },
  {
    name: 'measure_sections',
    description:
      'Cuts the active mesh with parallel planes and returns numbers for each cut: the extent along the two other axes, the outer surface on the midline (x = 0), how far the cut is from being centered on x = 0, and the corners of its outline: where the surface turns from one plane to the next, with how sharply and which way it faces on each side. Corners are what make a head read as built by a sculptor: the break from the front of the face to its side, the brow, the orbits, the cheekbone, the jaw border. Cut with axis y to find the front-to-side break, with axis x (at x = 0, 10, 20, ...) to find the brow, the orbits and the jaw border. Use it to measure instead of estimating from images: with axis y, width at each height and the front and back of the profile. Parts merged without a remesh also report their inner surfaces. It does not change anything.',
    inputSchema: {
      type: 'object',
      properties: {
        axis: { type: 'string', enum: ['x', 'y', 'z'], description: 'The axis the planes are perpendicular to. Default: y (horizontal cuts).' },
        at_mm: { type: 'array', items: { type: 'number' }, minItems: 1, maxItems: 30, description: 'Plane positions along the axis, in mm. Default: 9 planes evenly spread over the bounding box.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'surface_at',
    description:
      'Finds the surface under points seen from a view, as a ray cast from the camera of observe: for each point it returns where the ray first meets a visible mesh (or one of those in `meshes`) (with its normal), where it leaves the last one, and the depth between. The depth of each point along the view is ignored: from the front view give [x, y, anything] and get z. Use it to put a point you read on an observe image onto the mesh (a guide, the center of a move_region or a stroke), or to measure depth and thickness at a point. It does not move the camera or change anything.',
    inputSchema: {
      type: 'object',
      properties: {
        view: { type: 'string', enum: AGENT_VIEWS, description: 'Where the camera sits, as in observe.' },
        points_mm: { type: 'array', minItems: 1, maxItems: 2000, items: vec3('A point [x, y, z] in mm; its coordinate along the view is ignored.'), description: 'The points to look for.' },
        meshes: MESHES_FILTER
      },
      required: ['view', 'points_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'depth_map',
    description:
      'Casts a regular grid of rays from a view over a box and returns, for each, the first surface it meets with its normal: a depth map of the forms in the box, in one call. Meant for scripts that compare two meshes point by point (a pointing machine, a check against a reference mesh); to place a few points use surface_at. Give meshes to see one mesh only, even with others in front of it or hidden. A ray whose hit falls outside the box, or meets nothing, gives null. It does not move the camera or change anything.',
    inputSchema: {
      type: 'object',
      properties: {
        view: { type: 'string', enum: AGENT_VIEWS, description: 'Where the camera sits, as in observe.' },
        min_mm: vec3('Lower corner of the box, in mm.'),
        max_mm: vec3('Upper corner of the box, in mm. The grid covers the box as seen from the view; hits outside it are dropped.'),
        step_mm: { type: 'number', minimum: 0.2, description: 'Spacing of the rays, in mm. Default 2. At most 40000 rays.' },
        min_facing: { type: 'number', minimum: -1, maximum: 1, description: 'Drops hits whose normal faces the camera less than this (the cosine of the angle): 0.45 keeps surfaces turned at most about 63 degrees away. Default: -1, keeps all.' },
        meshes: MESHES_FILTER
      },
      required: ['view', 'min_mm', 'max_mm'],
      additionalProperties: false
    }
  },
  // ---------------------------------------------------------------- scene
  {
    name: 'add_primitive',
    description:
      'Adds a new mesh with a sphere, a cylinder or a box, and makes it active. A box has flat faces and sharp edges: use boxes to block in planar forms, such as the parts of a skull. Overlapping parts look joined but stay separate until merge_meshes and remesh. To remove it use delete_mesh, not undo.',
    inputSchema: {
      type: 'object',
      properties: {
        kind: { type: 'string', enum: ['sphere', 'cylinder', 'box'], description: 'The cylinder has its axis along Y and flat caps.' },
        center_mm: vec3('Center of the primitive, in mm.'),
        size_mm: vec3('Full size along X, Y and Z before rotation, in mm. Different values make an ellipsoid or an elliptic cylinder.'),
        rotation_deg: vec3('Rotation in degrees around X, then Y, then Z. Default: none.'),
        quads: { type: 'integer', minimum: 24, maximum: 500000, description: 'Approximate polygon count. Default 1000 (a box: 24, enough for its flat faces). Spheres and cylinders take at least 100.' },
        name: { type: 'string', description: 'Name shown in the mesh list, such as "nose".' },
        mirror: { type: 'boolean', description: 'Also adds the mirror image of the part across x = 0, rotation included, in the same mesh: give the part on one side and get both, such as the two halves of a mandible. Default: false.' }
      },
      required: ['kind', 'center_mm', 'size_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'select_mesh',
    description: 'Makes a mesh active. Sculpting, levels, undo and measures act only on the active mesh.',
    inputSchema: { type: 'object', properties: { id: { type: 'integer', description: 'The id from get_scene.' } }, required: ['id'], additionalProperties: false }
  },
  {
    name: 'set_visible',
    description:
      'Shows or hides meshes, like the eye in the mesh list: a hidden mesh is not drawn by observe and not met by surface_at or depth_map (unless listed in their `meshes`). Use it to clear the view of a part, the user\'s reference or the sphere of a new scene, instead of moving it. The active mesh is always shown: select another one to hide it. Tell the user what you hid. It does not change any mesh.',
    inputSchema: {
      type: 'object',
      properties: {
        ids: { type: 'array', minItems: 1, items: { type: 'integer' }, description: 'The ids from get_scene.' },
        visible: { type: 'boolean', description: 'true shows them, false hides them.' }
      },
      required: ['ids', 'visible'],
      additionalProperties: false
    }
  },
  {
    name: 'delete_mesh',
    description: 'Deletes a mesh you made with add_primitive or merge_meshes. It cannot be undone. Meshes made by the user cannot be deleted.',
    inputSchema: { type: 'object', properties: { id: { type: 'integer', description: 'The id from get_scene.' } }, required: ['id'], additionalProperties: false }
  },
  {
    name: 'transform_mesh',
    description:
      'Moves, rotates or scales the whole active mesh, rigidly and with no falloff. Different scale factors per axis stretch or squeeze it, and keep the surface clean. Use it before pushing masses with move_region. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        translate_mm: vec3('Translation, in mm. Default: none.'),
        rotate_deg: vec3('Rotation in degrees around X, then Y, then Z. Default: none.'),
        scale: vec3('Scale factors along X, Y and Z, all positive. 1 keeps the size. Default: none.'),
        pivot_mm: vec3('Center of rotation and scale. Default: the center of the active mesh.')
      },
      additionalProperties: false
    }
  },
  {
    name: 'merge_meshes',
    description:
      'Merges meshes into the first one listed. The result is one mesh with one level, but overlapping parts stay separate shells: call remesh right after to fuse them into one surface. Levels, masks and undo history are lost, so a checkpoint of each part is made first.',
    inputSchema: { type: 'object', properties: { ids: { type: 'array', items: { type: 'integer' }, minItems: 2, description: 'The ids from get_scene.' } }, required: ['ids'], additionalProperties: false }
  },
  {
    name: 'remesh',
    description:
      'Rebuilds the active mesh as an even quad mesh of about target_quads, fusing overlapping parts into one surface. Small details under the new edge length are lost. Levels, mask and undo history are lost, so a checkpoint is made first. It can take several seconds.',
    inputSchema: {
      type: 'object',
      properties: {
        target_quads: { type: 'integer', minimum: 100, maximum: 500000, description: 'Target polygon count. 2000 to 20000 suits most blockouts.' },
        close_mm: { type: 'number', minimum: 0, maximum: 30, description: 'Fills the gaps and holes between parts that are narrower than about twice this, before the surface is rebuilt; convex forms and edges stay. Use it after merging parts that leave empty space between them (a skull with its muscles): 5 to 10 mm. Default 0.' },
        blend_mm: { type: 'number', minimum: 0, maximum: 40, description: 'Fuses the parts like clay pressed together: the creases where they meet fill with a round of about this radius, and convex edges only soften. 4 to 10 mm joins blocked parts; 0 (default) keeps the joins sharp.' }
      },
      required: ['target_quads'],
      additionalProperties: false
    }
  },
  {
    name: 'subdivide',
    description: 'Goes one level up on the active mesh, adding a level with 4 times the polygons if there is none. The forms get smoother and small details become possible. One undo step.',
    inputSchema: NO_ARGS
  },
  {
    name: 'set_level',
    description: 'Shows another subdivision level of the active mesh. Low levels change big forms and keep the detail of higher levels. One undo step.',
    inputSchema: { type: 'object', properties: { level: { type: 'integer', minimum: 1, description: 'From 1 (the lowest) to the "levels" count in get_scene.' } }, required: ['level'], additionalProperties: false }
  },
  // ---------------------------------------------------------------- sculpting
  {
    name: 'move_region',
    description:
      'Moves a soft spherical region of the active mesh, like a large Move brush: every vertex within radius_mm of center_mm moves by delta_mm, fully at the center and fading smoothly to zero at the radius. Best for masses and proportions, not for fine detail. The result says how many vertices really moved and how far, and how the bounding box changed: a region can hold vertices and leave the outline as it was. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        center_mm: vec3('Center of the region, in mm. It need not lie exactly on the surface, but the sphere must contain vertices.'),
        radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Radius of the region, in mm. Larger gives broader, smoother changes.' },
        delta_mm: vec3('Displacement at the center of the region, in mm.'),
        symmetric: SYMMETRIC
      },
      required: ['center_mm', 'radius_mm', 'delta_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'scale_region',
    description:
      'Scales a soft spherical region of the active mesh around center_mm: the full factor applies within half of radius_mm, then it fades smoothly to nothing at radius_mm. Use it to narrow a jaw, widen cheeks or flatten a form (a small factor on one axis) without the dents a push can leave. The result says how many vertices really moved and how far, and how the bounding box changed. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        center_mm: vec3('Center of the region and of the scaling, in mm. Usually inside the form, not on its surface.'),
        radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Radius of the region, in mm. Use about twice the distance from the center to the surface being scaled, so that surface gets the full factor.' },
        scale: vec3('Scale factors along X, Y and Z, all positive. 1 keeps the size, 0.8 shrinks by a fifth.'),
        symmetric: SYMMETRIC
      },
      required: ['center_mm', 'radius_mm', 'scale'],
      additionalProperties: false
    }
  },
  {
    name: 'deform',
    description:
      'Moves chosen points of the surface of the active mesh and holds others still, and bends the surface between them smoothly, with no dents: each handle carries the surface at from_mm to to_mm, each pin keeps the surface where it is, and nothing farther than reach_mm from every handle and pin moves. Use it where move_region drags too much along: a jaw line, the edge of a cheekbone, the chin, a plane that must stop at a line. Pins make it precise: put them along the line where the change must stop, and between handles that must not pull each other. The result says how far the surface at each handle really moved, how far it moved at the pins, how many faces turned over (folds: undo and use a larger reach_mm or fewer pins close to the handles), and how the bounding box changed. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        handles: {
          type: 'array',
          minItems: 1,
          maxItems: 48,
          description: 'The points to move.',
          items: {
            type: 'object',
            properties: {
              from_mm: vec3('A point on the surface (surface_at gives one), or within a few mm of it.'),
              to_mm: vec3('Where that point of the surface goes.')
            },
            required: ['from_mm', 'to_mm'],
            additionalProperties: false
          }
        },
        pins_mm: { type: 'array', maxItems: 96, items: vec3('A point on or near the surface that stays put.'), description: 'Points that stay put. Default: none.' },
        reach_mm: { type: 'number', exclusiveMinimum: 0, description: 'How far each handle and pin acts. Default: the largest of 2.5 times the largest move, 3 times the gap between neighboring handles, and 15 mm. Larger bends more broadly; a row of handles farther apart than a third of it leaves a wavy surface; a pin much closer to a handle than its move can fold the surface.' },
        symmetric: SYMMETRIC
      },
      required: ['handles'],
      additionalProperties: false
    }
  },
  // ---------------------------------------------------------------- scoring
  {
    name: 'set_targets',
    description:
      'Sets the outlines the sculpt should match, row by row, so that score and try_variants can tell whether a change brought it closer: half widths seen from the front at heights y, the front and back seen from the side, half widths seen from the top at depths z. Take them from the reference (reference.py run sends its own), or from proportions you decided. Rows that cross the ears, the hair or the neck where the reference does not show the head should be left out. Replaces the targets set before. Returns the score as the sculpt is now. It does not change the sculpt.',
    inputSchema: {
      type: 'object',
      properties: {
        front: { type: 'array', maxItems: 200, description: 'Seen from the front.', items: { type: 'object', properties: { y_mm: { type: 'number' }, half_width_mm: { type: 'number', exclusiveMinimum: 0, description: 'Half the width at y_mm: the mean of the +X and -X sides.' } }, required: ['y_mm', 'half_width_mm'], additionalProperties: false } },
        side: { type: 'array', maxItems: 200, description: 'Seen from the side.', items: { type: 'object', properties: { y_mm: { type: 'number' }, front_mm: { type: 'number', description: 'Z of the front of the profile at y_mm.' }, back_mm: { type: 'number', description: 'Z of the back of the head at y_mm.' } }, required: ['y_mm'], additionalProperties: false } },
        top: { type: 'array', maxItems: 200, description: 'Seen from the top.', items: { type: 'object', properties: { z_mm: { type: 'number' }, half_width_mm: { type: 'number', exclusiveMinimum: 0 } }, required: ['z_mm', 'half_width_mm'], additionalProperties: false } },
        tolerance_mm: { type: 'number', exclusiveMinimum: 0, description: 'Differences up to this cost nothing: reading error of the reference. Default 3.' },
        clear: { type: 'boolean', description: 'Removes the targets. Nothing else may be given.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'score',
    description:
      'Scores the active mesh as it is: silhouette_mm, how far its outlines are from the targets of set_targets beyond the tolerance (mean over the rows, lower is better), with the worst rows; asymmetry_mm; and roughness_mm, how bumpy the surface is (root mean square of the distance from each vertex to the mean of its neighbors: near 0 on smooth forms, larger on bumps, dents and creases), over the whole mesh or a sphere. Every row is listed with the sculpt and the target. It does not change anything.',
    inputSchema: {
      type: 'object',
      properties: {
        center_mm: vec3('Center of a sphere the roughness is measured in. Default: the whole mesh.'),
        radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Radius of that sphere.' }
      },
      additionalProperties: false
    }
  },
  {
    name: 'try_variants',
    description:
      'Tries 2 to 8 alternative edits of the active mesh one after another and undoes each, so you can pick the best before keeping one: for each it reports silhouette_mm against the targets (if set_targets was called), the folds it made, how much bumpier the surface it changed became, the tool\'s own result, and a small picture of the changed area. Variants that fold the surface, make it bumpier where they change it than max_rougher_pct allows (15% by default), or move nothing are rejected; the others are ranked by silhouette_mm, then by roughness. Use it whenever you are unsure of an amount, a radius or where a handle goes: try two or three values instead of guessing one. Nothing is kept: apply_variant applies one, or pass apply_best. The tools allowed are move_region, scale_region, deform, stroke, hatch and smooth_region, with the same args as when called alone.',
    inputSchema: {
      type: 'object',
      properties: {
        variants: {
          type: 'array',
          minItems: 2,
          maxItems: 8,
          items: {
            type: 'object',
            properties: {
              tool: { type: 'string', enum: ['move_region', 'scale_region', 'deform', 'stroke', 'hatch', 'smooth_region'] },
              args: { type: 'object', description: 'The arguments of that tool.' }
            },
            required: ['tool', 'args'],
            additionalProperties: false
          }
        },
        view: { type: 'string', enum: ['front', 'back', 'left', 'right', 'top', 'bottom', 'three_quarter'], description: 'The view of the pictures. Default: three_quarter.' },
        thumbnails: { type: 'boolean', description: 'Default: true.' },
        max_rougher_pct: { type: 'number', exclusiveMinimum: 0, description: 'Rejects a variant that makes the surface it changes bumpier than this, in percent. Default 15, right for move_region, scale_region and deform; laying clay with stroke or hatch makes it 100-200% bumpier by design, so raise it there.' },
        apply_best: { type: 'boolean', description: 'Applies the best variant at the end. Default: false.' }
      },
      required: ['variants'],
      additionalProperties: false
    }
  },
  {
    name: 'apply_variant',
    description: 'Applies one of the variants of the last try_variants, exactly as it was tried (hatch with the same seed), and returns its result and the score after. Fails if the mesh changed since.',
    inputSchema: { type: 'object', properties: { variant: { type: 'integer', minimum: 0, description: 'Its index in the variants list.' } }, required: ['variant'], additionalProperties: false }
  },
  {
    name: 'stroke',
    description:
      'Draws one stroke of a real brush along a path of 3D points, as a sculptor would. The camera looks along `view` and each dab lands on the surface it sees at that point, so the points only need to be near the surface and visible from that view. The result says how many dabs hit the active mesh and how far they landed from the path. The user sees the viewport jump and come back. Masked vertices stay put. One undo step. Brushes: "Clay Build" and "Clay" and "Clay Strips" lay flat layers of clay (strips are the crispest); "Rake" rakes the surface level and cuts parallel grooves along the stroke; "Standard" raises a soft ridge; "Inflate" swells along the normals; "Nudge" pushes the surface along the stroke; "DamStandard" cuts a sharp crease; "Polish" flattens into planes; "Smooth" relaxes bumps and creases; "Mask" paints a mask that protects from later edits.',
    inputSchema: {
      type: 'object',
      properties: {
        brush: { type: 'string', enum: AGENT_BRUSHES },
        points_mm: { type: 'array', items: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 }, minItems: 1, maxItems: 200, description: 'The path, in mm. One point is a single press. Dabs are laid evenly between the points.' },
        radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Brush radius, in mm. It also sets the depth: a larger brush lays more material.' },
        strength: { type: 'number', exclusiveMinimum: 0, maximum: 4, description: "Multiplies the brush's own intensity. Default 1, a normal stroke." },
        invert: { type: 'boolean', description: 'Digs instead of building (with the Mask brush: erases the mask). Default: false.' },
        view: { type: 'string', enum: AGENT_VIEWS, description: 'Where the camera sits. Default: the side of the bounding box nearest to the path. Pick it yourself when the path is on a corner or in a hollow.' },
        symmetric: SYMMETRIC
      },
      required: ['brush', 'points_mm', 'radius_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'smooth_region',
    description:
      'Relaxes the surface around a point with the Smooth brush: bumps, creases and the edges left by small moves melt away, and the large form stays. Mix it in with move_region at any level, also while the polygons are stretched in the first form. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        center_mm: vec3('The point to smooth around, in mm, near the surface and visible from `view`.'),
        radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Radius of the smoothed area, in mm.' },
        passes: { type: 'integer', minimum: 1, maximum: 60, description: 'How many times the brush is applied. Default 8. More passes melt more.' },
        view: { type: 'string', enum: AGENT_VIEWS, description: 'Where the camera sits. Default: the side of the bounding box nearest to the point.' },
        symmetric: SYMMETRIC
      },
      required: ['center_mm', 'radius_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'hatch',
    description:
      'Covers an area with many short strokes of a brush, as a sculptor builds a form: rows of strokes fill an ellipse seen from `view`, and each pass crosses the one before at a new angle. Pressure fades toward the edge of the ellipse, so it leaves no step. This is how clay is built up into a mass (Clay Build, 2-4 passes), a plane is cut (Polish: every dab flattens toward the plane that spans the edge of the ellipse, so what bulges inside is cut into a facet; a larger ellipse cuts deeper; the plane is given in the result) or an area is relaxed (Smooth); then observe, and hatch again where it is still missing. With preview: true nothing changes: you get the view with the ellipse and the strokes drawn on it, to check the placement first. The result says how far the surface moved toward the camera inside the ellipse. Masked vertices stay put. One undo step.',
    inputSchema: {
      type: 'object',
      properties: {
        brush: { type: 'string', enum: AGENT_BRUSHES },
        center_mm: vec3('The center of the area, in mm, on or near the surface and visible from `view`.'),
        size_mm: { type: 'array', items: { type: 'number', exclusiveMinimum: 0 }, minItems: 2, maxItems: 2, description: 'Width and height of the ellipse, in mm, along the image axes of `view` (as observe shows them).' },
        angle_deg: { type: 'number', description: 'Direction of the strokes in the image, counterclockwise from its right axis. Default 0: horizontal.' },
        view: { type: 'string', enum: AGENT_VIEWS, description: 'Where the camera sits; the ellipse lies across this view. Default: the side of the bounding box nearest to the center.' },
        passes: { type: 'integer', minimum: 1, maximum: 12, description: 'Layers of strokes, each crossing the one before. Default 3.' },
        stroke_radius_mm: { type: 'number', exclusiveMinimum: 0, description: 'Radius of each stroke. Default: a quarter of the ellipse\'s shorter side, from 6 to 25 mm. A larger brush lays more material.' },
        strength: { type: 'number', exclusiveMinimum: 0, maximum: 4, description: "Multiplies the brush's own intensity. Default 1." },
        invert: { type: 'boolean', description: 'Digs instead of building. Default: false.' },
        jitter: { type: 'number', minimum: 0, maximum: 1, description: 'How much spacing, angle and pressure of the strokes vary, as by hand. Default 0.3; 0 is mechanical.' },
        seed: { type: 'integer', description: 'The same seed gives the same strokes. Default: a new one, given in the result.' },
        preview: { type: 'boolean', description: 'Only show where the strokes would go. Default: false.' },
        symmetric: SYMMETRIC
      },
      required: ['brush', 'center_mm', 'size_mm'],
      additionalProperties: false
    }
  },
  {
    name: 'mask_op',
    description: 'Changes the whole mask of the active mesh, which you paint with stroke and the Mask brush: "invert" swaps protected and free, "clear" removes it, "blur" softens its edge. Masked vertices ignore every edit until the mask is cleared. One undo step.',
    inputSchema: { type: 'object', properties: { op: { type: 'string', enum: ['invert', 'clear', 'blur'] } }, required: ['op'], additionalProperties: false }
  },
  // ---------------------------------------------------------------- safety
  {
    name: 'undo',
    description: 'Undoes the last step of the active mesh. Each mesh has its own history. merge_meshes and remesh clear it: go back from those with restore_checkpoint.',
    inputSchema: NO_ARGS
  },
  {
    name: 'checkpoint',
    description: 'Saves a hidden copy of the active mesh, with all its levels, to come back to with restore_checkpoint. Make one before a risky change. Only the latest few are kept.',
    inputSchema: { type: 'object', properties: { label: { type: 'string', description: 'A short note on this state, such as "masses ok".' } }, additionalProperties: false }
  },
  {
    name: 'restore_checkpoint',
    description: 'Brings back a checkpoint in place of the mesh it was saved from, and makes it active. The replaced version is not lost: it becomes a hidden checkpoint too.',
    inputSchema: { type: 'object', properties: { id: { type: 'integer', description: 'The checkpoint id from get_scene.' } }, required: ['id'], additionalProperties: false }
  }
]
