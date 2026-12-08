# Agent server (MCP)

Prassitele can let an LLM agent work on the scene through a local [Model Context Protocol](https://modelcontextprotocol.io) server. The agent does not move the mouse: it calls tools with parameters in millimetres, and you watch the scene change live in the window.

## Turning it on

- **Agent > Agent Server (MCP)** in the menu bar, or
- start the app with `PRASSITELE_AGENT=1`.

The server listens at `http://127.0.0.1:48765/mcp`. Set `PRASSITELE_AGENT_PORT` to use another port (for example to run a second instance).

It is off by default. It listens only on `127.0.0.1` and refuses requests that carry an `Origin` header, so web pages open in a browser cannot reach it.

While the server is on, a bar above the viewport shows its state with **Stop / Resume** and **Undo**. After Stop, every call fails with a message that tells the agent to wait for you.

## Connecting an agent

Clients that speak MCP over HTTP (Claude Code, for one) can use the `.mcp.json` in the project root:

```json
{ "mcpServers": { "prassitele": { "type": "http", "url": "http://127.0.0.1:48765/mcp" } } }
```

Clients that only start local commands (Claude Desktop, LM Studio and others) can use the stdio bridge in `scripts/mcp-stdio.mjs`, which needs only Node.js:

```json
{ "mcpServers": { "prassitele": { "command": "node", "args": ["/path/to/prassitele/scripts/mcp-stdio.mjs"] } } }
```

The list of tools is read when the client connects: restart the client after updating Prassitele.

## From another machine (Tailscale)

If Tailscale is running on the Mac when you turn on the Agent Server, the server also listens on the Mac's Tailscale address (100.x.y.z), so an agent on another computer of your tailnet can sculpt. Nothing to set up and no token: only devices of your tailnet reach that address. If Tailscale starts later, turn the Agent Server off and on again. On the other machine use the Mac's Tailscale IP or MagicDNS name:

```json
{ "mcpServers": { "prassitele": { "type": "http", "url": "http://<mac>:48765/mcp" } } }
```

or, for clients that only start commands, `node scripts/mcp-stdio.mjs <mac>`. Paths given to `set_reference` are read on the Mac, not on the agent's machine.

## Conventions

- Units are millimetres; one scene unit is 100 mm.
- Fixed axes: Y up, Z toward the viewer, X to the model's left (your right, seen from the front).
- Views: front, back, left, right, top, bottom and three-quarter views.

## Tools

**Looking**

| Tool | Does |
|---|---|
| `get_scene` | The scene as text: meshes, levels, polygon counts, bounding boxes, checkpoints, undo steps |
| `observe` | Orthographic views with a millimetre grid |
| `measure_sections` | Parallel cuts of the active mesh: extents, midline profile, corners of the outline |
| `surface_at` | The surface under points seen from a view, with normal and depth |
| `depth_map` | A grid of rays over a box: a depth map in one call |
| `get_reference` | The user's reference photo and the sculpture from the user's camera |

**Building**

| Tool | Does |
|---|---|
| `add_primitive` | A sphere, cylinder or box as a new mesh (optionally with its mirror image) |
| `select_mesh`, `set_visible`, `delete_mesh` | Make a mesh active, show or hide meshes, delete one the agent made |
| `transform_mesh` | Move, rotate or scale the whole active mesh |
| `merge_meshes`, `remesh` | Join meshes and rebuild them as one surface (with close and blend) |
| `subdivide`, `set_level` | Subdivision levels |

**Shaping**

| Tool | Does |
|---|---|
| `move_region`, `scale_region` | Soft spherical move or scale, like a large Move brush |
| `deform` | Handles and pins: carry chosen points, hold others, bend smoothly between them |
| `stroke`, `hatch` | Real brush strokes along a 3D path, or many short strokes over an area |
| `smooth_region`, `mask_op` | Relax an area; invert, clear or blur the mask |

**Checking and history**

| Tool | Does |
|---|---|
| `set_targets`, `score` | Outlines to match and how far the sculpture is from them |
| `try_variants`, `apply_variant` | Try several edits, undo each, keep the best |
| `set_reference`, `set_guides`, `set_reference_marks` | Set the reference photo, draw guide lines for the user on the sculpt and on the photo |
| `undo`, `checkpoint`, `restore_checkpoint` | Undo steps and hidden copies to come back to |

Each tool describes its parameters in its own schema, which the client shows to the agent.

## Skills

The tools say what an agent *can* do; a skill says how to do a job well. The repository comes with three, in `.claude/skills/`. Claude Code finds them when it runs in the project folder and loads one when a request matches it. Other agents can be given the `SKILL.md` to read.

| Skill | Does | Files |
|---|---|---|
| `prassitele-reference` | Checks a sculpture against the reference photo: traces the outline of the photo, brings it to the scale of the sculpture, reports the differences in millimetres and draws the outline as guides in the viewport. It measures and marks; it does not sculpt. | `SKILL.md`, `reference.py` |
| `prassitele-sculpting` | Blocks out a head or a bust from parts: a skull of boxes, soft masses over it, ears and neck, one fused remesh, then proportions from a photo. | `SKILL.md`, `bust.py` |
| `prassitele-torso` | Blocks out a torso: ribcage, abdomen and pelvis as volumes, muscle masses over them, the S curve of the back, arm and thigh stumps, one fused remesh. | `SKILL.md`, `torso.py`, `profile.py` |

All three stop at the blockout: the sculptor takes it from there.

The scripts build or measure many parts in one go over the same HTTP server, and the agent uses the MCP tools in between to look. They need Python 3 with numpy, and `reference.py` also Pillow. Run them from the repository root, for example:

```bash
python3 .claude/skills/prassitele-sculpting/bust.py 48765 skull
```

Try them on a new scene, or on a second instance of the app with its own port (`PRASSITELE_AGENT_PORT`) and its own `--user-data-dir`, so your own work is never in the way.
