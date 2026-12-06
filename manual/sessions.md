# Recorded sessions

Prassitele can record a sculpting session: strokes, gizmo moves, masks, level changes and undo, with the timing of each.

1. **Session > Record** starts recording.
2. Sculpt as usual.
3. **Session > Stop Recording** ends it and saves the session on its own.

Each session is saved as a PNG: a picture of the finished sculpture with the recording inside it. A packaged app saves them in `Documents/Prassitele/record`; when running from source they go in `record/` in the project.

## Replay

- **Session > Play** replays the last recording on the active mesh, with pause, stop and a live count of the steps left. **Stop Replay** ends it.
- **Session > Load Sculpting Session…** opens a saved PNG; then **Play** replays it on a new mesh.

During a replay the view follows the recording.

## Benchmarks

The Session menu also has two benchmarks: **Auto Stroke (3 s)**, whose result shows in the viewport stats, and **GPU Benchmark 100k → 66M**, which runs Clay Build, Smooth and Move on three temporary spheres of growing size.
