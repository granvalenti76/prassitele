# Tests

```
npm test            # unit tests, once
npm run test:watch  # unit tests, rerun on change
npm run coverage    # unit tests with coverage (text summary; HTML in coverage/)
```

The unit tests cover the code that runs without a GPU or a window: quad meshes, Catmull-Clark
levels, remesh, OBJ import, the session PNG, the stroke sampler, the noise curve, tiles, the
agent's RBF and score maths, and the agent tool schemas. They run in Node in a couple of seconds.

`helpers.ts` holds the shared checks: closed and consistently wound surface, signed volume,
radius range.

Not covered yet: the WebGPU engine and shaders, the UI, the agent tools themselves. The plan is
to drive a separate app instance through the agent server (`PRASSITELE_AGENT=1` on another port,
with a throwaway `--user-data-dir`) and check scenes and measures from the tests.
