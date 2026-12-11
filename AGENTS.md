# AGENTS.md

Guidance for coding agents working in **Shipwreck Bay 6x6**.

## Stack & Bundled Skills
- **WebGPU & Shaders:** `typegpu`, `@typegpu/kit`, `@typegpu/noise`, `@typegpu/color`, `wgpu-matrix`
- **UI & Audio:** Vanilla DOM HUD (`src/ui/hud.ts`), `tweakpane` lab (`src/ui/lab-pane.ts`), Web Audio `AudioWorklet` (`public/audio/estuary-worklet.js`)
- **Build & Deploy:** Vite + TypeScript, Cloudflare Workers static assets (`wrangler.jsonc`)
- **Read version-matched skills before editing GPU code:**
  - `node_modules/typegpu/skills/typegpu/SKILL.md`
  - `node_modules/@typegpu/kit/skills/typegpu-kit/SKILL.md`
- **Read visual and design constraints before editing UI/art:**
  - `DESIGN.md` (HUD & UI design system)
  - `docs/PHILOSOPHY.md` and `docs/DESIGN.md` (simulation & world target)

## Architecture & Layer Boundaries
Imports must only flow downward:
1. `src/ui/` & `src/main.ts` — HUD, Tweakpane lab, input, bootstrap
2. `src/audio/` — Web Audio controller (`public/audio/estuary-worklet.js`)
3. `src/gpu/` — TypeGPU render passes, compute sim, terrain, water, sky, props, shipwreck, headlands
4. `src/sim/` — Pure TypeScript physics, bathymetry (`baseEstuaryHeight`), colliders, game loop (**zero GPU/DOM imports**, unit-tested in Node)

Key invariants:
- **Single source of truth:** `baseEstuaryHeight` in `src/sim/estuary-field.ts` drives both CPU 6x6 physics and the initial GPU shallow-water/mud grid.
- **Zero per-frame allocations:** Create GPU buffers, textures, and pipelines during init (`pipelines.compile([...])`); reuse scratch buffers in the frame loop.
- **WGSL uniformity:** Never call `fwidth`, `dpdx`, `dpdy`, or `environment.stars()` inside a per-pixel non-uniform branch.
- **Outward winding:** Procedural meshes must use counter-clockwise outward winding and outward normals.

## Commands & Verification
Run after changes:
```bash
npm run test:sim     # Pure simulation unit tests (Node)
npm run typecheck    # TypeScript check (tsc --noEmit)
npm run build        # Production Vite bundle -> dist/
npm run test:start   # Headless WebGPU smoke test (must pass with 0 validation errors, 50-60 FPS)
```

On constrained machines (12 GB RAM), serialize heavy commands:
```bash
NODE_OPTIONS=--max-old-space-size=2048 flock /tmp/shipwreck-bay-heavy.lock nice -n 19 ionice -c3 <command>
```

## Deployment (Cloudflare Workers)
Static assets build to `dist/` and deploy via `wrangler.jsonc`:
```bash
npm run build && npx wrangler deploy
```
