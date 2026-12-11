# Shipwreck Bay 6x6

![Shipwreck Bay 6x6](media/hero-shipwreck-bay.png)

Real-time WebGPU coastal driving game built with **TypeGPU**, **@typegpu/kit**, and procedural **AudioWorklet** sound synthesis. Drive an amphibious 6x6 rover across a rising tidal bay with coupled GPU shallow-water waves, deformable mud ruts, silt plumes, and Bekker-Wong terramechanics.

## How to Play
Tag all **8 red-and-white channel beacons** across Shipwreck Bay before the tide overtakes the flats, then climb the **timber slipway** to finish the crossing (or choose **Continue Exploring** to freeride).

| Key | Action |
|---|---|
| `WASD` / Arrows | Drive & steer |
| `Shift` | Toggle tire pressure (`32 PSI` firm for speed vs `10 PSI` aired-down for soft mud) |
| `Space` | Toggle low-range diff-lock (extra torque for mud, dunes, and boulders) |
| `C` | Cycle camera (`Chase`, `Wheel`, `Scout`) |
| `R` | Reset crossing |
| `Tab` | Open physics, tide, time-of-day, and GPU debug Lab |

## Local Development
Requires a desktop browser with WebGPU enabled (Chrome, Edge, or Safari).

```bash
npm install
npm run dev
```

## Checks & Build
```bash
npm run test:sim     # Run simulation physics & game tests
npm run typecheck    # TypeScript type check
npm run build        # Build production assets into dist/
```

## Deploy to Cloudflare Workers
Configured in `wrangler.jsonc` as a Cloudflare Workers static site serving `./dist`:

```bash
npm run build
npx wrangler deploy
```
