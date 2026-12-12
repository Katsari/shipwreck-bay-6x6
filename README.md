# Shipwreck Bay 6x6

A water and mud simulation with a 6x6 rover.

**[Play Live Demo](https://shipwreck-bay-6x6.katsari.workers.dev)**

![Shipwreck Bay 6x6](media/shipwreck-bay-6x6-v3.jpg)

Shipwreck Bay 6x6 puts you in an amphibious 6x6 rover inside a 280 m bay. Drive past all 8 beacons before the tide floods the sandbars, then climb the wooden ramp to the hills. Everything runs in custom WebGPU code with **TypeGPU**, **@typegpu/kit**, and procedural **AudioWorklet** sound, with no game engine.

## How to Play
Drive past all **8 red-and-white channel beacons** before the tide floods the sandbars, then climb the wooden ramp to finish the crossing (or choose **Continue Exploring** to freeride).

| Key | Action |
|---|---|
| `WASD` / Arrows | Drive & steer |
| `Shift` | Toggle tire pressure (`32 PSI` firm for speed vs `10 PSI` aired-down for soft mud) |
| `Space` | Hold for low-range diff-lock (extra torque for mud, dunes, and boulders) |
| `C` | Cycle camera (`Chase`, `Wheel`, `Scout`) |
| `F` | Flip upright after a rollover |
| `H` | Hide / show HUD |
| `R` | Reset crossing |
| `Tab` | Open physics, tide, time-of-day, and GPU debug Lab |

Gamepad supported (`RT`/`LT` throttle & reverse, left stick steer, `A` diff-lock, `LB` tire pressure, `Y` camera).

## How the Simulation Works

### Soft mud and sand
Each wheel has independent suspension with asymmetric damping, anti-roll bars, and [Bekker-Wong terramechanics](https://archive.org/details/offtheroadlocomo0000bekk) for sinkage paired with Janosi-Hanamoto shear and a friction ellipse for grip. Wet mud lets tires sink deeper, carve ruts, and slide sideways under wheelspin. Dropping tire pressure from 32 PSI to 10 PSI widens the contact patch, locking the differentials adds grip on dunes and rocks, and steep jumps can roll the rover over.

### Rising water
Tide and waves solve the [Saint-Venant shallow-water equations](https://doi.org/10.4310/CMS.2007.v5.n1.a6) on a 512x512 GPU grid. As the tide rises, dry sand softens into mud and tire ruts fill with water. Spinning tires stir up [suspended sediment](https://inria.hal.science/inria-00402079) that drifts with the current. Deep water adds buoyancy that lifts the hull, and driving too far out to sea floods the engine.

### Living bay and sky
Hundreds of thousands of GPU grass blades and coastal shrubs sway in the wind and bend aside as the rover drives through. Cloud shadows drift over the dunes, sea mist pools over the flats, and Rayleigh-Mie haze blends the headlands into the sky from noon to night.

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

## Credits
- 6x6 rover model (`public/models/rover-6x6.glb`) adapted from ["wildlife protection special vehicle"](https://sketchfab.com/3d-models/wildlife-protection-special-vehicle-4be4022ad8884ded9ca959f9a89ca9ed) by [angelo raffaele catalano](https://sketchfab.com/angeloraffaelecatalano), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified (rescaled, re-oriented, wheel meshes split and pivoted, and optimized with `meshoptimizer`) via `scripts/prep-rover.mjs`.

## License
Code is licensed under the [MIT License](LICENSE). Third-party assets retain their respective licenses (see [Credits](#credits)).
