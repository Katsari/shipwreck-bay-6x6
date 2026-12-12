import { srgbToLinear } from '@typegpu/color';
import {
  cameras,
  environment,
  materials,
  passes,
  shading,
  type Environment,
} from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { CELL_SIZE, HALF_WORLD, SIM_RES, SLIPWAY, WORLD_SIZE } from '../sim/estuary-field.ts';
import {
  applyAerial,
  applyCloudShadow,
  cloudShadowAt,
  coastalMistColor,
  coastalMistFactor,
} from './atmosphere.ts';
import type { SimDebugMode, WaterMudSim } from './water-mud-sim.ts';

const GRID_QUADS = (SIM_RES - 1) * (SIM_RES - 1);
const GRID_INDICES = GRID_QUADS * 6;

// Grounded, realistic coastal linear albedos (sun-bleached coastal sand -> damp taupe -> earthy brown mud, NEVER black rings!)
const DRY_SAND = srgbToLinear(d.vec3f(0.79, 0.73, 0.61));
const SAND_WARM = srgbToLinear(d.vec3f(0.82, 0.75, 0.60));
const SAND_SHELL = srgbToLinear(d.vec3f(0.87, 0.84, 0.76));
const SAND_MINERAL = srgbToLinear(d.vec3f(0.32, 0.30, 0.27));
const DAMP_SAND = srgbToLinear(d.vec3f(0.55, 0.48, 0.36));
const WET_SAND = srgbToLinear(d.vec3f(0.38, 0.33, 0.24));
const SUB_SAND = srgbToLinear(d.vec3f(0.42, 0.36, 0.26));
const WET_MUD = srgbToLinear(d.vec3f(0.28, 0.24, 0.18));
const PEAT_BANK = srgbToLinear(d.vec3f(0.18, 0.15, 0.11));
const MARSH_TURF = srgbToLinear(d.vec3f(0.18, 0.23, 0.10));
const MARSH_SILT = srgbToLinear(d.vec3f(0.60, 0.54, 0.41));
const SAND_LITTER = srgbToLinear(d.vec3f(0.66, 0.59, 0.44));
const PASTURE_GREEN = srgbToLinear(d.vec3f(0.20, 0.26, 0.12));
const PASTURE_SUN = srgbToLinear(d.vec3f(0.36, 0.38, 0.18));
const DUNE_STRAW = srgbToLinear(d.vec3f(0.54, 0.49, 0.29));
const HEATHER_MOSS = srgbToLinear(d.vec3f(0.14, 0.18, 0.09));
const GORSE_BLOOM = srgbToLinear(d.vec3f(0.68, 0.54, 0.14));
const HEDGEROW_DARK = srgbToLinear(d.vec3f(0.10, 0.16, 0.07));
const CLIFF_ROCK = srgbToLinear(d.vec3f(0.32, 0.29, 0.25));
const CLIFF_OCHRE = srgbToLinear(d.vec3f(0.42, 0.35, 0.27));
const CLIFF_DARK = srgbToLinear(d.vec3f(0.16, 0.15, 0.14));
const TRACK_DIRT = srgbToLinear(d.vec3f(0.50, 0.43, 0.32));

const SILT_PLUME = srgbToLinear(d.vec3f(0.66, 0.52, 0.31));
const SILT_LIT = srgbToLinear(d.vec3f(0.76, 0.62, 0.40));
const SHALLOW_TINT = srgbToLinear(d.vec3f(0.11, 0.58, 0.50));
const SHALLOW_SSS = srgbToLinear(d.vec3f(0.16, 0.78, 0.68));
const DEEP_WATER = srgbToLinear(d.vec3f(0.04, 0.28, 0.42));
const FOAM_COLOR = srgbToLinear(d.vec3f(0.95, 0.97, 0.99));

const RenderParams = d.struct({
  time: d.f32,
  tideY: d.f32,
  debugMode: d.u32,
  pad: d.f32,
});

const TerrainVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  sim: d.vec4f, // mudDisp, waterDepth, moisture, silt
  vel: d.vec2f,
  curv: d.f32, // baked curvature: > 0 hollows, gullies & bank undercuts, < 0 crests & ridges
});

const WaterVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  waterDepth: d.f32,
  silt: d.f32,
  vel: d.vec2f,
});

const HorizonVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
});

const Seen = d.struct({
  color: d.vec4f,
});

export function debugModeToId(mode: SimDebugMode): number {
  switch (mode) {
    case 'water':
      return 1;
    case 'velocity':
      return 2;
    case 'mud':
      return 3;
    case 'silt':
      return 4;
    default:
      return 0;
  }
}

export function createEstuaryRender(
  root: TgpuRoot,
  sim: WaterMudSim,
  sky: Environment,
  noiseCache: { inject(): ReturnType<Environment['inject']> },
) {
  const indices = new Uint32Array(GRID_INDICES);
  let ptr = 0;
  for (let iz = 0; iz < SIM_RES - 1; iz++) {
    for (let ix = 0; ix < SIM_RES - 1; ix++) {
      const a = iz * SIM_RES + ix;
      const b = a + 1;
      const c = a + SIM_RES;
      const dd = c + 1;
      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = dd;
    }
  }
  const gridIndexBuf = root
    .createBuffer(d.arrayOf(d.u32, GRID_INDICES), [...indices])
    .$usage('index');

  const params = root.createUniform(RenderParams, {
    time: 0,
    tideY: 0.05,
    debugMode: 0,
    pad: 0,
  });

  const stateRead = sim.stateRead;
  const baseRead = sim.baseRead;
  const velRead = sim.velRead;

  // Multi-scale curvature baked once from the bathymetry (mean ring height minus centre at 1, 3 and
  // 7 cells). Small radii catch bank undercuts and rills, the large one gullies and dune hollows.
  const curvBuf = root.createBuffer(d.arrayOf(d.f32, SIM_RES * SIM_RES)).$usage('storage');
  const curvMut = curvBuf.as('mutable');
  const curvRead = curvBuf.as('readonly');
  const baseAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    return baseRead.$[d.u32(cz) * SIM_RES + d.u32(cx)];
  };
  const ringCurv = (ix: number, iz: number, r: number, h0: number) => {
    'use gpu';
    const ring =
      baseAt(ix + r, iz) + baseAt(ix - r, iz) + baseAt(ix, iz + r) + baseAt(ix, iz - r) +
      (baseAt(ix + r, iz + r) + baseAt(ix - r, iz - r) + baseAt(ix + r, iz - r) + baseAt(ix - r, iz + r)) * 0.7071;
    return (ring / 6.8284 - h0) / (d.f32(r) * d.f32(CELL_SIZE));
  };
  const bakeCurvature = tgpu.computeFn({
    workgroupSize: [8, 8],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const ix = d.i32(gid.x);
    const iz = d.i32(gid.y);
    const h0 = baseAt(ix, iz);
    const c = ringCurv(ix, iz, 1, h0) * 0.45 + ringCurv(ix, iz, 3, h0) * 0.35 + ringCurv(ix, iz, 7, h0) * 0.20;
    curvMut.$[gid.y * SIM_RES + gid.x] = c;
  });
  const curvPipeline = root.createComputePipeline({ compute: bakeCurvature });
  // Runs once at setup, after the sim has uploaded the bathymetry
  curvPipeline.dispatchWorkgroups(Math.ceil(SIM_RES / 8), Math.ceil(SIM_RES / 8));

  const mudAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    return stateRead.$[d.u32(cz) * SIM_RES + d.u32(cx)].x;
  };

  const dispAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    const idx = d.u32(cz) * SIM_RES + d.u32(cx);
    return stateRead.$[idx].x - baseRead.$[idx];
  };

  const surfAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    const s = stateRead.$[d.u32(cz) * SIM_RES + d.u32(cx)];
    return s.x + s.y;
  };

  // Analytical asymmetric bifurcating coastal sand-ripple field:
  // returns vec3f(crest01, dHeightDx, dHeightDz) in a single pass (cuts 12+ finite-diff noise taps per pixel!)
  const sandRippleWithGrad = (xz: d.v2f, nMacro: number) => {
    'use gpu';
    const warp = perlin2d.sample(std.mul(0.28, xz)) * 2.6 + perlin2d.sample(std.mul(0.72, xz)) * 0.85;
    const patchMask = std.smoothstep(0.25, 0.78, nMacro);
    const amp = 0.38 + patchMask * 0.62;
    const ph1 = xz.x * 3.9 + xz.y * 2.3 + warp;
    const ph2 = xz.x * 6.4 + xz.y * 3.6 - warp * 0.65;
    const s1 = std.sin(ph1);
    const s2 = std.sin(ph2);
    const w1 = std.sin(ph1 + 0.58 * s1) * 0.5 + 0.5;
    const w2 = std.sin(ph2 + 0.50 * s2) * 0.5 + 0.5;
    const crest = std.mix(d.f32(0.5), w1 * 0.74 + w2 * 0.26, amp);

    // Analytical phase derivatives for razor-sharp, alias-free ripple normals
    const dw1 = std.cos(ph1 + 0.58 * s1) * (1.0 + 0.58 * std.cos(ph1)) * 0.37;
    const dw2 = std.cos(ph2 + 0.50 * s2) * (1.0 + 0.50 * std.cos(ph2)) * 0.14;
    const scale = 0.115 * amp;
    const gx = (dw1 * 3.9 + dw2 * 6.4) * scale;
    const gz = (dw1 * 2.3 + dw2 * 3.6) * scale;
    return d.vec3f(crest, gx, gz);
  };

  // 1. Live Deformable Lagoon Sand, Continuous Saltmarsh Turf & Drivable Headlands Terrain
  const terrainDrawing: passes.Drawing<typeof TerrainVertex, d.Infer<typeof Seen>> = {
    label: 'estuary-terrain',
    Vertex: TerrainVertex,
    indices: gridIndexBuf,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const iz = d.i32(vertexIndex / SIM_RES);
      const ix = d.i32(vertexIndex - d.u32(iz) * SIM_RES);
      const st = stateRead.$[vertexIndex];
      const baseH = baseRead.$[vertexIndex];
      const v = velRead.$[vertexIndex];

      const wx = ((d.f32(ix) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
      const wz = ((d.f32(iz) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
      const world = d.vec3f(wx, st.x, wz);

      const dx = mudAt(ix + 1, iz) - mudAt(ix - 1, iz);
      const dz = mudAt(ix, iz + 1) - mudAt(ix, iz - 1);
      // Separate mud-displacement gradient (state.x - baseH) with balanced boost for smooth, realistic 3D rut walls & berms
      const dispDx = dispAt(ix + 1, iz) - dispAt(ix - 1, iz);
      const dispDz = dispAt(ix, iz + 1) - dispAt(ix, iz - 1);
      const rutBoostX = std.clamp(dispDx * 2.5, d.f32(-0.80), d.f32(0.80));
      const rutBoostZ = std.clamp(dispDz * 2.5, d.f32(-0.80), d.f32(0.80));
      const normal = std.normalize(d.vec3f(-(dx + rutBoostX), d.f32(2 * CELL_SIZE), -(dz + rutBoostZ)));

      return TerrainVertex({
        position: cameras.toClip(world),
        world,
        normal,
        sim: d.vec4f(st.x - baseH, st.y, st.z, st.w),
        vel: d.vec2f(v),
        curv: curvRead.$[vertexIndex],
      });
    },
    pixelOf: (v) => {
      'use gpu';
      const xz = v.world.xz;
      const fw = std.length(std.fwidth(xz));
      const detailFade = std.saturate(1.4 - fw * 12.0);

      const mode = params.$.debugMode;
      if (mode === 1) {
        const wCol = std.mix(
          d.vec3f(0.05, 0.08, 0.12),
          d.vec3f(0.1, 0.78, 0.95),
          std.saturate(v.sim.y * 1.4),
        );
        return Seen({ color: d.vec4f(wCol, 1) });
      }
      if (mode === 2) {
        const spd = std.length(v.vel);
        const vCol = std.mix(
          d.vec3f(0.06, 0.06, 0.09),
          d.vec3f(1.0, 0.45, 0.1),
          std.saturate(spd * 0.9),
        );
        return Seen({ color: d.vec4f(vCol, 1) });
      }
      if (mode === 3) {
        const disp = v.sim.x;
        const neg = std.saturate(-disp * 4.5);
        const pos = std.saturate(disp * 6.0);
        const mCol = std.add(
          std.add(d.vec3f(0.18, 0.18, 0.2), std.mul(neg, d.vec3f(0.9, 0.2, 0.1))),
          std.mul(pos, d.vec3f(0.15, 0.85, 0.35)),
        );
        return Seen({ color: d.vec4f(mCol, 1) });
      }
      if (mode === 4) {
        const sCol = std.mix(
          d.vec3f(0.05, 0.09, 0.14),
          d.vec3f(0.95, 0.72, 0.32),
          std.saturate(v.sim.w * 1.6),
        );
        return Seen({ color: d.vec4f(sCol, 1) });
      }

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, dist);
      const slope = 1 - v.normal.y;

      // Multi-scale coastal surface noise + high-frequency mineral grain & shell hash
      const nMacro = perlin2d.sample(std.mul(0.06, xz)) * 0.5 + 0.5;
      const nMed = perlin2d.sample(std.add(std.mul(0.55, xz), d.vec2f(5.1, -3.4))) * 0.5 + 0.5;
      const nFine = perlin2d.sample(std.add(std.mul(3.4, xz), d.vec2f(17.3, 9.2))) * 0.5 + 0.5;
      const nGrit = perlin2d.sample(std.mul(22.0, xz)) * detailFade;
      const nShell = perlin2d.sample(std.add(std.mul(14.5, xz), d.vec2f(-9.7, 13.4))) * 0.5 + 0.5;
      const nMineral = perlin2d.sample(std.add(std.mul(32.0, xz), d.vec2f(3.3, -11.8))) * 0.5 + 0.5;

      // Asymmetric ripple crest (1) vs trough (0) + analytical gradient (single pass!)
      const rip = sandRippleWithGrad(xz, nMacro);
      const rCrest = rip.x;
      const inTrough = 1.0 - std.smoothstep(0.18, 0.62, rCrest);

      // Broad organic moisture variation so sand -> damp sand -> mud transitions feather naturally (zero hard lines!)
      const moisture = std.saturate(v.sim.z + (nMacro - 0.5) * 0.30 + (nMed - 0.5) * 0.16);
      const rut = std.saturate(-v.sim.x * 13.5);
      const berm = std.saturate(v.sim.x * 9.5);

      // Wet micro-puddles in mudflats, depressed tire ruts, AND damp ripple troughs (wet troughs / dry crests!)
      const puddleNoise = perlin2d.sample(std.mul(0.48, xz)) * 0.5 + 0.5;
      const dampTroughFilm = inTrough * std.smoothstep(0.28, 0.72, moisture) * 0.72;
      const inPuddle = std.saturate(
        std.smoothstep(0.62, 0.90, moisture) * std.smoothstep(0.52, 0.30, puddleNoise) +
          rut * std.smoothstep(0.38, 0.72, moisture) * 0.85 +
          dampTroughFilm,
      );

      // Soft capillary damp sand band + rhythmic coastal swash pullback glistening on gentle shorelines
      const heightAboveWater = v.world.y - params.$.tideY;
      const shorePhase = params.$.time * 0.96 + perlin2d.sample(std.mul(0.09, xz)) * 4.2 + xz.x * 0.08;
      const swashSwell = std.sin(shorePhase) * 0.5 + 0.5;
      const swashReach = 0.11 + swashSwell * 0.16;
      const gentleShore = 1.0 - std.smoothstep(0.08, 0.28, slope);
      const swashWet =
        std.smoothstep(swashReach + 0.14, -0.02, heightAboveWater) *
        (1.0 - std.smoothstep(0.0, 0.08, v.sim.y)) *
        gentleShore;
      const swashEdge =
        std.smoothstep(0.07, 0.0, std.abs(heightAboveWater - swashReach * 0.65)) *
        gentleShore *
        std.smoothstep(0.24, 0.76, nFine) *
        (0.35 + swashSwell * 0.65) *
        (1.0 - std.smoothstep(0.01, 0.06, v.sim.y));

      const meniscus =
        std.smoothstep(0.30, -0.04, heightAboveWater) *
        (1 - std.smoothstep(0.0, 0.16, v.sim.y)) *
        (0.65 + nMed * 0.35);

      // 1) Organic warm dry sand with mineral flecks & crushed shell-hash -> damp golden-taupe -> wet sand -> tidal mud
      let dryBase = std.mix(DRY_SAND, SAND_WARM, std.smoothstep(0.25, 0.78, nMacro * 0.65 + nMed * 0.35));
      // Crushed pale shell-hash concentrates along high-tide wrack band & ripple troughs
      const wrackBand = std.smoothstep(0.55, 0.12, std.abs(heightAboveWater - 0.58));
      const shellFlecks =
        std.smoothstep(0.70, 0.90, nShell) * (0.28 + inTrough * 0.45 + wrackBand * 0.55) * detailFade;
      const mineralFlecks =
        std.smoothstep(0.72, 0.92, nMineral) * (0.35 + inTrough * 0.40) * detailFade;
      dryBase = std.mix(dryBase, SAND_SHELL, shellFlecks * 0.58);
      dryBase = std.mix(dryBase, SAND_MINERAL, mineralFlecks * 0.36);

      // Ripple troughs stay damp longer than wind-dried crests (wet troughs / dry crests!)
      const effectiveMoist = std.saturate(moisture + inTrough * 0.14 - (1.0 - inTrough) * 0.08);
      let albedo = std.mix(dryBase, DAMP_SAND, std.smoothstep(0.08, 0.52, effectiveMoist));
      albedo = std.mix(albedo, WET_SAND, std.smoothstep(0.42, 0.84, effectiveMoist));
      // Soft earthy mud occurs in natural organic patches, not a uniform black shoreline ring
      const mudPatch = std.smoothstep(0.58, 0.92, moisture) * std.smoothstep(0.32, 0.74, nMacro * 0.6 + nMed * 0.4);
      albedo = std.mix(albedo, WET_MUD, mudPatch * 0.75);

      // 2) Saltmarsh turf strictly inside the exact 3D marsh-grass bounds (NEVER paint bare sandbars/causeways green!)
      const isMarshZone =
        std.smoothstep(9.5, 13.5, v.world.x) *
        (1.0 - std.smoothstep(82.0, 90.0, v.world.x)) *
        std.smoothstep(-28.0, -22.0, v.world.z) *
        (1.0 - std.smoothstep(44.0, 52.0, v.world.z));
      const dryTerrain = 1.0 - std.smoothstep(0.008, 0.045, v.sim.y);
      const rawMarshTop =
        isMarshZone *
        dryTerrain *
        std.smoothstep(0.32, 0.48, v.world.y) *
        (1.0 - std.smoothstep(1.9, 2.4, v.world.y)) *
        (1.0 - std.smoothstep(0.05, 0.13, slope));
      const marshTop = std.smoothstep(0.20, 0.72, rawMarshTop);
      const marshBank =
        isMarshZone *
        std.smoothstep(0.04, 0.13, slope) *
        std.smoothstep(-0.08, 0.15, v.world.y) *
        (1 - std.smoothstep(0.75, 1.25, v.world.y));
      const marshFiber = 0.86 + nFine * 0.18 + nGrit * 0.10;
      // Ground between saltmarsh stems is pale sandy silt with a hint of olive litter, so it reads as sand
      const marshCol = std.mul(
        marshFiber,
        std.mix(MARSH_SILT, MARSH_TURF, std.saturate(0.10 + nMacro * 0.14 + nFine * 0.08)),
      );
      albedo = std.mix(albedo, PEAT_BANK, marshBank * 0.94);
      albedo = std.mix(albedo, marshCol, marshTop * 0.97);

      // 3) Rolling marram dune turf strictly under dense grass caps (NEVER stain exposed beach or blowout sand green!)
      const rightBankTurf =
        std.smoothstep(-18.5, -24.5, v.world.x) *
        std.smoothstep(-30.0, -24.0, v.world.z) *
        (1.0 - std.smoothstep(-2.0, 4.0, v.world.z)) *
        std.smoothstep(0.62, 1.05, v.world.y) *
        (1 - moisture);
      // Organic wind-scoured pale sand blowouts & bay-facing dune slip-faces (matches volumetric bay grass!)
      const blowoutNoise = perlin2d.sample(std.add(std.mul(0.044, xz), d.vec2f(-4.3, 8.7))) * 0.5 + 0.5;
      const blowoutFine = perlin2d.sample(std.add(std.mul(0.105, xz), d.vec2f(9.1, -3.5))) * 0.5 + 0.5;
      const bareField = blowoutNoise * 0.68 + blowoutFine * 0.32;
      // Bay-facing (-Z) steeper lower dune flanks expose clean bright dry sand right under the marram crowns
      // (strictly on sloped flanks — NEVER punch flat bare sand holes on grassy hilltops!)
      const bayFacing = std.saturate(-v.normal.z * 2.2);
      const slipFaceBlowout =
        bayFacing *
        std.smoothstep(0.06, 0.18, slope) *
        std.smoothstep(0.45, 1.15, v.world.y) *
        (1.0 - std.smoothstep(3.4, 5.2, v.world.y)) *
        std.smoothstep(0.20, 0.46, bareField);
      const sandBlowout = std.saturate(
        std.max(
          slipFaceBlowout,
          std.smoothstep(0.11, 0.24, slope) * std.smoothstep(0.50, 0.66, bareField),
        ),
      );
      const duneZone = std.smoothstep(23.0, 31.0, v.world.z + (nMacro - 0.5) * 6.0);
      // Keep green dune turf strictly inside the 3D grass shell bounds (SHELL_EXTENT = 158) and away from steep bare sand faces
      const inGrassBounds =
        (1.0 - std.smoothstep(144.0, 154.0, std.abs(v.world.x))) *
        (1.0 - std.smoothstep(144.0, 154.0, std.abs(v.world.z)));
      const rawDuneTurf =
        std.max(
          duneZone *
            std.smoothstep(1.25, 2.15, v.world.y) *
            (1 - moisture) *
            (1 - std.smoothstep(0.26, 0.42, slope)),
          rightBankTurf * 0.90,
        ) *
        (1 - sandBlowout) *
        inGrassBounds;
      // Only paint green turf soil deep under dense 3D grass so sparse edges & bare dunes stay 100% pure coastal sand!
      const duneTurf = std.smoothstep(0.32, 0.78, rawDuneTurf);

      const headlandHigh = std.smoothstep(2.4, 6.2, v.world.y);
      const pasturePatch = perlin2d.sample(std.add(std.mul(0.024, xz), d.vec2f(3.7, -5.2))) * 0.5 + 0.5;
      const scrubPatch = perlin2d.sample(std.add(std.mul(0.085, xz), d.vec2f(-9.1, 4.4))) * 0.5 + 0.5;
      const gorseScrub = std.smoothstep(0.58, 0.82, scrubPatch * 0.65 + nMed * 0.35) * (0.30 + headlandHigh * 0.55);
      const strawCrest = std.smoothstep(0.46, 0.82, pasturePatch * 0.5 + nMacro * 0.5) * std.smoothstep(1.5, 4.8, v.world.y);
      const gorseFlower = std.smoothstep(0.78, 0.92, nMed * 0.6 + nFine * 0.4) * gorseScrub;

      // Natural varied wind-swept grass contour bands + fibrous turf micro-texture matching 3D grass roots
      const grassBandMask = std.smoothstep(0.25, 0.78, nMacro);
      const grassContour = (rCrest - 0.5) * 0.20 * grassBandMask;
      const turfFiber = (nFine - 0.5) * 0.22 + nGrit * 0.14;

      let pastureCol = std.mix(PASTURE_GREEN, PASTURE_SUN, std.saturate(pasturePatch * 0.58 + nMacro * 0.42));
      pastureCol = std.mix(pastureCol, DUNE_STRAW, strawCrest * 0.50);
      pastureCol = std.mix(pastureCol, HEATHER_MOSS, std.smoothstep(0.42, 0.76, 1.0 - pasturePatch) * 0.54);
      pastureCol = std.mix(pastureCol, HEDGEROW_DARK, gorseScrub * 0.48);
      pastureCol = std.mix(pastureCol, GORSE_BLOOM, gorseFlower * 0.42);
      pastureCol = std.mul(std.clamp(0.90 + grassContour + turfFiber, 0.58, 1.22), pastureCol);
      // Between marram blades the ground is sand strewn with dry straw litter; only the high
      // headland plateaus carry short green pasture turf underneath
      let litterCol = std.mix(SAND_LITTER, DUNE_STRAW, std.smoothstep(0.35, 0.85, nMed * 0.6 + nFine * 0.4) * 0.55);
      litterCol = std.mul(std.clamp(0.92 + turfFiber, 0.70, 1.15), litterCol);
      const underGrass = std.mix(litterCol, pastureCol, std.smoothstep(4.5, 9.0, v.world.y) * 0.75);
      albedo = std.mix(albedo, underGrass, duneTurf * (0.86 + nMed * 0.14));

      // Soft grounding contact-shadow darkening along the sand edge where foreground & dune grass roots hug the sand
      const grassEdgeContact =
        std.smoothstep(0.08, 0.45, duneTurf) *
        (1.0 - std.smoothstep(0.55, 0.92, duneTurf)) *
        (0.55 + nMed * 0.45);
      albedo = std.mul(1.0 - grassEdgeContact * 0.28, albedo);

      // 4) Natural coastal rock outcrops on sheer cliff faces only (keep rolling dunes richly vegetated)
      const cliffMask = std.smoothstep(0.38, 0.58, slope) * std.smoothstep(3.2, 6.0, v.world.y);
      const rockFracture = 1.0 - std.abs(perlin2d.sample(d.vec2f(xz.x * 0.6, v.world.y * 0.45)));
      let cliffCol = std.mix(CLIFF_DARK, CLIFF_ROCK, nMed * 0.65 + nFine * 0.35);
      cliffCol = std.mix(cliffCol, CLIFF_OCHRE, nMacro * 0.42);
      cliffCol = std.mix(cliffCol, CLIFF_DARK, std.pow(rockFracture, 3.0) * 0.5);
      albedo = std.mix(albedo, cliffCol, cliffMask);

      // 5) Winding coastal dirt track leading from the timber slipway up over the right dunes & headland overlook
      const tTrack = std.clamp((v.world.z - d.f32(SLIPWAY.zEnd)) / 56.0, 0.0, 1.0);
      const trackCenterX = d.f32(SLIPWAY.x) - tTrack * 18.0 + std.sin(tTrack * 3.1) * 6.0;
      const onTrack =
        (1 - std.smoothstep(2.2, 4.2, std.abs(v.world.x - trackCenterX))) *
        std.smoothstep(d.f32(SLIPWAY.zEnd - 2), d.f32(SLIPWAY.zEnd + 2), v.world.z) *
        (1 - std.smoothstep(116.0, 122.0, v.world.z));
      albedo = std.mix(albedo, TRACK_DIRT, onTrack * 0.85);

      // Blend matte crushed-earth dirt under tire tracks on grass/dunes; on sand, only darken richly when wet!
      const isSand = (1 - marshTop) * (1 - duneTurf) * (1 - cliffMask);
      const rutWetness = std.smoothstep(0.08, 0.55, moisture);
      albedo = std.mix(albedo, TRACK_DIRT, rut * std.max(duneTurf, marshTop) * 0.70);
      albedo = std.mix(albedo, SUB_SAND, rut * isSand * (0.14 + rutWetness * 0.56));
      // Lighten dry crumbly sand pushed onto raised berm shoulders
      albedo = std.mix(albedo, SAND_WARM, berm * isSand * (1 - moisture * 0.7) * 0.34);

      // Dry sand ruts get subtle warm crease AO & grain-softened tread; damp/wet sand holds crisp staggered off-road lug blocks!
      const lugA = std.sin(xz.x * 18.0 + xz.y * 12.0) * 0.5 + 0.5;
      const lugB = std.sin(xz.x * 12.0 - xz.y * 18.0) * 0.5 + 0.5;
      const treadCrisp = 0.24 + rutWetness * 0.76; // dry loose sand crumbles and softens the lug imprint; damp sand holds it sharp
      const lugMark = std.smoothstep(0.28, 0.78, lugA * 0.55 + lugB * 0.45) * (0.65 + nFine * 0.35) * rut * detailFade * treadCrisp;
      const rutDarken = std.mix(d.f32(0.08), d.f32(0.42), rutWetness);
      const lugDarken = std.mix(d.f32(0.05), d.f32(0.16), rutWetness);
      const drySandMask = isSand * (1.0 - moisture * 0.75) * (1.0 - inPuddle) * detailFade;
      const rippleAO = (rCrest * 0.04 - inTrough * 0.11) * drySandMask;
      const grain =
        1 +
        nGrit * 0.14 +
        (nFine - 0.5) * 0.09 +
        rippleAO -
        rut * rutDarken -
        lugMark * lugDarken -
        inPuddle * 0.14 -
        meniscus * 0.07 +
        berm * 0.09;
      albedo = std.mul(std.clamp(grain, 0.36, 1.22), albedo);

      // Baked curvature: hollows, gullies and undercut banks collect shade, damp and darker silt;
      // wind-scoured crests and ridges dry out pale
      const cavity = std.smoothstep(0.004, 0.05, v.curv);
      const ridge = std.smoothstep(0.004, 0.05, -v.curv);
      const undercut = cavity * std.max(marshBank, std.smoothstep(0.12, 0.35, slope));
      albedo = std.mul(1.0 - cavity * 0.26 - undercut * 0.30 + ridge * 0.07 * isSand, albedo);
      albedo = std.mix(albedo, PEAT_BANK, undercut * 0.45);

      const cloudShadT = cloudShadowAt(xz, params.$.time);

      // AAA sunlit underwater caustics: dual-octave domain-warped filaments with subtle RGB chromatic dispersion
      const sunIntT = std.smoothstep(0.28, 0.65, shading.settings().sunIntensity);
      const underwater = std.smoothstep(0.012, 0.075, v.sim.y) * (1 - std.smoothstep(0.65, 1.95, v.sim.y)) * sunIntT;
      if (underwater > 0.005) {
        const tC = params.$.time * 0.78;
        const velShift = std.mul(0.22, v.vel);
        const cWarp = d.vec2f(
          perlin2d.sample(std.add(std.mul(0.65, xz), d.vec2f(tC * 0.45, -tC * 0.35))) * 0.55,
          perlin2d.sample(std.add(std.mul(0.65, xz), d.vec2f(-tC * 0.40 + 4.3, tC * 0.52 - 2.7))) * 0.55,
        );
        const cPos = std.add(std.add(std.mul(1.95, xz), cWarp), velShift);
        const cPos2 = std.add(std.mul(2.95, xz), std.mul(-0.65, cWarp));

        // Chromatic RGB phase offsets on primary caustic octave (reuses secondary octave cG2 for 38% fewer samples)
        const disp = d.vec2f(0.065, 0.038);
        const cR1 = 1.0 - std.abs(perlin2d.sample(std.add(std.add(cPos, disp), d.vec2f(tC, tC * 0.62))));
        const cG1 = 1.0 - std.abs(perlin2d.sample(std.add(cPos, d.vec2f(tC, tC * 0.62))));
        const cB1 = 1.0 - std.abs(perlin2d.sample(std.add(std.sub(cPos, disp), d.vec2f(tC, tC * 0.62))));
        const c2 = 1.0 - std.abs(perlin2d.sample(std.add(cPos2, d.vec2f(-tC * 0.85, tC * 0.92))));

        const webR = std.pow(std.saturate(cR1 * c2), 3.4);
        const webG = std.pow(std.saturate(cG1 * c2), 3.4);
        const webB = std.pow(std.saturate(cB1 * c2), 3.4);
        const clarity = underwater * (1 - std.saturate(v.sim.w * 1.45)) * (1.0 - cloudShadT * 0.68);
        const causticCol = std.mul(
          d.vec3f(webR * 1.06, webG * 1.02, webB * 0.90),
          d.vec3f(1.0, 0.95, 0.82),
        );
        // Brighten sunlit shallow sand floor + add sharp chromatic caustic web
        albedo = std.mix(albedo, DRY_SAND, underwater * 0.20);
        albedo = std.add(albedo, std.mul(clarity * 0.78, causticCol));
      }

      // Subtle delicate lacy foam edge where shoreline swash laps gently onto sandbars
      albedo = std.mix(albedo, FOAM_COLOR, swashEdge * 0.55 * (1 - marshTop) * (1 - duneTurf));

      // Analytical fragment normal mapping (ripple gradient + chevron lugs + micro-grit, zero 3x finite-diff overhead!)
      // Attenuated by uniform detailFade (zero distance moiré under TAA) and masked off turf/marsh/cliffs/puddles
      const ripScale = (1.18 - moisture * 0.55) * detailFade * isSand * (1.0 - inPuddle * 0.85);
      let dHx = rip.y * ripScale;
      let dHz = rip.z * ripScale;
      // Analytical staggered off-road lug normal inside carved ruts (softened on dry loose sand, crisp on damp cohesive sand)
      if (rut > 0.01 && detailFade > 0.02) {
        const cA = std.cos(xz.x * 18.0 + xz.y * 12.0) * 0.55;
        const cB = std.cos(xz.x * 12.0 - xz.y * 18.0) * 0.45;
        const lugS = 14.0 * (0.014 + rutWetness * 0.024) * rut * detailFade;
        dHx += (cA + cB * 0.7) * lugS;
        dHz += (cA * 0.7 - cB) * lugS;
      }
      // Lightweight near-field micro-grit normal perturbation
      if (detailFade > 0.05) {
        const gX = (nFine - 0.5) * 0.14 + nGrit * 0.11;
        const gZ = (nMed - 0.5) * 0.14 - nGrit * 0.11;
        dHx += gX * detailFade;
        dHz += gZ * detailFade;
      }
      const microN = std.normalize(std.add(v.normal, d.vec3f(-dHx, d.f32(0), -dHz)));
      const mirrorFlat = std.saturate(inPuddle * 0.88 + swashWet * 0.62 * (1 - marshTop) * (1 - duneTurf));
      const nrm = std.normalize(std.mix(microN, d.vec3f(0, 1, 0), mirrorFlat));

      const wetGloss = std.saturate(
        std.smoothstep(0.42, 0.88, moisture) * 0.72 * (1 - marshTop) * (1 - duneTurf) +
          meniscus * 0.50 +
          swashWet * 0.72 * (1 - marshTop) * (1 - duneTurf),
      );
      const roughness = std.mix(
        std.mix(d.f32(0.94), d.f32(0.14), wetGloss),
        d.f32(0.035),
        std.saturate(inPuddle + swashWet * 0.65) * (1 - marshTop) * (1 - duneTurf),
      );

      const mat = materials.glossy(albedo, roughness);
      const pt = shading.Point({
        position: v.world,
        normal: nrm,
        view: viewDir,
        uv: d.vec2f(0),
        uv1: d.vec2f(0),
      });
      let lit = shading.shade(mat, pt);

      // Subtle warm sand bounce-light in shaded dry sand hollows so shaded sand stays golden-taupe (NEVER icy sky-blue!)
      const sunSettingsT = shading.settings();
      const sunDirT = std.normalize(sunSettingsT.sunDirection);
      const sunIntH = sunSettingsT.sunIntensity;
      const isDayOrSunset = std.smoothstep(0.28, 0.55, sunIntH);
      const sunElev = sunDirT.y;
      const sandShadeMask = isSand * (1.0 - moisture * 0.65) * (1.0 - std.saturate(std.dot(nrm, sunDirT))) * isDayOrSunset;
      lit = std.add(lit, std.mul(sandShadeMask * 0.085, d.vec3f(0.95, 0.78, 0.48)));

      // Subtle view-dependent crystalline quartz sparkles on sunlit dry/damp sand grains
      const sandGlintMask = isSand * (1.0 - std.smoothstep(0.02, 0.09, v.sim.y)) * detailFade * isDayOrSunset * (1.0 - cloudShadT * 0.75);
      const halfSand = std.normalize(std.add(sunDirT, viewDir));
      const specCone = std.pow(std.saturate(std.dot(nrm, halfSand)), 12.0);
      const sparkA = perlin2d.sample(std.add(std.mul(58.0, xz), std.mul(2.8, viewDir.xz))) * 0.5 + 0.5;
      const sparkB = perlin2d.sample(std.add(std.mul(84.0, xz), d.vec2f(11.3, -7.9))) * 0.5 + 0.5;
      const quartzSpark = std.pow(std.smoothstep(0.66, 0.94, sparkA * sparkB * 1.55), 3.0) * specCone * sandGlintMask;
      lit = std.add(lit, std.mul(quartzSpark * 1.65, sunSettingsT.sunColor));

      // Close-range (< 15 m) individual quartz grain glints: each ~1 cm grain cell has its own random
      // facet, and only the few whose facet mirrors the sun into the eye flash
      const nearGlint = (1.0 - std.smoothstep(9.0, 15.0, dist)) * sandGlintMask * (1.0 - moisture * 0.6);
      if (nearGlint > 0.01) {
        const grainCell = std.floor(std.mul(95.0, xz));
        randf.seed2(std.mul(0.0137, grainCell));
        const isQuartz = std.step(0.93, randf.sample());
        const facet = std.normalize(d.vec3f(randf.sample() - 0.5, 1.1, randf.sample() - 0.5));
        const facetSpec = std.pow(std.saturate(std.dot(facet, halfSand)), 380.0);
        lit = std.add(lit, std.mul(isQuartz * facetSpec * nearGlint * 5.0, sunSettingsT.sunColor));
      }

      lit = applyCloudShadow(lit, cloudShadT, sunElev, isDayOrSunset);
      const mistColT = coastalMistColor(sunDirT, sunSettingsT.sunColor, sunIntH, viewDir);
      const mistAmtT = coastalMistFactor(v.world, params.$.tideY, dist, params.$.time, sunElev, isDayOrSunset);
      lit = std.mix(lit, mistColT, mistAmtT);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    inject: () => noiseCache.inject(),
    draw(pass) {
      pass.drawIndexed(GRID_INDICES);
    },
  };

  // 2. Crystal-Clear Sunlit Turquoise-Emerald Shallow Water Drawing
  const waterDrawing: passes.Drawing<typeof WaterVertex, d.Infer<typeof Seen>> = {
    label: 'estuary-water',
    Vertex: WaterVertex,
    indices: gridIndexBuf,
    blend: {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    },
    depthStencil: { depthWriteEnabled: false, depthCompare: 'less' },
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const iz = d.i32(vertexIndex / SIM_RES);
      const ix = d.i32(vertexIndex - d.u32(iz) * SIM_RES);
      const st = stateRead.$[vertexIndex];
      const v = velRead.$[vertexIndex];

      const wx = ((d.f32(ix) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
      const wz = ((d.f32(iz) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
      const wy = st.x + st.y + d.f32(0.008);
      const world = d.vec3f(wx, wy, wz);

      const dx = surfAt(ix + 1, iz) - surfAt(ix - 1, iz);
      const dz = surfAt(ix, iz + 1) - surfAt(ix, iz - 1);
      const normal = std.normalize(d.vec3f(-dx * 1.6, d.f32(2 * CELL_SIZE), -dz * 1.6));

      return WaterVertex({
        position: cameras.toClip(world),
        world,
        normal,
        waterDepth: st.y,
        silt: st.w,
        vel: d.vec2f(v),
      });
    },
    cutout: (v) => {
      'use gpu';
      return v.waterDepth < 0.003;
    },
    pixelOf: (v) => {
      'use gpu';
      const p = params.$;
      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewVec = std.div(toEye, dist);
      const xz = v.world.xz;

      // Crisp 3-layer capillary coastal ripples + subtle wind-gust shimmer
      const d1 = d.vec2f(p.time * 0.46, p.time * 0.28);
      const d2 = d.vec2f(-p.time * 0.31, p.time * 0.52);
      const d3 = d.vec2f(p.time * 0.88, -p.time * 0.62);
      const r1 = perlin2d.sample(std.add(std.mul(0.85, xz), d1));
      const r2 = perlin2d.sample(std.add(std.mul(2.4, xz), d2));
      const r3 = perlin2d.sample(std.add(std.mul(6.8, xz), d3));
      const rippleFade = std.saturate(1 - dist / 220.0);
      const speed = std.length(v.vel);
      const wakeBoost = 1.0 + std.saturate(speed * 1.1) * 0.85;
      const rx = (r1 * 0.52 + r2 * 0.36 + r3 * 0.26) * 0.092 * rippleFade * wakeBoost;
      const rz = (r2 * 0.48 - r1 * 0.38 + r3 * 0.28) * 0.092 * rippleFade * wakeBoost;
      const rippleN = std.normalize(std.add(v.normal, d.vec3f(rx, d.f32(0), rz)));

      // Fresnel sky-and-cloud reflection
      const ndotv = std.saturate(std.dot(rippleN, viewVec));
      const fresnel = 0.025 + 0.975 * std.pow(1 - ndotv, 4.6);
      const reflDir = std.reflect(std.mul(-1, viewVec), rippleN);
      const skyRefl = environment.reflection(reflDir, d.f32(0.025));

      // Physically lit water body & foam (adapts naturally from sunlit midday to moonlit night)
      const sunSettings = shading.settings();
      const sunDir = std.normalize(sunSettings.sunDirection);
      const sunIntW = sunSettings.sunIntensity;
      const isDayW = std.smoothstep(0.28, 0.55, sunIntW);
      const sunElev = sunDir.y;
      const cloudShadW = cloudShadowAt(xz, p.time);
      const sunVis = 1.0 - cloudShadW * 0.72;

      const waterLight = std.clamp(
        std.add(
          std.mul(0.55, environment.irradiance(d.vec3f(0, 1, 0))),
          std.mul(std.saturate(sunDir.y) * sunIntW * 0.40 * sunVis, sunSettings.sunColor),
        ),
        d.vec3f(0.05, 0.08, 0.14),
        d.vec3f(1.28, 1.28, 1.28),
      );

      // Luminous turquoise-emerald Beer-Lambert tint + subsurface sun glow + billowing tan-ochre silt clouds
      const depthFactor = 1 - std.exp(-v.waterDepth * 1.42);
      let bodyColor = std.mix(SHALLOW_TINT, DEEP_WATER, depthFactor);
      const sunLookW = std.pow(std.saturate(std.dot(std.mul(-1, viewVec), sunDir)), 3.2);
      const shallowGlow =
        (1.0 - std.smoothstep(0.18, 1.35, v.waterDepth)) *
        (0.24 + sunLookW * 0.55 + std.saturate(speed * 0.5) * 0.32) *
        isDayW *
        sunVis;
      bodyColor = std.mix(bodyColor, SHALLOW_SSS, std.saturate(shallowGlow * 0.62));

      const siltBillow = std.saturate(0.55 + r1 * 0.35 + r2 * 0.45 + r3 * 0.25);
      const siltCloud = std.saturate(v.silt * 1.85 * siltBillow);
      const siltTone = std.mix(SILT_PLUME, SILT_LIT, std.smoothstep(0.35, 0.9, siltBillow));
      bodyColor = std.mix(bodyColor, siltTone, siltCloud * 0.94);
      bodyColor = std.mul(bodyColor, waterLight);

      // Dual-scale sun/moon glints: silky broad highlight + razor-sharp diamond capillary sparkles
      const halfVec = std.normalize(std.add(sunDir, viewVec));
      const ndoth = std.saturate(std.dot(rippleN, halfVec));
      const broadSpec = std.pow(ndoth, 140.0) * (0.55 + sunIntW * 0.65);
      const sparkleSpec = std.pow(ndoth, 580.0) * (1.8 + sunIntW * 2.6) * rippleFade;
      const sunGlint = std.mul((broadSpec + sparkleSpec) * sunVis, sunSettings.sunColor);

      // Crisp lacy noise-broken whitewater wake foam + rhythmic pulsing shoreline swash foam
      const foamLace = std.smoothstep(0.00, 0.44, r2 * 0.52 + r3 * 0.58 + 0.24);
      const wakeFoam = std.smoothstep(0.20, 0.98, speed) * foamLace * 0.96;
      const shorePulse = std.sin(p.time * 0.96 + perlin2d.sample(std.mul(0.09, xz)) * 4.2 + xz.x * 0.08) * 0.5 + 0.5;
      const lapBand = 0.055 + shorePulse * 0.048;
      const lapFoam =
        std.smoothstep(lapBand, 0.006, v.waterDepth) *
        std.smoothstep(0.18, 0.68, r3 * 0.5 + 0.5) *
        (0.42 + shorePulse * 0.36);
      const foam = std.saturate(wakeFoam + lapFoam);
      const litFoam = std.mul(FOAM_COLOR, waterLight);

      let color = std.add(std.mix(bodyColor, skyRefl, fresnel), sunGlint);
      color = std.mix(color, litFoam, foam);
      color = applyCloudShadow(color, cloudShadW * 0.65, sunElev, isDayW);

      // Height-stratified coastal sea-mist at any sun hour
      const mistColW = coastalMistColor(sunDir, sunSettings.sunColor, sunIntW, viewVec);
      const mistAmtW = coastalMistFactor(v.world, p.tideY, dist, p.time, sunElev, isDayW);
      color = std.mix(color, mistColW, mistAmtW);
      color = applyAerial(color, v.world);

      // Crystal-clear shallow transparency that smoothly reaches opaque 1.0 in deep open sea (zero seam at ±140 m!)
      const edgeFeather = std.smoothstep(0.003, 0.065, v.waterDepth);
      const deepOpaque = std.smoothstep(0.85, 1.85, v.waterDepth);
      const alpha = std.saturate(
        std.max(
          deepOpaque,
          edgeFeather * (0.30 + depthFactor * 0.58 + siltCloud * 0.66 + fresnel * 0.52 + foam * 0.92),
        ),
      );
      return Seen({ color: d.vec4f(color, alpha) });
    },
    color: passes.shaded,
    inject: () => (cfg) => cfg.pipe(noiseCache.inject()).pipe(sky.inject()),
    draw(pass) {
      pass.drawIndexed(GRID_INDICES);
    },
  };

  // 3. Distant Coastal Ocean Horizon Skirt
  const horizonDrawing: passes.Drawing<typeof HorizonVertex, d.Infer<typeof Seen>> = {
    label: 'horizon-sea',
    Vertex: HorizonVertex,
    at: (vertexIndex: number, _instanceIndex: number) => {
      'use gpu';
      const corners = [
        d.vec2f(-1400, -1400),
        d.vec2f(1400, -1400),
        d.vec2f(-1400, 1400),
        d.vec2f(1400, -1400),
        d.vec2f(1400, 1400),
        d.vec2f(-1400, 1400),
      ];
      const c = corners[vertexIndex];
      const world = d.vec3f(c.x, params.$.tideY + d.f32(0.004), c.y);
      return HorizonVertex({ position: cameras.toClip(world), world });
    },
    cutout: (v) => {
      'use gpu';
      return (
        std.abs(v.world.x) < d.f32(HALF_WORLD - 1.2) &&
        std.abs(v.world.z) < d.f32(HALF_WORLD - 1.2)
      );
    },
    pixelOf: (v) => {
      'use gpu';
      const p = params.$;
      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewVec = std.div(toEye, dist);
      const xz = v.world.xz;

      // Exact same 3-layer Perlin capillary ripples, lighting, and haze as main waterDrawing (zero seam at ±140 m!)
      const d1 = d.vec2f(p.time * 0.42, p.time * 0.26);
      const d2 = d.vec2f(-p.time * 0.28, p.time * 0.48);
      const d3 = d.vec2f(p.time * 0.78, -p.time * 0.55);
      const r1 = perlin2d.sample(std.add(std.mul(0.85, xz), d1));
      const r2 = perlin2d.sample(std.add(std.mul(2.3, xz), d2));
      const r3 = perlin2d.sample(std.add(std.mul(6.2, xz), d3));
      const rippleFade = std.saturate(1 - dist / 220.0);
      const rx = (r1 * 0.55 + r2 * 0.35 + r3 * 0.22) * 0.085 * rippleFade;
      const rz = (r2 * 0.5 - r1 * 0.4 + r3 * 0.25) * 0.085 * rippleFade;
      const rippleN = std.normalize(d.vec3f(rx, d.f32(1), rz));

      const ndotv = std.saturate(std.dot(rippleN, viewVec));
      const fresnel = 0.025 + 0.975 * std.pow(1 - ndotv, 4.6);
      const reflDir = std.reflect(std.mul(-1, viewVec), rippleN);
      const refl = environment.reflection(reflDir, d.f32(0.03));

      const sunSettingsH = shading.settings();
      const sunDir = std.normalize(sunSettingsH.sunDirection);
      const sunIntO = sunSettingsH.sunIntensity;
      const isDayO = std.smoothstep(0.28, 0.55, sunIntO);
      const sunElev = sunDir.y;
      const cloudShadO = cloudShadowAt(xz, p.time);
      const sunVisO = 1.0 - cloudShadO * 0.68;

      const waterLight = std.clamp(
        std.add(
          std.mul(0.55, environment.irradiance(d.vec3f(0, 1, 0))),
          std.mul(std.saturate(sunElev) * sunIntO * 0.40 * sunVisO, sunSettingsH.sunColor),
        ),
        d.vec3f(0.05, 0.08, 0.14),
        d.vec3f(1.25, 1.25, 1.25),
      );
      const bodyColor = std.mul(DEEP_WATER, waterLight);

      const halfVec = std.normalize(std.add(sunDir, viewVec));
      const spec = std.pow(std.saturate(std.dot(rippleN, halfVec)), 260.0) * (1.2 + sunIntO * 1.4) * rippleFade * sunVisO;
      const sunGlint = std.mul(spec, sunSettingsH.sunColor);

      let col = std.add(std.mix(bodyColor, refl, fresnel), sunGlint);
      col = applyCloudShadow(col, cloudShadO * 0.65, sunElev, isDayO);
      const mistColO = coastalMistColor(sunDir, sunSettingsH.sunColor, sunIntO, viewVec);
      const mistAmtO = coastalMistFactor(v.world, p.tideY, dist, p.time, sunElev, isDayO);
      col = std.mix(col, mistColO, mistAmtO);
      col = applyAerial(col, v.world);
      return Seen({ color: d.vec4f(col, 1) });
    },
    color: passes.shaded,
    inject: () => (cfg) => cfg.pipe(noiseCache.inject()).pipe(sky.inject()),
    draw(pass) {
      pass.draw(6);
    },
  };

  return {
    terrainDrawing,
    waterDrawing,
    horizonDrawing,
    update(time: number, tideY: number, debugMode: SimDebugMode) {
      params.patch({ time, tideY, debugMode: debugModeToId(debugMode) });
    },
    destroy() {
      gridIndexBuf.destroy();
      curvBuf.destroy();
    },
  };
}
