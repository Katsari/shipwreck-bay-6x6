import { srgbToLinear } from '@typegpu/color';
import {
  cameras,
  environment,
  materials,
  passes,
  shading,
  type Environment,
} from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { CELL_SIZE, HALF_WORLD, SIM_RES, SLIPWAY, WORLD_SIZE } from '../sim/estuary-field.ts';
import type { SimDebugMode, WaterMudSim } from './water-mud-sim.ts';

const GRID_QUADS = (SIM_RES - 1) * (SIM_RES - 1);
const GRID_INDICES = GRID_QUADS * 6;

// Grounded, realistic coastal linear albedos (warm natural sand -> damp taupe -> earthy brown mud, NEVER black rings!)
const DRY_SAND = srgbToLinear(d.vec3f(0.76, 0.69, 0.55));
const DAMP_SAND = srgbToLinear(d.vec3f(0.55, 0.48, 0.36));
const WET_SAND = srgbToLinear(d.vec3f(0.40, 0.35, 0.26));
const WET_MUD = srgbToLinear(d.vec3f(0.28, 0.24, 0.18));
const PEAT_BANK = srgbToLinear(d.vec3f(0.18, 0.15, 0.11));
const MARSH_TURF = srgbToLinear(d.vec3f(0.24, 0.30, 0.13));
const MARSH_GOLD = srgbToLinear(d.vec3f(0.44, 0.42, 0.20));
const PASTURE_GREEN = srgbToLinear(d.vec3f(0.24, 0.35, 0.15));
const PASTURE_SUN = srgbToLinear(d.vec3f(0.42, 0.45, 0.21));
const HEDGEROW_DARK = srgbToLinear(d.vec3f(0.12, 0.18, 0.08));
const CLIFF_ROCK = srgbToLinear(d.vec3f(0.32, 0.29, 0.25));
const CLIFF_OCHRE = srgbToLinear(d.vec3f(0.42, 0.35, 0.27));
const CLIFF_DARK = srgbToLinear(d.vec3f(0.16, 0.15, 0.14));
const TRACK_DIRT = srgbToLinear(d.vec3f(0.50, 0.43, 0.32));

const SILT_PLUME = srgbToLinear(d.vec3f(0.66, 0.52, 0.31));
const SILT_LIT = srgbToLinear(d.vec3f(0.76, 0.62, 0.40));
const SHALLOW_TINT = srgbToLinear(d.vec3f(0.14, 0.56, 0.48));
const DEEP_WATER = srgbToLinear(d.vec3f(0.05, 0.30, 0.42));
const FOAM_COLOR = srgbToLinear(d.vec3f(0.95, 0.97, 0.99));
const HAZE_DAY = srgbToLinear(d.vec3f(0.62, 0.78, 0.89));
const HAZE_GOLD = srgbToLinear(d.vec3f(0.84, 0.58, 0.38));
const HAZE_NIGHT = srgbToLinear(d.vec3f(0.04, 0.07, 0.14));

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

  const mudAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    return stateRead.$[d.u32(cz) * SIM_RES + d.u32(cx)].x;
  };

  const surfAt = (ix: number, iz: number) => {
    'use gpu';
    const cx = std.clamp(ix, 0, SIM_RES - 1);
    const cz = std.clamp(iz, 0, SIM_RES - 1);
    const s = stateRead.$[d.u32(cz) * SIM_RES + d.u32(cx)];
    return s.x + s.y;
  };

  // Multi-scale micro-relief height for fragment normal mapping (sand ripples, cliff strata, chevron treads)
  const microHeight = (xz: d.v2f, y: number, moisture: number, rut: number, detailFade: number) => {
    'use gpu';
    const ripple =
      std.sin(xz.x * 3.8 + xz.y * 2.4 + perlin2d.sample(std.mul(0.52, xz)) * 3.2) *
      0.019 *
      (1 - moisture * 0.45);
    const lump = perlin2d.sample(std.mul(2.2, xz)) * 0.02 * (0.45 + moisture * 0.75);
    const grit = perlin2d.sample(std.mul(15.0, xz)) * 0.009 * detailFade;
    // Directional chevron tire lug imprints inside carved ruts
    const chevA = std.sin(xz.x * 16.0 + xz.y * 16.0);
    const chevB = std.sin(xz.x * 16.0 - xz.y * 16.0);
    const lug = (chevA * 0.6 + chevB * 0.4) * 0.030 * rut * detailFade;
    const strata = std.sin(y * 7.5 + perlin2d.sample(std.mul(0.25, xz)) * 2.5) * 0.025 * std.smoothstep(2.5, 5.5, y);
    return ripple + lump + grit + lug + strata;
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
      const normal = std.normalize(d.vec3f(-dx, d.f32(2 * CELL_SIZE), -dz));

      return TerrainVertex({
        position: cameras.toClip(world),
        world,
        normal,
        sim: d.vec4f(st.x - baseH, st.y, st.z, st.w),
        vel: d.vec2f(v),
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

      // Multi-scale coastal surface noise
      const nMacro = perlin2d.sample(std.mul(0.06, xz)) * 0.5 + 0.5;
      const nMed = perlin2d.sample(std.add(std.mul(0.55, xz), d.vec2f(5.1, -3.4))) * 0.5 + 0.5;
      const nFine = perlin2d.sample(std.add(std.mul(3.4, xz), d.vec2f(17.3, 9.2))) * 0.5 + 0.5;
      const nGrit = perlin2d.sample(std.mul(18.0, xz)) * detailFade;

      // Broad organic moisture variation so sand -> damp sand -> mud transitions feather naturally (zero hard lines!)
      const moisture = std.saturate(v.sim.z + (nMacro - 0.5) * 0.32 + (nMed - 0.5) * 0.18);
      const rut = std.saturate(-v.sim.x * 11.5);
      const berm = std.saturate(v.sim.x * 8.5);

      // Wet micro-puddles in mudflats and inside depressed tire ruts (only where soil is genuinely wet, never on dry grass!)
      const puddleNoise = perlin2d.sample(std.mul(0.48, xz)) * 0.5 + 0.5;
      const inPuddle = std.saturate(
        std.smoothstep(0.62, 0.90, moisture) * std.smoothstep(0.52, 0.30, puddleNoise) +
          rut * std.smoothstep(0.38, 0.72, moisture) * 0.85,
      );

      // Soft, natural capillary damp sand band where water laps against sandbars (never a black outline!)
      const heightAboveWater = v.world.y - params.$.tideY;
      const meniscus =
        std.smoothstep(0.26, -0.04, heightAboveWater) *
        (1 - std.smoothstep(0.0, 0.16, v.sim.y)) *
        (0.65 + nMed * 0.35);

      // 1) Organic warm dry sand -> damp golden-taupe beach -> wet sand -> patchy earthy tidal mud
      let albedo = std.mix(DRY_SAND, DAMP_SAND, std.smoothstep(0.08, 0.52, moisture));
      albedo = std.mix(albedo, WET_SAND, std.smoothstep(0.42, 0.84, moisture));
      // Soft earthy mud occurs in natural organic patches, not a uniform black shoreline ring
      const mudPatch = std.smoothstep(0.58, 0.92, moisture) * std.smoothstep(0.32, 0.74, nMacro * 0.6 + nMed * 0.4);
      albedo = std.mix(albedo, WET_MUD, mudPatch * 0.75);

      // 2) Continuous lush velvety saltmarsh turf on flat SCREEN-LEFT (+X) islands + sharp dark eroded peaty mudbanks
      const isMarshZone = std.smoothstep(9.0, 18.0, v.world.x) * std.smoothstep(-30.0, -14.0, v.world.z);
      const marshTop = isMarshZone * std.smoothstep(0.32, 0.50, v.world.y) * (1 - std.smoothstep(0.05, 0.14, slope));
      const marshBank =
        isMarshZone *
        std.smoothstep(0.04, 0.13, slope) *
        std.smoothstep(-0.08, 0.15, v.world.y) *
        (1 - std.smoothstep(0.75, 1.25, v.world.y));
      const marshCol = std.mix(MARSH_TURF, MARSH_GOLD, std.saturate(nMacro * 0.55 + nMed * 0.35 + nFine * 0.18));
      albedo = std.mix(albedo, PEAT_BANK, marshBank * 0.94);
      albedo = std.mix(albedo, marshCol, marshTop * 0.96);

      // 3) Rolling marram dune turf (-X) & drivable coastal headland organic pastures & gorse scrub
      const rightBankTurf =
        std.smoothstep(-12.0, -22.0, v.world.x) *
        std.smoothstep(0.36, 0.72, v.world.y) *
        (1 - moisture);
      const duneTurf = std.max(
        std.smoothstep(0.95, 2.1, v.world.y) * (1 - moisture) * (1 - std.smoothstep(0.11, 0.24, slope)),
        rightBankTurf * 0.72,
      );
      const headlandHigh = std.smoothstep(3.2, 6.2, v.world.y);
      const pasturePatch = perlin2d.sample(std.add(std.mul(0.022, xz), d.vec2f(3.7, -5.2))) * 0.5 + 0.5;
      const gorseScrub = std.smoothstep(0.58, 0.80, nMed) * headlandHigh;
      let pastureCol = std.mix(PASTURE_GREEN, PASTURE_SUN, std.saturate(pasturePatch * 0.65 + nMacro * 0.35));
      pastureCol = std.mix(pastureCol, HEDGEROW_DARK, gorseScrub * 0.55);
      albedo = std.mix(albedo, pastureCol, duneTurf * (0.78 + nMed * 0.20));

      // 4) Natural coastal rock outcrops on very steep dune/bank faces (fractured stone, no zebra stripes)
      const cliffMask = std.smoothstep(0.24, 0.42, slope) * std.smoothstep(2.2, 4.5, v.world.y);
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

      // Blend matte crushed-earth dirt under tire tracks on grass/dunes (realistic off-road tracks, never wet puddles!)
      albedo = std.mix(albedo, TRACK_DIRT, rut * std.max(duneTurf, marshTop) * 0.62);

      // Darken carved ruts with crisp chevron lug contrast on dry sand, grass, and wet mud
      const lugMark = (std.sin(xz.x * 16.0 + xz.y * 16.0) * 0.5 + 0.5) * rut * detailFade;
      const rutDarken = std.mix(d.f32(0.24), d.f32(0.44), std.smoothstep(0.15, 0.55, moisture));
      const grain =
        1 +
        nGrit * 0.12 +
        (nFine - 0.5) * 0.09 -
        rut * rutDarken -
        lugMark * 0.14 -
        inPuddle * 0.14 -
        meniscus * 0.07 +
        berm * 0.08;
      albedo = std.mul(std.clamp(grain, 0.42, 1.18), albedo);

      // Sunlit golden sandbed caustics dancing beneath crystal-clear shallow water (fade out cleanly at night)
      const sunIntT = std.smoothstep(0.28, 0.65, shading.settings().sunIntensity);
      const underwater = std.smoothstep(0.015, 0.09, v.sim.y) * (1 - std.smoothstep(0.75, 1.85, v.sim.y)) * sunIntT;
      if (underwater > 0.005) {
        const tC = params.$.time * 0.65;
        const c1 = 1.0 - std.abs(perlin2d.sample(std.add(std.mul(1.35, xz), d.vec2f(tC, tC * 0.6))));
        const c2 = 1.0 - std.abs(perlin2d.sample(std.add(std.mul(2.1, xz), d.vec2f(-tC * 0.8, tC * 0.9))));
        const causticWeb = std.pow(std.saturate(c1 * c2), 2.4) * underwater * (1 - std.saturate(v.sim.w * 1.4));
        // Subtle warm golden sunlit sand floor + sparkling caustic web
        albedo = std.mix(albedo, DRY_SAND, underwater * 0.16);
        albedo = std.add(albedo, std.mul(causticWeb * 0.36, d.vec3f(1.0, 0.92, 0.72)));
      }

      // Fragment-space normal mapping via finite differences of microHeight
      const eps = d.f32(0.06);
      const hC = microHeight(xz, v.world.y, moisture, rut, detailFade);
      const hX = microHeight(std.add(xz, d.vec2f(eps, 0)), v.world.y, moisture, rut, detailFade);
      const hZ = microHeight(std.add(xz, d.vec2f(0, eps)), v.world.y, moisture, rut, detailFade);
      const microN = std.normalize(
        std.add(v.normal, d.vec3f((hC - hX) / eps, d.f32(0), (hC - hZ) / eps)),
      );
      const nrm = std.normalize(std.mix(microN, d.vec3f(0, 1, 0), inPuddle * 0.88));

      const wetGloss = std.saturate(
        std.smoothstep(0.42, 0.88, moisture) * 0.72 * (1 - marshTop) * (1 - duneTurf) + meniscus * 0.45,
      );
      const roughness = std.mix(
        std.mix(d.f32(0.94), d.f32(0.18), wetGloss),
        d.f32(0.035),
        inPuddle * (1 - marshTop) * (1 - duneTurf),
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

      // Time-of-day atmospheric perspective + low morning marsh mist + warm Mie sun-haze glow
      const sunSettingsT = shading.settings();
      const sunDirT = std.normalize(sunSettingsT.sunDirection);
      const sunIntH = sunSettingsT.sunIntensity;
      const isDayOrSunset = std.smoothstep(0.28, 0.55, sunIntH);
      const sunElev = sunDirT.y;
      const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDayOrSunset;
      const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDayOrSunset;
      let hazeCol = std.mix(std.mix(HAZE_NIGHT, HAZE_GOLD, goldF), HAZE_DAY, dayF);

      // Warm coastal Mie forward-scattering when looking toward the low morning or sunset sun
      const sunLook = std.pow(std.saturate(std.dot(std.mul(-1, viewDir), sunDirT)), 5.0);
      const lowSunWarmth = (1.0 - std.smoothstep(0.18, 0.52, sunElev)) * isDayOrSunset;
      hazeCol = std.add(hazeCol, std.mul(sunLook * (0.28 + lowSunWarmth * 0.45), sunSettingsT.sunColor));

      // Low-lying morning marsh mist drifting softly over cool creeks & flats (0..1.9 m, burns off toward noon)
      const mistTime = params.$.time * 0.055;
      const mistDrift =
        perlin2d.sample(std.add(std.mul(0.032, xz), d.vec2f(mistTime, mistTime * 0.45))) * 0.5 + 0.5;
      const mistHeight = std.exp(-std.max(d.f32(0), v.world.y - params.$.tideY) * 1.15);
      const mistDist = std.smoothstep(14.0, 95.0, dist);
      const morningMistAmt = (0.14 + lowSunWarmth * 0.24) * mistHeight * mistDist * (0.55 + mistDrift * 0.65);

      const haze = std.saturate(std.smoothstep(85.0, 320.0, dist) * 0.48 + morningMistAmt);
      lit = std.mix(lit, hazeCol, haze);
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

      // Crisp 3-layer capillary coastal ripples
      const d1 = d.vec2f(p.time * 0.42, p.time * 0.26);
      const d2 = d.vec2f(-p.time * 0.28, p.time * 0.48);
      const d3 = d.vec2f(p.time * 0.78, -p.time * 0.55);
      const r1 = perlin2d.sample(std.add(std.mul(0.85, xz), d1));
      const r2 = perlin2d.sample(std.add(std.mul(2.3, xz), d2));
      const r3 = perlin2d.sample(std.add(std.mul(6.2, xz), d3));
      const rippleFade = std.saturate(1 - dist / 220.0);
      const rx = (r1 * 0.55 + r2 * 0.35 + r3 * 0.22) * 0.085 * rippleFade;
      const rz = (r2 * 0.5 - r1 * 0.4 + r3 * 0.25) * 0.085 * rippleFade;
      const rippleN = std.normalize(std.add(v.normal, d.vec3f(rx, d.f32(0), rz)));

      // Fresnel sky-and-cloud reflection
      const ndotv = std.saturate(std.dot(rippleN, viewVec));
      const fresnel = 0.025 + 0.975 * std.pow(1 - ndotv, 4.6);
      const reflDir = std.reflect(std.mul(-1, viewVec), rippleN);
      const skyRefl = environment.reflection(reflDir, d.f32(0.03));

      // Physically lit water body & foam (adapts naturally from sunlit midday to moonlit night — never glows at night!)
      const sunSettings = shading.settings();
      const sunDir = std.normalize(sunSettings.sunDirection);
      const sunIntW = sunSettings.sunIntensity;
      const isDayW = std.smoothstep(0.28, 0.55, sunIntW);
      const waterLight = std.clamp(
        std.add(
          std.mul(0.55, environment.irradiance(d.vec3f(0, 1, 0))),
          std.mul(std.saturate(sunDir.y) * sunIntW * 0.38, sunSettings.sunColor),
        ),
        d.vec3f(0.05, 0.08, 0.14),
        d.vec3f(1.25, 1.25, 1.25),
      );

      // Luminous turquoise-emerald Beer-Lambert tint + rich volumetric billowing tan-ochre silt clouds
      const depthFactor = 1 - std.exp(-v.waterDepth * 1.42);
      let bodyColor = std.mix(SHALLOW_TINT, DEEP_WATER, depthFactor);
      const siltBillow = std.saturate(0.55 + r1 * 0.35 + r2 * 0.45 + r3 * 0.25);
      const siltCloud = std.saturate(v.silt * 1.85 * siltBillow);
      const siltTone = std.mix(SILT_PLUME, SILT_LIT, std.smoothstep(0.35, 0.9, siltBillow));
      bodyColor = std.mix(bodyColor, siltTone, siltCloud * 0.94);
      bodyColor = std.mul(bodyColor, waterLight);

      // Crisp sparkling sun / moon glints
      const halfVec = std.normalize(std.add(sunDir, viewVec));
      const spec = std.pow(std.saturate(std.dot(rippleN, halfVec)), 260.0) * (1.2 + sunIntW * 1.4);
      const sunGlint = std.mul(spec, sunSettings.sunColor);

      // Crisp lacy noise-broken whitewater wake foam (lit by scene light!)
      const speed = std.length(v.vel);
      const foamLace = std.smoothstep(0.02, 0.46, r2 * 0.55 + r3 * 0.55 + 0.24);
      const wakeFoam = std.smoothstep(0.24, 1.05, speed) * foamLace * 0.94;
      const lapFoam =
        std.smoothstep(0.065, 0.008, v.waterDepth) *
        std.smoothstep(0.26, 0.72, r3 * 0.5 + 0.5) *
        0.26;
      const foam = std.saturate(wakeFoam + lapFoam);
      const litFoam = std.mul(FOAM_COLOR, waterLight);

      let color = std.add(std.mix(bodyColor, skyRefl, fresnel), sunGlint);
      color = std.mix(color, litFoam, foam);

      // Time-of-day water haze + low morning creek mist + warm Mie sun-haze glow
      const sunElev = sunDir.y;
      const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDayW;
      const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDayW;
      let hazeCol = std.mix(std.mix(HAZE_NIGHT, HAZE_GOLD, goldF), HAZE_DAY, dayF);
      const sunLookW = std.pow(std.saturate(std.dot(std.mul(-1, viewVec), sunDir)), 5.0);
      const lowSunW = (1.0 - std.smoothstep(0.18, 0.52, sunElev)) * isDayW;
      hazeCol = std.add(hazeCol, std.mul(sunLookW * (0.28 + lowSunW * 0.45), sunSettings.sunColor));

      const mistDriftW =
        perlin2d.sample(std.add(std.mul(0.032, xz), d.vec2f(p.time * 0.055, p.time * 0.025))) * 0.5 + 0.5;
      const waterMist = (0.12 + lowSunW * 0.20) * std.smoothstep(18.0, 110.0, dist) * (0.55 + mistDriftW * 0.65);

      const haze = std.saturate(std.smoothstep(110.0, 560.0, dist) * 0.72 + waterMist * (1.0 - std.smoothstep(110.0, 260.0, dist)));
      color = std.mix(color, hazeCol, haze);

      // Crystal-clear shallow transparency that smoothly reaches opaque 1.0 in deep open sea (zero seam at ±140 m!)
      const edgeFeather = std.smoothstep(0.003, 0.07, v.waterDepth);
      const deepOpaque = std.smoothstep(0.85, 1.85, v.waterDepth);
      const alpha = std.saturate(
        std.max(
          deepOpaque,
          edgeFeather * (0.32 + depthFactor * 0.56 + siltCloud * 0.66 + fresnel * 0.50 + foam * 0.90),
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
      const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDayO;
      const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDayO;
      const hazeCol = std.mix(std.mix(HAZE_NIGHT, HAZE_GOLD, goldF), HAZE_DAY, dayF);

      const waterLight = std.clamp(
        std.add(
          std.mul(0.55, environment.irradiance(d.vec3f(0, 1, 0))),
          std.mul(std.saturate(sunElev) * sunIntO * 0.38, sunSettingsH.sunColor),
        ),
        d.vec3f(0.05, 0.08, 0.14),
        d.vec3f(1.25, 1.25, 1.25),
      );
      const bodyColor = std.mul(DEEP_WATER, waterLight);

      const halfVec = std.normalize(std.add(sunDir, viewVec));
      const spec = std.pow(std.saturate(std.dot(rippleN, halfVec)), 260.0) * (1.2 + sunIntO * 1.4) * rippleFade;
      const sunGlint = std.mul(spec, sunSettingsH.sunColor);

      let col = std.add(std.mix(bodyColor, refl, fresnel), sunGlint);
      const sunLookO = std.pow(std.saturate(std.dot(std.mul(-1, viewVec), sunDir)), 5.0);
      const lowSunO = (1.0 - std.smoothstep(0.18, 0.52, sunElev)) * isDayO;
      const hazeColO = std.add(hazeCol, std.mul(sunLookO * (0.28 + lowSunO * 0.45), sunSettingsH.sunColor));
      const haze = std.smoothstep(110.0, 560.0, dist) * 0.72;
      col = std.mix(col, hazeColO, haze);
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
    },
  };
}
