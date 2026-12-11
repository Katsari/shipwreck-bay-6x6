import { srgbToLinear } from '@typegpu/color';
import { cameras, passes, shading, type Environment } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { CELL_SIZE, HALF_WORLD, SIM_RES, SLIPWAY, WORLD_SIZE } from '../sim/estuary-field.ts';
import {
  applyCloudShadow,
  cloudShadowAt,
  coastalMistColor,
  coastalMistFactor,
} from './atmosphere.ts';
import type { WaterMudSim } from './water-mud-sim.ts';

// High-Performance Crisp Volumetric Shell-Textured Coastal Grass:
// - 10 stacked height shells drawn TOP-TO-BOTTOM for fast depth rejection (55-60 FPS).
// - Per-pixel high-res persistent tire flattening (st.w) & live wetness (st.z + st.y) from sim.stateRead:
//   tires carve crisp flattened grass tracks that stay laid down, and wet tires / pushed waves
//   darken grass into glossy wet emerald-olive with crisp sunlight sheen.
// - Smooth, organic feathered grass-to-sand transition (zero blocky grid steps or black pepper dots).
// - Per-strand radial spine shading for crisp, sharp blades up close.

const SHELL_RES = 128;
const SHELL_QUADS = (SHELL_RES - 1) * (SHELL_RES - 1);
const SHELL_INDICES = SHELL_QUADS * 6;
const SHELL_COUNT = 12;
const SHELL_EXTENT = 158;

// Reference-matched coastal palette (linear RGB)
const GRASS_ROOT = srgbToLinear(d.vec3f(0.11, 0.14, 0.06));
const GRASS_EDGE_WARM = srgbToLinear(d.vec3f(0.46, 0.43, 0.28)); // soft sunlit straw/sand blend at edges
const MARRAM_OLIVE = srgbToLinear(d.vec3f(0.26, 0.34, 0.16));
const MARRAM_SAGE = srgbToLinear(d.vec3f(0.23, 0.32, 0.18));
const MARRAM_STRAW = srgbToLinear(d.vec3f(0.60, 0.55, 0.33));
const MARRAM_TIP_SUN = srgbToLinear(d.vec3f(0.78, 0.72, 0.47));
const MARSH_OLIVE = srgbToLinear(d.vec3f(0.26, 0.35, 0.14));
const MARSH_GOLD = srgbToLinear(d.vec3f(0.58, 0.52, 0.24));
const GRASS_SSS_OLIVE = srgbToLinear(d.vec3f(0.56, 0.64, 0.22));
const GRASS_SSS_STRAW = srgbToLinear(d.vec3f(0.88, 0.78, 0.44));

const GrassParams = d.struct({
  time: d.f32,
  tideY: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  roverPosYaw: d.vec4f, // x, y, z, yaw
});

const ShellVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  shellData: d.vec4f, // x = shellH (0..1), y = maxH, z = biome (0=marram, 1=marsh), w = clumpDome (0..1)
  roverBend: d.vec3f, // xy = layDir * liveFlat, z = liveFlat (0..1)
  atmo: d.vec4f,      // x = cloudShad, y = mistAmt, z = nPatch, w = windWave
});

const Seen = d.struct({
  color: d.vec4f,
});

export function createCoastalFlora(
  root: TgpuRoot,
  sim: WaterMudSim,
  noiseCache: { inject(): ReturnType<Environment['inject']> },
) {
  const params = root.createUniform(GrassParams, {
    time: 0,
    tideY: 0.05,
    pad0: 0,
    pad1: 0,
    roverPosYaw: d.vec4f(2, 0, -18, 0),
  });

  const indices = new Uint32Array(SHELL_INDICES);
  let ptr = 0;
  for (let iz = 0; iz < SHELL_RES - 1; iz++) {
    for (let ix = 0; ix < SHELL_RES - 1; ix++) {
      const a = iz * SHELL_RES + ix;
      const b = a + 1;
      const c = a + SHELL_RES;
      const dd = c + 1;
      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = dd;
    }
  }
  const shellIndexBuf = root
    .createBuffer(d.arrayOf(d.u32, SHELL_INDICES), [...indices])
    .$usage('index');

  const stateRead = sim.stateRead;
  const baseRead = sim.baseRead;

  // Fast deterministic 2D -> 3D hash in [0, 1)
  const hash23 = (p: d.v2f) => {
    'use gpu';
    const p3 = std.fract(std.mul(d.vec3f(p.x, p.y, p.x), d.vec3f(0.1031, 0.1030, 0.0973)));
    const dp = std.dot(p3, std.add(d.vec3f(p3.y, p3.z, p3.x), d.vec3f(33.33)));
    const q = std.add(p3, d.vec3f(dp));
    return std.fract(d.vec3f((q.x + q.y) * q.z, (q.x + q.z) * q.y, (q.y + q.z) * q.x));
  };

  // Fast bilinear sample of sim.stateRead at world (wx, wz): returns (bedY, waterDepth, moisture, flatTrack)
  const sampleSimState = (wx: number, wz: number) => {
    'use gpu';
    const u = ((wx + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const v = ((wz + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const fx = std.clamp(u, d.f32(1), d.f32(SIM_RES - 3));
    const fz = std.clamp(v, d.f32(1), d.f32(SIM_RES - 3));
    const ix = d.u32(std.floor(fx));
    const iz = d.u32(std.floor(fz));
    const tx = fx - std.floor(fx);
    const tz = fz - std.floor(fz);

    const i00 = iz * SIM_RES + ix;
    const i10 = iz * SIM_RES + ix + 1;
    const i01 = (iz + 1) * SIM_RES + ix;
    const i11 = (iz + 1) * SIM_RES + ix + 1;

    return std.mix(
      std.mix(stateRead.$[i00], stateRead.$[i10], tx),
      std.mix(stateRead.$[i01], stateRead.$[i11], tx),
      tz,
    );
  };

  const sampleBaseBed = (wx: number, wz: number) => {
    'use gpu';
    const u = ((wx + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const v = ((wz + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const ix = d.u32(std.clamp(std.floor(u), d.f32(1), d.f32(SIM_RES - 3)));
    const iz = d.u32(std.clamp(std.floor(v), d.f32(1), d.f32(SIM_RES - 3)));
    return baseRead.$[iz * SIM_RES + ix];
  };

  const sampleLiveNormal = (wx: number, wz: number) => {
    'use gpu';
    const u = ((wx + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const v = ((wz + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const ix = d.u32(std.clamp(std.floor(u), d.f32(1), d.f32(SIM_RES - 3)));
    const iz = d.u32(std.clamp(std.floor(v), d.f32(1), d.f32(SIM_RES - 3)));
    const hL = stateRead.$[iz * SIM_RES + (ix - 1)].x;
    const hR = stateRead.$[iz * SIM_RES + (ix + 1)].x;
    const hD = stateRead.$[(iz - 1) * SIM_RES + ix].x;
    const hU = stateRead.$[(iz + 1) * SIM_RES + ix].x;
    return std.normalize(d.vec3f(-(hR - hL), d.f32(2 * CELL_SIZE), -(hU - hD)));
  };

  // Multi-scale coastal vegetation mask & organic height variation
  const evalVegMask = (wx: number, wz: number, bedY: number, waterDepth: number, slope: number) => {
    'use gpu';
    const xz = d.vec2f(wx, wz);

    // 3 scales of coastal grass variation:
    const nExposure = perlin2d.sample(std.mul(0.032, xz)) * 0.5 + 0.5;
    const nClumpA = perlin2d.sample(std.mul(0.16, xz)) * 0.5 + 0.5;
    const nClumpB = perlin2d.sample(std.add(std.mul(0.38, xz), d.vec2f(11.4, -7.2))) * 0.5 + 0.5;
    const clumpRaw = std.saturate(nClumpA * 0.55 + nClumpB * 0.30 + nExposure * 0.15);
    const clumpDome = std.pow(clumpRaw, 1.70) * (0.48 + nExposure * 0.82);

    const nBareA = perlin2d.sample(std.add(std.mul(0.044, xz), d.vec2f(-4.3, 8.7))) * 0.5 + 0.5;
    const nBareB = perlin2d.sample(std.add(std.mul(0.105, xz), d.vec2f(9.1, -3.5))) * 0.5 + 0.5;
    const bareNoise = nBareA * 0.68 + nBareB * 0.32;

    const dryLand = (1.0 - std.smoothstep(0.008, 0.045, waterDepth)) * std.smoothstep(0.24, 0.36, bedY);

    // Exclude timber slipway
    const inSlipX = 1.0 - std.smoothstep(d.f32(SLIPWAY.width * 0.55), d.f32(SLIPWAY.width * 0.78), std.abs(wx - d.f32(SLIPWAY.x)));
    const inSlipZ =
      std.smoothstep(d.f32(SLIPWAY.zStart - 3), d.f32(SLIPWAY.zStart), wz) *
      (1.0 - std.smoothstep(d.f32(SLIPWAY.zEnd), d.f32(SLIPWAY.zEnd + 3), wz));
    const slipClear = 1.0 - inSlipX * inSlipZ;

    // Exclude winding headland dirt track
    const tTrack = std.clamp((wz - d.f32(SLIPWAY.zEnd)) / 56.0, d.f32(0.0), d.f32(1.0));
    const trackCenterX = d.f32(SLIPWAY.x) - tTrack * 18.0 + std.sin(tTrack * 3.1) * 6.0;
    const onTrackZ =
      std.smoothstep(d.f32(SLIPWAY.zEnd - 2), d.f32(SLIPWAY.zEnd + 2), wz) *
      (1.0 - std.smoothstep(115.0, 121.0, wz));
    const trackClear = 1.0 - (1.0 - std.smoothstep(3.2, 5.2, std.abs(wx - trackCenterX))) * onTrackZ;

    // Exclude central shipwreck sandbar
    const inWreckX = 1.0 - std.smoothstep(12.5, 16.0, std.abs(wx));
    const inWreckZ = std.smoothstep(2.0, 6.0, wz) * (1.0 - std.smoothstep(27.0, 32.0, wz));
    const wreckClear = 1.0 - inWreckX * inWreckZ;

    const allowed = dryLand * slipClear * trackClear * wreckClear;

    // 1. Saltmarsh (+X flat islands, crisp stop at eroded vertical peat bank)
    const marshMask =
      std.smoothstep(9.5, 13.5, wx) *
      (1.0 - std.smoothstep(82.0, 90.0, wx)) *
      std.smoothstep(-28.0, -22.0, wz) *
      (1.0 - std.smoothstep(44.0, 52.0, wz)) *
      std.smoothstep(0.28, 0.44, bedY) *
      (1.0 - std.smoothstep(1.9, 2.4, bedY)) *
      (1.0 - std.smoothstep(0.06, 0.13, slope));

    // 2. Foreground right bank: kept well back from the wide golden sandbar spit in front of the rover
    const fgEdgeWarp = (nClumpA - 0.5) * 4.8;
    const fgRightMask =
      std.smoothstep(-18.5, -24.5, wx + fgEdgeWarp) *
      std.smoothstep(-30.0, -24.0, wz) *
      (1.0 - std.smoothstep(-2.0, 5.0, wz)) *
      std.smoothstep(0.46, 0.78, bedY) *
      (1.0 - std.smoothstep(0.32, 0.52, slope));

    // 3. Dunes & hills with organic bare golden sand blowouts & wind-scoured pockets
    const steepBlowout = std.smoothstep(0.08, 0.22, slope) * std.smoothstep(0.50, 0.66, bareNoise);
    const patchBlowout = std.smoothstep(0.62, 0.74, bareNoise) * std.smoothstep(1.0, 2.2, bedY);
    const barePocket = std.saturate(std.max(steepBlowout, patchBlowout));

    const duneMask =
      std.smoothstep(19.0, 27.0, wz) *
      std.smoothstep(0.62, 1.35, bedY) *
      (1.0 - std.smoothstep(0.38, 0.58, slope)) *
      (1.0 - barePocket * 0.98);

    const vegMask = std.saturate(std.max(marshMask, std.max(fgRightMask, duneMask))) * allowed;
    const biome = std.saturate(marshMask / std.max(vegMask, 0.001));
    return d.vec4f(vegMask, biome, std.saturate(clumpDome), nExposure);
  };

  // Crisp adaptive micro-strand evaluation returning vec3f(hit01, tone, radialSpine01):
  // Lower frequency (16/m marram, 22/m marsh) + sharper radial spine keeps blades crisp & un-blurred under TAA!
  const evalMicroStrand = (xz: d.v2f, h: number, biome: number, dist: number, densityBias: number) => {
    'use gpu';
    const distWiden = 1.0 + std.smoothstep(16.0, 105.0, dist) * 0.85;
    const freqA = std.mix(d.f32(16.0), d.f32(22.0), biome);

    const pA = std.mul(freqA, xz);
    const cellA = std.floor(pA);
    const fA = std.sub(pA, cellA);
    const rndA = hash23(cellA);
    const ctrA = d.vec2f(0.18 + rndA.x * 0.64, 0.18 + rndA.y * 0.64);
    const distA = std.length(std.sub(fA, ctrA));
    const maxHA = (0.24 + rndA.z * 0.76) * densityBias;
    const taperA = std.saturate(1.0 - h / std.max(maxHA, 0.05));
    const radA = (0.36 + rndA.x * 0.18) * std.pow(taperA, 0.62) * distWiden;
    if (h <= maxHA && distA <= radA) {
      const spineA = 1.0 - std.saturate(distA / std.max(radA, 0.01));
      return d.vec3f(1.0, rndA.y, spineA);
    }

    // Second 37-degree rotated micro-strand layer in near/mid field (< 30 m)
    if (dist < 30.0) {
      const freqB = freqA * 1.29;
      const rX = xz.x * 0.7986 - xz.y * 0.6018;
      const rZ = xz.x * 0.6018 + xz.y * 0.7986;
      const pB = std.mul(freqB, d.vec2f(rX, rZ));
      const cellB = std.floor(pB);
      const fB = std.sub(pB, cellB);
      const rndB = hash23(std.add(cellB, d.vec2f(71.3, -43.7)));
      const ctrB = d.vec2f(0.18 + rndB.x * 0.64, 0.18 + rndB.y * 0.64);
      const distB = std.length(std.sub(fB, ctrB));
      const maxHB = (0.22 + rndB.z * 0.78) * densityBias;
      const taperB = std.saturate(1.0 - h / std.max(maxHB, 0.05));
      const radB = (0.34 + rndB.y * 0.18) * std.pow(taperB, 0.62) * distWiden;
      if (h <= maxHB && distB <= radB) {
        const spineB = 1.0 - std.saturate(distB / std.max(radB, 0.01));
        return d.vec3f(1.0, rndB.x, spineB);
      }
    }
    return d.vec3f(0.0, 0.0, 0.0);
  };

  // Single Instanced Volumetric Shell Drawing (10 shells drawn TOP-TO-BOTTOM for fast depth rejection)
  const grassDrawing: passes.Drawing<typeof ShellVertex, d.Infer<typeof Seen>> = {
    label: 'coastal-volumetric-grass',
    Vertex: ShellVertex,
    indices: shellIndexBuf,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const iz = std.intdiv(vertexIndex, d.u32(SHELL_RES));
      const ix = vertexIndex - iz * d.u32(SHELL_RES);
      const uGrid = d.f32(ix) / d.f32(SHELL_RES - 1);
      const vGrid = d.f32(iz) / d.f32(SHELL_RES - 1);
      const wx = (uGrid * 2.0 - 1.0) * d.f32(SHELL_EXTENT);
      const wz = (vGrid * 2.0 - 1.0) * d.f32(SHELL_EXTENT);
      const xz = d.vec2f(wx, wz);

      const p = params.$;
      // Draw TOP-TO-BOTTOM (instanceIndex 0 = highest shell -> instanceIndex N-1 = lowest shell)
      const shellH = (d.f32(SHELL_COUNT - 1) - d.f32(instanceIndex) + 0.5) / d.f32(SHELL_COUNT);

      const st = sampleSimState(wx, wz);
      const bedY = st.x;
      const waterDepth = st.y;
      const terrainNrm = sampleLiveNormal(wx, wz);
      const slope = 1.0 - terrainNrm.y;

      const veg = evalVegMask(wx, wz, bedY, waterDepth, slope);
      const vegMask = veg.x;
      const biome = veg.y;
      const clumpDome = veg.z;
      const nExposure = veg.w;

      // Realistic coastal height: marram dunes reach wheel-hub to fender height (~0.55-1.35 m),
      // saltmarsh cordgrass reaches mid-wheel height (~0.30-0.62 m)
      const hillLift = 1.0 + std.clamp((bedY - 1.0) * 0.065, d.f32(0.0), d.f32(0.42));
      const marramH = (0.32 + clumpDome * 0.96) * hillLift;
      const marshH = (0.28 + clumpDome * 0.36) * (0.85 + nExposure * 0.35);
      const rawMaxH = std.mix(marramH, marshH, biome) * vegMask;

      // Live rover footprint bend
      const rdx = wx - p.roverPosYaw.x;
      const rdz = wz - p.roverPosYaw.z;
      const cosY = std.cos(p.roverPosYaw.w);
      const sinY = std.sin(p.roverPosYaw.w);
      const localX = rdx * cosY - rdz * sinY;
      const localZ = rdx * sinY + rdz * cosY;
      const boxDist = std.max(std.abs(localX) - 1.30, std.abs(localZ) - 2.40);
      const liveFlat = 1.0 - std.smoothstep(-0.30, 1.25, boxDist);
      const pushDir = std.normalize(std.add(d.vec2f(rdx, rdz), d.vec2f(0.001, 0.001)));

      // Also gently compress mesh height where persistent tracks exist (fine per-pixel clipping happens in cutout!)
      const baseH = sampleBaseBed(wx, wz);
      const trackFlatV = std.saturate(std.max(st.w, (baseH - bedY) * 14.0));
      const flatV = std.saturate(std.max(liveFlat, trackFlatV * 0.75));
      const maxH = std.mix(rawMaxH, std.min(rawMaxH, d.f32(0.16) * vegMask), flatV * 0.70);

      // Rolling coastal wind sway (suppressed where flattened)
      const windPhase = p.time * 1.75 + wx * 0.085 + wz * 0.065;
      const gust = (std.sin(windPhase) * 0.65 + std.sin(windPhase * 2.2 + 1.1) * 0.35) * 0.20;
      const windScale = 1.0 - flatV * 0.85;
      const swayX = (0.16 + gust) * maxH * shellH * shellH * windScale;
      const swayZ = (0.06 + gust * 0.38) * maxH * shellH * shellH * windScale;

      const extrudeDir = std.normalize(std.mix(d.vec3f(0, 1, 0), terrainNrm, d.f32(0.50)));
      const lift = shellH * maxH;
      const world = d.vec3f(
        wx + extrudeDir.x * lift + swayX + pushDir.x * liveFlat * 0.34 * shellH,
        bedY + extrudeDir.y * lift - 0.012,
        wz + extrudeDir.z * lift + swayZ + pushDir.y * liveFlat * 0.34 * shellH,
      );

      // Evaluate macro atmosphere & patch noise ONCE PER VERTEX
      const sunSet = shading.settings();
      const sunDir = std.normalize(sunSet.sunDirection);
      const isDay = std.smoothstep(0.28, 0.55, sunSet.sunIntensity);
      const distV = std.length(std.sub(cameras.current.$.position, world));
      const cloudShad = cloudShadowAt(xz, p.time);
      const mistAmt = coastalMistFactor(world, p.tideY, distV, p.time, sunDir.y, isDay);
      const nPatch = perlin2d.sample(std.mul(0.034, xz)) * 0.5 + 0.5;
      const windWave = std.sin(windPhase + nPatch * 2.4) * 0.5 + 0.5;

      return ShellVertex({
        position: cameras.toClip(world),
        world,
        normal: terrainNrm,
        shellData: d.vec4f(shellH, maxH, biome, clumpDome),
        roverBend: d.vec3f(pushDir.x * liveFlat, pushDir.y * liveFlat, liveFlat),
        atmo: d.vec4f(cloudShad, mistAmt, nPatch, windWave),
      });
    },
    cutout: (v) => {
      'use gpu';
      const shellH = v.shellData.x;
      const maxH = v.shellData.y;
      const biome = v.shellData.z;
      const liveFlat = v.roverBend.z;

      if (maxH < 0.025) {
        return true;
      }

      // Per-pixel high-res (~0.8 m) tire flattening & organic sand-edge breakup!
      const stPx = sampleSimState(v.world.x, v.world.z);
      const persistentTrack = std.select(d.f32(0.0), stPx.w, stPx.y < 0.02);
      const flatAmt = std.saturate(std.max(liveFlat, persistentTrack));

      // Carve crisp, unmistakable flattened tire tracks right into the upper shells (lower 22% stays as laid-flat grass!)
      const flatShellCap = std.mix(d.f32(1.0), d.f32(0.22), flatAmt);
      if (shellH > flatShellCap) {
        return true;
      }

      // Smooth organic grass-to-sand feathering (breaks up 2.5 m vertex grid into wispy coastal edges!)
      const edgeFrac = std.smoothstep(0.025, 0.24, maxH);
      const edgeNoise = perlin2d.sample(std.mul(0.42, v.world.xz)) * 0.5 + 0.5;
      const organicEdge = std.smoothstep(0.18, 0.85, edgeFrac * 0.85 + edgeNoise * 0.42 - 0.14);
      if (organicEdge < 0.08) {
        return true;
      }

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);

      // Lay flattened blades sideways along the track / away from rover
      const archCurve = shellH * shellH * std.mix(d.f32(0.28), d.f32(0.14), biome);
      const layX = v.roverBend.x * 0.55 + persistentTrack * 0.35;
      const layZ = v.roverBend.y * 0.55 + persistentTrack * 0.15;
      const sampleXZ = d.vec2f(
        v.world.x - 0.85 * archCurve * (1.0 - flatAmt * 0.7) - layX * shellH,
        v.world.z - 0.30 * archCurve * (1.0 - flatAmt * 0.7) - layZ * shellH,
      );

      // Keep flattened grass mat dense so bare dirt NEVER peeks through inside tire tracks!
      const densityBias = std.max(organicEdge, flatAmt * 1.15);
      const res = evalMicroStrand(sampleXZ, shellH, biome, dist, densityBias);
      return res.x < 0.5;
    },
    pixelOf: (v) => {
      'use gpu';
      const shellH = v.shellData.x;
      const maxH = v.shellData.y;
      const biome = v.shellData.z;
      const clumpDome = v.shellData.w;
      const liveFlat = v.roverBend.z;

      const cloudShad = v.atmo.x;
      const mistAmt = v.atmo.y;
      const nPatch = v.atmo.z;
      const windWave = v.atmo.w;

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, dist);

      // Per-pixel live wetness (from wet tires OR waves/water pushed onto grass!) & tire track flattening
      const stPx = sampleSimState(v.world.x, v.world.z);
      const persistentTrack = std.select(d.f32(0.0), stPx.w, stPx.y < 0.02);
      const flatAmt = std.saturate(std.max(liveFlat, persistentTrack));
      const waterSplash = std.smoothstep(0.002, 0.035, stPx.y);
      const wetness = std.saturate(std.max(stPx.z * 1.15, waterSplash));

      // Match cutout's sample coordinate for crisp per-strand radial spine shading!
      const archCurve = shellH * shellH * std.mix(d.f32(0.28), d.f32(0.14), biome);
      const layX = v.roverBend.x * 0.55 + persistentTrack * 0.35;
      const layZ = v.roverBend.y * 0.55 + persistentTrack * 0.15;
      const sampleXZ = d.vec2f(
        v.world.x - 0.85 * archCurve * (1.0 - flatAmt * 0.7) - layX * shellH,
        v.world.z - 0.30 * archCurve * (1.0 - flatAmt * 0.7) - layZ * shellH,
      );
      const edgeFrac = std.smoothstep(0.025, 0.24, maxH);
      const res = evalMicroStrand(sampleXZ, shellH, biome, dist, std.max(edgeFrac, flatAmt * 1.15));
      const tone = res.y;
      const spine = res.z; // 1.0 at blade center spine, 0.0 at blade edge -> crisp anti-blur definition!

      // Reference-matched coastal palette
      const marramGreen = std.mix(MARRAM_OLIVE, MARRAM_SAGE, nPatch * 0.65);
      const strawMix = std.smoothstep(0.36, 0.86, tone + clumpDome * 0.28);
      const marramBody = std.mix(marramGreen, MARRAM_STRAW, strawMix);
      const marshBody = std.mix(MARSH_OLIVE, MARSH_GOLD, std.smoothstep(0.40, 0.86, tone));
      const bodyCol = std.mix(marramBody, marshBody, biome);

      // Warm-feather root color at the sand transition so edge wisps NEVER look like black pepper dots!
      const rootCol = std.mix(GRASS_EDGE_WARM, GRASS_ROOT, edgeFrac);
      let col = std.mix(rootCol, bodyCol, std.smoothstep(0.0, 0.40, shellH));
      const tipMask = std.smoothstep(0.44, 0.96, shellH);
      col = std.mix(col, MARRAM_TIP_SUN, tipMask * (0.34 + tone * 0.42));

      // Crisp per-strand spine highlight + volumetric clump-dome contrast + flattened track shading
      const spineContrast = 0.76 + spine * 0.46;
      col = std.mul((0.72 + clumpDome * 0.44 + windWave * 0.12 * shellH) * spineContrast, col);
      // Pressed-flat tire tracks darken slightly & shift slightly olive-earthy so tracks read unmistakably
      col = std.mul(1.0 - flatAmt * 0.26, col);
      // Wet grass (from wet tires or pushed water!) darkens deeply into rich saturated emerald-olive
      const wetTint = std.mix(d.vec3f(1.0), d.vec3f(0.38, 0.46, 0.34), wetness * 0.88);
      col = std.mul(col, wetTint);

      // Fast matte-velvet + glossy-wet coastal lighting
      const nrm = std.normalize(v.normal);
      const sunSet = shading.settings();
      const sunDir = std.normalize(sunSet.sunDirection);
      const sunInt = sunSet.sunIntensity;
      const isDay = std.smoothstep(0.28, 0.55, sunInt);
      const sunElev = sunDir.y;

      const pt = shading.Point({
        position: v.world,
        normal: nrm,
        view: viewDir,
        uv: d.vec2f(tone, shellH),
        uv1: d.vec2f(0),
      });
      const sunVis = shading.sunShare(pt) * (1.0 - cloudShad * 0.72) * std.saturate(sunElev * 3.5);
      // Lift AO softly at the feathered sand edge so sparse edge tufts blend softly into bright pale sand
      const rawAo = std.mix(d.f32(0.18), d.f32(1.0), std.pow(shellH, 0.74));
      const shellAo = std.mix(d.f32(0.62), rawAo, edgeFrac);

      const ndotl = std.saturate((std.dot(nrm, sunDir) + 0.35) / 1.35);
      const directSun = std.mul(ndotl * sunInt * sunVis * 0.88, sunSet.sunColor);
      const skyFill = std.mix(d.vec3f(0.10, 0.14, 0.22), d.vec3f(0.40, 0.50, 0.62), isDay);
      const ambient = std.mul(shellAo * (0.45 + 0.55 * nrm.y), skyFill);
      let lit = std.mul(col, std.add(ambient, std.mul(shellAo, directSun)));

      // Crisp glossy wet sunlight sheen when grass is soaked by wet tires or pushed waves!
      const halfVec = std.normalize(std.add(sunDir, viewDir));
      const wetSpec = std.pow(std.saturate(std.dot(nrm, halfVec)), 36.0) * wetness * sunVis * sunInt * (0.55 + spine * 0.45);
      lit = std.add(lit, std.mul(wetSpec, sunSet.sunColor));

      // Soft sun-aligned backlit translucency on wispy upper tips & hummock crowns
      const backDot = std.saturate(std.dot(std.mul(-1.0, viewDir), sunDir));
      const backScatter = std.pow(backDot, 2.8) * 0.65 + 0.20;
      const sssMask = std.smoothstep(0.36, 1.0, shellH);
      const sssTint = std.mix(GRASS_SSS_OLIVE, GRASS_SSS_STRAW, tone * 0.55 + sssMask * 0.45);
      const sssAmt = sssMask * backScatter * sunVis * sunInt * 0.34 * (1.0 - wetness * 0.35);
      lit = std.add(lit, std.mul(sssAmt, std.mul(sssTint, sunSet.sunColor)));

      lit = applyCloudShadow(lit, cloudShad, sunElev, isDay);
      const mistCol = coastalMistColor(sunDir, sunSet.sunColor, sunInt, viewDir);
      lit = std.mix(lit, mistCol, mistAmt);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    inject: () => noiseCache.inject(),
    draw(pass) {
      pass.drawIndexed(SHELL_INDICES, SHELL_COUNT);
    },
  };

  return {
    grassDrawing,
    update(time: number, tideY: number, roverX: number, roverY: number, roverZ: number, roverYaw: number) {
      params.patch({
        time,
        tideY,
        roverPosYaw: d.vec4f(roverX, roverY, roverZ, roverYaw),
      });
    },
    destroy() {
      shellIndexBuf.destroy();
    },
  };
}
