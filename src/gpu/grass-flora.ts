import { srgbToLinear } from '@typegpu/color';
import { cameras, passes, shading, type Environment } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import {
  baseEstuaryHeight,
  CELL_SIZE,
  HALF_WORLD,
  isOnSlipway,
  SIM_RES,
  SLIPWAY,
  WORLD_SIZE,
} from '../sim/estuary-field.ts';
import {
  applyAerial,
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

// Phase 2: Instanced 3D arching marram & coastal rush tufts for spiky sky/sand silhouettes
const BLADES_PER_TUFT = 7;
const VERTS_PER_BLADE = 9; // 2 segments (quad = 6 verts) + tapered tip triangle (3 verts)
const VERTS_PER_TUFT = BLADES_PER_TUFT * VERTS_PER_BLADE;
const MAX_TUFTS = 2400;

// Reference-matched coastal bay-grass palette (linear RGB: olive-khaki, sea-sage, dried thatch & russet tips)
export const GRASS_ROOT = srgbToLinear(d.vec3f(0.10, 0.12, 0.06));
const GRASS_EDGE_WARM = srgbToLinear(d.vec3f(0.48, 0.44, 0.29)); // soft sunlit straw/sand blend at edges
export const THATCH_STRAW = srgbToLinear(d.vec3f(0.42, 0.36, 0.21)); // dried coastal thatch in lower dune clumps
export const MARRAM_OLIVE = srgbToLinear(d.vec3f(0.24, 0.30, 0.15));
export const MARRAM_SAGE = srgbToLinear(d.vec3f(0.22, 0.29, 0.17));
export const MARRAM_STRAW = srgbToLinear(d.vec3f(0.58, 0.52, 0.31));
export const MARRAM_TIP_SUN = srgbToLinear(d.vec3f(0.76, 0.69, 0.44));
export const SEED_RUSSET = srgbToLinear(d.vec3f(0.66, 0.52, 0.27)); // warm russet/wheat seed-head crowns
export const MARSH_OLIVE = srgbToLinear(d.vec3f(0.25, 0.32, 0.14));
export const MARSH_GOLD = srgbToLinear(d.vec3f(0.56, 0.49, 0.23));
export const GRASS_SSS_OLIVE = srgbToLinear(d.vec3f(0.54, 0.60, 0.22));
export const GRASS_SSS_STRAW = srgbToLinear(d.vec3f(0.86, 0.75, 0.42));

const GrassParams = d.struct({
  time: d.f32,
  tideY: d.f32,
  bladeMix: d.f32, // 1 when GPU blades draw the near field, 0 when they are off
  pad1: d.f32,
  roverPosYaw: d.vec4f, // x, y, z, yaw
});

const ShellVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  shellData: d.vec4f, // x = shellH (0..1), y = maxH, z = biome (0=marram, 1=marsh), w = clumpDome (0..1)
  roverBend: d.vec4f, // xy = layDir * liveFlat, z = liveFlat (0..1), w = shell presence (blades take over near the camera)
  atmo: d.vec4f,      // x = cloudShad, y = mistAmt, z = nPatch, w = windWave
});

const Seen = d.struct({
  color: d.vec4f,
});

const TuftInstance = d.struct({
  posHeight: d.vec4f, // x, baseBedY, z, height
  style: d.vec4f,     // yaw, spread, biome (0=marram, 1=marsh), seed01
});

const TuftVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  blade: d.vec4f, // x = hFrac (0..1), y = biome, z = tone01, w = edgeDist01
  atmo: d.vec3f,  // x = cloudShad, y = mistAmt, z = flatAmt
});

function buildHeroTufts(seed = 1337): Array<{ posHeight: d.v4f; style: d.v4f }> {
  let s = (seed ^ 0x51a7b3) >>> 0;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };

  const out: Array<{ posHeight: d.v4f; style: d.v4f }> = [];
  const tryPlace = (
    x: number,
    z: number,
    minY: number,
    maxY: number,
    minH: number,
    maxH: number,
    biome: number,
    maxSlope: number,
  ) => {
    if (out.length >= MAX_TUFTS) return false;
    if (isOnSlipway(x, z)) return false;
    // Clear of slipway apron
    if (Math.abs(x - SLIPWAY.x) < SLIPWAY.width * 0.72 && z > SLIPWAY.zStart - 3 && z < SLIPWAY.zEnd + 3) {
      return false;
    }
    // Clear of winding headland dirt track
    if (z >= SLIPWAY.zEnd - 2 && z <= 118) {
      const tTrack = Math.max(0, Math.min(1, (z - SLIPWAY.zEnd) / 56));
      const trackCenterX = SLIPWAY.x - tTrack * 18 + Math.sin(tTrack * 3.1) * 6;
      if (Math.abs(x - trackCenterX) < 4.6) return false;
    }
    const y = baseEstuaryHeight(x, z, seed);
    if (y < minY || y > maxY) return false;
    const gx = (baseEstuaryHeight(x + 0.7, z, seed) - y) / 0.7;
    const gz = (baseEstuaryHeight(x, z + 0.7, seed) - y) / 0.7;
    const slope = Math.hypot(gx, gz);
    if (slope > maxSlope) return false;

    const h = minH + rand() * (maxH - minH);
    const spread = (biome < 0.5 ? 0.42 : 0.30) + rand() * 0.28;
    out.push({
      posHeight: d.vec4f(x, y, z, h),
      style: d.vec4f(rand() * Math.PI * 2, spread, biome, rand()),
    });
    return true;
  };

  // 1) Bridge-island dune crests, flanking knolls & blowout margins (~1350 shaggy marram tufts)
  let attempts = 0;
  while (out.length < 1350 && attempts < 14000) {
    attempts++;
    const x = -72 + rand() * 68; // [-72, -4]
    const z = 25 + rand() * 58;  // [25, 83]
    // Prefer higher dune crests & knoll shoulders so skylines are richly crowned
    const y = baseEstuaryHeight(x, z, seed);
    if (y < 1.35 && rand() > 0.22) continue;
    const crestBoost = Math.min(0.45, Math.max(0, (y - 2.0) * 0.14));
    tryPlace(x, z, 0.85, 11.5, 0.72 + crestBoost, 1.32 + crestBoost * 0.8, 0.0, 0.72);
  }

  // 2) Right-foreground tufted dune bank framing the bottom-right corner (~380 marram tufts)
  attempts = 0;
  while (out.length < 1730 && attempts < 6000) {
    attempts++;
    const x = -38 + rand() * 21; // [-38, -17]
    const z = -26 + rand() * 29; // [-26, +3]
    tryPlace(x, z, 0.48, 3.5, 0.62, 1.15, 0.0, 0.58);
  }

  // 3) Left salt-marsh benches & undercut bank rims (~670 coastal rush & bay-grass tufts)
  attempts = 0;
  while (out.length < MAX_TUFTS && attempts < 9000) {
    attempts++;
    const x = 10 + rand() * 44;  // [10, 54]
    const z = -25 + rand() * 62; // [-25, 37]
    tryPlace(x, z, 0.34, 1.5, 0.44, 0.86, 1.0, 0.38);
  }

  return out;
}

export function createCoastalFlora(
  root: TgpuRoot,
  sim: WaterMudSim,
  noiseCache: { inject(): ReturnType<Environment['inject']> },
  seed = 1337,
) {
  const params = root.createUniform(GrassParams, {
    time: 0,
    tideY: 0.05,
    bladeMix: 0,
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
  const evalVegMask = (wx: number, wz: number, bedY: number, waterDepth: number, slope: number, normalZ: number) => {
    'use gpu';
    const xz = d.vec2f(wx, wz);

    // 3 scales of coastal grass variation:
    const nExposure = perlin2d.sample(std.mul(0.032, xz)) * 0.5 + 0.5;
    const nClumpA = perlin2d.sample(std.mul(0.16, xz)) * 0.5 + 0.5;
    const nClumpB = perlin2d.sample(std.add(std.mul(0.38, xz), d.vec2f(11.4, -7.2))) * 0.5 + 0.5;
    const clumpRaw = std.saturate(nClumpA * 0.55 + nClumpB * 0.30 + nExposure * 0.15);
    const clumpDome = std.pow(clumpRaw, 1.55) * (0.45 + nExposure * 0.90);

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

    // 3. Dunes & hills with organic bare pale sand blowouts strictly on sloped flanks (never flat hilltop holes!)
    // Leaves ~12% pioneer marram density on slip-faces so isolated tufts poke out of pale sand!
    const bayFacing = std.saturate(-normalZ * 2.2);
    const slipFaceBlowout =
      bayFacing *
      std.smoothstep(0.06, 0.18, slope) *
      std.smoothstep(0.45, 1.15, bedY) *
      (1.0 - std.smoothstep(3.4, 5.2, bedY)) *
      std.smoothstep(0.20, 0.46, bareNoise);
    const steepBlowout = std.smoothstep(0.11, 0.24, slope) * std.smoothstep(0.50, 0.66, bareNoise);
    const barePocket = std.saturate(std.max(slipFaceBlowout, steepBlowout));

    const duneMask =
      std.smoothstep(23.0, 31.0, wz + (nExposure - 0.5) * 6.0) *
      std.smoothstep(1.05, 1.85, bedY) *
      (1.0 - std.smoothstep(0.30, 0.48, slope)) *
      (1.0 - barePocket * 0.90);

    const vegMask = std.saturate(std.max(marshMask, std.max(fgRightMask, duneMask))) * allowed;
    const biome = std.saturate(marshMask / std.max(vegMask, 0.001));
    return d.vec4f(vegMask, biome, std.saturate(clumpDome), nExposure);
  };

  // Ultra-fast 2x2 seamless cellular tussock field (near/mid field only, zero perlin taps!):
  // returns vec4f(tussockDome01, toCenterX, toCenterZ, clumpHeightVar)
  const evalTussock = (xz: d.v2f, biome: number) => {
    'use gpu';
    const warpX = std.sin(xz.y * 0.92 + xz.x * 0.37) * 0.24;
    const warpZ = std.cos(xz.x * 0.86 - xz.y * 0.41) * 0.24;
    const freq = std.mix(d.f32(0.82), d.f32(1.28), biome);
    const p = std.mul(freq, d.vec2f(xz.x + warpX, xz.y + warpZ));
    const base = std.floor(std.sub(p, d.vec2f(0.5, 0.5)));

    let minDist = d.f32(9.0);
    let bestToX = d.f32(0.0);
    let bestToZ = d.f32(0.0);
    let bestVar = d.f32(1.0);

    // 2x2 cells surrounding p with jitter in [0.25, 0.75] -> 100% C0 seamless with only 4 hashes
    for (let oz = 0; oz < 2; oz++) {
      for (let ox = 0; ox < 2; ox++) {
        const cell = d.vec2f(base.x + d.f32(ox), base.y + d.f32(oz));
        const rnd = hash23(cell);
        const ctr = d.vec2f(cell.x + 0.25 + rnd.x * 0.50, cell.y + 0.25 + rnd.y * 0.50);
        const toC = std.sub(ctr, p);
        const dCell = std.length(toC);
        if (dCell < minDist) {
          minDist = dCell;
          bestToX = toC.x;
          bestToZ = toC.y;
          bestVar = 0.68 + rnd.z * 0.46;
        }
      }
    }

    const dome = std.smoothstep(0.76, 0.12, minDist);
    return d.vec4f(dome, bestToX, bestToZ, bestVar);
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

      const veg = evalVegMask(wx, wz, bedY, waterDepth, slope, terrainNrm.z);
      const vegMask = veg.x;
      const biome = veg.y;
      const clumpDome = veg.z;
      const nExposure = veg.w;

      // Coastal bay-grass heights: tall shaggy marram crowns on dune knolls (~0.42-1.32 m),
      // dense saltmarsh cordgrass (~0.26-0.58 m) with taller rush tufts (~0.70 m) near undercut marsh rims
      const hillLift = 1.0 + std.clamp((bedY - 1.0) * 0.06, d.f32(0.0), d.f32(0.36));
      const marramH = (0.34 + clumpDome * 0.98) * hillLift;
      const marshRimRush = std.smoothstep(0.025, 0.075, slope) * (1.0 - std.smoothstep(0.08, 0.13, slope)) * 0.18;
      const marshH = (0.26 + clumpDome * 0.36 + marshRimRush) * (0.85 + nExposure * 0.35);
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

      // Shells are the far-field LOD only: near the camera the GPU blades are the grass,
      // so shells dither out over the band where the blades thin away (30-46 m)
      const camPos = cameras.current.$.position;
      const camDist = std.length(std.sub(camPos, d.vec3f(wx, bedY, wz)));
      const shellPresence = std.mix(d.f32(1.0), std.smoothstep(30.0, 46.0, camDist), p.bladeMix);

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
        roverBend: d.vec4f(pushDir.x * liveFlat, pushDir.y * liveFlat, liveFlat, shellPresence),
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

      // Screen-stable dither crossfade with the GPU blades (fully gone inside ~30 m)
      if (v.roverBend.w < 0.999) {
        const dither = hash23(std.floor(std.mul(37.0, v.world.xz))).x;
        if (dither >= v.roverBend.w) {
          return true;
        }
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

      // Per-pixel irregular bay-grass tussocks in near/mid field (< 55 m):
      // Fades smoothly to 0 on distant hills so far dunes stay velvety and fast (60 FPS)!
      const nearTuss = 1.0 - std.smoothstep(22.0, 52.0, dist);
      let tussDome = d.f32(0.62);
      let tussToX = d.f32(0.0);
      let tussToZ = d.f32(0.0);
      if (nearTuss > 0.01) {
        const tuss = evalTussock(v.world.xz, biome);
        tussDome = std.mix(d.f32(0.62), tuss.x, nearTuss);
        tussToX = tuss.y * nearTuss;
        tussToZ = tuss.z * nearTuss;
        const understoryFloor = std.mix(d.f32(-0.06), std.mix(d.f32(0.42), d.f32(0.48), biome), edgeFrac);
        const tussockCap = std.saturate(std.mix(understoryFloor, d.f32(1.0), tuss.x) * tuss.w);
        const effCap = std.mix(d.f32(1.0), std.max(tussockCap, flatAmt * 0.26), nearTuss);
        if (shellH > effCap) {
          return true;
        }
      }

      // Fountain-style radial splay away from tussock center + coastal wind arch + rover lay-down
      const archCurve = shellH * shellH * std.mix(d.f32(0.24), d.f32(0.13), biome);
      const splayAmt = shellH * shellH * std.mix(d.f32(0.20), d.f32(0.10), biome) * (1.0 - flatAmt * 0.8);
      const layX = v.roverBend.x * 0.55 + persistentTrack * 0.35;
      const layZ = v.roverBend.y * 0.55 + persistentTrack * 0.15;
      const sampleXZ = d.vec2f(
        v.world.x + tussToX * splayAmt - 0.78 * archCurve * (1.0 - flatAmt * 0.7) - layX * shellH,
        v.world.z + tussToZ * splayAmt - 0.28 * archCurve * (1.0 - flatAmt * 0.7) - layZ * shellH,
      );

      // Keep flattened grass mat dense so bare dirt NEVER peeks through inside tire tracks!
      const densityBias = std.max(organicEdge * (0.76 + tussDome * 0.28), flatAmt * 1.15);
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

      // Match cutout's near/mid-field tussock splay & sample coordinate (skipped on distant hills for 60 FPS!)
      const nearTuss = 1.0 - std.smoothstep(22.0, 52.0, dist);
      let tussDome = d.f32(0.62);
      let tussToX = d.f32(0.0);
      let tussToZ = d.f32(0.0);
      if (nearTuss > 0.01) {
        const tuss = evalTussock(v.world.xz, biome);
        tussDome = std.mix(d.f32(0.62), tuss.x, nearTuss);
        tussToX = tuss.y * nearTuss;
        tussToZ = tuss.z * nearTuss;
      }
      const archCurve = shellH * shellH * std.mix(d.f32(0.24), d.f32(0.13), biome);
      const splayAmt = shellH * shellH * std.mix(d.f32(0.20), d.f32(0.10), biome) * (1.0 - flatAmt * 0.8);
      const layX = v.roverBend.x * 0.55 + persistentTrack * 0.35;
      const layZ = v.roverBend.y * 0.55 + persistentTrack * 0.15;
      const sampleXZ = d.vec2f(
        v.world.x + tussToX * splayAmt - 0.78 * archCurve * (1.0 - flatAmt * 0.7) - layX * shellH,
        v.world.z + tussToZ * splayAmt - 0.28 * archCurve * (1.0 - flatAmt * 0.7) - layZ * shellH,
      );
      const edgeFrac = std.smoothstep(0.025, 0.24, maxH);
      const res = evalMicroStrand(
        sampleXZ,
        shellH,
        biome,
        dist,
        std.max(edgeFrac * (0.76 + tussDome * 0.28), flatAmt * 1.15),
      );
      const tone = res.y;
      const spine = res.z; // 1.0 at blade center spine, 0.0 at blade edge -> crisp anti-blur definition!

      // Reference-matched coastal bay-grass palette: dried lower thatch -> olive/sage body -> wheat/russet crown tips
      const marramGreen = std.mix(MARRAM_OLIVE, MARRAM_SAGE, nPatch * 0.65);
      const strawMix = std.smoothstep(0.32, 0.84, tone + clumpDome * 0.24 + tussDome * 0.14);
      const marramBody = std.mix(marramGreen, MARRAM_STRAW, strawMix);
      const marshBody = std.mix(MARSH_OLIVE, MARSH_GOLD, std.smoothstep(0.36, 0.84, tone + tussDome * 0.12));
      const bodyCol = std.mix(marramBody, marshBody, biome);

      // Warm-feather root color at the sand transition so edge wisps NEVER look like black pepper dots!
      const rootCol = std.mix(GRASS_EDGE_WARM, GRASS_ROOT, edgeFrac);
      let col = std.mix(rootCol, bodyCol, std.smoothstep(0.0, 0.40, shellH));
      // Dried coastal thatch layer in lower 30% of tall dune marram clumps
      const thatchAmt = (1.0 - biome) * (1.0 - std.smoothstep(0.08, 0.42, shellH)) * edgeFrac * 0.44;
      col = std.mix(col, THATCH_STRAW, thatchAmt);
      // Sun-bleached straw & russet seed-head tips on upper arching blades and tall tussock crowns
      const tipMask = std.smoothstep(0.44, 0.96, shellH);
      const crownTipCol = std.mix(MARRAM_TIP_SUN, SEED_RUSSET, std.smoothstep(0.55, 0.95, tussDome) * (0.35 + tone * 0.40));
      col = std.mix(col, crownTipCol, tipMask * (0.36 + tone * 0.42));

      // Crisp per-strand spine highlight + sculpted tussock-dome contrast + flattened track shading
      const spineContrast = 0.76 + spine * 0.46;
      col = std.mul((0.68 + clumpDome * 0.34 + tussDome * 0.22 + windWave * 0.12 * shellH) * spineContrast, col);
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
      // Lift AO softly at the feathered sand edge so sparse edge tufts blend softly into bright pale sand,
      // while deepening crevice shadows between bay-grass tussocks for sculpted sunlight contrast
      const rawAo = std.mix(d.f32(0.16), d.f32(1.0), std.pow(shellH, 0.74)) * (0.76 + tussDome * 0.28);
      const shellAo = std.mix(d.f32(0.62), std.saturate(rawAo), edgeFrac);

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
      lit = applyAerial(lit, v.world);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    inject: () => noiseCache.inject(),
    draw(pass) {
      pass.drawIndexed(SHELL_INDICES, SHELL_COUNT);
    },
  };

  // Phase 2: Instanced 3D Arching Bay-Grass & Marram Tufts for spiky crest & shore silhouettes
  const heroTufts = buildHeroTufts(seed);
  const tuftCount = heroTufts.length;
  const tuftBuf = root
    .createBuffer(d.arrayOf(TuftInstance, Math.max(1, tuftCount)), heroTufts)
    .$usage('storage');
  const tuftRead = tuftBuf.as('readonly');

  const tuftDrawing: passes.Drawing<typeof TuftVertex, d.Infer<typeof Seen>> = {
    label: 'coastal-3d-bay-tufts',
    Vertex: TuftVertex,
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const inst = tuftRead.$[instanceIndex];
      const wx = inst.posHeight.x;
      const wz = inst.posHeight.z;
      const baseH = inst.posHeight.w;
      const baseYaw = inst.style.x;
      const spread = inst.style.y;
      const biome = inst.style.z;
      const seed01 = inst.style.w;

      const bladeIdx = std.intdiv(vertexIndex, d.u32(VERTS_PER_BLADE));
      const localV = vertexIndex - bladeIdx * d.u32(VERTS_PER_BLADE);

      // Decode 9-vertex curved tapered blade:
      // tri 0 (0,1,2): (L0, R0, L1), tri 1 (3,4,5): (R0, R1, L1), tri 2 (6,7,8): (L1, R1, Tip)
      let seg = d.f32(0.0);
      let side = d.f32(0.0);
      if (localV === d.u32(0)) {
        seg = d.f32(0.0);
        side = d.f32(-1.0);
      } else if (localV === d.u32(1) || localV === d.u32(3)) {
        seg = d.f32(0.0);
        side = d.f32(1.0);
      } else if (localV === d.u32(2) || localV === d.u32(5) || localV === d.u32(6)) {
        seg = d.f32(0.54);
        side = d.f32(-1.0);
      } else if (localV === d.u32(4) || localV === d.u32(7)) {
        seg = d.f32(0.54);
        side = d.f32(1.0);
      } else {
        seg = d.f32(1.0);
        side = d.f32(0.0);
      }

      const st = sampleSimState(wx, wz);
      const bedY = st.x;
      const p = params.$;

      // Live rover footprint & persistent tire flattening
      const rdx = wx - p.roverPosYaw.x;
      const rdz = wz - p.roverPosYaw.z;
      const cosR = std.cos(p.roverPosYaw.w);
      const sinR = std.sin(p.roverPosYaw.w);
      const lxR = rdx * cosR - rdz * sinR;
      const lzR = rdx * sinR + rdz * cosR;
      const boxDist = std.max(std.abs(lxR) - 1.35, std.abs(lzR) - 2.45);
      const liveFlat = 1.0 - std.smoothstep(-0.25, 1.15, boxDist);
      const persistentTrack = std.select(d.f32(0.0), st.w, st.y < 0.02);
      const flatAmt = std.saturate(std.max(liveFlat, persistentTrack));

      // Per-blade azimuth, height variation & graceful fountain arch
      const bF = d.f32(bladeIdx);
      const azim = baseYaw + bF * 0.8976 + std.sin(bF * 3.7 + seed01 * 12.0) * 0.24;
      const dirX = std.cos(azim);
      const dirZ = std.sin(azim);
      const perpX = -dirZ;
      const perpZ = dirX;

      const bladeH = baseH * (0.76 + std.fract(seed01 * 7.3 + bF * 0.37) * 0.42) * (1.0 - flatAmt * 0.78);
      const rootRad = 0.05 + std.fract(seed01 * 3.1 + bF * 0.61) * 0.14;
      const halfW = (0.042 + (1.0 - biome) * 0.014) * (1.0 - seg * 0.72);

      // Travelling sea-breeze sway synchronized with shell grass
      const windPhase = p.time * 1.75 + wx * 0.085 + wz * 0.065 + seed01 * 3.0;
      const gust = (std.sin(windPhase) * 0.65 + std.sin(windPhase * 2.2 + 1.1) * 0.35) * 0.22;
      const windScale = 1.0 - flatAmt * 0.85;
      const swayX = (0.16 + gust) * bladeH * seg * seg * windScale;
      const swayZ = (0.06 + gust * 0.38) * bladeH * seg * seg * windScale;

      // Radial fountain arch + gentle tip droop
      const archOut = rootRad + seg * seg * spread * bladeH * (1.0 + flatAmt * 0.65);
      const droopY = seg * seg * bladeH * 0.22;
      const world = d.vec3f(
        wx + dirX * archOut + perpX * side * halfW + swayX,
        bedY + seg * bladeH - droopY - 0.03,
        wz + dirZ * archOut + perpZ * side * halfW + swayZ,
      );

      // Soft upward-tilted coastal blade normal
      const nrm = std.normalize(d.vec3f(dirX * 0.42 + perpX * side * 0.28, 0.85, dirZ * 0.42 + perpZ * side * 0.28));

      const sunSet = shading.settings();
      const sunDir = std.normalize(sunSet.sunDirection);
      const isDay = std.smoothstep(0.28, 0.55, sunSet.sunIntensity);
      const distV = std.length(std.sub(cameras.current.$.position, world));
      const cloudShad = cloudShadowAt(d.vec2f(wx, wz), p.time);
      const mistAmt = coastalMistFactor(world, p.tideY, distV, p.time, sunDir.y, isDay);
      const tone01 = std.fract(seed01 * 5.7 + bF * 0.29);

      return TuftVertex({
        position: cameras.toClip(world),
        world,
        normal: nrm,
        blade: d.vec4f(seg, biome, tone01, 1.0 - std.abs(side)),
        atmo: d.vec3f(cloudShad, mistAmt, flatAmt),
      });
    },
    pixelOf: (v) => {
      'use gpu';
      const h = v.blade.x;
      const biome = v.blade.y;
      const tone = v.blade.z;
      const spine = v.blade.w;
      const cloudShad = v.atmo.x;
      const mistAmt = v.atmo.y;
      const flatAmt = v.atmo.z;

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, dist);

      // Coastal bay-grass palette matching the volumetric shell understory
      const marramBody = std.mix(MARRAM_OLIVE, MARRAM_STRAW, std.smoothstep(0.25, 0.85, tone + h * 0.25));
      const marshBody = std.mix(MARSH_OLIVE, MARSH_GOLD, std.smoothstep(0.32, 0.86, tone));
      const bodyCol = std.mix(marramBody, marshBody, biome);
      let col = std.mix(GRASS_ROOT, bodyCol, std.smoothstep(0.0, 0.35, h));
      col = std.mix(col, THATCH_STRAW, (1.0 - biome) * (1.0 - std.smoothstep(0.08, 0.38, h)) * 0.42);
      const tipCol = std.mix(MARRAM_TIP_SUN, SEED_RUSSET, tone * 0.55);
      col = std.mix(col, tipCol, std.smoothstep(0.55, 0.98, h) * (0.45 + tone * 0.35));
      col = std.mul((0.82 + spine * 0.30) * (1.0 - flatAmt * 0.22), col);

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
        uv: d.vec2f(tone, h),
        uv1: d.vec2f(0),
      });
      const sunVis = shading.sunShare(pt) * (1.0 - cloudShad * 0.72) * std.saturate(sunElev * 3.5);
      const ao = std.mix(d.f32(0.26), d.f32(1.0), std.pow(h, 0.65));
      const ndotl = std.saturate((std.dot(nrm, sunDir) + 0.40) / 1.40);
      const directSun = std.mul(ndotl * sunInt * sunVis * 0.90, sunSet.sunColor);
      const skyFill = std.mix(d.vec3f(0.10, 0.14, 0.22), d.vec3f(0.40, 0.50, 0.62), isDay);
      let lit = std.mul(col, std.add(std.mul(ao, skyFill), std.mul(ao, directSun)));

      // Backlit straw translucency on upper arching blade tips
      const backDot = std.saturate(std.dot(std.mul(-1.0, viewDir), sunDir));
      const sssAmt = std.smoothstep(0.35, 1.0, h) * (std.pow(backDot, 2.6) * 0.70 + 0.22) * sunVis * sunInt * 0.38;
      const sssTint = std.mix(GRASS_SSS_OLIVE, GRASS_SSS_STRAW, h * 0.6 + tone * 0.4);
      lit = std.add(lit, std.mul(sssAmt, std.mul(sssTint, sunSet.sunColor)));

      lit = applyCloudShadow(lit, cloudShad, sunElev, isDay);
      const mistCol = coastalMistColor(sunDir, sunSet.sunColor, sunInt, viewDir);
      lit = std.mix(lit, mistCol, mistAmt);
      lit = applyAerial(lit, v.world);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    inject: () => noiseCache.inject(),
    draw(pass) {
      if (tuftCount > 0) {
        pass.draw(VERTS_PER_TUFT, tuftCount);
      }
    },
  };

  let bladeMix = 0;
  const roverScratch = d.vec4f();

  return {
    grassDrawing,
    tuftDrawing,
    /** Shared vegetation field, also read by the GPU blade generator so both agree on where grass grows. */
    field: {
      hash23,
      sampleSimState,
      sampleBaseBed,
      sampleLiveNormal,
      evalVegMask,
      evalTussock,
    },
    setBladeMix(enabled: boolean) {
      bladeMix = enabled ? 1 : 0;
    },
    update(time: number, tideY: number, roverX: number, roverY: number, roverZ: number, roverYaw: number) {
      roverScratch.x = roverX;
      roverScratch.y = roverY;
      roverScratch.z = roverZ;
      roverScratch.w = roverYaw;
      params.patch({
        time,
        tideY,
        bladeMix,
        roverPosYaw: roverScratch,
      });
    },
    destroy() {
      shellIndexBuf.destroy();
      tuftBuf.destroy();
    },
  };
}

export type CoastalFlora = ReturnType<typeof createCoastalFlora>;
