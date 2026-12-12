import { srgbToLinear } from '@typegpu/color';
import { cameras, passes, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { HALF_WORLD, SIM_RES, WORLD_SIZE } from '../sim/estuary-field.ts';
import {
  applyAerial,
  applyCloudShadow,
  cloudShadowAt,
  coastalMistColor,
  coastalMistFactor,
} from './atmosphere.ts';
import {
  GRASS_ROOT,
  GRASS_SSS_OLIVE,
  GRASS_SSS_STRAW,
  MARRAM_OLIVE,
  MARRAM_SAGE,
  MARRAM_STRAW,
  MARRAM_TIP_SUN,
  MARSH_GOLD,
  MARSH_OLIVE,
  SEED_RUSSET,
  THATCH_STRAW,
  type CoastalFlora,
} from './grass-flora.ts';

// GPU-driven grass blades (Jahrmann & Wimmer 2017, Wohllaib / Ghost of Tsushima GDC 2021).
//
// Every frame a compute pass scatters blades on two camera-snapped jittered grids, reads the same
// vegetation field as the shell grass, culls by density, distance and frustum, and appends the
// survivors to two lists. Each list is drawn with one drawIndirect: a 5-segment cubic Bezier strip
// near the camera and a 3-segment strip further out. The CPU never touches a blade.

const NEAR_CAP = 120_000;
const MID_CAP = 160_000;
const NEAR_SEGMENTS = 5;
const MID_SEGMENTS = 3;
const NEAR_LOD_DIST = 11.0;
const NEAR_HALF = 23.0; // half-size of the dense grid around the camera (m)
const MID_HALF = 48.0; // half-size of the sparse outer grid (m)
const VEG_EXTENT = 150.0; // shell grass reaches 158 m; stay inside it
const WG = 8;
const CELLS = SIM_RES * SIM_RES;

export type BladeTier = 'high' | 'ultra';

// Grid spacing per tier. The caps above are sized for ultra; high draws about half as many blades.
const TIER_SPACING: Record<BladeTier, { near: number; mid: number }> = {
  high: { near: 0.075, mid: 0.2 },
  ultra: { near: 0.055, mid: 0.15 },
};

const Blade = d.struct({
  root: d.vec4f, // x, y, z, height
  shape: d.vec4f, // dirX, dirZ, bend (rad), width (m)
  look: d.vec4f, // biome, tone, flatten, cloud shadow
  extra: d.vec4f, // pushX, pushZ, mist, wetness
});

const DrawArgs = d.struct({
  vertexCount: d.u32,
  instanceCount: d.atomic(d.u32),
  firstVertex: d.u32,
  firstInstance: d.u32,
});

const BladeParams = d.struct({
  origin: d.vec4f, // near grid min corner (x, z), mid grid min corner (x, z)
  grid: d.vec4f, // near spacing, near cells per side, mid spacing, mid cells per side
  timeTide: d.vec4f, // time, tideY, pixelScale (world m per px at 1 m), unused
  rover: d.vec4f, // x, y, z, yaw
});

const BladeVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  blade: d.vec4f, // t (root 0 -> tip 1), biome, tone, side (-1..1 across the width)
  atmo: d.vec4f, // cloud shadow, mist, flatten, wetness
});

const Seen = d.struct({
  color: d.vec4f,
});

type Injectable = { inject(): Parameters<TgpuRoot['pipe']>[0] };

const RUSH_BASE = srgbToLinear(d.vec3f(0.16, 0.15, 0.09));
const RUSH_GREEN = srgbToLinear(d.vec3f(0.20, 0.30, 0.15));
const RUSH_TIP = srgbToLinear(d.vec3f(0.42, 0.31, 0.17));
const ROOT_SAND = srgbToLinear(d.vec3f(0.50, 0.45, 0.32));

export function createGrassBlades(
  root: TgpuRoot,
  flora: CoastalFlora,
  noiseCache: Injectable,
  view: Injectable,
  light: Injectable,
  tier: BladeTier,
) {
  const { hash23, sampleSimState, sampleBaseBed, sampleLiveNormal, evalVegMask, evalTussock } = flora.field;

  const params = root.createUniform(BladeParams, {
    origin: d.vec4f(0),
    grid: d.vec4f(0.12, 1, 0.34, 1),
    timeTide: d.vec4f(0, 0.05, 0.0012, 0),
    rover: d.vec4f(0),
  });

  // Static vegetation field (mask, biome, clump, exposure) baked once from the bathymetry
  const vegCacheBuf = root.createBuffer(d.arrayOf(d.vec4f, CELLS)).$usage('storage');
  const vegCacheMut = vegCacheBuf.as('mutable');
  const vegCacheRead = vegCacheBuf.as('readonly');

  const nearBuf = root.createBuffer(d.arrayOf(Blade, NEAR_CAP)).$usage('storage');
  const midBuf = root.createBuffer(d.arrayOf(Blade, MID_CAP)).$usage('storage');
  const nearMut = nearBuf.as('mutable');
  const midMut = midBuf.as('mutable');
  const nearRead = nearBuf.as('readonly');
  const midRead = midBuf.as('readonly');

  const nearArgsBuf = root
    .createBuffer(DrawArgs, {
      vertexCount: NEAR_SEGMENTS * 2 + 1,
      instanceCount: 0,
      firstVertex: 0,
      firstInstance: 0,
    })
    .$usage('storage', 'indirect');
  const midArgsBuf = root
    .createBuffer(DrawArgs, {
      vertexCount: MID_SEGMENTS * 2 + 1,
      instanceCount: 0,
      firstVertex: 0,
      firstInstance: 0,
    })
    .$usage('storage', 'indirect');
  const nearArgs = nearArgsBuf.as('mutable');
  const midArgs = midArgsBuf.as('mutable');

  const sampleVeg = (wx: number, wz: number) => {
    'use gpu';
    const u = ((wx + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const v = ((wz + d.f32(HALF_WORLD)) / d.f32(WORLD_SIZE)) * d.f32(SIM_RES) - 0.5;
    const fx = std.clamp(u, d.f32(0), d.f32(SIM_RES - 2));
    const fz = std.clamp(v, d.f32(0), d.f32(SIM_RES - 2));
    const ix = d.u32(std.floor(fx));
    const iz = d.u32(std.floor(fz));
    const tx = fx - std.floor(fx);
    const tz = fz - std.floor(fz);
    const i00 = iz * SIM_RES + ix;
    return std.mix(
      std.mix(vegCacheRead.$[i00], vegCacheRead.$[i00 + 1], tx),
      std.mix(vegCacheRead.$[i00 + SIM_RES], vegCacheRead.$[i00 + SIM_RES + 1], tx),
      tz,
    );
  };

  const bakeVeg = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const wx = ((d.f32(gid.x) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
    const wz = ((d.f32(gid.y) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
    const bedY = sampleBaseBed(wx, wz);
    const nrm = sampleLiveNormal(wx, wz);
    // Water depth 0: live water is applied per blade so the rising tide still drowns grass
    vegCacheMut.$[gid.y * SIM_RES + gid.x] = evalVegMask(wx, wz, bedY, 0.0, 1.0 - nrm.y, nrm.z);
  });

  const resetCounts = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    std.atomicStore(nearArgs.$.instanceCount, 0);
    std.atomicStore(midArgs.$.instanceCount, 0);
  });

  // atomicAdd keeps counting past the cap, so clamp before the indirect draws read the counts
  const clampCounts = tgpu.computeFn({ workgroupSize: [1] })(() => {
    'use gpu';
    const n = std.atomicLoad(nearArgs.$.instanceCount);
    std.atomicStore(nearArgs.$.instanceCount, std.min(n, d.u32(NEAR_CAP)));
    const m = std.atomicLoad(midArgs.$.instanceCount);
    std.atomicStore(midArgs.$.instanceCount, std.min(m, d.u32(MID_CAP)));
  });

  const makeGenerator = (ring: number) =>
    tgpu.computeFn({
      workgroupSize: [WG, WG],
      in: { gid: d.builtin.globalInvocationId },
    })(({ gid }) => {
      'use gpu';
      const p = params.$;
      const ringF = d.f32(ring);
      const cellsPerSide = d.u32(std.mix(p.grid.y, p.grid.w, ringF));
      if (gid.x >= cellsPerSide || gid.y >= cellsPerSide) {
        return;
      }
      const spacing = std.mix(p.grid.x, p.grid.z, ringF);
      const corner = std.mix(d.vec2f(p.origin.x, p.origin.y), d.vec2f(p.origin.z, p.origin.w), ringF);
      // World-snapped cells: a blade keeps its place and shape while the camera moves
      const cell = std.add(corner, std.mul(spacing, d.vec2f(d.f32(gid.x), d.f32(gid.y))));
      const rndA = hash23(std.add(std.mul(1.37, cell), d.vec2f(ringF * 41.7, 3.1)));
      const rndB = hash23(std.add(std.mul(2.11, d.vec2f(cell.y, cell.x)), d.vec2f(17.3, ringF * 9.4)));
      const pos = std.add(cell, std.mul(spacing, d.vec2f(rndA.x, rndA.y)));

      if (std.abs(pos.x) > VEG_EXTENT || std.abs(pos.y) > VEG_EXTENT) {
        return;
      }

      const st = sampleSimState(pos.x, pos.y); // bedY, waterDepth, moisture, flattened track
      const bedY = st.x;
      const dryNow = 1.0 - std.smoothstep(0.004, 0.03, st.y);

      // Sea-rush: tall straight dark clumps along the wet creek banks of the saltmarsh,
      // in the strip just above the waterline where marsh grass gives out
      const marshBox =
        std.smoothstep(8.0, 12.0, pos.x) *
        (1.0 - std.smoothstep(84.0, 90.0, pos.x)) *
        std.smoothstep(-30.0, -24.0, pos.y) *
        (1.0 - std.smoothstep(46.0, 52.0, pos.y));
      const rushBand = std.smoothstep(0.08, 0.15, bedY) * (1.0 - std.smoothstep(0.38, 0.50, bedY));
      const rushPatch = std.smoothstep(0.52, 0.72, perlin2d.sample(std.mul(0.23, pos)) * 0.5 + 0.5);
      const rushMask = marshBox * rushBand * rushPatch * dryNow;

      const veg = sampleVeg(pos.x, pos.y);
      if (veg.x < 0.02 && rushMask < 0.02) {
        return;
      }
      const vegMask = veg.x * (1.0 - std.smoothstep(0.008, 0.045, st.y));
      // Feather density with the mask so grass thins out organically into sand
      const isGrass = rndB.x <= std.smoothstep(0.03, 0.5, vegMask);
      const isRush = !isGrass && rndB.x <= rushMask * 0.85;
      if (!isGrass && !isRush) {
        return;
      }
      const rushF = std.select(d.f32(0.0), d.f32(1.0), isRush);

      const cam = cameras.current.$.position;
      const dist = std.length(std.sub(d.vec3f(pos.x, bedY + 0.3, pos.y), cam));

      // Stable per-blade thinning: the near ring hands over to the sparse ring, which fades into the shells
      const nearKeep = 1.0 - std.smoothstep(13.0, 21.0, dist);
      const midKeep = std.smoothstep(13.0, 21.0, dist) * (1.0 - std.smoothstep(36.0, 46.0, dist));
      if (rndA.z >= std.mix(nearKeep, midKeep, ringF)) {
        return;
      }

      // Frustum test on the blade's middle with a margin for its lean and wind sway
      const clip = cameras.toClip(d.vec3f(pos.x, bedY + 0.35, pos.y));
      const margin = clip.w * 1.08 + 1.2;
      if (clip.w < -1.0 || std.abs(clip.x) > margin || std.abs(clip.y) > margin) {
        return;
      }

      // Height from the same recipe as the shell grass, then shaped by Voronoi tussock clumps
      const grassBiome = veg.y;
      const clumpDome = veg.z;
      const nExposure = veg.w;
      const nrm = sampleLiveNormal(pos.x, pos.y);
      const slope = 1.0 - nrm.y;
      const hillLift = 1.0 + std.clamp((bedY - 1.0) * 0.06, d.f32(0.0), d.f32(0.36));
      const marramH = (0.34 + clumpDome * 0.98) * hillLift;
      const marshRimRush =
        std.smoothstep(0.025, 0.075, slope) * (1.0 - std.smoothstep(0.08, 0.13, slope)) * 0.18;
      const marshH = (0.26 + clumpDome * 0.36 + marshRimRush) * (0.85 + nExposure * 0.35);
      const grassH = std.mix(marramH, marshH, grassBiome) * std.smoothstep(0.0, 0.45, vegMask);
      const rushH = 0.55 + rushMask * 0.45;
      const baseH = std.mix(grassH, rushH, rushF);
      // biome 0 = dune marram, 1 = saltmarsh grass, 2 = sea-rush
      const biome = std.mix(grassBiome, d.f32(2.0), rushF);

      const tuss = evalTussock(pos, std.min(biome, d.f32(1.0))); // dome, toCenterX, toCenterZ, clump height variation
      const clumpH = std.mix(std.mix(d.f32(0.42), d.f32(0.7), rushF), d.f32(1.0), tuss.x) * tuss.w;
      // Blades right at a low camera would fill the screen, so they shrink away within ~3 m of the lens
      const lensFade = std.smoothstep(1.2, 3.4, dist);
      const height = baseH * clumpH * (0.70 + rndB.y * 0.52) * lensFade;
      if (height < 0.05) {
        return;
      }

      // Blades in a clump share a fountain-like facing away from its centre
      const away = std.normalize(std.sub(d.vec2f(0.0001, 0.0001), d.vec2f(tuss.y, tuss.z)));
      const ang = rndB.z * 6.2831853;
      const randDir = d.vec2f(std.cos(ang), std.sin(ang));
      const dir = std.normalize(std.add(std.mix(randDir, away, tuss.x * 0.6), d.vec2f(0.0001, 0.0)));
      const grassBend =
        std.mix(d.f32(0.62), d.f32(0.34), grassBiome) + (1.0 - tuss.x) * 0.40 + rndA.y * 0.36;
      // Rushes stand nearly upright
      const bend = std.mix(grassBend, 0.06 + rndA.y * 0.16, rushF);
      // Fine, soft blades; sparser grids get wider blades so coverage holds as density drops
      const width =
        std.mix(std.mix(d.f32(0.016), d.f32(0.015), grassBiome), d.f32(0.010), rushF) *
        (0.8 + rndA.x * 0.4) *
        std.pow(spacing / 0.075, 0.72);

      // Live rover footprint and persistent tire tracks lay the blades down
      const rdx = pos.x - p.rover.x;
      const rdz = pos.y - p.rover.z;
      const cosY = std.cos(p.rover.w);
      const sinY = std.sin(p.rover.w);
      const localX = rdx * cosY - rdz * sinY;
      const localZ = rdx * sinY + rdz * cosY;
      const boxDist = std.max(std.abs(localX) - 1.30, std.abs(localZ) - 2.40);
      const liveFlat = 1.0 - std.smoothstep(-0.30, 1.0, boxDist);
      const baseBed = sampleBaseBed(pos.x, pos.y);
      const persistent = std.select(
        d.f32(0.0),
        std.saturate(std.max(st.w, (baseBed - bedY) * 14.0)),
        st.y < 0.02,
      );
      const flat = std.saturate(std.max(liveFlat, persistent));
      const pushAway = std.normalize(std.add(d.vec2f(rdx, rdz), d.vec2f(0.0001, 0.0001)));
      const push = std.normalize(std.mix(dir, pushAway, liveFlat / std.max(flat, 0.001)));
      const wetness = std.saturate(std.max(st.z * 1.15, std.smoothstep(0.002, 0.035, st.y)));

      const sunSet = shading.settings();
      const sunDir = std.normalize(sunSet.sunDirection);
      const isDay = std.smoothstep(0.28, 0.55, sunSet.sunIntensity);
      const cloudShad = cloudShadowAt(pos, p.timeTide.x);
      const mid = d.vec3f(pos.x, bedY + height * 0.5, pos.y);
      const mist = coastalMistFactor(mid, p.timeTide.y, dist, p.timeTide.x, sunDir.y, isDay);

      const blade = Blade({
        root: d.vec4f(pos.x, bedY - 0.02, pos.y, height),
        shape: d.vec4f(dir.x, dir.y, bend, width),
        look: d.vec4f(biome, rndB.y, flat, cloudShad),
        extra: d.vec4f(push.x, push.y, mist, wetness),
      });

      if (ring === 0 && dist < NEAR_LOD_DIST) {
        const slot = std.atomicAdd(nearArgs.$.instanceCount, 1);
        if (slot < NEAR_CAP) {
          nearMut.$[slot] = Blade(blade);
        }
      } else {
        const slot = std.atomicAdd(midArgs.$.instanceCount, 1);
        if (slot < MID_CAP) {
          midMut.$[slot] = Blade(blade);
        }
      }
    });

  const computeRoot = root.pipe(noiseCache.inject()).pipe(view.inject()).pipe(light.inject());
  const bakePipeline = computeRoot.createComputePipeline({ compute: bakeVeg });
  const resetPipeline = root.createComputePipeline({ compute: resetCounts });
  const clampPipeline = root.createComputePipeline({ compute: clampCounts });
  const nearGenPipeline = computeRoot.createComputePipeline({ compute: makeGenerator(0) });
  const midGenPipeline = computeRoot.createComputePipeline({ compute: makeGenerator(1) });

  const makeDrawing = (
    label: string,
    segments: number,
    blades: typeof nearRead,
    argsBuf: typeof nearArgsBuf,
  ): passes.Drawing<typeof BladeVertex, d.Infer<typeof Seen>> => ({
    label,
    Vertex: BladeVertex,
    primitive: { topology: 'triangle-strip', cullMode: 'none' },
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const b = blades.$[instanceIndex];
      const p = params.$;

      // Strip order: L0 R0 L1 R1 ... then a single tip vertex
      const seg = std.intdiv(vertexIndex, d.u32(2));
      const isRight = vertexIndex - seg * d.u32(2) === d.u32(1);
      let t = d.f32(seg) / d.f32(segments);
      let side = std.select(d.f32(-1.0), d.f32(1.0), isRight);
      if (vertexIndex >= d.u32(segments * 2)) {
        t = d.f32(1.0);
        side = d.f32(0.0);
      }

      const rootP = b.root.xyz;
      const h = b.root.w;
      const dir = d.vec2f(b.shape.x, b.shape.y);
      const flat = b.look.z;

      // Shared coastal wind field (same phase as the shell grass and tufts) plus per-blade flutter
      const time = p.timeTide.x;
      const windPhase = time * 1.75 + rootP.x * 0.085 + rootP.z * 0.065;
      const gust = std.sin(windPhase) * 0.65 + std.sin(windPhase * 2.2 + 1.1) * 0.35;
      const flutter = std.sin(time * 5.3 + b.look.y * 37.0 + rootP.x * 1.7) * 0.035;
      const windScale = (1.0 - flat * 0.9) * std.mix(d.f32(1.0), d.f32(0.7), std.min(b.look.x, d.f32(1.0)));
      const windX = (0.16 + gust * 0.20 + flutter) * windScale;
      const windZ = (0.06 + gust * 0.076 + flutter * 0.6) * windScale;

      // Tip target: lean along the facing, pushed by wind, laid flat by tires, length kept near h
      const lean = std.sin(b.shape.z);
      let tipX = std.mix(dir.x * lean * h + windX * h, b.extra.x * h * 0.92, flat);
      let tipZ = std.mix(dir.y * lean * h + windZ * h, b.extra.y * h * 0.92, flat);
      const horiz = std.sqrt(tipX * tipX + tipZ * tipZ);
      const horizC = std.min(horiz, h * 0.94);
      const shrink = horizC / std.max(horiz, 0.0001);
      tipX = tipX * shrink;
      tipZ = tipZ * shrink;
      const tipY = std.sqrt(std.max(h * h * 0.9 - horizC * horizC, h * h * 0.012));

      const p1 = d.vec3f(tipX * 0.08, h * 0.38 * (1.0 - flat * 0.6), tipZ * 0.08);
      const p2 = d.vec3f(tipX * 0.52, std.max(tipY * 1.12, h * 0.62 * (1.0 - flat * 0.75)), tipZ * 0.52);
      const p3 = d.vec3f(tipX, tipY, tipZ);

      // Cubic Bezier with P0 at the root, and its analytic tangent for smooth normals
      const u = 1.0 - t;
      const bez = std.add(
        std.add(std.mul(3.0 * u * u * t, p1), std.mul(3.0 * u * t * t, p2)),
        std.mul(t * t * t, p3),
      );
      const tangent = std.normalize(
        std.add(
          std.add(std.mul(3.0 * u * u, p1), std.mul(6.0 * u * t, std.sub(p2, p1))),
          std.add(std.mul(3.0 * t * t, std.sub(p3, p2)), d.vec3f(0.0, 0.0001, 0.0)),
        ),
      );
      const center = std.add(rootP, bez);

      const camPos = cameras.current.$.position;
      const toCamRaw = std.sub(camPos, center);
      const dist = std.length(toCamRaw);
      const toCam = std.div(toCamRaw, std.max(dist, 0.001));

      // Glancing-angle widening: edge-on blades turn their width toward the camera so thin blades stay full
      const perp = d.vec3f(-dir.y, 0.0, dir.x);
      const planeN = std.normalize(std.cross(perp, tangent));
      const edgeOn = 1.0 - std.abs(std.dot(planeN, toCam));
      const camRight = std.normalize(d.vec3f(toCam.z, 0.0, -toCam.x + 0.00001));
      const rightSign = std.select(d.f32(-1.0), d.f32(1.0), std.dot(perp, camRight) >= 0.0);
      const sideDir = std.normalize(std.mix(perp, std.mul(rightSign, camRight), edgeOn * 0.55));

      // Taper to the tip, but never thinner than ~0.6 px so distant blades do not shimmer
      const taper = 1.0 - std.pow(t, 1.6) * 0.9;
      const halfW = std.max(b.shape.w * 0.5, p.timeTide.z * dist * 0.6) * taper;
      const world = std.add(center, std.mul(side * halfW, sideDir));

      // Normal faces the camera, curves across the width, and leans toward the ground normal
      let nrm = std.normalize(std.cross(tangent, sideDir));
      nrm = std.mul(std.select(d.f32(-1.0), d.f32(1.0), std.dot(nrm, toCam) >= 0.0), nrm);
      nrm = std.normalize(std.add(nrm, std.mul(side * 0.38, sideDir)));
      nrm = std.normalize(std.mix(nrm, d.vec3f(0.0, 1.0, 0.0), d.f32(0.32)));

      return BladeVertex({
        position: cameras.toClip(world),
        world,
        normal: nrm,
        blade: d.vec4f(t, b.look.x, b.look.y, side),
        atmo: d.vec4f(b.look.w, b.extra.z, flat, b.extra.w),
      });
    },
    pixelOf: (v) => {
      'use gpu';
      const t = v.blade.x;
      const biome = std.min(v.blade.y, d.f32(1.0));
      const rush = std.saturate(v.blade.y - 1.0);
      const tone = v.blade.z;
      const spine = 1.0 - std.abs(v.blade.w);
      const cloudShad = v.atmo.x;
      const mistAmt = v.atmo.y;
      const flatAmt = v.atmo.z;
      const wetness = v.atmo.w;

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, std.max(dist, 0.001));

      // Same bay-grass palette as the shells: thatch at the base, olive body, sun-bleached straw tips
      const marramBody = std.mix(
        std.mix(MARRAM_OLIVE, MARRAM_SAGE, tone),
        MARRAM_STRAW,
        std.smoothstep(0.30, 0.90, tone + t * 0.22),
      );
      const marshBody = std.mix(std.mul(1.15, MARSH_OLIVE), MARSH_GOLD, std.smoothstep(0.50, 0.95, tone));
      const bodyCol = std.mix(marramBody, marshBody, biome);
      // Roots pick up the pale sand they grow from instead of reading as dark hairlines
      let col = std.mix(std.mix(GRASS_ROOT, ROOT_SAND, 0.55), bodyCol, std.smoothstep(0.0, 0.30, t));
      col = std.mix(col, THATCH_STRAW, (1.0 - biome) * (1.0 - std.smoothstep(0.06, 0.34, t)) * 0.40);
      const tipCol = std.mix(MARRAM_TIP_SUN, SEED_RUSSET, tone * 0.55);
      col = std.mix(col, tipCol, std.smoothstep(0.55, 0.98, t) * (0.40 + tone * 0.38));
      col = std.mul((0.86 + spine * 0.20) * (1.0 - flatAmt * 0.24), col);
      // Sea-rush: dark glaucous green stems with russet-brown seed tips
      let rushCol = std.mix(RUSH_BASE, RUSH_GREEN, std.smoothstep(0.0, 0.3, t));
      rushCol = std.mix(rushCol, RUSH_TIP, std.smoothstep(0.78, 1.0, t) * (0.5 + tone * 0.5));
      col = std.mix(col, std.mul(0.85 + tone * 0.3, rushCol), rush);
      col = std.mul(col, std.mix(d.vec3f(1.0), d.vec3f(0.40, 0.48, 0.36), wetness * 0.85));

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
        uv: d.vec2f(tone, t),
        uv1: d.vec2f(0),
      });
      const sunVis = shading.sunShare(pt) * (1.0 - cloudShad * 0.72) * std.saturate(sunElev * 3.5);
      // Fake root occlusion: the bottom of a dense stand barely sees the sky
      const ao = std.mix(d.f32(0.55), d.f32(1.0), std.smoothstep(0.0, 0.55, t));
      const ndotl = std.saturate((std.dot(nrm, sunDir) + 0.35) / 1.35);
      const directSun = std.mul(ndotl * sunInt * sunVis * 0.90, sunSet.sunColor);
      const skyFill = std.mix(d.vec3f(0.10, 0.14, 0.22), d.vec3f(0.40, 0.50, 0.62), isDay);
      let lit = std.mul(col, std.mul(ao, std.add(std.mul(0.45 + 0.55 * nrm.y, skyFill), directSun)));

      // Backlit translucency through thin blades, strongest toward the tips
      const backDot = std.saturate(std.dot(std.mul(-1.0, viewDir), sunDir));
      const sssAmt =
        std.pow(backDot, 3.0) * (0.25 + 0.75 * t) * sunVis * sunInt * 0.42 * (1.0 - wetness * 0.35);
      const sssTint = std.mix(GRASS_SSS_OLIVE, GRASS_SSS_STRAW, t * 0.6 + tone * 0.4);
      lit = std.add(lit, std.mul(sssAmt, std.mul(sssTint, sunSet.sunColor)));

      // Glossy sheen on wet blades
      const halfVec = std.normalize(std.add(sunDir, viewDir));
      const wetSpec =
        std.pow(std.saturate(std.dot(nrm, halfVec)), 40.0) * wetness * sunVis * sunInt * (0.5 + spine * 0.5);
      lit = std.add(lit, std.mul(wetSpec, sunSet.sunColor));

      lit = applyCloudShadow(lit, cloudShad, sunElev, isDay);
      const mistCol = coastalMistColor(sunDir, sunSet.sunColor, sunInt, viewDir);
      lit = std.mix(lit, mistCol, mistAmt);
      lit = applyAerial(lit, v.world);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    draw(pass) {
      pass.drawIndirect(argsBuf);
    },
  });

  const nearDrawing = makeDrawing('grass-blades-near', NEAR_SEGMENTS, nearRead, nearArgsBuf);
  const midDrawing = makeDrawing('grass-blades-mid', MID_SEGMENTS, midRead, midArgsBuf);

  let spacing = TIER_SPACING[tier];
  let baked = false;
  let nearCells = 1;
  let midCells = 1;
  const origin = d.vec4f();
  const grid = d.vec4f();
  const timeTide = d.vec4f();
  const rover = d.vec4f();

  return {
    nearDrawing,
    midDrawing,

    setTier(next: BladeTier) {
      spacing = TIER_SPACING[next];
    },

    /**
     * Snaps both grids to the camera and writes the frame's parameters.
     * pixelScale is world metres per pixel at 1 m distance: 2 * tan(fov / 2) / heightPx.
     */
    update(
      camX: number,
      camZ: number,
      time: number,
      tideY: number,
      pixelScale: number,
      roverX: number,
      roverY: number,
      roverZ: number,
      roverYaw: number,
    ) {
      nearCells = Math.ceil((NEAR_HALF * 2) / spacing.near);
      midCells = Math.ceil((MID_HALF * 2) / spacing.mid);
      origin.x = Math.floor((camX - NEAR_HALF) / spacing.near) * spacing.near;
      origin.y = Math.floor((camZ - NEAR_HALF) / spacing.near) * spacing.near;
      origin.z = Math.floor((camX - MID_HALF) / spacing.mid) * spacing.mid;
      origin.w = Math.floor((camZ - MID_HALF) / spacing.mid) * spacing.mid;
      grid.x = spacing.near;
      grid.y = nearCells;
      grid.z = spacing.mid;
      grid.w = midCells;
      timeTide.x = time;
      timeTide.y = tideY;
      timeTide.z = pixelScale;
      rover.x = roverX;
      rover.y = roverY;
      rover.z = roverZ;
      rover.w = roverYaw;
      params.write({ origin, grid, timeTide, rover });
    },

    /** Records the blade generation compute pass. Call after the water/mud sim step, before the scene pass. */
    record(encoder: ReturnType<TgpuRoot['createCommandEncoder']>, enabled = true) {
      const pass = encoder.beginComputePass();
      if (!baked) {
        pass.setPipeline(bakePipeline);
        pass.dispatchWorkgroups(Math.ceil(SIM_RES / WG), Math.ceil(SIM_RES / WG));
        baked = true;
      }
      // Reset always runs, so turning blades off leaves both indirect draws empty
      pass.setPipeline(resetPipeline);
      pass.dispatchWorkgroups(1);
      if (enabled) {
        pass.setPipeline(nearGenPipeline);
        pass.dispatchWorkgroups(Math.ceil(nearCells / WG), Math.ceil(nearCells / WG));
        pass.setPipeline(midGenPipeline);
        pass.dispatchWorkgroups(Math.ceil(midCells / WG), Math.ceil(midCells / WG));
        pass.setPipeline(clampPipeline);
        pass.dispatchWorkgroups(1);
      }
      pass.end();
    },

    /** Debug: reads how many blades each list drew last frame (async GPU readback, never per frame). */
    async readCounts() {
      const [near, mid] = await Promise.all([nearArgsBuf.read(), midArgsBuf.read()]);
      return { near: near.instanceCount, mid: mid.instanceCount };
    },

    initAsync: async () => {
      await Promise.all([
        bakePipeline.initAsync(),
        resetPipeline.initAsync(),
        clampPipeline.initAsync(),
        nearGenPipeline.initAsync(),
        midGenPipeline.initAsync(),
      ]);
    },

    destroy() {
      vegCacheBuf.destroy();
      nearBuf.destroy();
      midBuf.destroy();
      nearArgsBuf.destroy();
      midArgsBuf.destroy();
    },
  };
}

export type GrassBlades = ReturnType<typeof createGrassBlades>;
