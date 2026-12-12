import { srgbToLinear } from '@typegpu/color';
import { cameras, instances, materials, shading, type meshPool } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { applyCloudShadow, cloudShadowAt } from './atmosphere.ts';

// Authentic Cornish / Welsh coastal headland & fractured sea-cliff palette
const PASTURE_DARK = srgbToLinear(d.vec3f(0.22, 0.36, 0.14));
const PASTURE_MID = srgbToLinear(d.vec3f(0.38, 0.50, 0.20));
const PASTURE_GOLD = srgbToLinear(d.vec3f(0.60, 0.60, 0.29));
const HEDGEROW_DARK = srgbToLinear(d.vec3f(0.11, 0.18, 0.08));
const CLIFF_SLATE = srgbToLinear(d.vec3f(0.36, 0.35, 0.33));
const CLIFF_WARM = srgbToLinear(d.vec3f(0.55, 0.47, 0.36));
const CLIFF_CREVICE = srgbToLinear(d.vec3f(0.16, 0.15, 0.14));

// Subtle dark-attenuated distant coastal air tint (stays natural after PBR sun lighting — NEVER glows like a glacier!)
const DIST_AIR_DAY = srgbToLinear(d.vec3f(0.24, 0.32, 0.39));
const DIST_AIR_GOLD = srgbToLinear(d.vec3f(0.34, 0.25, 0.20));
const DIST_AIR_NIGHT = srgbToLinear(d.vec3f(0.03, 0.05, 0.10));

function hash2(ix: number, iz: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function vNoise(x: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed);
  const b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed);
  const dd = hash2(ix + 1, iz + 1, seed);
  return (a + (b - a) * ux + (c - a) * uz + (a - b - c + dd) * ux * uz) * 2 - 1;
}

function fbm(x: number, z: number, seed: number, octaves = 5): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += vNoise(x * freq, z * freq, seed + i * 71) * amp;
    freq *= 2.04;
    amp *= 0.48;
  }
  return sum;
}

function ridged(x: number, z: number, seed: number, octaves = 5): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    const n = 1 - Math.abs(vNoise(x * freq, z * freq, seed + i * 113));
    sum += n * n * amp;
    freq *= 2.15;
    amp *= 0.47;
  }
  return sum;
}

/**
 * High-detail craggy Cornish coastal headland (156 x 56 mesh) with dramatic sheer sea-facing
 * rocky cliff buttresses, eroded gullies, and rolling patchwork upland pasture crests.
 */
function buildCoastalHeadlandMesh(
  width: number,
  depth: number,
  peakHeight: number,
  seed: number,
  cliffSide: 'right' | 'center' = 'right',
): meshPool.MeshData {
  const cols = 156;
  const rows = 56;
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const heightAt = (u: number, v: number) => {
    // Solid outer perimeter skirt below sea level so there are NEVER floating gaps/arches
    if (u <= 0.001 || u >= 0.999 || v <= 0.001 || v >= 0.999) return -2.4;

    // Asymmetric coastal promontory ending in a bold, steep sea-cliff headland nose
    const noseEdge =
      cliffSide === 'right'
        ? Math.pow(Math.max(0, Math.sin(Math.min(1, u) * Math.PI)), 0.46) *
          (1 - Math.pow(Math.max(0, (u - 0.78) / 0.22), 2.8))
        : Math.pow(Math.max(0, Math.sin(u * Math.PI)), 0.55);

    // Sheer sea-facing cliff escarpment along the front edge (solid down to sea level, zero holes!)
    const frontCliff = Math.min(1, Math.pow(Math.max(0, v) / 0.20, 0.42));
    const backTaper = Math.pow(Math.max(0, 1 - Math.max(0, (v - 0.62) / 0.38)), 0.75);
    const envelope = Math.max(0, noseEdge * frontCliff * backTaper);

    // Rolling upland ridge + sharp coastal drainage gullies + craggy cliff ledges
    const broad = 0.58 + fbm(u * 4.2, v * 2.5, seed, 5) * 0.42;
    const gullies = ridged(u * 9.5 + 1.3, v * 6.5 - 0.7, seed + 300, 5) * 0.32;
    const crags = ridged(u * 24.0, v * 15.0, seed + 600, 3) * 0.09;

    // Flat-ish upland pasture crest above steep coastal sea cliffs
    const raw = envelope * (broad + gullies + crags);
    const plateau = raw > 0.64 ? 0.64 + (raw - 0.64) * 0.38 : raw;
    return Math.max(-2.4, plateau * peakHeight - 1.2);
  };

  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    const z = (v - 0.5) * depth;
    for (let c = 0; c <= cols; c++) {
      const u = c / cols;
      const x = (u - 0.5) * width;
      const y = heightAt(u, v);

      const du = 1 / cols;
      const dv = 1 / rows;
      const dx = (heightAt(Math.min(1, u + du), v) - heightAt(Math.max(0, u - du), v)) / (2 * du * width);
      const dz = (heightAt(u, Math.min(1, v + dv)) - heightAt(u, Math.max(0, v - dv))) / (2 * dv * depth);
      const nx = -dx;
      const ny = 1;
      const nz = -dz;
      const len = Math.hypot(nx, ny, nz) || 1;

      positions.push(x, y, z);
      normals.push(nx / len, ny / len, nz / len);
      uvs.push(u, v);
    }
  }

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = r * (cols + 1) + c;
      const b = a + 1;
      const cc = a + cols + 1;
      const dd = cc + 1;
      indices.push(a, cc, b, b, cc, dd);
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.94,
      metallic: 0,
      emission: [0, 0, 0],
      textures: {},
    },
  };
}

export function createCoastalHeadlands(
  root: TgpuRoot,
  pool: meshPool.MeshPool,
  noiseCache: { inject(): any },
  timeUniform: TgpuUniform<d.F32>,
) {
  // 1) Sweeping distant Cornish coastal headland far across the deep sea bay (unreachable by rover — deep sea sinks first)
  const mainPromontory = pool.add({
    meshes: [buildCoastalHeadlandMesh(520, 180, 44, 17, 'right')],
    images: [],
  }).meshes[0];

  // 2) Secondary rolling headland ridge receding further along the horizon
  const farPromontory = pool.add({
    meshes: [buildCoastalHeadlandMesh(620, 200, 38, 83, 'center')],
    images: [],
  }).meshes[0];

  // 3) Soft distant coastal cape low on the horizon across the sea
  const distantCape = pool.add({
    meshes: [buildCoastalHeadlandMesh(380, 130, 22, 149, 'center')],
    images: [],
  }).meshes[0];

  const HeadlandKind = instances.define('CoastalHeadland', {
    material: (pixel) => {
      'use gpu';
      const p = pixel.point.position;
      const n = pixel.point.normal;
      const xz = p.xz;

      // Multi-scale coastal geology & vegetation detail
      const nMacro = perlin2d.sample(std.mul(0.015, xz)) * 0.5 + 0.5;
      const nMed = perlin2d.sample(std.add(std.mul(0.065, xz), d.vec2f(7.3, -4.1))) * 0.5 + 0.5;
      const nFine = perlin2d.sample(std.add(std.mul(0.24, xz), d.vec2f(-11.2, 8.9))) * 0.5 + 0.5;

      // High-frequency fractured coastal cliff crags & vertical rock joints (breaks up smooth silhouette shading!)
      const jointA = 1.0 - std.abs(perlin2d.sample(d.vec2f(xz.x * 0.18 + xz.y * 0.10, p.y * 0.08)));
      const jointB = 1.0 - std.abs(perlin2d.sample(d.vec2f(xz.x * 0.42 - xz.y * 0.25, p.y * 0.22)));
      const rockFacet = perlin2d.sample(d.vec2f(xz.x * 0.30, p.y * 0.38));

      // Crisp Cornish agricultural pasture fields & dark hedgerows on upland slopes
      const warpX = xz.x * 0.024 + perlin2d.sample(std.mul(0.010, xz)) * 0.55;
      const warpZ = xz.y * 0.028 + perlin2d.sample(std.add(std.mul(0.010, xz), d.vec2f(19.1, -6.3))) * 0.55;
      const cellX = std.fract(warpX);
      const cellZ = std.fract(warpZ);
      const fieldId = perlin2d.sample(d.vec2f(std.floor(warpX) * 1.37, std.floor(warpZ) * 1.91)) * 0.5 + 0.5;
      const edgeX = std.min(cellX, 1.0 - cellX);
      const edgeZ = std.min(cellZ, 1.0 - cellZ);
      const hedge = (1.0 - std.smoothstep(0.018, 0.065, std.min(edgeX, edgeZ))) * std.smoothstep(5.0, 12.0, p.y);

      let pasture = std.mix(PASTURE_DARK, PASTURE_MID, std.smoothstep(0.18, 0.72, fieldId));
      pasture = std.mix(pasture, PASTURE_GOLD, std.smoothstep(0.46, 0.84, fieldId * 0.65 + nMacro * 0.35) * 0.82);
      pasture = std.mix(pasture, HEDGEROW_DARK, std.saturate(hedge * 0.85 + std.smoothstep(0.62, 0.82, nMed) * 0.36));

      // Exposed jagged dark-slate & warm-ochre sea cliffs on steep & sea-facing slopes
      const slope = 1.0 - n.y;
      const seaFacing = std.saturate(-n.z * 0.85 + 0.15);
      const cliffMask = std.saturate(
        std.smoothstep(0.07, 0.20, slope) * (0.55 + seaFacing * 0.45) +
          std.smoothstep(0.14, 0.28, slope),
      ) * std.smoothstep(0.2, 3.0, p.y);

      let cliff = std.mix(CLIFF_SLATE, CLIFF_WARM, std.saturate(nMed * 0.55 + nFine * 0.45));
      cliff = std.mix(cliff, CLIFF_CREVICE, std.saturate(std.pow(jointA, 3.0) * 0.65 + std.pow(jointB, 4.0) * 0.45));
      // Micro-facet lighting contrast on rock faces so crags catch raking sunlight sharply
      const rockMicroShade = std.clamp(0.76 + rockFacet * 0.38 + nFine * 0.18, 0.42, 1.32);
      cliff = std.mul(rockMicroShade, cliff);

      let col = std.mix(pasture, cliff, cliffMask);
      col = std.mul(0.84 + nFine * 0.28, col);

      // Subtle atmospheric perspective + drifting cloud shadows + low coastal sea-mist hugging cliff bases
      const toEye = std.sub(cameras.current.$.position, p);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, dist);
      const sunSettings = shading.settings();
      const sunDir = std.normalize(sunSettings.sunDirection);
      const sunInt = sunSettings.sunIntensity;
      const isDay = std.smoothstep(0.28, 0.55, sunInt);
      const sunElev = sunDir.y;
      const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDay;
      const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDay;

      // Drifting cumulus cloud shadows sweeping over the distant green headland pastures & cliffs
      const cloudShad = cloudShadowAt(xz, timeUniform.$);
      col = applyCloudShadow(col, cloudShad * 0.9, sunElev, isDay);

      let airTint = std.mix(std.mix(DIST_AIR_NIGHT, DIST_AIR_GOLD, goldF), DIST_AIR_DAY, dayF);
      const sunLook = std.pow(std.saturate(std.dot(std.mul(-1, viewDir), sunDir)), 4.0);
      const lowSun = (1.0 - std.smoothstep(0.18, 0.52, sunElev)) * isDay;
      airTint = std.add(airTint, std.mul(sunLook * (0.08 + lowSun * 0.18), sunSettings.sunColor));

      // Low-lying coastal sea-mist ribbon clinging to the base of the sea cliffs (y = 0..14 m)
      const mistDrift =
        perlin2d.sample(std.add(std.mul(0.012, xz), d.vec2f(-timeUniform.$ * 0.032, -timeUniform.$ * 0.015))) *
          0.5 +
        0.5;
      const baseMist =
        std.exp(-std.max(d.f32(0), p.y) * 0.13) *
        (0.36 + lowSun * 0.18) *
        (0.55 + mistDrift * 0.55);
      // Distance haze comes from the lighting's physically based fog hook; only cliff-base mist stays here
      col = std.mix(col, airTint, std.saturate(baseMist));

      return materials.glossy(col, d.f32(0.96));
    },
  });

  const headlands = instances.create(root, pool, { kind: HeadlandKind, capacity: 4 });

  // Placed far across the deep sea bay (z = 360..540 m) so they frame the horizon naturally
  // and sit well beyond the deep-ocean sinking ring around the estuary.
  headlands.add(mainPromontory, {
    position: [265, -0.8, 370],
    rotation: [0, Math.sin(-0.18 / 2), 0, Math.cos(-0.18 / 2)],
  });

  headlands.add(farPromontory, {
    position: [440, -0.8, 490],
    rotation: [0, Math.sin(0.24 / 2), 0, Math.cos(0.24 / 2)],
  });

  headlands.add(distantCape, {
    position: [75, -0.8, 540],
    rotation: [0, Math.sin(-0.08 / 2), 0, Math.cos(-0.08 / 2)],
  });

  headlands.flush();

  return {
    renderer: headlands.renderer().pipe(noiseCache.inject()),
    destroy() {
      headlands.destroy();
    },
  };
}
