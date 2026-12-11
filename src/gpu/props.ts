import { srgbToLinear } from '@typegpu/color';
import { instances, materials, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import type { WorldPropsLayout } from '../sim/colliders.ts';
import { SLIPWAY, type BeaconDef } from '../sim/estuary-field.ts';
import { BRIDGE_RES_X, BRIDGE_RES_Z, type WaterMudSim } from './water-mud-sim.ts';

const TIMBER_WOOD = srgbToLinear(d.vec3f(0.41, 0.36, 0.29));
const TIMBER_DIRT_TRACK = srgbToLinear(d.vec3f(0.49, 0.41, 0.30));
const TIMBER_CURB = srgbToLinear(d.vec3f(0.28, 0.24, 0.19));
const PILING_DARK = srgbToLinear(d.vec3f(0.21, 0.18, 0.14));
const DRIFTWOOD_BLEACHED = srgbToLinear(d.vec3f(0.58, 0.54, 0.47));
const ROCK_GRANITE = srgbToLinear(d.vec3f(0.40, 0.38, 0.34));
const ROCK_DARK = srgbToLinear(d.vec3f(0.18, 0.17, 0.15));
const ROCK_LICHEN = srgbToLinear(d.vec3f(0.48, 0.49, 0.30));
const ROCK_MOSS = srgbToLinear(d.vec3f(0.16, 0.21, 0.11));
const BEACON_RED = srgbToLinear(d.vec3f(0.84, 0.20, 0.11));
const BEACON_WHITE = srgbToLinear(d.vec3f(0.92, 0.91, 0.88));

/**
 * Angular, stratified coastal granite boulder mesh with fractured facets and flat embedded base.
 */
function buildBoulderMesh(): meshPool.MeshData {
  const latSteps = 16;
  const lonSteps = 22;
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const samplePos = (theta: number, phi: number): [number, number, number] => {
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    let x = sinT * Math.cos(phi);
    let y = cosT;
    let z = sinT * Math.sin(phi);

    // Multi-frequency angular coastal rock fractures + subtle bedding ledges
    const ridge1 = 1 - Math.abs(Math.sin(x * 2.8 + z * 2.3 + y * 1.9));
    const ridge2 = 1 - Math.abs(Math.cos(x * 5.4 - z * 4.7 + y * 3.8));
    const ledge = Math.sin(y * 6.5 + x * 2.1) * 0.055;
    const disp = 0.86 + ridge1 * 0.22 + ridge2 * 0.11 + ledge;
    x *= disp;
    y *= disp * 0.92;
    z *= disp;
    if (y < -0.32) y = -0.32 + (y + 0.32) * 0.22;
    return [x, y, z];
  };

  for (let lat = 0; lat <= latSteps; lat++) {
    const theta = (lat / latSteps) * Math.PI;
    for (let lon = 0; lon <= lonSteps; lon++) {
      const phi = (lon / lonSteps) * Math.PI * 2;
      const [x, y, z] = samplePos(theta, phi);
      positions.push(x, y, z);
      normals.push(0, 1, 0);
      uvs.push(lon / lonSteps, lat / latSteps);
    }
  }

  for (let lat = 0; lat < latSteps; lat++) {
    for (let lon = 0; lon < lonSteps; lon++) {
      const a = lat * (lonSteps + 1) + lon;
      const b = a + lonSteps + 1;
      // Counter-clockwise outward winding so front faces render solid (never inside-out shells!)
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }

  // Compute outward-facing geometric normals from actual fractured triangle faces
  const nAcc = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i] * 3;
    const ib = indices[i + 1] * 3;
    const ic = indices[i + 2] * 3;
    const ux = positions[ib] - positions[ia];
    const uy = positions[ib + 1] - positions[ia + 1];
    const uz = positions[ib + 2] - positions[ia + 2];
    const vx = positions[ic] - positions[ia];
    const vy = positions[ic + 1] - positions[ia + 1];
    const vz = positions[ic + 2] - positions[ia + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const idx of [ia, ib, ic]) {
      nAcc[idx] += nx;
      nAcc[idx + 1] += ny;
      nAcc[idx + 2] += nz;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    // Guarantee outward normal sign (dot with position vector from center > 0)
    const dot = nAcc[i] * positions[i] + nAcc[i + 1] * positions[i + 1] + nAcc[i + 2] * positions[i + 2];
    const sign = dot < 0 ? -1 : 1;
    const len = Math.hypot(nAcc[i], nAcc[i + 1], nAcc[i + 2]) || 1;
    normals[i] = (nAcc[i] / len) * sign;
    normals[i + 1] = (nAcc[i + 1] / len) * sign;
    normals[i + 2] = (nAcc[i + 2] / len) * sign;
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.88,
      metallic: 0.02,
      emission: [0, 0, 0],
      textures: {},
    },
  };
}

export function createCoastalProps(
  root: TgpuRoot,
  pool: meshPool.MeshPool,
  beacons: readonly BeaconDef[],
  layout: WorldPropsLayout,
  _timeUniform: TgpuUniform<d.F32>,
  noiseCache: { inject(): any },
  sim: WaterMudSim,
  _seed = 1337,
) {
  const tideUniform = root.createUniform(d.f32, 0.05);
  const boxMesh = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const cylMesh = pool.add(meshes.cylinder({ radius: 0.5, height: 1, radialSegments: 12 }));
  const boulderMesh = pool.add({ meshes: [buildBoulderMesh()], images: [] }).meshes[0];

  // 1. Static props: timber slipway curbs/pilings, beacons, groynes, driftwood
  const staticProps = instances.create(root, pool, { capacity: 420 });

  // Dedicated weathered coastal timber shader for the bridge planks with live wet & dirt tire marks
  const bridgeMarks = sim.bridgeMarksRead;
  const SlipwayKind = instances.define('SlipwayTimber', {
    material: (pixel, base) => {
      'use gpu';
      const p = pixel.point.position;
      const n = pixel.point.normal;

      // Weathered wood grain stretched along each plank's X axis
      const grain = perlin2d.sample(d.vec2f(p.x * 1.4, p.z * 14.5)) * 0.5 + 0.5;
      const fiber = perlin2d.sample(d.vec2f(p.x * 4.2, p.z * 42.0)) * 0.5 + 0.5;
      const knot = perlin2d.sample(d.vec2f(p.x * 2.2 + 5.0, p.z * 4.5)) * 0.5 + 0.5;
      let col = std.mul(
        base.color,
        0.80 + grain * 0.28 + (fiber - 0.5) * 0.16 - std.pow(knot, 5.0) * 0.18,
      );

      // Bilinear sample of the 64x192 (~10 cm) bridge tire-mark map (x = wetness, y = dirt)
      const u = std.clamp(
        (p.x - d.f32(SLIPWAY.x - SLIPWAY.width * 0.5)) / d.f32(SLIPWAY.width),
        0.0,
        1.0,
      );
      const v = std.clamp(
        (p.z - d.f32(SLIPWAY.zStart)) / d.f32(SLIPWAY.zEnd - SLIPWAY.zStart),
        0.0,
        1.0,
      );
      const fx = u * d.f32(BRIDGE_RES_X - 1);
      const fz = v * d.f32(BRIDGE_RES_Z - 1);
      const ix0 = d.u32(std.floor(fx));
      const iz0 = d.u32(std.floor(fz));
      const ix1 = std.min(d.u32(BRIDGE_RES_X - 1), ix0 + 1);
      const iz1 = std.min(d.u32(BRIDGE_RES_Z - 1), iz0 + 1);
      const tx = fx - std.floor(fx);
      const tz = fz - std.floor(fz);

      const m00 = bridgeMarks.$[iz0 * BRIDGE_RES_X + ix0];
      const m10 = bridgeMarks.$[iz0 * BRIDGE_RES_X + ix1];
      const m01 = bridgeMarks.$[iz1 * BRIDGE_RES_X + ix0];
      const m11 = bridgeMarks.$[iz1 * BRIDGE_RES_X + ix1];
      const mark = std.mix(std.mix(m00, m10, tx), std.mix(m01, m11, tx), tz);

      const topMask = std.smoothstep(0.45, 0.85, n.y);
      const tread = std.sin(p.z * 20.0 + std.abs(p.x - d.f32(SLIPWAY.x)) * 8.0) * 0.5 + 0.5;

      // Water wicks slightly along porous wood fibers + natural tidal wetting near waterline
      const rawWet = mark.x * topMask;
      const wickedWet = std.saturate(
        rawWet * (0.85 + grain * 0.32) + std.smoothstep(0.08, 0.45, rawWet) * (fiber - 0.5) * 0.16,
      );
      const tideWet = 1.0 - std.smoothstep(tideUniform.$ - 0.02, tideUniform.$ + 0.24, p.y + (grain - 0.5) * 0.05);
      const wet = std.saturate(std.max(wickedWet, tideWet * 0.92));

      // Dry dusty sand/earth tracks when wheels carry dirt without being soaked
      const dirt = std.saturate(mark.y * topMask * (0.82 + tread * 0.28) * (1.0 - wet * 0.42));
      col = std.mix(col, TIMBER_DIRT_TRACK, dirt * 0.58);

      // Wet porous wood darkens deeply and warms in hue, with realistic satin-wet wood fiber sheen (not glass)
      const wetTimberCol = std.mul(col, d.vec3f(0.32, 0.29, 0.25));
      col = std.mix(col, wetTimberCol, std.smoothstep(0.04, 0.72, wet) * (0.86 + tread * 0.14));

      let rough = std.mix(d.f32(0.88), d.f32(0.95), dirt * 0.75);
      rough = std.mix(rough, d.f32(0.28) + (1.0 - fiber) * 0.08, std.smoothstep(0.15, 0.85, wet));
      return materials.glossy(col, rough);
    },
  });

  const slipwayInstances = instances.create(root, pool, { kind: SlipwayKind, capacity: 40 });

  const plankCount = 32;
  const slipLen = SLIPWAY.zEnd - SLIPWAY.zStart;
  const slopeAngle = -Math.atan2(SLIPWAY.topY - 0.08, slipLen);
  const qSlip = [Math.sin(slopeAngle / 2), 0, 0, Math.cos(slopeAngle / 2)] as const;

  for (const side of [-1, 1]) {
    staticProps.add(boxMesh, {
      position: [
        SLIPWAY.x + side * (SLIPWAY.width * 0.47),
        (SLIPWAY.topY + 0.08) * 0.5 + 0.14,
        (SLIPWAY.zStart + SLIPWAY.zEnd) * 0.5,
      ],
      rotation: [qSlip[0], qSlip[1], qSlip[2], qSlip[3]],
      scale: [0.24, 0.22, slipLen],
      color: [TIMBER_CURB.x, TIMBER_CURB.y, TIMBER_CURB.z],
      roughness: 0.92,
      metallic: 0,
    });
  }

  for (let i = 0; i < plankCount; i++) {
    const t = (i + 0.5) / plankCount;
    const z = SLIPWAY.zStart + t * slipLen;
    const y = 0.08 + t * (SLIPWAY.topY - 0.08) + 0.03;
    const shade = 0.84 + ((i * 17) % 7) * 0.045;
    slipwayInstances.add(boxMesh, {
      position: [SLIPWAY.x, y, z],
      rotation: [qSlip[0], qSlip[1], qSlip[2], qSlip[3]],
      scale: [SLIPWAY.width - 0.5, 0.14, 0.62],
      color: [TIMBER_WOOD.x * shade, TIMBER_WOOD.y * shade, TIMBER_WOOD.z * shade],
      roughness: 0.88,
      metallic: 0,
    });
  }
  slipwayInstances.flush();

  for (let i = 0; i <= 9; i++) {
    const t = i / 9;
    const z = SLIPWAY.zStart + t * slipLen;
    const y = 0.08 + t * (SLIPWAY.topY - 0.08);
    for (const side of [-1, 1]) {
      const px = SLIPWAY.x + side * (SLIPWAY.width * 0.5 + 0.14);
      staticProps.add(cylMesh, {
        position: [px, y + 0.35, z],
        scale: [0.34, 1.48, 0.34],
        color: [PILING_DARK.x, PILING_DARK.y, PILING_DARK.z],
        roughness: 0.92,
        metallic: 0,
      });
    }
  }

  // Clean, grounded red-and-white coastal channel marker posts (zero floating parts)
  const beaconLampIds: ReturnType<typeof staticProps.add>[] = [];
  for (const b of beacons) {
    // Weathered dark timber piling base embedded firmly into the sand/water
    staticProps.add(cylMesh, {
      position: [b.x, b.groundY + 0.35, b.z],
      scale: [0.30, 1.40, 0.30],
      color: [PILING_DARK.x, PILING_DARK.y, PILING_DARK.z],
      roughness: 0.90,
      metallic: 0,
    });
    // Flush-stacked red & white painted cylindrical bands seamlessly continuing the post
    const bandH = 0.56;
    const bandBaseY = b.groundY + 1.05;
    for (let seg = 0; seg < 4; seg++) {
      const col = seg % 2 === 0 ? BEACON_RED : BEACON_WHITE;
      staticProps.add(cylMesh, {
        position: [b.x, bandBaseY + (seg + 0.5) * bandH, b.z],
        scale: [0.27, bandH + 0.01, 0.27],
        color: [col.x, col.y, col.z],
        roughness: 0.48,
        metallic: 0.04,
      });
    }
    // Crisp solid red topmark beacon cap seated flush on the top of the post
    const topY = bandBaseY + 4 * bandH;
    staticProps.add(boxMesh, {
      position: [b.x, topY + 0.20, b.z],
      scale: [0.36, 0.42, 0.36],
      color: [BEACON_RED.x, BEACON_RED.y, BEACON_RED.z],
      roughness: 0.44,
      metallic: 0.05,
    });
    // Small integrated beacon indicator lens seated flush on the cap top
    const lampId = staticProps.add(cylMesh, {
      position: [b.x, topY + 0.46, b.z],
      scale: [0.16, 0.12, 0.16],
      color: [1.0, 0.65, 0.1],
      roughness: 0.18,
      metallic: 0,
      emission: [4.2, 2.0, 0.15],
    });
    beaconLampIds.push(lampId);
  }

  for (const gp of layout.groynePosts) {
    staticProps.add(cylMesh, {
      position: [gp.x, gp.y + gp.height * 0.4, gp.z],
      scale: [gp.radius * 2, gp.height, gp.radius * 2],
      color: [PILING_DARK.x * 1.1, PILING_DARK.y * 1.1, PILING_DARK.z * 1.1],
      roughness: 0.92,
      metallic: 0,
    });
  }

  // Dedicated weathered coastal granite boulder shader (fractured grain, golden sea-lichen tops, damp moss base)
  const BoulderKind = instances.define('CoastalBoulder', {
    material: (pixel, base) => {
      'use gpu';
      const p = pixel.point.position;
      const n = pixel.point.normal;
      const grain = perlin2d.sample(d.vec2f(p.x * 2.6 + p.y * 1.9, p.z * 2.6 - p.y * 1.4)) * 0.5 + 0.5;
      const speckle = perlin2d.sample(d.vec2f(p.x * 9.5, p.z * 9.5 + p.y * 7.2)) * 0.5 + 0.5;
      const crack = 1.0 - std.abs(perlin2d.sample(d.vec2f(p.x * 3.8 + p.z * 2.2, p.y * 4.5)));

      let col = std.mix(ROCK_DARK, base.color, grain * 0.65 + speckle * 0.35);
      // Crisp dark fracture veins
      col = std.mix(col, ROCK_DARK, std.pow(crack, 4.0) * 0.65);
      // Subtle sunlit golden coastal lichen on upward-facing granite surfaces
      const topMask = std.smoothstep(0.55, 0.88, n.y) * std.smoothstep(0.52, 0.78, grain);
      col = std.mix(col, ROCK_LICHEN, topMask * 0.42);
      // Damp dark sea-moss around lower tidal edges
      const wetBase = 1.0 - std.smoothstep(0.05, 0.55, p.y);
      col = std.mix(col, ROCK_MOSS, wetBase * 0.52);

      const rough = std.mix(d.f32(0.92), d.f32(0.46), wetBase * 0.7);
      return materials.glossy(col, rough);
    },
  });

  const boulderInstances = instances.create(root, pool, { kind: BoulderKind, capacity: 32 });
  for (const b of layout.boulders) {
    const shade = 0.86 + (b.seed % 4) * 0.09;
    boulderInstances.add(boulderMesh, {
      position: [b.x, b.y + b.radiusY * 0.18, b.z],
      rotation: [0, Math.sin(b.yaw / 2), 0, Math.cos(b.yaw / 2)],
      scale: [b.radiusX, b.radiusY, b.radiusZ],
      color: [ROCK_GRANITE.x * shade, ROCK_GRANITE.y * shade, ROCK_GRANITE.z * shade],
      roughness: 0.88,
      metallic: 0.02,
    });
  }
  boulderInstances.flush();

  for (const log of layout.driftwood) {
    const halfY = log.yaw * 0.5;
    const cy = Math.cos(halfY);
    const sy = Math.sin(halfY);
    const s45 = Math.SQRT1_2;
    staticProps.add(cylMesh, {
      position: [log.x, log.y + log.radius * 0.65, log.z],
      rotation: [cy * s45, sy * s45, -sy * s45, cy * s45],
      scale: [log.radius * 2, log.length, log.radius * 1.8],
      color: [DRIFTWOOD_BLEACHED.x, DRIFTWOOD_BLEACHED.y, DRIFTWOOD_BLEACHED.z],
      roughness: 0.94,
      metallic: 0,
    });
  }

  staticProps.flush();

  return {
    staticRenderer: staticProps.renderer(),
    slipwayRenderer: slipwayInstances.renderer().pipe(noiseCache.inject()),
    boulderRenderer: boulderInstances.renderer().pipe(noiseCache.inject()),

    updateBeacons(time: number, tagged: readonly boolean[], tideY = 0.05) {
      tideUniform.write(tideY);
      const pulse = 0.35 + 0.65 * Math.pow(Math.max(0, Math.sin(time * 3.2)), 4);
      for (let i = 0; i < beaconLampIds.length; i++) {
        if (tagged[i]) {
          staticProps.write(beaconLampIds[i], {
            color: [0.15, 0.95, 0.45],
            emission: [0.4, 5.2, 1.6],
          });
        } else {
          staticProps.write(beaconLampIds[i], {
            color: [1.0, 0.6, 0.1],
            emission: [7.0 * pulse, 2.9 * pulse, 0.15 * pulse],
          });
        }
      }
      staticProps.flush();
    },

    destroy() {
      staticProps.destroy();
      slipwayInstances.destroy();
      boulderInstances.destroy();
    },
  };
}
