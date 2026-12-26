/**
 * Solid world colliders (beacon towers, slipway guide pilings, timber groynes, coastal boulders).
 * Pure TypeScript so collision resolution is shared by physics and prop placement and tested in Node.
 */
import {
  baseEstuaryHeight,
  SHIPWRECK_POS,
  SHIPWRECK_SCALE,
  SLIPWAY,
  type BeaconDef,
  type ShipwreckDef,
} from './estuary-field.ts';

export type ColliderKind = 'beacon' | 'piling' | 'groyne' | 'boulder' | 'driftwood' | 'shipwreck';

export interface CylinderCollider {
  readonly x: number;
  readonly z: number;
  readonly radius: number;
  readonly topY: number;
  readonly kind: ColliderKind;
}

export interface BoulderDef {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radiusX: number;
  readonly radiusY: number;
  readonly radiusZ: number;
  readonly yaw: number;
  readonly seed: number;
}

export interface GroynePostDef {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly height: number;
  readonly radius: number;
}

export interface DriftwoodDef {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly length: number;
  readonly radius: number;
  readonly yaw: number;
}

export interface SlipwayPilingDef {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface WorldPropsLayout {
  readonly colliders: CylinderCollider[];
  readonly slipwayPilings: SlipwayPilingDef[];
  readonly boulders: BoulderDef[];
  readonly groynePosts: GroynePostDef[];
  readonly driftwood: DriftwoodDef[];
  readonly shipwreck: ShipwreckDef;
}

function hash01(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
}

/**
 * Generates deterministic solid prop placements and matching cylinder colliders
 * for the estuary so physics and visuals share one exact layout.
 */
export function buildWorldPropsLayout(beacons: readonly BeaconDef[], seed = 1337): WorldPropsLayout {
  const colliders: CylinderCollider[] = [];
  const slipwayPilings: SlipwayPilingDef[] = [];
  const boulders: BoulderDef[] = [];
  const groynePosts: GroynePostDef[] = [];
  const driftwood: DriftwoodDef[] = [];

  // 1. Solid channel beacon plinths & towers
  for (const b of beacons) {
    colliders.push({
      x: b.x,
      z: b.z,
      radius: 0.92,
      topY: b.groundY + 5.2,
      kind: 'beacon',
    });
  }

  // 2. Solid timber slipway guide pilings (both sides of the wooden ramp)
  const slipLen = SLIPWAY.zEnd - SLIPWAY.zStart;
  for (let i = 0; i <= 9; i++) {
    const t = i / 9;
    const z = SLIPWAY.zStart + t * slipLen;
    const y = 0.08 + t * (SLIPWAY.topY - 0.08);
    for (const side of [-1, 1]) {
      const px = SLIPWAY.x + side * (SLIPWAY.width * 0.5 + 0.14);
      slipwayPilings.push({ x: px, y, z });
      colliders.push({
        x: px,
        z,
        radius: 0.24,
        topY: y + 1.15,
        kind: 'piling',
      });
    }
  }

  // 3. Two weathered coastal timber groynes (breakwater rows of posts) on the outer flanks
  const groyneLines = [
    { x0: 46, z0: 26, dx: -1.4, dz: -0.9, count: 9 },
    { x0: -48, z0: 28, dx: 1.3, dz: -1.0, count: 9 },
  ];
  for (let g = 0; g < groyneLines.length; g++) {
    const line = groyneLines[g];
    for (let i = 0; i < line.count; i++) {
      const px = line.x0 + line.dx * i;
      const pz = line.z0 + line.dz * i;
      const gy = baseEstuaryHeight(px, pz, seed);
      const h = 1.05 + hash01(g * 31 + i * 7) * 0.45;
      const rad = 0.19;
      groynePosts.push({ x: px, y: gy, z: pz, height: h, radius: rad });
      colliders.push({ x: px, z: pz, radius: rad + 0.08, topY: gy + h, kind: 'groyne' });
    }
  }

  // 4. Sea-worn coastal boulders clustered naturally along dune toes & slipway flanks (clear of slipway & track!)
  const boulderSeeds: Array<[number, number, number]> = [
    [SLIPWAY.x - 7.8, SLIPWAY.zStart + 5, 0.85],
    [SLIPWAY.x - 9.4, SLIPWAY.zStart + 11, 1.15],
    [SLIPWAY.x + 7.6, SLIPWAY.zStart + 4, 0.92],
    [SLIPWAY.x + 9.8, SLIPWAY.zStart + 13, 0.72],
    [22, 32, 1.10],
    [25, 34, 0.78],
    [42, 16, 1.05],
    [45, 13, 0.75],
    [-42, 36, 1.15],
    [-46, 39, 0.78],
    [-10, 32, 0.65],
    [8, 30, 0.62],
  ];
  for (let i = 0; i < boulderSeeds.length; i++) {
    const [bx, bz, r] = boulderSeeds[i];
    const by = baseEstuaryHeight(bx, bz, seed);
    const rx = r * (0.95 + hash01(i * 11 + 1) * 0.35);
    const ry = r * (0.48 + hash01(i * 11 + 2) * 0.24);
    const rz = r * (0.90 + hash01(i * 11 + 3) * 0.35);
    const yaw = hash01(i * 11 + 4) * Math.PI * 2;
    boulders.push({ x: bx, y: by, z: bz, radiusX: rx, radiusY: ry, radiusZ: rz, yaw, seed: i + 1 });
    // Coastal boulders are fully climbable by the 6x6 wheels (only huge cliff-sized rocks > 1.1m tall block horizontally)
    if (ry > 1.1) {
      colliders.push({
        x: bx,
        z: bz,
        radius: Math.max(rx, rz) * 0.72,
        topY: by + ry * 1.15,
        kind: 'boulder',
      });
    }
  }

  // 5. Bleached coastal driftwood logs along the high-tide wrack line
  const logSpecs: Array<[number, number, number, number]> = [
    [-32, 36, 4.4, 0.4],
    [-6, 39, 3.8, -0.25],
    [29, 37, 4.8, 0.65],
    [-46, -12, 3.6, 1.15],
  ];
  for (let i = 0; i < logSpecs.length; i++) {
    const [lx, lz, len, yaw] = logSpecs[i];
    const ly = baseEstuaryHeight(lx, lz, seed);
    const rad = 0.24;
    driftwood.push({ x: lx, y: ly, z: lz, length: len, radius: rad, yaw });
    // Represent log as 3 small spheres/cylinders along its axis so it's solid end-to-end
    const dx = Math.sin(yaw);
    const dz = Math.cos(yaw);
    for (const offset of [-len * 0.33, 0, len * 0.33]) {
      colliders.push({
        x: lx + dx * offset,
        z: lz + dz * offset,
        radius: rad + 0.14,
        topY: ly + rad * 2.1,
        kind: 'driftwood',
      });
    }
  }

  // 6. Hero tilted wooden fishing trawler shipwreck on the central sandbar (5 overlapping hull colliders)
  const wreckY = baseEstuaryHeight(SHIPWRECK_POS.x, SHIPWRECK_POS.z, seed);
  const shipwreck: ShipwreckDef = {
    x: SHIPWRECK_POS.x,
    z: SHIPWRECK_POS.z,
    groundY: wreckY,
    yaw: SHIPWRECK_POS.yaw,
    roll: SHIPWRECK_POS.roll,
    pitch: SHIPWRECK_POS.pitch,
  };
  const wFwdX = Math.sin(shipwreck.yaw);
  const wFwdZ = Math.cos(shipwreck.yaw);
  const hullStations: Array<[number, number]> = [
    [-5.2, 1.9],
    [-2.8, 2.35],
    [0.0, 2.55],
    [2.8, 2.25],
    [5.4, 1.55],
  ];
  for (const [offset, rad] of hullStations) {
    colliders.push({
      x: shipwreck.x + wFwdX * offset * SHIPWRECK_SCALE,
      z: shipwreck.z + wFwdZ * offset * SHIPWRECK_SCALE,
      radius: rad * SHIPWRECK_SCALE,
      topY: wreckY + 4.5 * SHIPWRECK_SCALE,
      kind: 'shipwreck',
    });
  }

  return { colliders, slipwayPilings, boulders, groynePosts, driftwood, shipwreck };
}
