import { srgbToLinear } from '@typegpu/color';
import { instances, materials, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { SHIPWRECK_SCALE, type ShipwreckDef } from '../sim/estuary-field.ts';

// Authentic weathered North Sea / Cornish wooden trawler palette
const HULL_TIMBER = srgbToLinear(d.vec3f(0.44, 0.37, 0.28));
const HULL_TIMBER_DARK = srgbToLinear(d.vec3f(0.24, 0.19, 0.14));
const HULL_PAINT_CREAM = srgbToLinear(d.vec3f(0.76, 0.72, 0.63));
const HULL_PAINT_TEAL = srgbToLinear(d.vec3f(0.28, 0.40, 0.43));
const HULL_RUST = srgbToLinear(d.vec3f(0.46, 0.19, 0.09));
const HULL_RUST_DARK = srgbToLinear(d.vec3f(0.26, 0.10, 0.05));
const HULL_ALGAE = srgbToLinear(d.vec3f(0.15, 0.21, 0.11));
const DECK_WOOD = srgbToLinear(d.vec3f(0.47, 0.41, 0.32));
const CABIN_CREAM = srgbToLinear(d.vec3f(0.72, 0.67, 0.58));
const CABIN_TIMBER = srgbToLinear(d.vec3f(0.32, 0.25, 0.19));
const CABIN_INTERIOR = srgbToLinear(d.vec3f(0.06, 0.06, 0.055));
const CABIN_GLASS = srgbToLinear(d.vec3f(0.07, 0.12, 0.15));
const MAST_WOOD = srgbToLinear(d.vec3f(0.35, 0.28, 0.21));
const RUST_IRON = srgbToLinear(d.vec3f(0.30, 0.15, 0.09));
const BRASS_LANTERN = srgbToLinear(d.vec3f(0.62, 0.46, 0.22));
const RIGGING_WIRE = srgbToLinear(d.vec3f(0.14, 0.13, 0.12));
const LIFE_RING_RED = srgbToLinear(d.vec3f(0.82, 0.20, 0.11));

/**
 * Curved, flared clinker-planked wooden fishing trawler hull (~14.8 m long, 4.9 m beam)
 * with physical lapstrake plank ridges, rounded cruiser stern counter, and bulwark gunwale lip.
 */
function buildTrawlerHullMesh(): meshPool.MeshData {
  const zSteps = 32;
  const uSteps = 24;
  const halfLen = 7.4;
  const maxHalfBeam = 2.48;
  const strakes = 11;

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let iz = 0; iz <= zSteps; iz++) {
    const tz = iz / zSteps; // 0 = stern (-Z), 1 = bow (+Z)
    const z = (tz * 2 - 1) * halfLen;

    let beamFrac = 1.0;
    if (tz > 0.50) {
      const b = (tz - 0.50) / 0.50;
      beamFrac = Math.pow(Math.max(0.012, 1 - b * b), 0.70);
    } else if (tz < 0.28) {
      // Rounded cruiser trawler stern counter (tapers gracefully instead of a flat box)
      const s = (0.28 - tz) / 0.28;
      beamFrac = Math.pow(Math.max(0.18, 1 - s * s * 0.72), 0.62);
    }

    const sheerY =
      2.22 +
      Math.pow(Math.max(0, tz - 0.38), 1.65) * 1.48 +
      Math.pow(Math.max(0, 0.32 - tz), 1.45) * 0.52;
    const keelY =
      tz > 0.78
        ? ((tz - 0.78) / 0.22) * 1.32
        : tz < 0.14
          ? ((0.14 - tz) / 0.14) * 0.65
          : 0.0;

    for (let iu = 0; iu <= uSteps; iu++) {
      const tu = iu / uSteps;
      const side = (tu - 0.5) * 2;
      const absS = Math.abs(side);

      // Graceful bow flare and soft midship bilge curve
      const flare = tz > 0.58 ? 1 + (tz - 0.58) * 0.42 * Math.pow(absS, 1.9) : 1;
      // Physical clinker lapstrake step so directional sunlight rakes across individual planks
      const strakePhase = (absS * strakes) % 1;
      const clinkerOut = absS > 0.12 && absS < 0.96 ? (1 - strakePhase) * 0.032 : 0;
      // Subtle gunwale tumblehome/cap thickness at top sheer
      const x =
        Math.sign(side) *
        (Math.pow(absS, 0.68) * maxHalfBeam * beamFrac * flare + clinkerOut);
      const y = keelY + Math.pow(absS, 1.48) * (sheerY - keelY);

      const nx = Math.sign(side) * (0.22 + absS * 0.78);
      const ny = -(1 - absS) * 0.78 + 0.16 + (strakePhase > 0.85 ? -0.18 : 0.04);
      const nz = tz > 0.72 ? 0.38 : tz < 0.16 ? -0.35 : 0;
      const nLen = Math.hypot(nx, ny, nz) || 1;

      positions.push(x, y, z);
      normals.push(nx / nLen, ny / nLen, nz / nLen);
      uvs.push(tz, absS);
    }
  }

  for (let iz = 0; iz < zSteps; iz++) {
    for (let iu = 0; iu < uSteps; iu++) {
      const a = iz * (uSteps + 1) + iu;
      const b = a + 1;
      const c = a + (uSteps + 1);
      const dd = c + 1;
      indices.push(a, c, b, b, c, dd);
    }
  }

  // Rounded stern counter closure
  const sternCenterIdx = positions.length / 3;
  positions.push(0, 1.65, -halfLen - 0.18);
  normals.push(0, 0.15, -0.98);
  uvs.push(0, 0.55);
  for (let iu = 0; iu < uSteps; iu++) {
    indices.push(sternCenterIdx, iu, iu + 1);
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.88,
      metallic: 0.03,
      emission: [0, 0, 0],
      textures: {},
      doubleSided: true,
    },
  };
}

/**
 * Tapered wooden spar mesh (bottom radius 0.5, top radius 0.22, height 1 centered at origin)
 * so masts, yardarms, and derrick booms taper realistically.
 */
function buildTaperedSparMesh(rBottom = 0.5, rTop = 0.22, radialSegments = 10): meshPool.MeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let row = 0; row <= 1; row++) {
    const y = row - 0.5;
    const r = row === 0 ? rBottom : rTop;
    for (let i = 0; i <= radialSegments; i++) {
      const u = i / radialSegments;
      const theta = u * Math.PI * 2;
      const cx = Math.cos(theta);
      const cz = Math.sin(theta);
      positions.push(cx * r, y, cz * r);
      const ny = rBottom - rTop;
      const nLen = Math.hypot(cx, ny, cz) || 1;
      normals.push(cx / nLen, ny / nLen, cz / nLen);
      uvs.push(u, row);
    }
  }

  const stride = radialSegments + 1;
  for (let i = 0; i < radialSegments; i++) {
    const a = i;
    const b = i + 1;
    const c = i + stride;
    const dd = i + stride + 1;
    indices.push(a, c, b, b, c, dd);
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.86,
      metallic: 0.04,
      emission: [0, 0, 0],
      textures: {},
    },
  };
}

/** Quaternion rotating +Y axis to point along unit vector (dx, dy, dz). */
function quatFromYTo(dx: number, dy: number, dz: number): Float32Array {
  const len = Math.hypot(dx, dy, dz) || 1;
  const vx = dx / len;
  const vy = dy / len;
  const vz = dz / len;
  if (vy > 0.9999) return quat.identity();
  if (vy < -0.9999) return quat.fromAxisAngle([1, 0, 0], Math.PI);
  // cross((0,1,0), v) = (vz, 0, -vx)
  const ax = vz;
  const az = -vx;
  const aLen = Math.hypot(ax, az) || 1;
  const angle = Math.acos(Math.max(-1, Math.min(1, vy)));
  return quat.fromAxisAngle([ax / aLen, 0, az / aLen], angle);
}

export function createShipwreck(
  root: TgpuRoot,
  pool: meshPool.MeshPool,
  wreck: ShipwreckDef,
  noiseCache: { inject(): any },
) {
  const hullModel = pool.add({ meshes: [buildTrawlerHullMesh()], images: [] });
  const hullMesh = hullModel.meshes[0];
  const sparMesh = pool.add({ meshes: [buildTaperedSparMesh(0.5, 0.22, 10)], images: [] }).meshes[0];
  const boxMesh = pool.add(meshes.box({ width: 1, height: 1, depth: 1 }));
  const cylMesh = pool.add(meshes.cylinder({ radius: 0.5, height: 1, radialSegments: 10 }));
  const lifeRingMesh = pool.add(meshes.torus({ radius: 0.34, tube: 0.08, ringSegments: 12, tubeSegments: 8 }));

  // Weathered clinker-planked hull: crisp lapstrake seams, peeling cream/teal paint, vertical rust streaks, algae keel
  const HullKind = instances.define('ShipwreckHull', {
    material: (pixel) => {
      'use gpu';
      const u = pixel.point.uv.x;
      const v = pixel.point.uv.y;

      // Fine weathered wood grain + subtle chipped paint (high-frequency realistic decay, never blobby camo)
      const strakeF = std.fract(v * 13.0);
      const seamDark = std.smoothstep(0.0, 0.14, strakeF) * (1.0 - std.smoothstep(0.92, 1.0, strakeF) * 0.35);
      const woodGrain = perlin2d.sample(d.vec2f(u * 38.0, v * 12.0)) * 0.5 + 0.5;

      // Fine peeling paint along upper gunwale & mid-planks
      const paintMacro = perlin2d.sample(d.vec2f(u * 14.0, v * 8.5)) * 0.5 + 0.5;
      const paintChip = perlin2d.sample(d.vec2f(u * 34.0 + 3.1, v * 26.0 - 2.3)) * 0.5 + 0.5;
      const flakeMask = std.smoothstep(0.52, 0.64, paintMacro * 0.55 + paintChip * 0.45);

      // Vertical rust streaks weeping downward from scuppers, portholes & iron fastenings
      const rustColNoise = perlin2d.sample(d.vec2f(u * 42.0, v * 3.0)) * 0.5 + 0.5;
      const rustFine = perlin2d.sample(d.vec2f(u * 72.0, v * 7.5)) * 0.5 + 0.5;
      const rustStreak = std.smoothstep(0.50, 0.74, rustColNoise * 0.68 + rustFine * 0.32) * std.smoothstep(0.14, 0.90, v);

      // Base warm dark weathered oak planking
      let col = std.mix(HULL_TIMBER_DARK, HULL_TIMBER, woodGrain * 0.72 + 0.22);

      // Subtle faded cream-white upper sheer & weathered grey-teal mid-hull remnants
      const isUpperBand = std.smoothstep(0.72, 0.80, v);
      const paintCol = std.mix(HULL_PAINT_TEAL, HULL_PAINT_CREAM, isUpperBand);
      col = std.mix(col, paintCol, flakeMask * std.smoothstep(0.32, 0.56, v) * 0.55);

      // Rich iron-oxide rust streaks
      const rustTone = std.mix(HULL_RUST_DARK, HULL_RUST, rustFine);
      col = std.mix(col, rustTone, rustStreak * 0.76);

      // Dark wet olive-green algae & barnacle crust near tidal waterline
      const algaeMask = (1 - std.smoothstep(0.06, 0.32, v)) * (0.68 + paintChip * 0.32);
      col = std.mix(col, HULL_ALGAE, algaeMask * 0.90);

      // Apply lapstrake plank shadow
      col = std.mul(0.64 + seamDark * 0.40, col);

      const rough = std.mix(d.f32(0.42), d.f32(0.93), std.smoothstep(0.08, 0.36, v));
      return materials.glossy(col, rough);
    },
  });

  // Weathered cabin, timber bulwarks, decks, and spars with crisp vertical board seams & rust drips
  const CabinKind = instances.define('ShipwreckCabin', {
    material: (pixel, base) => {
      'use gpu';
      const p = pixel.point.position;
      const boardF = std.fract((p.x + p.z) * 3.8);
      const boardSeam = std.smoothstep(0.0, 0.12, boardF);
      const rot = perlin2d.sample(d.vec2f(p.x * 2.2 + p.z * 1.6, p.y * 2.6)) * 0.5 + 0.5;
      const rust = perlin2d.sample(d.vec2f(p.x * 5.2 - p.z * 4.1, p.y * 1.4)) * 0.5 + 0.5;
      let col = std.mix(CABIN_TIMBER, base.color, std.smoothstep(0.32, 0.58, rot));
      col = std.mix(col, HULL_RUST, std.smoothstep(0.64, 0.84, rust) * 0.58);
      col = std.mul(0.76 + boardSeam * 0.28, col);
      return materials.glossy(col, d.f32(0.88));
    },
  });

  const hullInstances = instances.create(root, pool, { kind: HullKind, capacity: 2 });
  const cabinInstances = instances.create(root, pool, { kind: CabinKind, capacity: 110 });
  const parts = instances.create(root, pool, { capacity: 110 });

  const qYaw = quat.fromAxisAngle([0, 1, 0], wreck.yaw);
  const qPitch = quat.fromAxisAngle([1, 0, 0], wreck.pitch);
  const qRoll = quat.fromAxisAngle([0, 0, 1], wreck.roll);
  const qShip = quat.mul(quat.mul(qYaw, qPitch), qRoll);

  const S = SHIPWRECK_SCALE;
  const shipBaseY = wreck.groundY - 0.38 * S;

  const shipPos = (lx: number, ly: number, lz: number): [number, number, number] => {
    const slx = lx * S;
    const sly = ly * S;
    const slz = lz * S;
    const qx = qShip[0];
    const qy = qShip[1];
    const qz = qShip[2];
    const qw = qShip[3];
    const tx = 2 * (qy * slz - qz * sly);
    const ty = 2 * (qz * slx - qx * slz);
    const tz = 2 * (qx * sly - qy * slx);
    return [
      wreck.x + slx + qw * tx + (qy * tz - qz * ty),
      shipBaseY + sly + qw * ty + (qz * tx - qx * tz),
      wreck.z + slz + qw * tz + (qx * ty - qy * tx),
    ];
  };

  const addWeathered = (
    mesh: meshPool.Mesh,
    lx: number,
    ly: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    col: d.v3f,
    extraRot?: Float32Array,
  ) => {
    const r = extraRot ? quat.mul(qShip, extraRot) : qShip;
    cabinInstances.add(mesh, {
      position: shipPos(lx, ly, lz),
      rotation: [r[0], r[1], r[2], r[3]],
      scale: [sx * S, sy * S, sz * S],
      color: [col.x, col.y, col.z],
      roughness: 0.88,
      metallic: 0.04,
    });
  };

  const addPart = (
    mesh: meshPool.Mesh,
    lx: number,
    ly: number,
    lz: number,
    sx: number,
    sy: number,
    sz: number,
    col: d.v3f,
    roughness = 0.86,
    metallic = 0.05,
    extraRot?: Float32Array,
  ) => {
    const r = extraRot ? quat.mul(qShip, extraRot) : qShip;
    parts.add(mesh, {
      position: shipPos(lx, ly, lz),
      rotation: [r[0], r[1], r[2], r[3]],
      scale: [sx * S, sy * S, sz * S],
      color: [col.x, col.y, col.z],
      roughness,
      metallic,
    });
  };

  /** Add a taut rigging stay or spar connecting exact ship-local points A -> B. */
  const addLineBetween = (
    mesh: meshPool.Mesh,
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    thickness: number,
    col: d.v3f,
    useWeathered = false,
  ) => {
    const dx = bx - ax;
    const dy = by - ay;
    const dz = bz - az;
    const len = Math.hypot(dx, dy, dz);
    const mx = (ax + bx) * 0.5;
    const my = (ay + by) * 0.5;
    const mz = (az + bz) * 0.5;
    const rot = quatFromYTo(dx, dy, dz);
    if (useWeathered) {
      addWeathered(mesh, mx, my, mz, thickness, len, thickness, col, rot);
    } else {
      addPart(mesh, mx, my, mz, thickness, len, thickness, col, 0.78, 0.55, rot);
    }
  };

  // 1. Curved Clinker-Planked Hull
  hullInstances.add(hullMesh, {
    position: [wreck.x, shipBaseY, wreck.z],
    rotation: [qShip[0], qShip[1], qShip[2], qShip[3]],
    scale: [S, S, S],
  });
  hullInstances.flush();

  // 2. Weathered Timber Deck, Fish-Hold Hatch Coaming, Bulwark Ribs, Cap Rails & Deck Winch
  addWeathered(boxMesh, 0, 1.88, -0.5, 4.05, 0.16, 11.4, DECK_WOOD);
  addWeathered(boxMesh, 0, 2.28, 5.1, 2.55, 0.16, 3.0, DECK_WOOD);
  // Raised fish-hold hatch coaming with slatted timber cover
  addWeathered(boxMesh, 0, 2.18, 1.75, 2.05, 0.56, 2.35, HULL_TIMBER);
  addWeathered(boxMesh, 0, 2.49, 1.75, 2.16, 0.08, 2.46, DECK_WOOD);

  // Heavy rusted trawl winch assembly forward of wheelhouse (twin drums + side frames + hawser)
  const qRotZ90 = quat.fromAxisAngle([0, 0, 1], Math.PI / 2);
  addPart(cylMesh, -0.42, 2.38, 0.05, 0.46, 0.52, 0.46, RUST_IRON, 0.82, 0.65, qRotZ90);
  addPart(cylMesh, 0.42, 2.38, 0.05, 0.46, 0.52, 0.46, RUST_IRON, 0.82, 0.65, qRotZ90);
  addPart(cylMesh, 0, 2.38, 0.05, 0.14, 1.56, 0.14, RUST_IRON, 0.78, 0.7, qRotZ90);
  for (const wx of [-0.76, 0, 0.76]) {
    addPart(boxMesh, wx, 2.26, 0.05, 0.10, 0.62, 0.58, RUST_IRON, 0.84, 0.6);
  }
  // Foredeck anchor windlass & mooring bollards
  addPart(cylMesh, 0, 2.55, 5.65, 0.32, 0.72, 0.32, RUST_IRON, 0.82, 0.6, qRotZ90);
  for (const side of [-1.75, 1.75]) {
    addPart(cylMesh, side, 2.35, 3.6, 0.16, 0.42, 0.16, RUST_IRON, 0.84, 0.55);
    addPart(cylMesh, side, 2.12, -4.4, 0.16, 0.42, 0.16, RUST_IRON, 0.84, 0.55);
  }

  // Interior timber bulwark frames (ribs) & thick gunwale cap rails along port & starboard
  for (const lz of [-4.2, -2.8, -1.2, 0.2, 1.4, 2.6, 3.8, 5.0]) {
    const bw = lz > 3.2 ? 1.55 : lz < -3.2 ? 1.82 : 2.02;
    const by = lz > 3.2 ? 2.52 : 2.32;
    for (const side of [-1, 1]) {
      addWeathered(boxMesh, side * bw, by, lz, 0.12, 0.82, 0.12, HULL_TIMBER_DARK);
    }
  }
  addWeathered(boxMesh, -2.02, 2.74, 0.4, 0.18, 0.10, 7.6, HULL_TIMBER);
  addWeathered(boxMesh, 2.02, 2.74, 0.4, 0.18, 0.10, 7.6, HULL_TIMBER);

  // 3. Detailed Multi-Pane Wheelhouse with Real Recessed Interior Depth!
  // Lower solid cabin bulkhead walls (below window sill y = 2.95)
  addWeathered(boxMesh, 0, 2.42, -2.2, 2.66, 1.06, 2.96, CABIN_CREAM);
  // Dark interior cabin core (recessed inside so windows look into a real shadowed wheelhouse!)
  addPart(boxMesh, 0, 3.45, -2.35, 2.15, 1.15, 2.35, CABIN_INTERIOR, 0.96, 0.0);
  // Interior helm console + wooden ship's wheel visible through front windows
  addWeathered(boxMesh, 0, 3.05, -1.35, 0.95, 0.48, 0.42, CABIN_TIMBER);
  addPart(lifeRingMesh, 0, 3.36, -1.52, 0.72, 0.72, 0.72, MAST_WOOD, 0.84, 0.05);
  // Upper cabin header fascia above windows + solid aft bulkhead wall
  addWeathered(boxMesh, 0, 3.88, -2.2, 2.68, 0.42, 2.98, CABIN_CREAM);
  addWeathered(boxMesh, 0, 3.38, -3.60, 2.66, 1.05, 0.18, CABIN_CREAM);
  // 4 stout corner pillars of the wheelhouse
  for (const cx of [-1.25, 1.25]) {
    for (const cz of [-0.78, -3.60]) {
      addWeathered(boxMesh, cx, 3.38, cz, 0.18, 1.05, 0.18, CABIN_CREAM);
    }
  }
  // Recessed tinted glass panes slightly behind the wooden window mullions
  addPart(boxMesh, 0, 3.32, -0.86, 2.28, 0.72, 0.03, CABIN_GLASS, 0.08, 0.25);
  addPart(boxMesh, -1.24, 3.32, -2.18, 0.03, 0.72, 2.45, CABIN_GLASS, 0.08, 0.25);
  addPart(boxMesh, 1.24, 3.32, -2.18, 0.03, 0.72, 2.45, CABIN_GLASS, 0.08, 0.25);
  // Crisp front multi-pane wooden mullions (3 front panes) + horizontal sash bars
  for (const mx of [-1.14, -0.38, 0.38, 1.14]) {
    addWeathered(boxMesh, mx, 3.32, -0.74, 0.08, 0.82, 0.10, CABIN_TIMBER);
  }
  addWeathered(boxMesh, 0, 3.69, -0.74, 2.38, 0.08, 0.12, CABIN_TIMBER);
  addWeathered(boxMesh, 0, 2.95, -0.74, 2.38, 0.09, 0.14, CABIN_TIMBER);
  // Crisp side multi-pane wooden mullions (3 side panes per side)
  for (const side of [-1.32, 1.32]) {
    for (const mz of [-3.36, -2.56, -1.76, -0.96]) {
      addWeathered(boxMesh, side, 3.32, mz, 0.10, 0.82, 0.08, CABIN_TIMBER);
    }
    addWeathered(boxMesh, side, 3.69, -2.16, 0.12, 0.08, 2.52, CABIN_TIMBER);
    addWeathered(boxMesh, side, 2.95, -2.16, 0.14, 0.09, 2.52, CABIN_TIMBER);
  }
  // Overhanging pitched wheelhouse roof + skylight hatch + roof handrail
  addWeathered(boxMesh, 0, 4.16, -2.15, 3.04, 0.16, 3.45, HULL_PAINT_TEAL);
  addWeathered(boxMesh, 0, 4.30, -1.95, 1.15, 0.16, 1.05, CABIN_TIMBER);

  // 4. Rusty Smokestack Funnel with Cowl Cap + Red Life-Rings + Side Portholes
  addPart(cylMesh, 0.58, 4.88, -3.32, 0.40, 2.05, 0.40, RUST_IRON, 0.82, 0.55);
  addPart(cylMesh, 0.58, 5.92, -3.32, 0.48, 0.16, 0.48, HULL_RUST_DARK, 0.86, 0.5);
  const qRotY90 = quat.fromAxisAngle([0, 1, 0], Math.PI / 2);
  addPart(lifeRingMesh, -1.38, 2.48, -1.65, 1, 1, 1, LIFE_RING_RED, 0.58, 0.02, qRotY90);
  addPart(lifeRingMesh, 1.38, 2.48, -1.65, 1, 1, 1, LIFE_RING_RED, 0.58, 0.02, qRotY90);

  // Brass-rimmed dark portholes along upper hull sides
  for (const pz of [-1.2, 0.8, 2.8]) {
    for (const side of [-1, 1]) {
      addPart(cylMesh, side * 2.28, 1.92, pz, 0.24, 0.08, 0.24, RUST_IRON, 0.72, 0.65, qRotZ90);
      addPart(cylMesh, side * 2.30, 1.92, pz, 0.15, 0.06, 0.15, CABIN_INTERIOR, 0.2, 0.1, qRotZ90);
    }
  }

  // 5. Tapered Main Foremast, Crow's Nest / Crosstrees, Masthead Lantern, Derrick Boom & Mizzen Mast
  // Main foremast rising from foredeck (z = 3.55, y = 1.9 -> 9.6)
  addWeathered(sparMesh, 0, 5.75, 3.55, 0.28, 7.7, 0.28, MAST_WOOD);
  // Crosstrees & wooden crow's nest platform at y = 7.65
  addWeathered(boxMesh, 0, 7.62, 3.55, 1.25, 0.10, 0.95, CABIN_TIMBER);
  addWeathered(boxMesh, 0, 7.98, 3.98, 1.20, 0.58, 0.08, CABIN_TIMBER);
  addWeathered(boxMesh, -0.58, 7.98, 3.55, 0.08, 0.58, 0.86, CABIN_TIMBER);
  addWeathered(boxMesh, 0.58, 7.98, 3.55, 0.08, 0.58, 0.86, CABIN_TIMBER);
  // Tapered cross-yardarm
  addWeathered(sparMesh, 0, 7.45, 3.55, 0.13, 3.9, 0.13, MAST_WOOD, qRotZ90);
  // Masthead brass lantern cage
  addPart(cylMesh, 0, 9.72, 3.55, 0.20, 0.34, 0.20, BRASS_LANTERN, 0.45, 0.72);
  addPart(cylMesh, 0, 9.94, 3.55, 0.26, 0.08, 0.26, RUST_IRON, 0.8, 0.6);

  // Angled wooden derrick boom extending aft from foremast toward deck winch
  addLineBetween(sparMesh, 0, 2.75, 3.45, 0.25, 6.25, -0.35, 0.16, MAST_WOOD, true);
  // Tapered aft mizzen mast (z = -4.65, y = 2.0 -> 8.1) + small aft lantern
  addWeathered(sparMesh, 0, 5.05, -4.65, 0.21, 6.1, 0.21, MAST_WOOD);
  addPart(cylMesh, 0, 8.20, -4.65, 0.16, 0.26, 0.16, BRASS_LANTERN, 0.48, 0.7);

  // 6. Crisp Point-to-Point Rigging Shrouds, Forestays, Backstays & Topping Lift
  // Forestay from foremast head to bow stempost
  addLineBetween(cylMesh, 0, 9.25, 3.55, 0, 3.45, 7.22, 0.032, RIGGING_WIRE);
  addLineBetween(cylMesh, 0, 7.55, 3.55, 0, 3.15, 6.75, 0.026, RIGGING_WIRE);
  // Port & starboard foremast shrouds (twin stays per side from crosstrees to gunwale chainplates)
  addLineBetween(cylMesh, -0.15, 7.55, 3.55, -2.02, 2.65, 3.85, 0.028, RIGGING_WIRE);
  addLineBetween(cylMesh, -0.15, 7.55, 3.55, -2.02, 2.65, 2.95, 0.028, RIGGING_WIRE);
  addLineBetween(cylMesh, 0.15, 7.55, 3.55, 2.02, 2.65, 3.85, 0.028, RIGGING_WIRE);
  addLineBetween(cylMesh, 0.15, 7.55, 3.55, 2.02, 2.65, 2.95, 0.028, RIGGING_WIRE);
  // Triatic stay connecting foremast head to mizzen mast head
  addLineBetween(cylMesh, 0, 9.35, 3.55, 0, 7.85, -4.65, 0.026, RIGGING_WIRE);
  // Derrick boom topping lift from foremast head to boom tip
  addLineBetween(cylMesh, 0, 9.15, 3.55, 0.25, 6.25, -0.35, 0.024, RIGGING_WIRE);
  // Mizzen shrouds & stern backstay
  addLineBetween(cylMesh, 0, 7.75, -4.65, -1.78, 2.48, -4.85, 0.025, RIGGING_WIRE);
  addLineBetween(cylMesh, 0, 7.75, -4.65, 1.78, 2.48, -4.85, 0.025, RIGGING_WIRE);
  addLineBetween(cylMesh, 0, 7.75, -4.65, 0, 2.62, -7.15, 0.026, RIGGING_WIRE);

  cabinInstances.flush();
  parts.flush();

  return {
    hullRenderer: hullInstances.renderer().pipe(noiseCache.inject()),
    cabinRenderer: cabinInstances.renderer().pipe(noiseCache.inject()),
    partsRenderer: parts.renderer(),
    destroy() {
      hullInstances.destroy();
      cabinInstances.destroy();
      parts.destroy();
    },
  };
}
