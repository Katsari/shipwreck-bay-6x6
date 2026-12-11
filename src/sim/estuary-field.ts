/**
 * Deterministic braided Shipwreck Lagoon & drivable Coastal Headlands bathymetry.
 * Pure TypeScript (zero GPU/DOM imports) so physics tests run in Node.
 *
 * World coordinates: 1 unit = 1 metre, Y is up.
 * Playable world covers [-140, +140] on X and Z (280 m x 280 m).
 * -Z is open sea, center is the braided turquoise lagoon + shipwreck sandbar + saltmarsh islands,
 * +Z rises into rolling marram dunes, timber slipway, and drivable green coastal headlands (up to 16 m).
 */

export const WORLD_SIZE = 420;
export const HALF_WORLD = WORLD_SIZE / 2;
export const SIM_RES = 512; // 512x512 coupled GPU shallow-water + mud grid (~0.82 m/cell)
export const CELL_SIZE = WORLD_SIZE / SIM_RES;

export interface BeaconDef {
  readonly id: number;
  readonly name: string;
  readonly x: number;
  readonly z: number;
  readonly groundY: number;
}

export interface SlipwayDef {
  readonly x: number;
  readonly zStart: number;
  readonly zEnd: number;
  readonly width: number;
  readonly topY: number;
}

export interface ShipwreckDef {
  readonly x: number;
  readonly z: number;
  readonly groundY: number;
  readonly yaw: number;
  readonly roll: number;
  readonly pitch: number;
}

export interface SurfaceSample {
  bedY: number;
  waterY: number;
  waterDepth: number;
  moisture: number;
  rutDepth: number;
  flowX: number;
  flowZ: number;
  onSlipway: boolean;
  grassDensity: number;
}

function hash2(ix: number, iz: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export function noise2D(x: number, z: number, seed = 1337): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed);
  const b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed);
  const d = hash2(ix + 1, iz + 1, seed);
  const v = a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
  return v * 2 - 1;
}

export function fbm2D(x: number, z: number, seed = 1337): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    sum += noise2D(x * freq, z * freq, seed + i * 97) * amp;
    freq *= 2.03;
    amp *= 0.48;
  }
  return sum;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export const SHIPWRECK_SCALE = 1.42;
export const SHIPWRECK_POS = { x: 2.5, z: 22.5, yaw: 1.15, roll: 0.21, pitch: -0.04 } as const;

export const SLIPWAY: SlipwayDef = {
  x: -25,
  zStart: 22,
  zEnd: 46,
  width: 6.8,
  topY: 2.65,
};

/**
 * Analytical base height of the Shipwreck Lagoon and drivable Coastal Headlands.
 * Single source of truth shared between CPU 6x6 physics and GPU terrain/water simulation.
 *
 * Orientation when looking toward +Z (starting camera view):
 *   +X = screen left  (velvety saltmarsh islands + eroded mudbanks, far-left green coastal headlands)
 *   -X = screen right (damp golden sandbar spit, timber slipway, lush marram dunes & dirt track)
 *   Center (0, +15)   = golden shipwreck sandbar surrounded by turquoise channels
 *   -Z (< -55)        = deep open sea
 */
export function baseEstuaryHeight(x: number, z: number, seed = 1337): number {
  // Base coastal plane sloping gently from open sea (-Z) up toward lagoon and dunes (+Z)
  const north = Math.max(0, Math.min(1, (z + 80) / 160));
  let h = -0.50 + north * 0.96;

  // Open sea drop-off on ALL four outer edges of the expanded 420x420 m world so the estuary is a vast
  // drivable coastal peninsula/lagoon surrounded by deep ocean (zero sharp terrain cutoffs!)
  const southSea = 1 - smoothstep(-95, -44, z);
  const northSea = smoothstep(148, 192, z);
  const eastSea = smoothstep(146, 192, x);
  const westSea = 1 - smoothstep(-192, -146, x);
  const outerSea = Math.max(southSea, northSea, eastSea, westSea);
  h -= outerSea * 4.2;
  if (z < -95) {
    h -= Math.min(6.0, (-95 - z) * 0.14);
  }
  const edgeDist = Math.max(Math.abs(x), Math.abs(z));
  if (edgeDist > 190) {
    h -= Math.min(4.5, (edgeDist - 190) * 0.18);
  }

  // Sculpted rolling marram grass dunes along the right shore (-X, z in [26, 150])
  // Lower, hummocky coastal sand dunes (2.5-5.5 m) with wind-sculpted bumpy crests matching the reference!
  const rightDuneX = smoothstep(-7, -22, x) * (1 - westSea);
  const duneBand = smoothstep(26, 48, z) * (1 - northSea) * rightDuneX;
  const windWarp = noise2D(x * 0.042, z * 0.042, seed + 17) * 4.8;
  const duneHummock =
    Math.sin((x + windWarp) * 0.16) * Math.cos((z - windWarp * 0.5) * 0.14) * 0.72 +
    (1 - Math.abs(noise2D((x + windWarp) * 0.068, (z - windWarp * 0.4) * 0.068, seed + 29))) * 1.15;
  const duneRelief = 1.65 + fbm2D(x * 0.052, z * 0.052, seed + 11) * 1.35 + duneHummock;
  h += duneBand * duneRelief;

  // Right-foreground low tufted marram dune bank framing the bottom-right edge (x < -14, z in [-28, -4])
  const dxRightFg = (x + 26) / 15;
  const dzRightFg = (z + 14) / 11;
  const rightFgBank = Math.exp(-(dxRightFg * dxRightFg + dzRightFg * dzRightFg));
  h += smoothstep(0.16, 0.54, rightFgBank) * 1.35 * (1 - outerSea);

  // Bridge-island rolling coastal dune hummocks around SLIPWAY.zEnd (x = -25, z = 46):
  // creates undulating 3-5.5 m sand dunes with a sandy track saddle, NOT a giant smooth mountain!
  {
    // Inner-left low dune mound beside the bridge landing
    const lx = (x + 14.5) / 8.0;
    const lz = (z - 46.5) / 7.5;
    const lAsymZ = lz < 0 ? lz * 1.40 : lz * 0.85;
    const leftKnoll = Math.exp(-(lx * lx + lAsymZ * lAsymZ));

    // Right-flank bumpy dune knoll framing the right side of the ramp
    const rx = (x + 38.0) / 9.5;
    const rz = (z - 42.0) / 8.0;
    const rAsymZ = rz < 0 ? rz * 1.42 : rz * 0.85;
    const rightKnoll = Math.exp(-(rx * rx + rAsymZ * rAsymZ));

    // Secondary rolling marram hummocks behind the bridge saddle
    const bx1 = (x + 22.0) / 9.0;
    const bz1 = (z - 58.0) / 8.5;
    const backMoundA = Math.exp(-(bx1 * bx1 + bz1 * bz1));

    const bx2 = (x + 54.0) / 11.0;
    const bz2 = (z - 50.0) / 9.5;
    const backMoundB = Math.exp(-(bx2 * bx2 + bz2 * bz2));

    h += (leftKnoll * 2.15 + rightKnoll * 2.55 + backMoundA * 1.85 + backMoundB * 2.40) * (1 - outerSea);
  }

  // Drivable western dune overlook well behind the bridge dunes (kept lower & rolling)
  const rightOverlook = smoothstep(-20, -56, x) * smoothstep(56, 86, z) * (1 - northSea) * (1 - westSea);
  const headlandMask = rightOverlook;
  h += rightOverlook * (2.6 + fbm2D(x * 0.030, z * 0.030, seed + 73) * 1.85);

  // === EXPANDED DRIVABLE LANDMARKS & STEEP JUMPABLE DUNES ===
  // 1) Steep Dune Kicker #1 tucked behind the right-flank bridge dunes (-46, 66): smooth approach, sharp 8 m launch crest!
  {
    const dx = (x + 46) / 18;
    const dz = (z - 66) / 13;
    const asymZ = dz < 0 ? dz * 0.72 : dz * 1.45; // gentler south ramp, steeper north drop-off for big jumps!
    const kicker1 = Math.exp(-(dx * dx + asymZ * asymZ));
    h += kicker1 * 6.5 * (1 - outerSea);
  }

  // 2) Steep Dune Bowl & Twin Rim Kickers (-88, 92): banked coastal sand amphitheater (~10 m rim, jumpable crests)
  {
    const bdx = x + 88;
    const bdz = z - 92;
    const br = Math.hypot(bdx, bdz);
    const bowlOuter = 1 - smoothstep(18, 56, br);
    const bowlRim = Math.exp(-Math.pow((br - 26) / 10.5, 2));
    const bowlCenter = Math.exp(-Math.pow(br / 17, 2));
    h += (bowlOuter * 2.2 + bowlRim * 6.8 - bowlCenter * 2.4) * (1 - outerSea);
  }

  // 3) Western Mega-Dune Spine (-116, 44): dramatic 9.5 m asymmetric coastal jump dune facing the bay
  {
    const dx = (x + 116) / 22;
    const dz = (z - 44) / 28;
    const asymX = dx > 0 ? dx * 0.78 : dx * 1.45;
    const megaDune = Math.exp(-(asymX * asymX + dz * dz));
    h += megaDune * 8.4 * (1 - outerSea);
  }

  // 4) Far-Left Coastal Headland Ridge (x in [+52, +145], z in [88, 155]):
  // Leaves the central vista directly behind the shipwreck OPEN to the turquoise estuary & ocean horizon!
  {
    const farLeftHeadland =
      smoothstep(86, 118, z) *
      (1 - smoothstep(144, 168, z)) *
      smoothstep(48, 82, x) *
      (1 - smoothstep(138, 168, x));
    const ridgeWave = 3.8 + Math.sin(x * 0.065) * 1.6 + fbm2D(x * 0.028, z * 0.028, seed + 211) * 1.8;
    h += farLeftHeadland * ridgeWave * (1 - outerSea);
  }

  // 5) Eastern Sandbar Causeway & Outer Reef Dune Island (x ~ 112, z ~ 34): drivable causeway + steep 7.5 m jump dune
  {
    // Shallow golden sandbar causeway bridging across from the saltmarsh flats
    const cDist = Math.abs(z - (16 + Math.sin(x * 0.05) * 10));
    const causeway =
      smoothstep(58, 76, x) *
      (1 - smoothstep(104, 122, x)) *
      (1 - smoothstep(5.5, 14.0, cDist));
    h += causeway * 1.15 * (1 - outerSea);

    // Outer Dune Island with a steep jumpable berm crest & sheltered tide-pool cove
    const idx = (x - 116) / 34;
    const idz = (z - 36) / 36;
    const islandBase = Math.exp(-(idx * idx + idz * idz));
    const kdx = (x - 118) / 15;
    const kdz = (z - 46) / 11;
    const islandKicker = Math.exp(-(kdx * kdx + (kdz < 0 ? kdz * 0.72 : kdz * 1.48) ** 2));
    h += (smoothstep(0.16, 0.55, islandBase) * 2.4 + islandKicker * 6.4) * (1 - outerSea);
  }

  // Right-center damp golden sandbar spit where the rover drives out of the creek toward the beacons
  const dxSpit = (x + 11) / 14;
  const dzSpit = (z - 2) / 13;
  const spitBar = Math.exp(-(dxSpit * dxSpit + dzSpit * dzSpit));
  h += spitBar * 0.80;

  // Central shipwreck sandbar (x ~ 0, z ~ 14) — shipwreck sits at its back edge partly in the water!
  const dxWreck = (x - 0) / 13.5;
  const dzWreck = (z - 14) / 9.5;
  const wreckBar = Math.exp(-(dxWreck * dxWreck + dzWreck * dzWreck));
  h += wreckBar * 0.86;

  // Stepped flat-topped saltmarsh grass islands on SCREEN LEFT (+X) with crisp tidal-eroded muddy banks
  const bankWarp =
    noise2D(x * 0.095, z * 0.095, seed + 401) * 0.082 +
    noise2D(x * 0.23, z * 0.23, seed + 419) * 0.032;
  // Left foreground marsh tongue right beside the turquoise creek (brought closer into left frame like reference)
  const dxM1 = (x - 21) / 15.5;
  const dzM1 = (z + 11) / 14;
  const m1Raw = Math.exp(-(dxM1 * dxM1 + dzM1 * dzM1)) + bankWarp;
  const m1Plateau = smoothstep(0.32, 0.39, m1Raw) * 0.88;

  // Left midground marsh island
  const dxM2 = (x - 27) / 18;
  const dzM2 = (z - 14) / 15;
  const m2Raw = Math.exp(-(dxM2 * dxM2 + dzM2 * dzM2)) + bankWarp;
  const m2Plateau = smoothstep(0.31, 0.38, m2Raw) * 0.84;

  // Far-left outer marsh flats
  const dxM3 = (x - 56) / 26;
  const dzM3 = (z - 2) / 28;
  const m3Raw = Math.exp(-(dxM3 * dxM3 + dzM3 * dzM3)) + bankWarp;
  const m3Plateau = smoothstep(0.31, 0.40, m3Raw) * 0.78;

  h += Math.max(m1Plateau, m2Plateau, m3Plateau) * (1 - headlandMask * 0.85);

  // Subtle braided sandbar relief in the central lagoon
  const barNoise = fbm2D(x * 0.032, z * 0.032, seed);
  h += barNoise * 0.42 * (1 - duneBand * 0.7) * (1 - headlandMask * 0.8);

  // Foreground shallow golden wading apron under the starting creek (keeps depth ~10-18 cm like reference)
  const dxShoal = (x - 1) / 13;
  const dzShoal = (z + 15) / 15;
  const wadingShoal = Math.exp(-(dxShoal * dxShoal + dzShoal * dzShoal));
  h += wadingShoal * 0.62;

  // Winding crystal-clear turquoise tidal channels:
  // 1) Main foreground wading creek passing right under the rover (+2, -18) and curving around the shipwreck
  const creekCenter = Math.sin(z * 0.055 + 0.5) * 9 + 4;
  const creekDist = Math.abs(x - creekCenter);
  const ch1Cut = (1 - smoothstep(4.5, 13.0, creekDist)) * (1 - smoothstep(26, 46, z) * 0.35);

  // 2) Cross-channel between foreground spit and shipwreck/slipway (z ~ 14..22)
  const crossZ = 18 + Math.sin(x * 0.06) * 4.5;
  const crossDist = Math.abs(z - crossZ);
  const ch2Cut = (1 - smoothstep(4.0, 11.5, crossDist)) * smoothstep(24, 6, x) * smoothstep(-48, -28, x);

  // 3) Left marsh creek separating foreground marsh island from midground marsh island (z ~ +1)
  const marshCreekZ = 1.5 + Math.sin(x * 0.07) * 3.5;
  const ch3Cut = (1 - smoothstep(2.5, 7.5, Math.abs(z - marshCreekZ))) * smoothstep(4, 16, x);

  // 4) Wide open turquoise lagoon bay & sea channel behind the shipwreck (z ~ 28..110, x in [-10, +48])
  const bayCut =
    smoothstep(24, 34, z) *
    (1 - smoothstep(105, 132, z)) *
    smoothstep(-12, 2, x) *
    (1 - smoothstep(32, 54, x)) *
    0.85;

  const channelDepth =
    Math.max(ch1Cut * 0.44, ch2Cut * 0.62, ch3Cut * 0.58, bayCut) *
    (1 - duneBand * 0.92) *
    (1 - wreckBar * 0.88) *
    (1 - headlandMask * 0.95);
  h -= channelDepth;

  // Fine sand-ripple micro-relief
  h += noise2D(x * 0.22, z * 0.22, seed + 303) * 0.035;

  // Carve a graded coastal dirt track winding from top of timber slipway up over the right dunes & overlook
  if (z >= SLIPWAY.zEnd - 2 && z <= 88) {
    const tTrack = (z - SLIPWAY.zEnd) / 42;
    const trackCenterX = SLIPWAY.x - tTrack * 18 + Math.sin(tTrack * 3.1) * 6;
    const dTrack = Math.abs(x - trackCenterX);
    const onTrack = (1 - smoothstep(3.5, 9.5, dTrack)) * (1 - northSea);
    if (onTrack > 0.001) {
      const targetTrackY = SLIPWAY.topY + tTrack * 3.8;
      h = h + (targetTrackY - h) * onTrack * 0.68;
    }
  }

  // Carve a clean graded approach for the timber slipway leading onto the dunes
  if (
    Math.abs(x - SLIPWAY.x) < SLIPWAY.width * 0.85 &&
    z > SLIPWAY.zStart - 6 &&
    z < SLIPWAY.zEnd + 8
  ) {
    const across = 1 - smoothstep(SLIPWAY.width * 0.45, SLIPWAY.width * 0.85, Math.abs(x - SLIPWAY.x));
    const along =
      smoothstep(SLIPWAY.zStart - 4, SLIPWAY.zStart + 2, z) *
      (1 - smoothstep(SLIPWAY.zEnd + 1, SLIPWAY.zEnd + 7, z));
    const t = Math.max(0, Math.min(1, (z - SLIPWAY.zStart) / (SLIPWAY.zEnd - SLIPWAY.zStart)));
    const rampY = 0.08 + t * (SLIPWAY.topY - 0.08);
    h = h + (rampY - h) * across * along;
  }

  return h;
}

export function isOnSlipway(x: number, z: number): boolean {
  return (
    Math.abs(x - SLIPWAY.x) <= SLIPWAY.width * 0.5 &&
    z >= SLIPWAY.zStart &&
    z <= SLIPWAY.zEnd
  );
}

/** Places 8 red-and-white channel beacons across the entire braided estuary for a longer, rewarding crossing. */
export function buildBeacons(seed = 1337): BeaconDef[] {
  const candidates: Array<{ name: string; x: number; z: number }> = [
    { name: 'Sandbar Spit', x: -8.5, z: 2 },
    { name: 'Channel Mid', x: -16.5, z: 16 },
    { name: 'Slipway Mouth', x: -24.5, z: 7 },
    { name: 'Saltmarsh Creek', x: 20.5, z: 22 },
    { name: 'West Marsh Flats', x: 46, z: -6 },
    { name: 'Outer Marsh Point', x: 42, z: 32 },
    { name: 'North Shoal', x: 4, z: 46 },
    { name: 'East Wrack Cove', x: -46, z: 12 },
  ];
  return candidates.map((c, id) => {
    const gy = baseEstuaryHeight(c.x, c.z, seed);
    return { id, name: c.name, x: c.x, z: c.z, groundY: gy };
  });
}

export class CpuEstuaryField {
  readonly seed: number;
  readonly res = 128;
  readonly ruts: Float32Array;
  tideY = 0.05;
  tideSpeed = 0.0045;
  readonly beacons: BeaconDef[];

  constructor(seed = 1337) {
    this.seed = seed;
    this.ruts = new Float32Array(this.res * this.res);
    this.beacons = buildBeacons(seed);
  }

  reset(): void {
    this.ruts.fill(0);
    this.tideY = 0.05;
  }

  private gridIndex(x: number, z: number): number {
    const gx = Math.max(0, Math.min(this.res - 1, Math.floor(((x + HALF_WORLD) / WORLD_SIZE) * this.res)));
    const gz = Math.max(0, Math.min(this.res - 1, Math.floor(((z + HALF_WORLD) / WORLD_SIZE) * this.res)));
    return gz * this.res + gx;
  }

  stampWheel(x: number, z: number, radius: number, depth: number): void {
    if (isOnSlipway(x, z) || depth <= 0.0005) return;
    const cellM = WORLD_SIZE / this.res;
    const cx = ((x + HALF_WORLD) / WORLD_SIZE) * this.res;
    const cz = ((z + HALF_WORLD) / WORLD_SIZE) * this.res;
    const rCells = Math.ceil((radius * 2.2) / cellM);
    const ix0 = Math.max(0, Math.floor(cx - rCells));
    const ix1 = Math.min(this.res - 1, Math.ceil(cx + rCells));
    const iz0 = Math.max(0, Math.floor(cz - rCells));
    const iz1 = Math.min(this.res - 1, Math.ceil(cz + rCells));

    for (let iz = iz0; iz <= iz1; iz++) {
      for (let ix = ix0; ix <= ix1; ix++) {
        const dx = (ix + 0.5 - cx) * cellM;
        const dz = (iz + 0.5 - cz) * cellM;
        const dist = Math.hypot(dx, dz);
        const idx = iz * this.res + ix;
        if (dist < radius) {
          const w = 1 - (dist / radius) * (dist / radius);
          this.ruts[idx] = Math.max(-0.48, this.ruts[idx] - depth * w);
        } else if (dist < radius * 2.0) {
          const t = (dist - radius) / radius;
          const berm = Math.sin(t * Math.PI) * depth * 0.28;
          this.ruts[idx] = Math.min(0.24, this.ruts[idx] + berm);
        }
      }
    }
  }

  sample(x: number, z: number, out: SurfaceSample): SurfaceSample {
    const baseY = baseEstuaryHeight(x, z, this.seed);
    const onSlip = isOnSlipway(x, z);
    const rut = onSlip ? 0 : this.ruts[this.gridIndex(x, z)];
    const bedY = baseY + rut;
    const waterY = this.tideY;
    const waterDepth = Math.max(0, waterY - bedY);

    const heightAboveWater = bedY - waterY;
    const moisture = onSlip ? 0.1 : Math.max(0, Math.min(1, 1 - heightAboveWater / 0.4));

    const inChannel = Math.max(0, Math.min(1, waterDepth / 0.6));
    const flowZ = inChannel * (0.45 + this.tideSpeed * 40);
    const flowX = inChannel * Math.cos(z * 0.045) * 0.25;

    let grassDensity = 0;
    if (!onSlip && waterDepth < 0.05) {
      let onTrack = false;
      if (z >= SLIPWAY.zEnd - 2 && z <= 118) {
        const tTrack = (z - SLIPWAY.zEnd) / 56;
        const trackCenterX = SLIPWAY.x - tTrack * 18 + Math.sin(tTrack * 3.1) * 6;
        if (Math.abs(x - trackCenterX) < 4.2) onTrack = true;
      }
      if (!onTrack) {
        const duneGrass = smoothstep(0.58, 1.35, baseY) * smoothstep(18, 28, z);
        const rightBankGrass =
          smoothstep(0.34, 0.65, baseY) *
          smoothstep(-12, -20, x) *
          smoothstep(-30, -22, z) *
          (1 - smoothstep(0, 6, z));
        const marshGrass = smoothstep(0.28, 0.50, baseY) * smoothstep(9, 18, x) * smoothstep(-28, -10, z);
        grassDensity = Math.max(duneGrass, rightBankGrass, marshGrass);
      }
    }

    out.bedY = bedY;
    out.waterY = waterY;
    out.waterDepth = waterDepth;
    out.moisture = moisture;
    out.rutDepth = rut;
    out.flowX = flowX;
    out.flowZ = flowZ;
    out.onSlipway = onSlip;
    out.grassDensity = grassDensity;
    return out;
  }
}
