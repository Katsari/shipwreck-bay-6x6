import type { BoulderDef, CylinderCollider } from './colliders.ts';
import { baseEstuaryHeight, CpuEstuaryField, HALF_WORLD, type SurfaceSample } from './estuary-field.ts';
import {
  solveWheelTerramechanics,
  TIRE_AIRED_DOWN,
  TIRE_FIRM,
  type TireMode,
} from './terramechanics.ts';

export interface VehicleInput {
  throttle: number; // -1..1
  steer: number; // -1..1 (positive = steer right / clockwise from above)
  diffLock: boolean;
  airedDown: boolean;
}

export interface WheelSpec {
  readonly name: 'wheel_fl' | 'wheel_fr' | 'wheel_ml' | 'wheel_mr' | 'wheel_rl' | 'wheel_rr';
  readonly localX: number;
  readonly localY: number;
  readonly localZ: number;
  readonly radius: number;
  readonly steerable: boolean;
}

/** Exact wheel pivots from scripts/prep-rover.mjs (+Z forward, +Y up, +X right). */
export const WHEEL_SPECS: readonly WheelSpec[] = [
  { name: 'wheel_fl', localX: -0.96, localY: 0.55, localZ: 2.27, radius: 0.55, steerable: true },
  { name: 'wheel_fr', localX: 0.96, localY: 0.55, localZ: 2.27, radius: 0.55, steerable: true },
  { name: 'wheel_ml', localX: -0.96, localY: 0.55, localZ: -0.08, radius: 0.55, steerable: false },
  { name: 'wheel_mr', localX: 0.96, localY: 0.55, localZ: -0.08, radius: 0.55, steerable: false },
  { name: 'wheel_rl', localX: -0.96, localY: 0.55, localZ: -1.27, radius: 0.55, steerable: false },
  { name: 'wheel_rr', localX: 0.96, localY: 0.55, localZ: -1.27, radius: 0.55, steerable: false },
];

export interface WheelState {
  readonly spec: WheelSpec;
  worldX: number;
  worldY: number;
  worldZ: number;
  compression: number; // 0 = full droop, >0 = compressed upward
  spinAngle: number;
  angularVel: number;
  steerAngle: number;
  sinkage: number;
  waterDepth: number;
  moisture: number;
  slipRatio: number;
  grounded: boolean;
  onSlipway: boolean;
  grassDensity: number;
  mudCoat: number; // 0..1 visual mud/dirt coverage on tire
  wetness: number; // 0..1 water carried on tire tread (for wet wood tracks)
}

export interface VehicleTelemetry {
  speedMs: number;
  speedKmh: number;
  floating: boolean;
  maxSinkage: number;
  avgMoisture: number;
  waterDepth: number;
  rpmNorm: number; // 0..1 for procedural engine audio
  slipIntensity: number; // 0..1 for mud squelch & particles
  splashIntensity: number; // 0..1 for water splash audio & particles
  grassRustle: number; // 0..1 for grass brush audio & dust
  impactImpulse: number; // 0..1 transient collision thud
  floodLevel: number; // 0..1 progressive sinking in deep sea
  sinking: boolean;
  needsAutoReset: boolean;
  mudCoat: number; // 0..1 chassis lower mud coat
  airborne: boolean;
  overturned: boolean;
}

const GRAVITY = 9.81;
const TRACTION_DAMPER = 4800;
const WATER_DENSITY = 1025; // coastal seawater kg/m^3

/** Upper roll-cage & bumper collision points so the 6x6 can tumble and rest realistically upside-down. */
const HULL_CONTACT_POINTS: ReadonlyArray<readonly [number, number, number]> = [
  [-0.92, 1.88, 1.45],  // roof front-left
  [0.92, 1.88, 1.45],   // roof front-right
  [-0.92, 1.88, -1.25], // roof rear-left
  [0.92, 1.88, -1.25],  // roof rear-right
  [-0.96, 0.85, 2.35],  // front bumper left
  [0.96, 0.85, 2.35],   // front bumper right
  [-0.96, 0.85, -1.95], // rear bumper left
  [0.96, 0.85, -1.95],  // rear bumper right
];

/**
 * 6-DOF amphibious 6x6 rover solver.
 * Pure TypeScript, zero allocations per step.
 */
export class AmphibiousRover {
  // Position & orientation (yaw, pitch, roll in radians; +Z is forward when yaw=0, +X is left, -X is right)
  x = 2.0;
  y = 1.0;
  z = -17.5;
  yaw = -0.44;
  pitch = 0;
  roll = 0;

  // Linear & angular velocity
  vx = 0;
  vy = 0;
  vz = 0;
  yawRate = 0;
  pitchRate = 0;
  rollRate = 0;

  readonly mass = 2650; // kg
  mudSoftness = 1.0;
  waterDragScale = 1.0;

  tireMode: TireMode = TIRE_FIRM;
  diffLock = false;
  steerSmooth = 0;
  chassisMudCoat = 0;
  strobePhase = 0;
  floodLevel = 0;
  sunkTimer = 0;

  readonly wheels: WheelState[];
  readonly telemetry: VehicleTelemetry = {
    speedMs: 0,
    speedKmh: 0,
    floating: false,
    maxSinkage: 0,
    avgMoisture: 0,
    waterDepth: 0,
    rpmNorm: 0.15,
    slipIntensity: 0,
    splashIntensity: 0,
    grassRustle: 0,
    impactImpulse: 0,
    floodLevel: 0,
    sinking: false,
    needsAutoReset: false,
    mudCoat: 0,
    airborne: false,
    overturned: false,
  };

  private readonly sampleScratch: SurfaceSample = {
    bedY: 0,
    waterY: 0,
    waterDepth: 0,
    moisture: 0,
    rutDepth: 0,
    flowX: 0,
    flowZ: 0,
    onSlipway: false,
    grassDensity: 0,
  };

  constructor(field: CpuEstuaryField) {
    this.wheels = WHEEL_SPECS.map((spec) => ({
      spec,
      worldX: 0,
      worldY: 0,
      worldZ: 0,
      compression: 0,
      spinAngle: 0,
      angularVel: 0,
      steerAngle: 0,
      sinkage: 0,
      waterDepth: 0,
      moisture: 0,
      slipRatio: 0,
      grounded: true,
      onSlipway: false,
      grassDensity: 0,
      mudCoat: 0,
      wetness: 0,
    }));
    this.reset(field);
  }

  reset(field: CpuEstuaryField): void {
    this.x = 2.0;
    this.z = -17.5;
    const s = field.sample(this.x, this.z, this.sampleScratch);
    this.y = Math.max(s.bedY, s.waterY) + 0.12;
    this.yaw = -0.44; // angled forward-right across the foreground turquoise creek toward the sandbar spit & slipway
    this.pitch = 0;
    this.roll = 0;
    this.vx = 0;
    this.vy = 0;
    this.vz = 0;
    this.yawRate = 0;
    this.pitchRate = 0;
    this.rollRate = 0;
    this.steerSmooth = 0;
    this.chassisMudCoat = 0.12;
    this.floodLevel = 0;
    this.sunkTimer = 0;
    this.telemetry.floodLevel = 0;
    this.telemetry.sinking = false;
    this.telemetry.needsAutoReset = false;
    this.telemetry.impactImpulse = 0;
    this.telemetry.airborne = false;
    this.telemetry.overturned = false;
    for (const w of this.wheels) {
      w.compression = 0;
      w.spinAngle = 0;
      w.angularVel = 0;
      w.sinkage = 0;
      w.onSlipway = false;
      w.grassDensity = 0;
      w.mudCoat = 0.15;
      w.wetness = 0.25;
    }
    this.updateWheelWorldPositions();
  }

  /** Rights an overturned rover cleanly in place with a gentle hop. */
  flipUpright(field: CpuEstuaryField): void {
    const s = field.sample(this.x, this.z, this.sampleScratch);
    this.y = Math.max(this.y, Math.max(s.bedY, s.waterY) + 0.85);
    this.roll = 0;
    this.pitch = 0;
    this.rollRate = 0;
    this.pitchRate = 0;
    this.yawRate = 0;
    this.vy = Math.max(this.vy, 1.6);
    this.telemetry.overturned = false;
    this.updateWheelWorldPositions();
  }

  /** Local (x, y, z) to world position using yaw-pitch-roll. */
  localToWorld(lx: number, ly: number, lz: number): [number, number, number] {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cr = Math.cos(this.roll);
    const sr = Math.sin(this.roll);

    // Roll (Z), then Pitch (X), then Yaw (Y)
    const rx = lx * cr - ly * sr;
    const ry = lx * sr + ly * cr;
    const rz = lz;

    const px = rx;
    const py = ry * cp - rz * sp;
    const pz = ry * sp + rz * cp;

    const wx = px * cy + pz * sy + this.x;
    const wy = py + this.y;
    const wz = -px * sy + pz * cy + this.z;
    return [wx, wy, wz];
  }

  private updateWheelWorldPositions(): void {
    for (const w of this.wheels) {
      const [wx, wy, wz] = this.localToWorld(
        w.spec.localX,
        w.spec.localY + w.compression,
        w.spec.localZ,
      );
      w.worldX = wx;
      w.worldY = wy;
      w.worldZ = wz;
    }
  }

  step(
    dt: number,
    input: VehicleInput,
    field: CpuEstuaryField,
    colliders: readonly CylinderCollider[] = [],
    boulders: readonly BoulderDef[] = [],
  ): void {
    this.tireMode = input.airedDown ? TIRE_AIRED_DOWN : TIRE_FIRM;
    this.diffLock = input.diffLock;
    this.strobePhase = (this.strobePhase + dt * 5.2) % (Math.PI * 2);

    // Progressive engine power loss as the rover takes on water in deep sea
    const engineAlive = Math.max(0, 1 - this.floodLevel * 1.35);
    const effThrottle = input.throttle * engineAlive;

    // Smooth steering: positive input.steer (D / Right) turns clockwise (negative yaw around +Y)
    const targetSteer = -Math.max(-1, Math.min(1, input.steer)) * 0.42;
    this.steerSmooth += (targetSteer - this.steerSmooth) * Math.min(1, dt * 9.0);

    const fwdX = Math.sin(this.yaw);
    const fwdZ = Math.cos(this.yaw);

    const vForward = this.vx * fwdX + this.vz * fwdZ;

    let fx = 0;
    let fy = -this.mass * GRAVITY;
    let fz = 0;
    let tauYaw = 0;
    let tauPitch = 0;
    let tauRoll = 0;

    let groundedCount = 0;
    let submergedVolumeTotal = 0;
    let maxSinkage = 0;
    let moistureSum = 0;
    let waterDepthSum = 0;
    let slipSum = 0;
    let splashSum = 0;
    let grassSum = 0;

    const maxSpeed = this.diffLock ? this.tireMode.maxSpeed * 0.58 : this.tireMode.maxSpeed;
    const driveTorquePerWheel = this.diffLock ? 8200 : 5800; // N at tire patch
    const springK = 28000;
    // Asymmetric dampers: soft bump soaks up ruts and tussocks, firm rebound stops pogoing (zeta ~0.30 / ~0.55)
    const damperBump = 3600;
    const damperRebound = 6600;
    // Per-axle anti-roll bars resist body roll without stiffening single-wheel articulation
    const antiRollK = 16000;
    const restTravel = 0.34;

    // Buoyancy degrades as the hull floods in deep open ocean
    const buoyancyScale = Math.max(0.18, 1 - this.floodLevel * 0.82);

    const upY = Math.cos(this.roll) * Math.cos(this.pitch);
    const wheelsCanContact = upY > 0.15;

    for (let i = 0; i < this.wheels.length; i++) {
      const w = this.wheels[i];
      w.steerAngle = w.spec.steerable ? this.steerSmooth : 0;

      const [wx, wy, wz] = this.localToWorld(w.spec.localX, w.spec.localY, w.spec.localZ);
      const s = field.sample(wx, wz, this.sampleScratch);

      // Allow wheels to climb smoothly onto top of coastal rocks/boulders with realistic slope resistance
      let surfaceBedY = s.bedY;
      let onRock = false;
      let rockSlopeX = 0;
      let rockSlopeZ = 0;
      for (let bi = 0; bi < boulders.length; bi++) {
        const b = boulders[bi];
        const dx = wx - b.x;
        const dz = wz - b.z;
        const effRx = b.radiusX + 0.28;
        const effRz = b.radiusZ + 0.28;
        const maxR = Math.max(effRx, effRz);
        if (dx * dx + dz * dz < maxR * maxR) {
          const cy = Math.cos(-b.yaw);
          const sy = Math.sin(-b.yaw);
          const lx = (dx * cy - dz * sy) / effRx;
          const lz = (dx * sy + dz * cy) / effRz;
          const r2 = lx * lx + lz * lz;
          if (r2 < 1.0) {
            const hDome = Math.sqrt(Math.max(0.01, 1 - r2));
            const rockY = b.y + b.radiusY * 0.16 + b.radiusY * hDome * 0.94;
            if (rockY > surfaceBedY) {
              surfaceBedY = rockY;
              onRock = true;
              // Analytical outward slope gradient for realistic climbing resistance & cresting feel
              const dLocalX = -(b.radiusY * 0.94 * lx) / (effRx * hDome);
              const dLocalZ = -(b.radiusY * 0.94 * lz) / (effRz * hDome);
              rockSlopeX = Math.max(-1.1, Math.min(1.1, dLocalX * cy + dLocalZ * sy));
              rockSlopeZ = Math.max(-1.1, Math.min(1.1, -dLocalX * sy + dLocalZ * cy));
            }
          }
        }
      }

      w.waterDepth = s.waterDepth;
      w.moisture = onRock ? 0.08 : s.moisture;
      w.onSlipway = s.onSlipway;
      w.grassDensity = onRock ? 0 : s.grassDensity;
      moistureSum += w.moisture;
      waterDepthSum += s.waterDepth;
      grassSum += w.grassDensity;

      // Wheel & hull buoyancy (weighted so wheels & lower hull sit realistically IN the water, never hovering)
      const wheelBottomY = wy - w.spec.radius;
      const submerge = Math.max(0, Math.min(1.25, s.waterY - wheelBottomY));
      const wheelVol = submerge * 0.48 * buoyancyScale;
      submergedVolumeTotal += wheelVol;
      if (wheelVol > 0) {
        const buoyN = wheelVol * WATER_DENSITY * GRAVITY;
        fy += buoyN;
        tauPitch -= buoyN * w.spec.localZ * 0.45;
        tauRoll += buoyN * w.spec.localX * 0.65;
      }

      // Ground contact & suspension (wheels climb seamlessly over rocks & launch off steep dunes)
      const nominalPenetration = surfaceBedY - wheelBottomY;
      if (wheelsCanContact && nominalPenetration > -0.1) {
        const prevComp = w.compression;
        const targetComp = Math.max(0, Math.min(restTravel, nominalPenetration));
        const compVel = (targetComp - prevComp) / Math.max(dt, 1e-4);
        // Traction load estimate keeps the original symmetric damper so tuned grip and top speed are unchanged
        const normalLoad = Math.max(
          (this.mass * GRAVITY) / 6 * 0.65,
          targetComp * springK + compVel * TRACTION_DAMPER,
        );

        const desiredSpeed = effThrottle * maxSpeed;
        const rawSlip =
          Math.abs(effThrottle) > 0.05
            ? Math.max(-1, Math.min(1, (desiredSpeed - vForward) / Math.max(2.5, Math.abs(desiredSpeed))))
            : 0;
        const soilRes = solveWheelTerramechanics(
          normalLoad,
          rawSlip,
          w.moisture,
          this.tireMode,
          s.onSlipway || onRock,
          this.mudSoftness,
        );

        w.sinkage = onRock ? 0 : soilRes.sinkage + s.grassDensity * 0.03;
        maxSinkage = Math.max(maxSinkage, w.sinkage);
        const effBedY = surfaceBedY - w.sinkage * 0.35;
        const effPen = Math.max(0, effBedY - wheelBottomY);
        w.compression = Math.min(restTravel, effPen);
        w.grounded = true;
        groundedCount++;

        if (!s.onSlipway && !onRock && soilRes.sinkage > 0.015) {
          const stampRate = (Math.abs(vForward) * 0.08 + Math.abs(rawSlip) * 0.45) * dt;
          field.stampWheel(wx, wz, this.tireMode.width * 0.65, soilRes.sinkage * stampRate * 0.85);
        }

        // Subtle dune-grass suspension chatter when brushing through thick clumps
        const grassChatter =
          s.grassDensity > 0.1 && Math.abs(vForward) > 0.5
            ? Math.sin(wx * 4.5 + wz * 3.7) * 950 * s.grassDensity
            : 0;

        // Left/right partner on the same axle (wheels are stored as L,R pairs)
        const partner = this.wheels[i ^ 1];
        const antiRollF = partner.grounded ? (w.compression - partner.compression) * antiRollK : 0;
        const suspVel = (w.compression - prevComp) / dt;
        const suspF = Math.max(
          0,
          effPen * springK + suspVel * (suspVel > 0 ? damperBump : damperRebound) + antiRollF + grassChatter,
        );
        // Project suspension force along local terrain normal (only compute slope probes when grounded!)
        let slX = rockSlopeX;
        let slZ = rockSlopeZ;
        if (!onRock && !s.onSlipway) {
          const baseC = baseEstuaryHeight(wx, wz, field.seed);
          slX = Math.max(-1.25, Math.min(1.25, (baseEstuaryHeight(wx + 0.6, wz, field.seed) - baseC) / 0.6));
          slZ = Math.max(-1.25, Math.min(1.25, (baseEstuaryHeight(wx, wz + 0.6, field.seed) - baseC) / 0.6));
        }
        const nLen = Math.hypot(slX, 1, slZ);
        const nX = -slX / nLen;
        const nY = 1 / nLen;
        const nZ = -slZ / nLen;
        fx += suspF * nX * 0.65;
        fy += suspF * nY;
        fz += suspF * nZ * 0.65;
        tauPitch -= suspF * w.spec.localZ * 0.54;
        tauRoll += suspF * w.spec.localX * 0.72;

        const wheelYaw = this.yaw + w.steerAngle;
        const wFwdX = Math.sin(wheelYaw);
        const wFwdZ = Math.cos(wheelYaw);
        const wRightX = -Math.cos(wheelYaw);
        const wRightZ = Math.sin(wheelYaw);

        let driveF = effThrottle * driveTorquePerWheel;
        if (Math.abs(vForward) > maxSpeed && Math.sign(effThrottle) === Math.sign(vForward)) {
          driveF *= 0.1;
        }
        const tractionCap = this.diffLock ? soilRes.maxTractionN * 1.35 : soilRes.maxTractionN;
        const clampedDrive = Math.max(-tractionCap, Math.min(tractionCap, driveF));

        // Tall marram grass & loose dune sand add realistic brush rolling drag
        const grassDragN = s.grassDensity * (480 + Math.abs(vForward) * 260);
        const dragSign = Math.abs(vForward) > 0.05 ? Math.sign(vForward) : 0;
        const speedDragBlend = Math.min(1, Math.abs(vForward) / 1.5);
        const longForce =
          clampedDrive -
          dragSign * (soilRes.resistanceN * (0.25 + 0.75 * speedDragBlend) + grassDragN);

        fx += wFwdX * longForce;
        fz += wFwdZ * longForce;
        // Realistic gravity grade pull when climbing or descending a rock slope
        if (onRock) {
          const wheelGravity = (this.mass * GRAVITY) / 6;
          fx -= rockSlopeX * wheelGravity * 0.55;
          fz -= rockSlopeZ * wheelGravity * 0.55;
        }

        const wheelLatVel = this.vx * wRightX + this.vz * wRightZ;
        let latForce = -wheelLatVel * 2200 * (soilRes.lateralGrip * (1 - s.grassDensity * 0.18));
        // Friction ellipse: a tire spinning hard under drive has less grip left for cornering,
        // so wheelspin in wet mud lets the tail slide instead of grip being unlimited sideways
        const latCap = Math.max(tractionCap, normalLoad * 0.95 * soilRes.lateralGrip);
        const usage = Math.hypot(clampedDrive / Math.max(tractionCap, 1), latForce / Math.max(latCap, 1));
        if (usage > 1) {
          latForce /= usage;
        }
        fx += wRightX * latForce;
        fz += wRightZ * latForce;
        // Authentic lateral cornering rollover torque (center-of-mass lever arm ~0.78 m above tire patch!)
        tauRoll -= latForce * 0.78;

        const wheelSpeed = vForward + rawSlip * 3.5;
        w.angularVel = wheelSpeed / w.spec.radius;
        w.spinAngle += w.angularVel * dt;
        w.slipRatio = Math.abs(rawSlip);
        slipSum += w.slipRatio * s.moisture;

        if (s.waterDepth > 0.025) {
          w.wetness = Math.min(1, w.wetness + dt * 3.8);
        } else if (!s.onSlipway && s.moisture > 0.35 && Math.abs(wheelSpeed) > 0.25) {
          w.wetness = Math.min(s.moisture * 0.85, w.wetness + dt * 0.65);
        } else {
          // Tires gradually dry / transfer water onto dry sand, grass, or timber planks as they roll
          w.wetness = Math.max(0, w.wetness - dt * (0.015 + Math.abs(wheelSpeed) * 0.024));
        }

        if (s.waterDepth > 0.16) {
          w.mudCoat = Math.max(0, w.mudCoat - dt * 0.45 * (1 + Math.abs(vForward) * 0.2));
        } else if (!s.onSlipway && Math.abs(wheelSpeed) > 0.35) {
          if (s.moisture > 0.3) {
            w.mudCoat = Math.min(1, w.mudCoat + dt * 0.28 * s.moisture);
          } else if (w.mudCoat < 0.48) {
            // Dry sand, dirt track, or grass still dusts the tire tread lightly
            w.mudCoat = Math.min(0.48, w.mudCoat + dt * 0.24);
          }
        } else if (s.onSlipway && Math.abs(wheelSpeed) > 0.2) {
          w.mudCoat = Math.max(0, w.mudCoat - dt * Math.abs(wheelSpeed) * 0.018);
        }
      } else {
        w.grounded = false;
        w.compression += (0 - w.compression) * Math.min(1, dt * 10);
        w.sinkage = 0;
        w.slipRatio = 0;
        w.angularVel = effThrottle * 11;
        w.spinAngle += w.angularVel * dt;
        if (s.waterDepth > 0.04) {
          w.wetness = Math.min(1, w.wetness + dt * 3.5);
        } else {
          w.wetness = Math.max(0, w.wetness - dt * 0.02);
        }
      }

      if (s.waterDepth > 0.04) {
        const wSpeed = Math.hypot(this.vx - s.flowX, this.vz - s.flowZ) + Math.abs(w.angularVel) * 0.2;
        splashSum += Math.min(1, (wSpeed / 9) * Math.min(1, s.waterDepth / 0.35));
      }
    }

    const avgWaterDepth = waterDepthSum / 6;
    const avgGrass = grassSum / 6;
    const floating = groundedCount <= 1 && submergedVolumeTotal > 0.75;
    const airborne = groundedCount === 0 && !floating && upY > 0.25;

    // 6-DOF roof-cage & upper hull contact points (only evaluated when tilted/low/airborne — skips 8 samples during flat driving!)
    let hullImpact = 0;
    const centerSample = field.sample(this.x, this.z, this.sampleScratch);
    if (upY < 0.88 || groundedCount < 4 || this.y < centerSample.bedY + 0.35) {
      const hullK = 26000;
      const hullC = 4400;
      for (let hi = 0; hi < HULL_CONTACT_POINTS.length; hi++) {
        const [lx, ly, lz] = HULL_CONTACT_POINTS[hi];
        const [hx, hy, hz] = this.localToWorld(lx, ly, lz);
        const bedY = baseEstuaryHeight(hx, hz, field.seed);
        const pen = bedY - hy;
        if (pen > 0) {
          const relY = hy - this.y;
          const ptVy = this.vy - this.pitchRate * lz + this.rollRate * lx;
          const normalF = Math.max(0, pen * hullK - ptVy * hullC);
          fy += normalF;
          const cosR = Math.cos(this.roll);
          const sinR = Math.sin(this.roll);
          tauPitch -= normalF * (lz * cosR - ly * Math.sin(this.pitch)) * 0.45;
          tauRoll += normalF * (lx * cosR - ly * sinR) * 0.55;
          const drag = Math.min(18000, normalF * 0.55);
          const horizSpd = Math.hypot(this.vx, this.vz);
          if (horizSpd > 0.08) {
            fx -= (this.vx / horizSpd) * drag;
            fz -= (this.vz / horizSpd) * drag;
          }
          if (relY < 0.2 && ptVy < -1.2) {
            hullImpact = Math.max(hullImpact, Math.min(1, -ptVy / 9));
          }
        }
      }
    }

    // Deep-water flooding & sinking in ANY direction once you venture out into deep open ocean (> 1.95 m)
    const outerLimit = HALF_WORLD - 24;
    const inDeepSea =
      centerSample.waterDepth > 1.95 ||
      this.z < -78 ||
      this.z > outerLimit ||
      Math.abs(this.x) > outerLimit;
    if (inDeepSea) {
      const floodRate = 0.24 + Math.min(0.38, Math.max(0, centerSample.waterDepth - 1.55) * 0.20);
      this.floodLevel = Math.min(1, this.floodLevel + dt * floodRate);
      // Nose-heavy pitch as water fills the engine bay
      tauPitch += this.floodLevel * 4200;
      if (this.floodLevel >= 0.98) {
        this.sunkTimer += dt;
      }
    } else if (this.floodLevel > 0) {
      // Bilge pumps slowly drain if you make it back to shallow water in time
      this.floodLevel = Math.max(0, this.floodLevel - dt * 0.25);
      this.sunkTimer = 0;
    }

    // Hydrodynamic drag, cross-current drift, and amphibious paddle propulsion
    if (submergedVolumeTotal > 0.05) {
      const relVx = this.vx - centerSample.flowX;
      const relVz = this.vz - centerSample.flowZ;
      const relSpeed = Math.hypot(relVx, relVz);
      const subFrac = Math.min(1, submergedVolumeTotal / 2.2);

      const dragCoeff = 420 * subFrac * this.waterDragScale;
      fx -= relVx * (180 * subFrac + dragCoeff * relSpeed);
      fz -= relVz * (180 * subFrac + dragCoeff * relSpeed);
      fy -= this.vy * 3800 * subFrac;

      const paddleThrust = effThrottle * 6200 * subFrac;
      fx += fwdX * paddleThrust;
      fz += fwdZ * paddleThrust;
      tauYaw -= input.steer * (floating ? 3800 : 1400) * subFrac * engineAlive;

      if (avgWaterDepth > 0.35) {
        this.chassisMudCoat = Math.max(0, this.chassisMudCoat - dt * 0.35);
      }
    } else if (slipSum > 0.4) {
      this.chassisMudCoat = Math.min(1, this.chassisMudCoat + dt * 0.08 * slipSum);
    }

    if (groundedCount >= 2 && Math.abs(vForward) > 0.12) {
      const turnSign = Math.sign(vForward);
      const speedFactor = Math.min(1, Math.abs(vForward) / 3.0);
      const targetYawRate = this.steerSmooth * 1.65 * speedFactor * turnSign;
      tauYaw += (targetYawRate - this.yawRate) * 7500;
    }

    // Authentic angular damping: NO magic righting spring on land/air so steep dunes can genuinely flip the 6x6!
    if (floating) {
      // Gentle buoyant metacentric stability when floating in deep water
      tauPitch += -this.pitch * 4800 - this.pitchRate * 3200;
      tauRoll += -this.roll * 5600 - this.rollRate * 3600;
    } else if (groundedCount > 0) {
      // Natural suspension/chassis rotational damping on ground (no artificial zero-angle spring!)
      tauPitch -= this.pitchRate * 2600;
      tauRoll -= this.rollRate * 2400;
    } else {
      // Light aerodynamic damping in mid-air so jumps hold realistic momentum & flips feel weighty
      tauPitch -= this.pitchRate * 850;
      tauRoll -= this.rollRate * 700;
    }
    tauYaw -= this.yawRate * (groundedCount > 0 ? 2600 : 1100);

    // Subtle aerodynamic drag (much lighter in air so big jumps carry realistic horizontal momentum!)
    const airDrag = groundedCount > 0 ? 35 : 14;
    fx -= this.vx * airDrag;
    fz -= this.vz * airDrag;

    this.vx += (fx / this.mass) * dt;
    this.vy += (fy / this.mass) * dt;
    this.vz += (fz / this.mass) * dt;

    this.x += this.vx * dt;
    this.y += this.vy * dt;
    this.z += this.vz * dt;

    // Resolve solid collisions against beacon towers, slipway pilings, groynes, boulders, and driftwood
    let maxImpact = hullImpact;
    const bodyOffsets = [1.95, 0.2, -1.35];
    const bodyRadius = 1.24;
    for (let cIdx = 0; cIdx < colliders.length; cIdx++) {
      const col = colliders[cIdx];
      if (this.y > col.topY + 0.3) continue;
      for (let bIdx = 0; bIdx < bodyOffsets.length; bIdx++) {
        const lz = bodyOffsets[bIdx];
        const bx = this.x + fwdX * lz;
        const bz = this.z + fwdZ * lz;
        const dx = bx - col.x;
        const dz = bz - col.z;
        const minDist = bodyRadius + col.radius;
        const distSq = dx * dx + dz * dz;
        if (distSq < minDist * minDist && distSq > 1e-6) {
          const dist = Math.sqrt(distSq);
          const nx = dx / dist;
          const nz = dz / dist;
          const overlap = minDist - dist;
          // Push rover out of solid obstacle
          this.x += nx * overlap;
          this.z += nz * overlap;

          const vn = this.vx * nx + this.vz * nz;
          if (vn < 0) {
            const restitution = col.kind === 'boulder' ? 0.22 : 0.32;
            const j = -(1 + restitution) * vn;
            this.vx += nx * j;
            this.vz += nz * j;
            // Torque kick on off-center hits
            const cross = (fwdX * nz - fwdZ * nx) * lz;
            this.yawRate += cross * j * 0.12;
            this.rollRate += (Math.random() - 0.5) * Math.min(0.6, j * 0.08);
            maxImpact = Math.max(maxImpact, Math.min(1, Math.abs(vn) / 8));
          }
        }
      }
    }

    // Hard floor guard so chassis center never tunnels below bed or clips through straddled coastal rocks
    const centerGround = field.sample(this.x, this.z, this.sampleScratch);
    const overturnedClearance = upY < 0.25 ? 0.55 : -0.14;
    let minY = centerGround.bedY + overturnedClearance;
    for (let bi = 0; bi < boulders.length; bi++) {
      const b = boulders[bi];
      const dx = this.x - b.x;
      const dz = this.z - b.z;
      const r = Math.max(b.radiusX, b.radiusZ) + 0.25;
      if (dx * dx + dz * dz < r * r) {
        const d2 = (dx * dx) / ((b.radiusX + 0.25) * (b.radiusX + 0.25)) + (dz * dz) / ((b.radiusZ + 0.25) * (b.radiusZ + 0.25));
        if (d2 < 1.0) {
          const rockBellyY = b.y + b.radiusY * 0.18 + b.radiusY * Math.sqrt(1 - d2) * 0.72 - 0.12;
          if (rockBellyY > minY) minY = rockBellyY;
        }
      }
    }
    if (this.y < minY) {
      this.y = minY;
      if (this.vy < 0) this.vy = 0;
    }

    const inertiaYaw = 4200;
    const inertiaPitch = 4600;
    const inertiaRoll = 2200;
    this.yawRate += (tauYaw / inertiaYaw) * dt;
    this.pitchRate += (tauPitch / inertiaPitch) * dt;
    this.rollRate += (tauRoll / inertiaRoll) * dt;

    // Safety clamp on angular velocity to keep tumbles physical and prevent numeric blow-up
    this.pitchRate = Math.max(-4.5, Math.min(4.5, this.pitchRate));
    this.rollRate = Math.max(-5.5, Math.min(5.5, this.rollRate));

    this.yaw += this.yawRate * dt;
    // Wide pitch (±78°) and FULL 360° roll so the 6x6 can genuinely launch nose-high and turn completely over!
    this.pitch = Math.max(-1.36, Math.min(1.36, this.pitch + this.pitchRate * dt));
    this.roll += this.rollRate * dt;
    if (this.roll > Math.PI) this.roll -= Math.PI * 2;
    if (this.roll < -Math.PI) this.roll += Math.PI * 2;

    this.updateWheelWorldPositions();

    const overturned = Math.cos(this.roll) * Math.cos(this.pitch) < 0.25;
    const speedMs = Math.hypot(this.vx, this.vz);
    this.telemetry.speedMs = speedMs;
    this.telemetry.speedKmh = speedMs * 3.6;
    this.telemetry.floating = floating;
    this.telemetry.airborne = airborne;
    this.telemetry.overturned = overturned;
    this.telemetry.maxSinkage = maxSinkage;
    this.telemetry.avgMoisture = moistureSum / 6;
    this.telemetry.waterDepth = avgWaterDepth;
    this.telemetry.rpmNorm =
      Math.min(
        1,
        0.16 + Math.abs(effThrottle) * 0.52 + (speedMs / 16) * 0.35 + (this.diffLock ? 0.15 : 0),
      ) * engineAlive;
    this.telemetry.slipIntensity = Math.min(1, slipSum / 3.5);
    this.telemetry.splashIntensity = Math.min(1, splashSum / 3.0);
    this.telemetry.grassRustle = Math.min(1, avgGrass * Math.min(1, speedMs / 5));
    this.telemetry.impactImpulse = maxImpact;
    this.telemetry.floodLevel = this.floodLevel;
    this.telemetry.sinking = this.floodLevel > 0.05;
    this.telemetry.needsAutoReset = this.sunkTimer >= 1.2;
    this.telemetry.mudCoat = this.chassisMudCoat;
  }
}
