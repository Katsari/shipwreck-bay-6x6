import type { BoulderDef, CylinderCollider } from './colliders.ts';
import { CpuEstuaryField, type SurfaceSample } from './estuary-field.ts';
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
}

const GRAVITY = 9.81;
const WATER_DENSITY = 1025; // coastal seawater kg/m^3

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
    for (const w of this.wheels) {
      w.compression = 0;
      w.spinAngle = 0;
      w.angularVel = 0;
      w.sinkage = 0;
      w.mudCoat = 0.15;
      w.wetness = 0.25;
    }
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
    const damperC = 4800;
    const restTravel = 0.34;

    // Buoyancy degrades as the hull floods in deep open ocean
    const buoyancyScale = Math.max(0.18, 1 - this.floodLevel * 0.82);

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
      moistureSum += w.moisture;
      waterDepthSum += s.waterDepth;
      grassSum += onRock ? 0 : s.grassDensity;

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

      // Ground contact & suspension (wheels climb seamlessly over rocks)
      const nominalPenetration = surfaceBedY - wheelBottomY;
      if (nominalPenetration > -0.1) {
        const prevComp = w.compression;
        const targetComp = Math.max(0, Math.min(restTravel, nominalPenetration));
        const compVel = (targetComp - prevComp) / Math.max(dt, 1e-4);
        const normalLoad = Math.max(
          (this.mass * GRAVITY) / 6 * 0.65,
          targetComp * springK + compVel * damperC,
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

        const suspF = Math.max(
          0,
          effPen * springK + ((w.compression - prevComp) / dt) * damperC + grassChatter,
        );
        fy += suspF;
        tauPitch -= suspF * w.spec.localZ * 0.52;
        tauRoll += suspF * w.spec.localX * 0.68;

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
        const latForce = -wheelLatVel * 2200 * (soilRes.lateralGrip * (1 - s.grassDensity * 0.18));
        fx += wRightX * latForce;
        fz += wRightZ * latForce;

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

    // Deep-water flooding & sinking in ANY direction once you venture out into deep open ocean (> 1.95 m)
    const centerSample = field.sample(this.x, this.z, this.sampleScratch);
    const inDeepSea =
      centerSample.waterDepth > 1.95 ||
      this.z < -78 ||
      this.z > 116 ||
      Math.abs(this.x) > 116;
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

    tauPitch += -this.pitch * 9000 - this.pitchRate * 3600;
    tauRoll += -this.roll * 11000 - this.rollRate * 4200;
    tauYaw -= this.yawRate * 2600;

    fx -= this.vx * 35;
    fz -= this.vz * 35;

    this.vx += (fx / this.mass) * dt;
    this.vy += (fy / this.mass) * dt;
    this.vz += (fz / this.mass) * dt;

    this.x += this.vx * dt;
    this.y += this.vy * dt;
    this.z += this.vz * dt;

    // Resolve solid collisions against beacon towers, slipway pilings, groynes, boulders, and driftwood
    let maxImpact = 0;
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

    // Hard floor guard so chassis never tunnels below bed or clips through straddled coastal rocks
    const centerGround = field.sample(this.x, this.z, this.sampleScratch);
    let minY = centerGround.bedY - 0.14;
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
    const inertiaRoll = 2400;
    this.yawRate += (tauYaw / inertiaYaw) * dt;
    this.pitchRate += (tauPitch / inertiaPitch) * dt;
    this.rollRate += (tauRoll / inertiaRoll) * dt;

    this.yaw += this.yawRate * dt;
    this.pitch = Math.max(-0.52, Math.min(0.52, this.pitch + this.pitchRate * dt));
    this.roll = Math.max(-0.45, Math.min(0.45, this.roll + this.rollRate * dt));

    this.updateWheelWorldPositions();

    const speedMs = Math.hypot(this.vx, this.vz);
    this.telemetry.speedMs = speedMs;
    this.telemetry.speedKmh = speedMs * 3.6;
    this.telemetry.floating = floating;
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
