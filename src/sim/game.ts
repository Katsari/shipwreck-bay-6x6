import { CpuEstuaryField, SLIPWAY } from './estuary-field.ts';
import type { AmphibiousRover } from './vehicle.ts';

export type GameMode = 'crossing' | 'freeride';

export interface RunScore {
  total: number;
  timePoints: number;
  beaconPoints: number;
  tideBonus: number;
  elapsedSec: number;
  beaconsTagged: number;
  totalBeacons: number;
  medal: 'GOLD' | 'SILVER' | 'BRONZE' | 'COMPLETE';
}

export class EstuaryGame {
  mode: GameMode = 'crossing';
  elapsedSec = 0;
  taggedBeacons: boolean[];
  finished = false;
  score: RunScore | null = null;
  lastTagFlash = 0;
  lastTaggedName = '';

  readonly maxTideY = 1.15;

  constructor(readonly field: CpuEstuaryField) {
    this.taggedBeacons = field.beacons.map(() => false);
  }

  reset(): void {
    this.elapsedSec = 0;
    this.taggedBeacons.fill(false);
    this.finished = false;
    this.score = null;
    this.lastTagFlash = 0;
    this.lastTaggedName = '';
    this.field.reset();
  }

  /** Dismisses the finish summary and lets the player keep exploring freely from their current spot. */
  continueExploring(): void {
    this.mode = 'freeride';
    this.finished = false;
    this.score = null;
  }

  get beaconsTaggedCount(): number {
    let n = 0;
    for (const t of this.taggedBeacons) if (t) n++;
    return n;
  }

  get tideFraction(): number {
    return Math.max(0, Math.min(1, (this.field.tideY - 0.05) / (this.maxTideY - 0.05)));
  }

  /** Returns the nearest untagged beacon, or the timber slipway once beacons are tagged (or skipped). */
  getNextTarget(roverX: number, roverZ: number): { label: string; x: number; z: number; dist: number; isFinish: boolean } {
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < this.field.beacons.length; i++) {
      if (this.taggedBeacons[i]) continue;
      const b = this.field.beacons[i];
      const d = Math.hypot(b.x - roverX, b.z - roverZ);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      const b = this.field.beacons[bestIdx];
      return { label: b.name, x: b.x, z: b.z, dist: bestDist, isFinish: false };
    }
    const finishX = SLIPWAY.x;
    const finishZ = SLIPWAY.zEnd - 4;
    return {
      label: 'High-Ground Slipway',
      x: finishX,
      z: finishZ,
      dist: Math.hypot(finishX - roverX, finishZ - roverZ),
      isFinish: true,
    };
  }

  /** Advances tide, checks beacon tags, and detects high-ground slipway finish. Returns true if a beacon was just tagged. */
  step(dt: number, rover: AmphibiousRover): boolean {
    if (this.lastTagFlash > 0) this.lastTagFlash = Math.max(0, this.lastTagFlash - dt);
    if (this.finished) return false;

    this.elapsedSec += dt;

    // Advance rising coastal tide up to max king-tide level
    if (this.field.tideY < this.maxTideY) {
      this.field.tideY = Math.min(this.maxTideY, this.field.tideY + this.field.tideSpeed * dt);
    }

    let justTagged = false;
    for (let i = 0; i < this.field.beacons.length; i++) {
      if (this.taggedBeacons[i]) continue;
      const b = this.field.beacons[i];
      if (Math.hypot(rover.x - b.x, rover.z - b.z) < 7.5) {
        this.taggedBeacons[i] = true;
        this.lastTagFlash = 2.2;
        this.lastTaggedName = b.name;
        justTagged = true;
      }
    }

    // Finish on the high-ground timber slipway once ALL channel beacons have been tagged!
    if (
      this.mode === 'crossing' &&
      this.beaconsTaggedCount >= this.field.beacons.length &&
      Math.abs(rover.x - SLIPWAY.x) <= SLIPWAY.width * 0.7 &&
      rover.z >= SLIPWAY.zEnd - 8 &&
      rover.y >= SLIPWAY.topY - 0.65
    ) {
      this.finished = true;
      const tagged = this.beaconsTaggedCount;
      const totalB = this.field.beacons.length;
      const beaconPoints = Math.round((tagged / totalB) * 450);
      const timePoints = Math.round(Math.max(0, Math.min(400, 400 - Math.max(0, this.elapsedSec - 75) * 3.0)));
      const tideBonus = Math.round((1 - this.tideFraction) * 150);
      const total = beaconPoints + timePoints + tideBonus;
      const medal =
        total >= 850 ? 'GOLD' : total >= 680 ? 'SILVER' : total >= 480 ? 'BRONZE' : 'COMPLETE';
      this.score = {
        total,
        timePoints,
        beaconPoints,
        tideBonus,
        elapsedSec: this.elapsedSec,
        beaconsTagged: tagged,
        totalBeacons: totalB,
        medal,
      };
    }

    return justTagged;
  }
}
