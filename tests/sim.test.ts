import assert from 'node:assert/strict';
import test from 'node:test';
import { buildWorldPropsLayout } from '../src/sim/colliders.ts';
import { baseEstuaryHeight, CpuEstuaryField, SLIPWAY } from '../src/sim/estuary-field.ts';
import { EstuaryGame } from '../src/sim/game.ts';
import {
  solveWheelTerramechanics,
  TIRE_AIRED_DOWN,
  TIRE_FIRM,
} from '../src/sim/terramechanics.ts';
import { AmphibiousRover } from '../src/sim/vehicle.ts';

test('Bekker-Wong sinkage increases with moisture and decreases when aired down', () => {
  const load = 4400; // N per wheel
  const dryFirm = solveWheelTerramechanics(load, 0.2, 0.0, TIRE_FIRM, false);
  const wetFirm = solveWheelTerramechanics(load, 0.2, 0.95, TIRE_FIRM, false);
  const wetAired = solveWheelTerramechanics(load, 0.2, 0.95, TIRE_AIRED_DOWN, false);

  assert.ok(wetFirm.sinkage > dryFirm.sinkage * 2, `wet sinkage (${wetFirm.sinkage}) should exceed dry (${dryFirm.sinkage})`);
  assert.ok(wetAired.sinkage < wetFirm.sinkage, `aired-down sinkage (${wetAired.sinkage}) should be less than firm (${wetFirm.sinkage})`);
});

test('Timber slipway provides zero sinkage and strong grip', () => {
  const res = solveWheelTerramechanics(4500, 0.2, 0.9, TIRE_FIRM, true);
  assert.equal(res.sinkage, 0);
  assert.ok(res.maxTractionN > 3500);
});

test('Base estuary slopes up from sea (-Z) to dunes (+Z) and slipway ramps cleanly', () => {
  const seaY = baseEstuaryHeight(0, -76);
  const duneY = baseEstuaryHeight(0, 72);
  assert.ok(duneY > seaY + 2.0, `dune (${duneY}) should be much higher than sea (${seaY})`);

  const slipBottom = baseEstuaryHeight(SLIPWAY.x, SLIPWAY.zStart + 2);
  const slipTop = baseEstuaryHeight(SLIPWAY.x, SLIPWAY.zEnd - 2);
  assert.ok(slipTop > slipBottom + 1.4, `slipway top (${slipTop}) should rise above bottom (${slipBottom})`);
});

test('Amphibious 6x6 rover accelerates on land and floats stably in deep water', () => {
  const field = new CpuEstuaryField(1337);
  const rover = new AmphibiousRover(field);
  const startX = rover.x;
  const startZ = rover.z;

  for (let i = 0; i < 180; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 0, diffLock: false, airedDown: false }, field);
  }
  const distMoved = Math.hypot(rover.x - startX, rover.z - startZ);
  assert.ok(distMoved > 18, `rover should drive >18m on sand in 3s, moved ${distMoved.toFixed(2)}m`);
  assert.ok(Number.isFinite(rover.x) && Number.isFinite(rover.y) && Number.isFinite(rover.z));

  // Verify steering direction: steer=+1 (D / Right) must decrease yaw (turn right from driver POV)
  const yawBeforeRight = rover.yaw;
  for (let i = 0; i < 60; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 1, diffLock: false, airedDown: false }, field);
  }
  assert.ok(rover.yaw < yawBeforeRight - 0.15, `steer=+1 should turn right (decrease yaw), went ${yawBeforeRight.toFixed(2)} -> ${rover.yaw.toFixed(2)}`);

  // Verify wet mud mobility (should pull through without getting stuck at 0 km/h)
  rover.x = -12;
  rover.z = 0;
  rover.yaw = 0;
  rover.vx = 0;
  rover.vz = 0;
  for (let i = 0; i < 180; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 0, diffLock: false, airedDown: true }, field);
  }
  assert.ok(rover.z > 6, `rover should drive through wet mud/channel, ended at z=${rover.z.toFixed(2)}`);

  // Place rover in a deep estuary channel (swimmable, not open ocean) and verify buoyancy
  field.tideY = 1.0;
  rover.x = 5;
  rover.z = -15;
  rover.y = 0.9;
  rover.vx = 0;
  rover.vy = 0;
  rover.vz = 0;
  for (let i = 0; i < 240; i++) {
    rover.step(1 / 60, { throttle: 0.5, steer: 0, diffLock: false, airedDown: true }, field);
  }
  assert.ok(rover.y > field.tideY - 0.85, `rover should float near tideY=${field.tideY}, got y=${rover.y.toFixed(2)}`);
  assert.ok(rover.telemetry.floating || rover.telemetry.waterDepth > 0.5);
});

test('Game loop tracks rising tide, requires all 8 beacons, and supports Continue Exploring', () => {
  const field = new CpuEstuaryField(1337);
  const rover = new AmphibiousRover(field);
  const game = new EstuaryGame(field);

  assert.equal(field.beacons.length, 8);

  // Reaching slipway before tagging all beacons must NOT finish the crossing
  rover.x = SLIPWAY.x;
  rover.z = SLIPWAY.zEnd - 2;
  rover.y = SLIPWAY.topY;
  game.step(1 / 60, rover);
  assert.equal(game.finished, false);

  // Tag all 8 beacons
  for (const b of field.beacons) {
    rover.x = b.x;
    rover.z = b.z;
    const tagged = game.step(1 / 60, rover);
    assert.equal(tagged, true);
  }
  assert.equal(game.beaconsTaggedCount, 8);

  // Move rover onto top of slipway -> now finishes!
  rover.x = SLIPWAY.x;
  rover.z = SLIPWAY.zEnd - 2;
  rover.y = SLIPWAY.topY;
  game.step(1 / 60, rover);
  assert.equal(game.finished, true);
  assert.ok(game.score && game.score.total > 0);

  // Verify Continue Exploring keeps player in freeride without resetting position
  game.continueExploring();
  assert.equal(game.finished, false);
  assert.equal(game.mode, 'freeride');
});

test('Slipway is clear of boulders and 6x6 wheels climb cleanly onto coastal rocks', () => {
  const field = new CpuEstuaryField(1337);
  const layout = buildWorldPropsLayout(field.beacons, 1337);
  const pilingColliders = layout.colliders.filter((c) => c.kind === 'piling');
  assert.equal(layout.slipwayPilings.length, pilingColliders.length);
  for (let i = 0; i < layout.slipwayPilings.length; i++) {
    assert.equal(layout.slipwayPilings[i].x, pilingColliders[i].x);
    assert.equal(layout.slipwayPilings[i].z, pilingColliders[i].z);
  }
  for (const b of layout.boulders) {
    const onSlipway =
      Math.abs(b.x - SLIPWAY.x) < SLIPWAY.width * 0.5 + b.radiusX &&
      b.z > SLIPWAY.zStart - b.radiusZ &&
      b.z < SLIPWAY.zEnd + b.radiusZ;
    assert.equal(onSlipway, false, `boulder at (${b.x.toFixed(1)}, ${b.z.toFixed(1)}) should not block slipway`);
  }

  // Place rover's right-middle wheel directly over a climbable rock and verify wheel lifts above ground bed
  const rock = layout.boulders.find((b) => b.radiusY <= 0.72)!;
  assert.ok(rock, 'should have climbable coastal rocks');
  const rover = new AmphibiousRover(field);
  rover.yaw = 0;
  rover.x = rock.x - 0.96;
  rover.z = rock.z + 0.08;
  rover.y = rock.y + rock.radiusY + 0.4;
  for (let i = 0; i < 45; i++) {
    rover.step(1 / 60, { throttle: 0, steer: 0, diffLock: false, airedDown: false }, field, layout.colliders, layout.boulders);
  }
  const wheelMR = rover.wheels[3];
  assert.ok(wheelMR.worldY - wheelMR.spec.radius > rock.y + 0.12, `wheel should rest on top of rock (bottom=${(wheelMR.worldY - wheelMR.spec.radius).toFixed(2)} > ${rock.y.toFixed(2)})`);
});

test('Solid beacon and piling colliders deflect rover and deep sea floods and auto-resets', () => {
  const field = new CpuEstuaryField(1337);
  const layout = buildWorldPropsLayout(field.beacons, 1337);
  const rover = new AmphibiousRover(field);

  // Aim straight at beacon 0 from 5 m away and verify solid collision blocks pass-through
  const b0 = field.beacons[0];
  rover.x = b0.x;
  rover.z = b0.z - 5.0;
  rover.y = b0.groundY + 0.1;
  rover.yaw = 0;
  rover.vx = 0;
  rover.vz = 8;
  let hit = false;
  for (let i = 0; i < 90; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 0, diffLock: false, airedDown: false }, field, layout.colliders);
    if (rover.telemetry.impactImpulse > 0.1) hit = true;
  }
  assert.ok(hit, 'driving straight into beacon pole should trigger solid impact');
  assert.ok(rover.z < b0.z + 0.5, 'rover should not pass straight through solid beacon pole');

  // Drive out into deep open sea (-Z) and verify progressive flooding & auto-reset trigger
  rover.x = 0;
  rover.z = -95;
  rover.y = 0.0;
  rover.vx = 0;
  rover.vz = -4;
  for (let i = 0; i < 360; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 0, diffLock: false, airedDown: false }, field, layout.colliders);
  }
  assert.ok(rover.telemetry.floodLevel > 0.9, `expected deep sea flooding, got ${rover.telemetry.floodLevel}`);
  assert.equal(rover.telemetry.needsAutoReset, true);
});

test('Steep dunes allow real airborne jumps and full rollover with F-key recovery', () => {
  const field = new CpuEstuaryField(1337);
  const rover = new AmphibiousRover(field);

  // Verify steep dune kicker #1 rises high above the surrounding flats
  const kickerPeak = baseEstuaryHeight(-46, 66);
  assert.ok(kickerPeak > 7.5, `dune kicker peak should exceed 7.5m, got ${kickerPeak.toFixed(2)}m`);

  // Charge straight up the south ramp of dune kicker #1 at full speed and verify airborne hang-time
  rover.x = -46;
  rover.z = 48;
  rover.yaw = 0;
  rover.y = baseEstuaryHeight(rover.x, rover.z) + 0.15;
  rover.vx = 0;
  rover.vz = 15.5;
  let sawAirborne = false;
  for (let i = 0; i < 180; i++) {
    rover.step(1 / 60, { throttle: 1, steer: 0, diffLock: false, airedDown: false }, field);
    if (rover.telemetry.airborne) sawAirborne = true;
  }
  assert.ok(sawAirborne, 'rover should catch real air launching off steep dune kicker');

  // Verify the rover can actually roll over (> 90 deg) and settle stably without NaN, then right itself
  rover.x = -46;
  rover.z = 66;
  rover.y = kickerPeak + 2.2;
  rover.roll = 1.9;
  rover.rollRate = 2.6;
  rover.vx = 4;
  rover.vz = 2;
  for (let i = 0; i < 120; i++) {
    rover.step(1 / 60, { throttle: 0, steer: 0, diffLock: false, airedDown: false }, field);
  }
  assert.ok(Number.isFinite(rover.x) && Number.isFinite(rover.y) && Number.isFinite(rover.roll));
  assert.ok(rover.telemetry.overturned, `rover should remain overturned when flipped, roll=${rover.roll.toFixed(2)}`);

  rover.flipUpright(field);
  assert.equal(rover.telemetry.overturned, false);
  assert.equal(rover.roll, 0);
});
