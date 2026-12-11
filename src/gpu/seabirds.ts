import { srgbToLinear } from '@typegpu/color';
import { instances, type meshPool } from '@typegpu/kit';
import { d, std, type TgpuRoot, type TgpuUniform } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { SHIPWRECK_POS } from '../sim/estuary-field.ts';

const GULL_WHITE = srgbToLinear(d.vec3f(0.95, 0.96, 0.97));
const GULL_SLATE = srgbToLinear(d.vec3f(0.32, 0.36, 0.42));

/**
 * Builds a sleek soaring coastal gull mesh (slender fuselage + swept tapered wings, ~1.25 m wingspan).
 */
function buildGullMesh(): meshPool.MeshData {
  // Simple crisp gull silhouette: body spine + left & right swept wings
  const positions = new Float32Array([
    // Body center spine (beak +Z to tail -Z)
    0, 0.02, 0.36,   // 0 beak
    0, 0.06, 0.08,   // 1 chest top
    0, -0.04, 0.08,  // 2 chest bottom
    0, 0.02, -0.34,  // 3 tail
    // Left wing (-X)
    -0.06, 0.03, 0.14,  // 4 root lead
    -0.06, 0.02, -0.08, // 5 root trail
    -0.34, 0.07, 0.08,  // 6 mid lead (slight gull dihedral)
    -0.34, 0.05, -0.07, // 7 mid trail
    -0.64, 0.02, -0.06, // 8 wingtip
    // Right wing (+X)
    0.06, 0.03, 0.14,   // 9 root lead
    0.06, 0.02, -0.08,  // 10 root trail
    0.34, 0.07, 0.08,   // 11 mid lead
    0.34, 0.05, -0.07,  // 12 mid trail
    0.64, 0.02, -0.06,  // 13 wingtip
  ]);
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    normals[i] = 0;
    normals[i + 1] = 1;
    normals[i + 2] = 0;
  }
  const uvs = new Float32Array((positions.length / 3) * 2);
  const rawTris = [
    // Body
    0, 1, 4, 0, 9, 1, 1, 3, 5, 1, 10, 3, 0, 4, 2, 0, 2, 9, 2, 5, 3, 2, 3, 10,
    // Left wing (top)
    4, 6, 5, 5, 6, 7, 6, 8, 7,
    // Right wing (top)
    9, 10, 11, 10, 12, 11, 11, 12, 13,
  ];
  // Double-sided for clean soaring silhouettes from below
  const indices: number[] = [];
  for (let i = 0; i < rawTris.length; i += 3) {
    const a = rawTris[i];
    const b = rawTris[i + 1];
    const c = rawTris[i + 2];
    indices.push(a, b, c, a, c, b);
  }

  return {
    positions,
    normals,
    uvs,
    indices: new Uint32Array(indices),
    material: {
      color: [1, 1, 1, 1],
      roughness: 0.7,
      metallic: 0,
      emission: [0, 0, 0],
      textures: {},
      doubleSided: true,
    },
  };
}

export function createSeabirds(
  root: TgpuRoot,
  pool: meshPool.MeshPool,
  timeUniform: TgpuUniform<d.F32>,
) {
  const gullMesh = pool.add({ meshes: [buildGullMesh()], images: [] }).meshes[0];

  const GullKind = instances.define('Seabird', {
    deform: (vertex, inst) => {
      'use gpu';
      const span = std.abs(vertex.position.x);
      // Graceful slow gull wingbeats driven by each bird's world position phase
      const flap = std.sin(timeUniform.$ * 5.2 + inst.position.x * 0.25 + inst.position.z * 0.19) * 0.26 * span;
      return d.vec3f(vertex.position.x, vertex.position.y + flap, vertex.position.z);
    },
    deformShadow: false,
  });

  const birds = instances.create(root, pool, { kind: GullKind, capacity: 16, history: true });
  const orbits: Array<{
    readonly id: ReturnType<typeof birds.add>;
    readonly cx: number;
    readonly cz: number;
    readonly rx: number;
    readonly rz: number;
    readonly alt: number;
    readonly speed: number;
    readonly phase: number;
  }> = [];

  for (let i = 0; i < 14; i++) {
    const t = i / 14;
    const isNearWreck = i < 9;
    const cx = isNearWreck ? SHIPWRECK_POS.x + ((i % 3) - 1) * 10 : -15 + (i - 9) * 14;
    const cz = isNearWreck ? SHIPWRECK_POS.z + ((i % 4) - 1.5) * 9 : 18 + (i % 3) * 14;
    const rx = 12 + (i % 5) * 5.5;
    const rz = 10 + ((i * 3) % 5) * 4.5;
    const alt = 9.5 + (i % 6) * 2.8;
    const speed = (0.28 + (i % 4) * 0.06) * (i % 2 === 0 ? 1 : -1);
    const phase = t * Math.PI * 2;
    const col = i % 3 === 0 ? GULL_SLATE : GULL_WHITE;
    const id = birds.add(gullMesh, {
      position: [cx, alt, cz],
      scale: [1.05, 1.05, 1.05],
      color: [col.x, col.y, col.z],
      roughness: 0.72,
      metallic: 0,
    });
    orbits.push({ id, cx, cz, rx, rz, alt, speed, phase });
  }

  const qYaw = quat.create();
  const qBank = quat.create();
  const qFinal = quat.create();

  return {
    renderer: birds.renderer(),

    update(time: number, target: Parameters<typeof birds.flush>[0]) {
      for (const o of orbits) {
        const a = o.phase + time * o.speed;
        const x = o.cx + Math.cos(a) * o.rx;
        const z = o.cz + Math.sin(a) * o.rz;
        const y = o.alt + Math.sin(a * 2.0) * 1.1;

        const vx = -Math.sin(a) * o.rx * o.speed;
        const vz = Math.cos(a) * o.rz * o.speed;
        const yaw = Math.atan2(vx, vz);
        const bank = o.speed > 0 ? 0.24 : -0.24;

        quat.fromAxisAngle([0, 1, 0], yaw, qYaw);
        quat.fromAxisAngle([0, 0, 1], bank, qBank);
        quat.mul(qYaw, qBank, qFinal);

        birds.write(o.id, {
          position: [x, y, z],
          rotation: [qFinal[0], qFinal[1], qFinal[2], qFinal[3]],
        });
      }
      birds.flush(target);
    },

    destroy() {
      birds.destroy();
    },
  };
}
