import { frames } from '@typegpu/kit';
import * as web from '@typegpu/kit/web';
import { tgpu } from 'typegpu';
import { EstuaryAudio } from './audio/estuary-audio.ts';
import { createEstuaryScene, type CameraMode, type SceneSettings } from './gpu/scene.ts';
import { createInputController } from './input.ts';
import { createHud } from './ui/hud.ts';
import { createLabPane } from './ui/lab-pane.ts';

declare global {
  interface Window {
    __estuary?: {
      ready: boolean;
      frames: number;
      fps: number;
      roverPos: [number, number, number];
      tideY: number;
      setCameraMode: (mode: CameraMode) => void;
      setSunHour: (hour: number) => void;
      teleportRover: (x: number, z: number, yaw?: number) => void;
      readGrassCounts?: () => Promise<{ near: number; mid: number }>;
      patchSettings?: (patch: Partial<SceneSettings>) => void;
    };
  }
}

async function boot() {
  const canvas = document.querySelector('#gpu-canvas') as HTMLCanvasElement;
  const hudEl = document.querySelector('#hud') as HTMLElement;
  const noWebGpuEl = document.querySelector('#no-webgpu') as HTMLElement;

  if (!('gpu' in navigator)) {
    noWebGpuEl.hidden = false;
    return;
  }

  let root: Awaited<ReturnType<typeof tgpu.init>>;
  try {
    root = await tgpu.init();
  } catch {
    noWebGpuEl.hidden = false;
    return;
  }

  const surface = web.surface(root, canvas);
  const audio = new EstuaryAudio();

  const settings: SceneSettings = {
    tier: 'high',
    sunHour: 8.0,
    tideSpeed: 0.0045,
    mudSoftness: 1.0,
    waterDrag: 1.0,
    debugMode: 'final',
    gameMode: 'crossing',
    shadows: true,
    occlusion: true,
    taa: true,
    bloom: true,
    grassBlades: true,
  };

  const scene = await createEstuaryScene(
    root,
    surface,
    settings,
    () => audio.playBeaconChime(),
    (impulse) => audio.playImpact(impulse),
  );

  // Allow mouse drag/wheel to orbit camera, then resume chase after cooldown
  web.orbitControls(scene.view, canvas);
  canvas.addEventListener('pointerdown', () => {
    void audio.unlock();
    scene.notifyManualOrbit();
  });
  canvas.addEventListener('wheel', () => scene.notifyManualOrbit(), { passive: true });

  const camOrder: CameraMode[] = ['chase', 'wheel', 'scout'];

  const lab = createLabPane(settings, audio, {
    onSunChange: (h) => scene.applySun(h),
    onSettingsChange: () => scene.applySettings(),
    onReset: () => scene.resetRun(),
  });

  const hud = createHud(
    hudEl,
    () => {
      settings.gameMode = 'crossing';
      scene.game.mode = 'crossing';
      scene.resetRun();
    },
    () => {
      settings.gameMode = 'freeride';
      scene.game.continueExploring();
    },
  );

  const input = createInputController({
    onCycleCamera: () => {
      const idx = (camOrder.indexOf(scene.getCameraMode()) + 1) % camOrder.length;
      scene.setCameraMode(camOrder[idx]);
    },
    onFlipUpright: () => {
      scene.rover.flipUpright(scene.field);
    },
    onReset: () => scene.resetRun(),
    onToggleLab: () => lab.toggle(),
    onToggleHud: () => hud.toggle(),
    onUserInteract: () => {
      void audio.unlock();
    },
  });

  let paused = document.hidden;
  document.addEventListener('visibilitychange', () => {
    paused = document.hidden;
    audio.setPaused(paused);
  });

  let frameCount = 0;
  let fpsSmooth = 60;

  window.__estuary = {
    ready: true,
    frames: 0,
    fps: 60,
    roverPos: [scene.rover.x, scene.rover.y, scene.rover.z],
    tideY: scene.field.tideY,
    setCameraMode: (m) => scene.setCameraMode(m),
    readGrassCounts: () => scene.readGrassCounts(),
    patchSettings: (patch) => {
      Object.assign(settings, patch);
      scene.applySettings();
    },
    setSunHour: (h) => {
      settings.sunHour = h;
      scene.applySun(h);
    },
    teleportRover: (x, z, yaw = 0) => {
      const s = scene.field.sample(x, z, {
        bedY: 0, waterY: 0, waterDepth: 0, moisture: 0, rutDepth: 0, flowX: 0, flowZ: 0, onSlipway: false, grassDensity: 0,
      });
      scene.rover.x = x;
      scene.rover.y = s.bedY + 0.95;
      scene.rover.z = z;
      scene.rover.yaw = yaw;
      scene.rover.vx = 0;
      scene.rover.vy = 0;
      scene.rover.vz = 0;
      scene.view.goal.target[0] = x;
      scene.view.goal.target[1] = scene.rover.y + 1.2;
      scene.view.goal.target[2] = z;
      scene.view.goal.yaw = yaw + Math.PI + 0.25;
      scene.view.goal.pitch = 0.26;
      scene.view.goal.distance = 8.5;
      scene.view.jump();
    },
  };

  const loop = frames.create(root, (frame) => {
    if (paused) return;
    const rawFps = frame.dt > 0.0005 ? 1 / frame.dt : 60;
    fpsSmooth += (rawFps - fpsSmooth) * 0.08;

    const inp = input.poll();
    scene.record(frame, inp);
    audio.update(scene.rover.telemetry);
    hud.update(scene.rover, scene.game, scene.getCameraMode());
    lab.update(fpsSmooth, scene.rover.telemetry);

    frameCount++;
    if (window.__estuary) {
      window.__estuary.frames = frameCount;
      window.__estuary.fps = Math.round(fpsSmooth);
      window.__estuary.roverPos = [scene.rover.x, scene.rover.y, scene.rover.z];
      window.__estuary.tideY = scene.field.tideY;
    }
  });

  frames.animate(loop);
}

boot().catch((err) => {
  console.error(err);
});
