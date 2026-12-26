import { Pane } from 'tweakpane';
import type { EstuaryAudio } from '../audio/estuary-audio.ts';
import type { SceneSettings } from '../gpu/scene.ts';
import type { VehicleTelemetry } from '../sim/vehicle.ts';

interface BindingHandle<T> {
  on(event: 'change', fn: (ev: { value: T }) => void): BindingHandle<T>;
}

interface ButtonHandle {
  on(event: 'click', fn: () => void): ButtonHandle;
}

interface PaneContainer {
  element: HTMLElement;
  addFolder(opts: { title: string }): PaneContainer;
  addBinding<O extends object, K extends keyof O>(
    obj: O,
    key: K,
    opts?: Record<string, unknown>,
  ): BindingHandle<O[K]>;
  addButton(opts: { title: string }): ButtonHandle;
  dispose(): void;
}

export interface LabCallbacks {
  onSunChange(hour: number): void;
  onSettingsChange(): void;
  onReset(): void;
}

export function createLabPane(
  settings: SceneSettings,
  audio: EstuaryAudio,
  callbacks: LabCallbacks,
) {
  const pane = new Pane({ title: 'Shipwreck Bay Lab (Tab)', expanded: true }) as unknown as PaneContainer;
  pane.element.style.position = 'fixed';
  pane.element.style.top = '16px';
  pane.element.style.right = '16px';
  pane.element.style.zIndex = '40';

  const metrics = {
    fps: 60,
    sinkageCm: 0,
    waterDepthM: 0,
  };

  let visible = false;
  pane.element.style.display = 'none';

  const simFolder = pane.addFolder({ title: 'Physics & Tide' });
  simFolder
    .addBinding(settings, 'gameMode', {
      label: 'Mode',
      options: { Crossing: 'crossing', Freeride: 'freeride' },
    })
    .on('change', () => callbacks.onSettingsChange());
  simFolder
    .addBinding(settings, 'tideSpeed', { label: 'Tide Rate', min: 0, max: 0.02, step: 0.0005 })
    .on('change', () => callbacks.onSettingsChange());
  simFolder
    .addBinding(settings, 'mudSoftness', { label: 'Mud Soft', min: 0.4, max: 1.8, step: 0.05 })
    .on('change', () => callbacks.onSettingsChange());
  simFolder
    .addBinding(settings, 'waterDrag', { label: 'Water Drag', min: 0.4, max: 2.0, step: 0.05 })
    .on('change', () => callbacks.onSettingsChange());

  const lookFolder = pane.addFolder({ title: 'Look & GPU Debug' });
  lookFolder
    .addBinding(settings, 'sunHour', { label: 'Sun Hour', min: 5.5, max: 20.5, step: 0.1 })
    .on('change', (ev) => callbacks.onSunChange(ev.value));
  lookFolder
    .addBinding(settings, 'debugMode', {
      label: 'Overlay',
      options: {
        Final: 'final',
        'Water Depth': 'water',
        'Flow Velocity': 'velocity',
        'Mud Ruts/Berms': 'mud',
        'Silt Plume': 'silt',
      },
    })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'shadows', { label: 'Sun Shadows' })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'occlusion', { label: 'GTAO' })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'taa', { label: 'TAA' })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'bloom', { label: 'Bloom' })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'grassBlades', { label: 'GPU Grass' })
    .on('change', () => callbacks.onSettingsChange());
  lookFolder
    .addBinding(settings, 'tier', { label: 'Quality', options: { High: 'high', Ultra: 'ultra' } })
    .on('change', () => callbacks.onSettingsChange());

  const audioFolder = pane.addFolder({ title: 'Procedural Audio' });
  audioFolder.addBinding(audio, 'volume', { label: 'Volume', min: 0, max: 1, step: 0.05 });
  audioFolder.addBinding(audio, 'muted', { label: 'Mute' });

  const monFolder = pane.addFolder({ title: 'Telemetry' });
  monFolder.addBinding(metrics, 'fps', { readonly: true, view: 'graph', min: 0, max: 120, label: 'FPS' });
  monFolder.addBinding(metrics, 'sinkageCm', { readonly: true, view: 'graph', min: 0, max: 45, label: 'Sink (cm)' });
  monFolder.addBinding(metrics, 'waterDepthM', { readonly: true, label: 'Depth (m)' });

  pane.addButton({ title: 'Reset Crossing (R)' }).on('click', () => callbacks.onReset());

  return {
    toggle() {
      visible = !visible;
      pane.element.style.display = visible ? 'block' : 'none';
    },
    update(fps: number, telemetry: VehicleTelemetry) {
      metrics.fps = Math.round(fps);
      metrics.sinkageCm = +(telemetry.maxSinkage * 100).toFixed(1);
      metrics.waterDepthM = +telemetry.waterDepth.toFixed(2);
    },
    destroy() {
      pane.dispose();
    },
  };
}
