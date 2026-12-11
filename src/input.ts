import type { VehicleInput } from './sim/vehicle.ts';

export interface InputCallbacks {
  onCycleCamera(): void;
  onFlipUpright(): void;
  onReset(): void;
  onToggleLab(): void;
  onToggleHud(): void;
  onUserInteract(): void;
}

export function createInputController(callbacks: InputCallbacks) {
  const keys = new Set<string>();
  let airedDown = false;
  let prevGamepadShift = false;
  let prevGamepadCam = false;

  const onKeyDown = (e: KeyboardEvent) => {
    callbacks.onUserInteract();
    if (e.code === 'Tab') {
      e.preventDefault();
      callbacks.onToggleLab();
      return;
    }
    if (e.repeat) return;
    keys.add(e.code);
    if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') {
      airedDown = !airedDown;
    } else if (e.code === 'KeyC') {
      callbacks.onCycleCamera();
    } else if (e.code === 'KeyF') {
      callbacks.onFlipUpright();
    } else if (e.code === 'KeyR') {
      callbacks.onReset();
    } else if (e.code === 'KeyH') {
      callbacks.onToggleHud();
    }
  };

  const onKeyUp = (e: KeyboardEvent) => {
    keys.delete(e.code);
  };

  const onBlur = () => {
    keys.clear();
  };

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);

  const state: VehicleInput = {
    throttle: 0,
    steer: 0,
    diffLock: false,
    airedDown: false,
  };

  return {
    poll(): VehicleInput {
      let throttle = 0;
      let steer = 0;
      if (keys.has('KeyW') || keys.has('ArrowUp')) throttle += 1;
      if (keys.has('KeyS') || keys.has('ArrowDown')) throttle -= 1;
      if (keys.has('KeyD') || keys.has('ArrowRight')) steer += 1;
      if (keys.has('KeyA') || keys.has('ArrowLeft')) steer -= 1;
      let diffLock = keys.has('Space');

      // Poll first connected gamepad if present
      const pads = navigator.getGamepads ? navigator.getGamepads() : [];
      const pad = pads[0];
      if (pad) {
        const rt = pad.buttons[7]?.value ?? 0;
        const lt = pad.buttons[6]?.value ?? 0;
        if (rt > 0.05 || lt > 0.05) throttle = rt - lt;
        const lx = pad.axes[0] ?? 0;
        if (Math.abs(lx) > 0.12) steer = lx;
        if (pad.buttons[0]?.pressed) diffLock = true;
        const lbPressed = Boolean(pad.buttons[4]?.pressed);
        if (lbPressed && !prevGamepadShift) airedDown = !airedDown;
        prevGamepadShift = lbPressed;
        const yPressed = Boolean(pad.buttons[3]?.pressed);
        if (yPressed && !prevGamepadCam) callbacks.onCycleCamera();
        prevGamepadCam = yPressed;
      }

      state.throttle = throttle;
      state.steer = steer;
      state.diffLock = diffLock;
      state.airedDown = airedDown;
      return state;
    },

    setAiredDown(v: boolean) {
      airedDown = v;
    },

    destroy() {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    },
  };
}
