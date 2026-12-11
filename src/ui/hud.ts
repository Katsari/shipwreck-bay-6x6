import type { CameraMode } from '../gpu/scene.ts';
import type { EstuaryGame, RunScore } from '../sim/game.ts';
import type { AmphibiousRover } from '../sim/vehicle.ts';

function medalHeading(medal: RunScore['medal']): string {
  switch (medal) {
    case 'GOLD':
      return 'Gold Crossing';
    case 'SILVER':
      return 'Silver Crossing';
    case 'BRONZE':
      return 'Bronze Crossing';
    default:
      return 'Crossing Complete';
  }
}

export function createHud(
  container: HTMLElement,
  onRestart: () => void,
  onContinue: () => void,
) {
  container.innerHTML = `
    <div class="hud-nav" aria-live="polite">
      <div class="hud-waypoint">
        <svg class="hud-waypoint-icon" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
          <path d="M8 2.2L13.2 13.4L8 10.7L2.8 13.4Z" fill="currentColor" />
        </svg>
        <span class="hud-waypoint-name" id="hud-target">Sandbar Spit</span>
        <span class="hud-waypoint-dist" id="hud-dist">22 m</span>
      </div>
      <div class="hud-beacons" id="hud-beacons" aria-label="Channel beacons"></div>
      <div class="hud-toast" id="hud-toast" hidden></div>
      <div class="hud-warn" id="hud-warn" hidden>Taking on water</div>
    </div>

    <div class="hud-tide">
      <div class="tide-row">
        <span class="tide-title">Tide</span>
        <span class="tide-val" id="hud-tide-val">+0.05 m</span>
      </div>
      <div class="tide-track"><div class="tide-fill" id="hud-tide-fill"></div></div>
      <div class="tide-row tide-meta">
        <span id="hud-mode">Crossing</span>
        <span class="tide-clock" id="hud-timer">00:00</span>
      </div>
    </div>

    <div class="hud-drive">
      <div class="speed-readout">
        <span class="speed-num" id="hud-speed">0</span>
        <span class="speed-unit">km/h</span>
      </div>
      <div class="drive-pills">
        <span class="pill" id="hud-psi">32 PSI</span>
        <span class="pill" id="hud-diff">Open Diff</span>
        <span class="pill pill-water" id="hud-float" hidden>Floating</span>
        <span class="pill pill-active" id="hud-air" hidden>Airborne</span>
      </div>
    </div>

    <div class="hud-controls" id="hud-controls">
      <div class="controls-popover" id="hud-controls-pop" role="region" aria-label="Controls" hidden>
        <div class="controls-row"><kbd>WASD</kbd><span>Drive</span></div>
        <div class="controls-row"><kbd>Shift</kbd><span>Tire PSI</span></div>
        <div class="controls-row"><kbd>Space</kbd><span>Diff Lock</span></div>
        <div class="controls-row"><kbd>C</kbd><span>Camera (<em id="hud-cam">Chase</em>)</span></div>
        <div class="controls-row"><kbd>F</kbd><span>Flip Upright</span></div>
        <div class="controls-row"><kbd>R</kbd><span>Reset Run</span></div>
        <div class="controls-row"><kbd>H</kbd><span>Hide HUD</span></div>
        <div class="controls-row"><kbd>Tab</kbd><span>Lab Pane</span></div>
      </div>
      <button
        class="controls-toggle"
        id="hud-controls-btn"
        type="button"
        aria-expanded="false"
        aria-controls="hud-controls-pop"
      >
        <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
          <rect x="1.5" y="3.5" width="13" height="9" rx="2" />
          <path d="M4.5 6.5h1M7.5 6.5h1M10.5 6.5h1M5 9.5h6" stroke-linecap="round" />
        </svg>
        <span>Controls</span>
      </button>
    </div>

    <div class="finish-overlay" id="hud-finish" role="dialog" aria-modal="true" aria-labelledby="fin-title" hidden>
      <div class="finish-card">
        <div class="finish-head">
          <h2 id="fin-title">Gold Crossing</h2>
          <div class="finish-total"><span id="fin-score">920</span><small>/ 1000</small></div>
        </div>
        <div class="finish-rows" id="fin-rows"></div>
        <div class="finish-actions">
          <button class="btn-primary" id="fin-continue" type="button">Continue Exploring</button>
          <button class="btn-secondary" id="fin-retry" type="button">New Crossing <kbd>R</kbd></button>
        </div>
      </div>
    </div>
  `;

  const elTarget = container.querySelector('#hud-target') as HTMLElement;
  const elDist = container.querySelector('#hud-dist') as HTMLElement;
  const elBeaconsWrap = container.querySelector('#hud-beacons') as HTMLElement;
  let elBeaconDots: HTMLElement[] = [];
  const elToast = container.querySelector('#hud-toast') as HTMLElement;
  const elWarn = container.querySelector('#hud-warn') as HTMLElement;
  const elTideVal = container.querySelector('#hud-tide-val') as HTMLElement;
  const elTideFill = container.querySelector('#hud-tide-fill') as HTMLElement;
  const elMode = container.querySelector('#hud-mode') as HTMLElement;
  const elTimer = container.querySelector('#hud-timer') as HTMLElement;
  const elSpeed = container.querySelector('#hud-speed') as HTMLElement;
  const elPsi = container.querySelector('#hud-psi') as HTMLElement;
  const elDiff = container.querySelector('#hud-diff') as HTMLElement;
  const elFloat = container.querySelector('#hud-float') as HTMLElement;
  const elAir = container.querySelector('#hud-air') as HTMLElement;
  const elCam = container.querySelector('#hud-cam') as HTMLElement;
  const elControlsWrap = container.querySelector('#hud-controls') as HTMLElement;
  const elControlsBtn = container.querySelector('#hud-controls-btn') as HTMLButtonElement;
  const elControlsPop = container.querySelector('#hud-controls-pop') as HTMLElement;
  const elFinish = container.querySelector('#hud-finish') as HTMLElement;
  const elFinTitle = container.querySelector('#fin-title') as HTMLElement;
  const elFinScore = container.querySelector('#fin-score') as HTMLElement;
  const elFinRows = container.querySelector('#fin-rows') as HTMLElement;
  const elContinue = container.querySelector('#fin-continue') as HTMLButtonElement;
  const elRetry = container.querySelector('#fin-retry') as HTMLButtonElement;

  let shownFinish = false;
  let hudHidden = false;
  let controlsOpen = false;

  const setControlsOpen = (open: boolean) => {
    controlsOpen = open;
    elControlsPop.hidden = !open;
    elControlsBtn.setAttribute('aria-expanded', String(open));
    elControlsBtn.classList.toggle('is-open', open);
  };

  elControlsBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    setControlsOpen(!controlsOpen);
  });

  window.addEventListener('pointerdown', (ev) => {
    if (controlsOpen && !elControlsWrap.contains(ev.target as Node)) {
      setControlsOpen(false);
    }
  });

  const dismissToContinue = () => {
    shownFinish = false;
    elFinish.hidden = true;
    onContinue();
  };

  elContinue.addEventListener('click', dismissToContinue);
  elRetry.addEventListener('click', () => {
    shownFinish = false;
    elFinish.hidden = true;
    onRestart();
  });

  window.addEventListener('keydown', (ev) => {
    if (shownFinish && ev.key === 'Escape') {
      ev.preventDefault();
      dismissToContinue();
    } else if (controlsOpen && ev.key === 'Escape') {
      ev.preventDefault();
      setControlsOpen(false);
    } else if (!ev.repeat && ev.key === '?') {
      setControlsOpen(!controlsOpen);
    }
  });

  return {
    toggle() {
      hudHidden = !hudHidden;
      if (hudHidden && controlsOpen) setControlsOpen(false);
      container.classList.toggle('hud-hidden', hudHidden);
      container.setAttribute('aria-hidden', String(hudHidden));
    },

    update(rover: AmphibiousRover, game: EstuaryGame, camMode: CameraMode) {
      if (game.mode === 'freeride') {
        elTarget.textContent = 'Freeride';
        elDist.textContent = '';
      } else {
        const target = game.getNextTarget(rover.x, rover.z);
        elTarget.textContent = target.label;
        elDist.textContent = `${Math.round(target.dist)} m`;
      }

      if (elBeaconDots.length !== game.field.beacons.length) {
        elBeaconsWrap.innerHTML = game.field.beacons.map(() => '<span class="beacon-dot"></span>').join('');
        elBeaconDots = Array.from(elBeaconsWrap.querySelectorAll('.beacon-dot')) as HTMLElement[];
      }
      for (let i = 0; i < elBeaconDots.length; i++) {
        elBeaconDots[i].classList.toggle('tagged', Boolean(game.taggedBeacons[i]));
      }

      if (game.lastTagFlash > 0) {
        elToast.hidden = false;
        elToast.textContent = `${game.lastTaggedName} tagged`;
      } else {
        elToast.hidden = true;
      }

      elTideVal.textContent = `+${game.field.tideY.toFixed(2)} m`;
      elTideFill.style.width = `${Math.round(game.tideFraction * 100)}%`;
      elMode.textContent = game.mode === 'freeride' ? 'Freeride' : 'Crossing';

      const mins = Math.floor(game.elapsedSec / 60);
      const secs = Math.floor(game.elapsedSec % 60);
      elTimer.textContent = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;

      elSpeed.textContent = String(Math.round(rover.telemetry.speedKmh));
      elPsi.textContent = `${rover.tireMode.psi} PSI`;
      elPsi.classList.toggle('pill-active', rover.tireMode.psi < 20);

      elDiff.textContent = rover.diffLock ? 'Diff Locked' : 'Open Diff';
      elDiff.classList.toggle('pill-active', rover.diffLock);

      if (rover.telemetry.sinking) {
        elWarn.hidden = false;
        elWarn.textContent = `Taking on water · ${Math.round(rover.telemetry.floodLevel * 100)}%`;
      } else if (rover.telemetry.overturned) {
        elWarn.hidden = false;
        elWarn.textContent = 'Overturned · Press F to right';
      } else {
        elWarn.hidden = true;
      }

      elFloat.hidden = !rover.telemetry.floating;
      elAir.hidden = !rover.telemetry.airborne;
      elCam.textContent = `${camMode[0].toUpperCase()}${camMode.slice(1)}`;

      if (game.finished && game.score && !shownFinish) {
        shownFinish = true;
        elFinish.hidden = false;
        elFinTitle.textContent = medalHeading(game.score.medal);
        elFinScore.textContent = String(game.score.total);
        elFinRows.innerHTML = `
          <div class="finish-row"><span>Beacons (${game.score.beaconsTagged}/${game.score.totalBeacons})</span><span>${game.score.beaconPoints}</span></div>
          <div class="finish-row"><span>Time (${game.score.elapsedSec.toFixed(1)}s)</span><span>${game.score.timePoints}</span></div>
          <div class="finish-row"><span>Beat the Tide</span><span>${game.score.tideBonus}</span></div>
        `;
        elContinue.focus();
      } else if (!game.finished && shownFinish) {
        shownFinish = false;
        elFinish.hidden = true;
      }
    },
  };
}
