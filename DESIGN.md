---
name: Shipwreck Bay 6x6
description: Real-time WebGPU coastal driving and shallow-water terramechanics game.
colors:
  expedition-amber: "#f5b038"
  expedition-amber-hover: "#f7be55"
  expedition-amber-ink: "#1a1102"
  beacon-teal: "#2dd4bf"
  tidal-sky: "#38bdf8"
  flood-crimson: "#ef4444"
  slate-canvas: "#0b121a"
  slate-panel: "#0f1822"
  slate-scrim: "rgba(11, 18, 26, 0.62)"
  chalk-ink: "#f4f7fa"
  sea-mist-muted: "rgba(232, 240, 248, 0.72)"
  hairline-border: "rgba(255, 255, 255, 0.13)"
  hairline-strong: "rgba(255, 255, 255, 0.22)"
typography:
  display:
    fontFamily: "'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "42px"
    fontWeight: 700
    lineHeight: 0.94
    letterSpacing: "-0.03em"
  headline:
    fontFamily: "'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "20px"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.02em"
  body:
    fontFamily: "'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "14px"
    fontWeight: 500
    lineHeight: 1.5
    letterSpacing: "0em"
  label:
    fontFamily: "'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    fontSize: "12px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "0em"
rounded:
  keycap: "4px"
  button: "10px"
  panel: "12px"
  dialog: "14px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "8px"
  md: "12px"
  lg: "20px"
  xl: "24px"
components:
  hud-pill:
    backgroundColor: "{colors.slate-scrim}"
    textColor: "{colors.chalk-ink}"
    rounded: "{rounded.pill}"
    padding: "7px 12px"
  hud-pill-active:
    backgroundColor: "{colors.expedition-amber}"
    textColor: "{colors.expedition-amber-ink}"
    rounded: "{rounded.pill}"
    padding: "5px 10px"
  tide-card:
    backgroundColor: "{colors.slate-scrim}"
    textColor: "{colors.chalk-ink}"
    rounded: "{rounded.panel}"
    padding: "11px 14px"
    width: "176px"
  finish-card:
    backgroundColor: "{colors.slate-panel}"
    textColor: "{colors.chalk-ink}"
    rounded: "{rounded.dialog}"
    padding: "24px"
    width: "368px"
  button-primary:
    backgroundColor: "{colors.expedition-amber}"
    textColor: "{colors.expedition-amber-ink}"
    rounded: "{rounded.button}"
    padding: "11px 16px"
  button-primary-hover:
    backgroundColor: "{colors.expedition-amber-hover}"
  button-secondary:
    backgroundColor: "transparent"
    textColor: "{colors.chalk-ink}"
    rounded: "{rounded.button}"
    padding: "11px 16px"
---

# Design System: Shipwreck Bay 6x6

## Overview

**Creative North Star: "The Coastal Field Instrument"**

Shipwreck Bay 6x6 is a live WebGPU landscape first and an interface second. Every UI element sits lightly over sunlit turquoise water, golden sandbars, and moody coastal skies, receding into quiet, high-contrast marine instrumentation so the player reads terrain, tide, and traction directly from the world.

Surfaces use restrained dark translucent coastal slate paired with crisp tabular numbers and a single warm expedition-amber accent echoing the 6x6 rover. The system rejects heavy chrome, stacked eyebrows, decorative glow, and noisy borders.

**Key Characteristics:**
- The live 3D estuary always commands 100% of the viewport.
- Translucent dark slate instruments preserve contrast over bright sky, sand, and night water alike.
- Warm expedition amber marks active traction states and primary actions; emerald teal marks tagged beacons.
- Numeric telemetry uses `tabular-nums` inside a clean geometric sans rather than monospace prose.

## Colors

The palette anchors dark marine slate neutrals against warm expedition amber and coastal water accents so every control remains legible from noon glare to moonlit night.

### Primary
- **Expedition Amber** (`{colors.expedition-amber}`): Active drivetrain states (10 PSI aired-down, diff-lock), waypoint pointer, score total, and the primary finish-dialog action.
- **Expedition Amber Hover** (`{colors.expedition-amber-hover}`): Hover state for primary buttons.

### Secondary
- **Beacon Teal** (`{colors.beacon-teal}`): Tagged beacon dots and confirmation toasts.
- **Tidal Sky** (`{colors.tidal-sky}`): Tide progress bar fill, floating state pill, and keyboard focus rings.

### Tertiary
- **Flood Crimson** (`{colors.flood-crimson}`): Deep-water flooding warning pill only.

### Neutral
- **Slate Canvas** (`{colors.slate-canvas}`): Full-screen backdrop beneath the WebGPU canvas.
- **Slate Panel** (`{colors.slate-panel}`): Solid dialog surface for the crossing completion card and WebGPU notice.
- **Slate Scrim** (`{colors.slate-scrim}`): Translucent backdrop for corner HUD instruments.
- **Chalk Ink** (`{colors.chalk-ink}`): Primary text, speed numerals, and keycaps.
- **Sea Mist Muted** (`{colors.sea-mist-muted}`): Secondary labels, units, and distances.
- **Hairline Border / Strong** (`{colors.hairline-border}`, `{colors.hairline-strong}`): Single-pixel structural framing on dark surfaces.

**The Quiet Instrument Rule.** Expedition Amber is reserved for active vehicle states, the waypoint icon, and the single primary action on dialogs. At rest, HUD chrome stays neutral slate.

## Typography

**Display & Body Font:** Inter, with system sans-serif fallback (`system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`).

**Character:** Clean, neutral geometric sans-serif that stays razor-sharp at 12–14px over live 3D motion, paired with `font-variant-numeric: tabular-nums` so speed, distance, tide, and clock values never jitter horizontally.

### Hierarchy
- **Display** (`700`, `42px`, `0.94` line-height, `-0.03em` tracking): Live vehicle speed readout at bottom-left.
- **Headline** (`700`, `20px`, `1.2` line-height, `-0.02em` tracking): Crossing result heading (`Gold Crossing`, `Silver Crossing`, etc.) with no eyebrow above it.
- **Body** (`500`, `14px`, `1.5` line-height): Finish score rows, dialog actions, and fallback notice copy.
- **Label** (`600`, `12px`, `1.3` line-height): Waypoint name, tide title, status pills, and keycap hints.

**The No-Monospace-Costume Rule.** Use proportional sans with `tabular-nums` for telemetry; never switch prose or headings to monospace just to look technical.

## Layout

Four quiet corner anchors frame the open center of the 3D viewport with `20px` vertical and `22px` horizontal outer margins:
- **Top-left:** Waypoint pill (`Sandbar Spit 22 m`), 8 beacon indicator dots, and transient tag/flood pills.
- **Top-right:** Compact `176px` tide and elapsed-time card.
- **Bottom-left:** Speed readout paired with drivetrain pills (`32 PSI`, `Open Diff`, `Floating`).
- **Bottom-right:** Single-line keycap hint bar (`WASD`, `Shift`, `Space`, `C`, `R`, `Tab`), hidden below `780px` viewport width.
- **Center modal (on completion only):** Centered `368px` max-width completion card over a `10px` blurred scrim.

## Elevation & Depth

Surfaces declare elevation once through a single `1px` translucent hairline border (`{colors.hairline-border}` or `{colors.hairline-strong}`) combined with `backdrop-filter: blur(8px–10px)` over the live canvas. Floating HUD cards do not stack drop shadows on top of borders; only the bare speed numeral carries a soft legibility text shadow (`0 2px 10px rgba(7, 13, 20, 0.55)`).

**The Single-Boundary Rule.** Never combine a `1px` border with a wide drop shadow on HUD panels or dialogs.

## Shapes

- **Full pills (`999px`):** Small controls and readouts — waypoint pill, drivetrain status pills, keycap bar, beacon dots, and the `3px` tide progress hairline.
- **Panels & Dialogs (`12px` / `14px`):** Tide instrument card (`12px`) and crossing completion / WebGPU notice dialogs (`14px`).
- **Buttons & Keycaps (`10px` / `4px`):** Tactile dialog buttons (`10px`) and inline keyboard caps (`4px`).

## Components

### Waypoint Pill & Beacon Dots
- **Shape:** Full pill (`999px`) with inline SVG compass chevron (`14px`) and a horizontal row of `8px` beacon dots beneath.
- **States:** Untagged dots sit at muted translucent white; tagged dots fill with Beacon Teal and scale to `1.12`.

### Tide & Clock Card
- **Shape:** Rounded panel (`12px`), `176px` wide, `11px 14px` padding.
- **Content:** Tide height (`+0.05 m`), `3px` Tidal Sky progress bar, and mode + tabular clock row.

### Drivetrain Pills
- **Shape:** Full pills (`999px`), `5px 10px` padding.
- **States:** Neutral slate at rest (`32 PSI`, `Open Diff`); flips to solid Expedition Amber with dark ink when active (`10 PSI`, `Diff Locked`); Tidal Sky when floating.

### Crossing Complete Card
- **Shape:** Solid Slate Panel (`14px` radius), `24px` padding, `368px` max width.
- **Structure:** Result heading + right-aligned tabular score on one row, hairline-divided 3-row breakdown (`Beacons`, `Time`, `Beat the Tide`), and two stacked actions: primary **Continue Exploring** (Expedition Amber) and secondary **New Crossing** (ghost border with `R` keycap). `Escape` dismisses to Continue Exploring.

## Do's and Don'ts

### Do:
- **Do** keep every HUD element anchored to the four corners so the center of the estuary stays unobstructed.
- **Do** apply `font-variant-numeric: tabular-nums` to every live number (speed, distance, tide, timer, score).
- **Do** provide a `2px` Tidal Sky `focus-visible` outline (`2px` offset) on all interactive dialog buttons.

### Don't:
- **Don't** add eyebrows or kickers above headings on the HUD or completion card.
- **Don't** replace inline SVG icons with Unicode arrows or emoji.
- **Don't** use bright opaque white cards over the 3D scene; keep HUD surfaces dark coastal slate so they read cleanly in daylight and moonlit night alike.
