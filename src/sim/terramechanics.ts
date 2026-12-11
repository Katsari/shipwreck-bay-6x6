/**
 * Terramechanics model for pneumatic balloon tires on coastal mud and sand.
 *
 * References:
 * - Bekker (1956), Wong (2022) Theory of Ground Vehicles: pressure-sinkage z = (p / (k_c/b + k_phi))^(1/n)
 * - Janosi & Hanamoto (1961): shear stress tau = (c + sigma * tan(phi)) * (1 - exp(-j / K))
 * - Bingham-plastic moisture softening for saturated intertidal mud.
 */

export interface SoilParams {
  /** Cohesive modulus k_c (kN/m^(n+1)). */
  kc: number;
  /** Frictional modulus k_phi (kN/m^(n+2)). */
  kphi: number;
  /** Sinkage exponent n. */
  n: number;
  /** Cohesion c (kPa). */
  cohesion: number;
  /** Internal friction angle phi (radians). */
  frictionRad: number;
  /** Shear deformation modulus K (m). */
  shearK: number;
  /** Viscosity / suction factor in saturated mud (0..1). */
  mudSoftness: number;
}

export interface TireMode {
  readonly label: 'FIRM' | 'AIRED-DOWN';
  readonly psi: number;
  /** Effective contact width b (m). */
  readonly width: number;
  /** Effective contact patch length l (m). */
  readonly length: number;
  /** Visual lateral bulge factor. */
  readonly visualWidthScale: number;
  /** Visual vertical squash factor. */
  readonly visualHeightScale: number;
  /** Rolling resistance on firm dry sand. */
  readonly rollingResistance: number;
  /** Top drivetrain speed cap (m/s). */
  readonly maxSpeed: number;
}

export const TIRE_FIRM: TireMode = {
  label: 'FIRM',
  psi: 32,
  width: 0.52,
  length: 0.42,
  visualWidthScale: 1.0,
  visualHeightScale: 1.0,
  rollingResistance: 0.035,
  maxSpeed: 18.5,
};

export const TIRE_AIRED_DOWN: TireMode = {
  label: 'AIRED-DOWN',
  psi: 10,
  width: 0.68,
  length: 0.72,
  visualWidthScale: 1.18,
  visualHeightScale: 0.91,
  rollingResistance: 0.065,
  maxSpeed: 10.5,
};

export interface WheelSoilResult {
  /** Equilibrium sinkage z (m). */
  sinkage: number;
  /** Max available traction force F_tractive (N). */
  maxTractionN: number;
  /** Compaction + bulldozing resistance force F_drag (N). */
  resistanceN: number;
  /** Effective lateral cornering stiffness factor (0..1). */
  lateralGrip: number;
}

/**
 * Interpolates soil properties from firm dry coastal sand (moisture=0)
 * to soft saturated intertidal mud (moisture=1).
 */
export function soilAtMoisture(moisture: number, mudSoftness = 1.0): SoilParams {
  const m = Math.max(0, Math.min(1, moisture));
  const soft = Math.max(0.2, Math.min(2.0, mudSoftness));
  // Dry sand: high k_phi, ~32 deg friction, low cohesion.
  // Saturated mud: low k_phi, ~10 deg friction, moderate cohesion, high sinkage.
  const mudFactor = m * m;
  return {
    kc: (12 + mudFactor * 16) / soft,
    kphi: (1100 * (1 - mudFactor * 0.88) + 65) / soft,
    n: 1.05 - mudFactor * 0.35,
    cohesion: 1.2 + mudFactor * 4.5,
    frictionRad: ((33 - mudFactor * 22) * Math.PI) / 180,
    shearK: 0.025 + mudFactor * 0.065,
    mudSoftness: soft,
  };
}

/**
 * Computes Bekker-Wong sinkage, Janosi-Hanamoto traction, and compaction + bulldozing drag
 * for one wheel carrying `normalLoadN` newtons at slip `slipRatio` (-1..1).
 */
export function solveWheelTerramechanics(
  normalLoadN: number,
  slipRatio: number,
  moisture: number,
  tire: TireMode,
  onSlipway: boolean,
  mudSoftness = 1.0,
): WheelSoilResult {
  if (normalLoadN <= 1) {
    return { sinkage: 0, maxTractionN: 0, resistanceN: 0, lateralGrip: 0 };
  }

  if (onSlipway) {
    return {
      sinkage: 0,
      maxTractionN: normalLoadN * 1.05,
      resistanceN: normalLoadN * 0.02,
      lateralGrip: 1.0,
    };
  }

  const soil = soilAtMoisture(moisture, mudSoftness);
  const contactArea = tire.width * tire.length;
  // Ground contact pressure in kPa
  const pressureKpa = (normalLoadN / 1000) / contactArea;
  const kEff = soil.kc / tire.width + soil.kphi;

  // Bekker-Wong static sinkage + slip-induced dynamic sinkage (scaled for large balloon tires)
  const staticSinkage = Math.pow(Math.max(0, pressureKpa / kEff), 1 / soil.n) * 0.65;
  const slipDig = Math.abs(slipRatio) * moisture * 0.08;
  const sinkage = Math.min(0.32, staticSinkage + slipDig);

  // Compaction + bulldozing resistance (realistic for oversized low-pressure balloon tires)
  const compactionN =
    tire.width * kEff * (Math.pow(sinkage, soil.n + 1) / (soil.n + 1)) * 280;
  const bulldozingN = tire.width * sinkage * sinkage * (650 + moisture * 1650);
  const rollingN = normalLoadN * tire.rollingResistance;
  const resistanceN = compactionN + bulldozingN + rollingN;

  // Janosi-Hanamoto shear traction: strong lug bite on sand, softer on wet mud
  const shearDisp = Math.max(0.055, Math.abs(slipRatio) * tire.length);
  const janosiFactor = 1 - Math.exp(-shearDisp / soil.shearK);
  const maxShearKpa = soil.cohesion + pressureKpa * Math.tan(soil.frictionRad);
  const lugBoost = 1.28; // aggressive off-road chevron tread bite
  const maxTractionN = Math.max(
    normalLoadN * (0.42 - moisture * 0.14),
    maxShearKpa * contactArea * 1000 * janosiFactor * lugBoost,
  );

  const lateralGrip = Math.max(0.32, 1.0 - moisture * 0.45);

  return { sinkage, maxTractionN, resistanceN, lateralGrip };
}
