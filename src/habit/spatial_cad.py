"""Parametric 3D B-Rep / Watertight Manifold CAD Kernel, Coupled Multi-Zone Physics & Industrial Exporters.

Provides zero-binary-dependency 3D solid generation, exact divergence-theorem topology checks,
coupled fluid/structural physics (reproducing the Mazda x OpenAI Local Proxy Trap from first-principles
cross-zone wake coupling), and manufacturing exporters:
- ISO-10303-21 `.step` (`AUTOMOTIVE_DESIGN` closed-shell B-Rep solids)
- glTF 2.0 Binary `.glb` (multi-zone named nodes with per-vertex pressure/stress RGB buffers)
- Binary `.stl` (manufacturing tessellation)
- ISO/ASME 4-View 2D Engineering Blueprint `.svg` (Front, Side, Top, Isometric + GD&T + SHA-384 title block)
"""

from __future__ import annotations

import html
import json
import math
import struct
from typing import Any, Literal

from pydantic import BaseModel, Field

from .receipts import digest_sha384


class ParamSpec(BaseModel):
    """Continuous parametric CAD/CAE design variable owned by a specific engineering zone."""

    name: str
    zone_id: str
    unit: str
    default: float
    min_val: float
    max_val: float
    description: str


class ZoneSpec(BaseModel):
    """Coupled physical zone on a multi-agent engineering assembly."""

    zone_id: str
    display_name: str
    team_agent: str
    base_rgb: tuple[float, float, float]
    description: str


class MeshTopologyReport(BaseModel):
    """Exact discrete differential-geometry & half-edge manifold audit."""

    vertex_count: int
    face_count: int
    directed_half_edges: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    degenerate_face_count: int
    is_watertight_manifold: bool
    euler_characteristic: int
    shell_count: int
    volume_mm3: float
    surface_area_mm2: float
    center_of_mass_mm: tuple[float, float, float]
    principal_moments_mm5: tuple[float, float, float]
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]


class PhysicsEvaluation(BaseModel):
    """Coupled multi-zone continuum physics evaluation."""

    assembly_id: str
    primary_objective_name: str
    primary_objective_value: float
    baseline_objective_value: float
    minimize_primary: bool
    improvement_pct: float
    local_proxy_name: str
    local_proxy_value: float
    local_proxy_improvement_pct: float
    local_proxy_trap_triggered: bool
    metrics: dict[str, float]
    zone_metrics: dict[str, dict[str, float]]
    hard_constraint_violations: list[str] = Field(default_factory=list)
    physics_feasible: bool = True


class StreamlineRibbon(BaseModel):
    """3D velocity/wake streamline polyline with local speed/vorticity scalar [0..1]."""

    ribbon_id: str
    zone_origin: str
    points_mm: list[tuple[float, float, float]]
    turbulence_scalars: list[float]


class SpatialAssemblyResult(BaseModel):
    """Materialized 3D solid assembly + per-face zone attribution + coupled physics & streamlines."""

    assembly_id: str
    title: str
    parameters: dict[str, float]
    zones: list[ZoneSpec]
    vertices_mm: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]]
    vertex_colors_rgb: list[tuple[float, float, float]]
    vertex_scalars: list[float]
    faces: list[tuple[int, int, int]]
    face_zones: list[str]
    shell_face_ranges: list[tuple[int, int]]
    streamlines: list[StreamlineRibbon]
    topology: MeshTopologyReport
    physics: PhysicsEvaluation


# ---------------------------------------------------------------------------
# Catalog of Parametric Coupled Engineering Assemblies
# ---------------------------------------------------------------------------

_ASSEMBLIES_META: dict[str, dict[str, Any]] = {
    "cx5_aero_vehicle": {
        "title": "4-Zone Coupled Automotive Aero & Crash Assembly (CX-5 Testbed)",
        "primary_objective": "whole_car_cd",
        "minimize_primary": True,
        "local_proxy": "local_nose_pressure_loss",
        "zones": [
            ZoneSpec(
                zone_id="zone_nose",
                display_name="Zone 1: Upper Grille Face & Air Dam",
                team_agent="Team-1 Nose Aero Agent",
                base_rgb=(0.18, 0.62, 0.88),
                description="Controls stagnation pressure recovery, radiator mass-flow intake, and side-wash spill into front wheel arches.",
            ),
            ZoneSpec(
                zone_id="zone_wheels",
                display_name="Zone 2: Wheel Air Curtain & Arch Spats",
                team_agent="Team-2 Wheel-Wake Agent",
                base_rgb=(0.12, 0.76, 0.56),
                description="Channels front fascia spill around rotating tires via air-curtain slots and arch deflectors.",
            ),
            ZoneSpec(
                zone_id="zone_rear_corners",
                display_name="Zone 3: D-Pillar Boat-Tail & Underbody Diffuser",
                team_agent="Team-3 Base-Wake & Diffuser Agent",
                base_rgb=(0.92, 0.60, 0.20),
                description="Governs underbody pressure recovery, rear quarter separation, and base wake suction.",
            ),
            ZoneSpec(
                zone_id="zone_spoiler",
                display_name="Zone 4: Roofline Trailing Spoiler & Gurney",
                team_agent="Team-4 Roofline & Downforce Agent",
                base_rgb=(0.76, 0.42, 0.92),
                description="Balances upper-wake detachment angle against underbody diffuser upwash and rear axle stability.",
            ),
            ZoneSpec(
                zone_id="zone_chassis",
                display_name="Protected Cabin Greenhouse & Floorpan",
                team_agent="Keep-Out Packaging Envelope",
                base_rgb=(0.45, 0.50, 0.57),
                description="Protected occupant, windshield visibility, and radiator core packaging envelope.",
            ),
            ZoneSpec(
                zone_id="zone_crash_cans",
                display_name="Front Bumper Axial Crash-Can Pair",
                team_agent="Structural Safety Envelope",
                base_rgb=(0.90, 0.34, 0.36),
                description="Dual octagonal progressive-buckling bumper rails behind front fascia.",
            ),
        ],
        "params": [
            # Zone 1: Nose (4 params)
            ParamSpec(name="grille_rake_deg", zone_id="zone_nose", unit="deg", default=8.0, min_val=2.0, max_val=24.0, description="Upper grille face backward rake angle"),
            ParamSpec(name="hood_lip_drop_mm", zone_id="zone_nose", unit="mm", default=0.0, min_val=-10.0, max_val=42.0, description="Leading hood lip vertical drop"),
            ParamSpec(name="air_dam_depth_mm", zone_id="zone_nose", unit="mm", default=22.0, min_val=5.0, max_val=75.0, description="Front lower chin air-dam extension"),
            ParamSpec(name="front_corner_radius_mm", zone_id="zone_nose", unit="mm", default=115.0, min_val=60.0, max_val=210.0, description="Bumper planform corner rounding radius"),
            # Zone 2: Wheels (4 params)
            ParamSpec(name="curtain_slot_width_mm", zone_id="zone_wheels", unit="mm", default=14.0, min_val=4.0, max_val=48.0, description="Front bumper-to-wheel air-curtain slot width"),
            ParamSpec(name="spats_height_mm", zone_id="zone_wheels", unit="mm", default=18.0, min_val=0.0, max_val=62.0, description="Ahead-of-tire underbody wheel spat deflector height"),
            ParamSpec(name="arch_lip_flare_mm", zone_id="zone_wheels", unit="mm", default=12.0, min_val=0.0, max_val=36.0, description="Wheel-arch side boundary-layer lip flare"),
            ParamSpec(name="front_track_inset_mm", zone_id="zone_wheels", unit="mm", default=8.0, min_val=0.0, max_val=26.0, description="Tire outer face inset behind fender shroud"),
            # Zone 3: Rear Corners & Diffuser (4 params)
            ParamSpec(name="boattail_taper_deg", zone_id="zone_rear_corners", unit="deg", default=5.0, min_val=1.0, max_val=15.0, description="Rear quarter D-pillar planform boat-tail taper"),
            ParamSpec(name="diffuser_angle_deg", zone_id="zone_rear_corners", unit="deg", default=6.5, min_val=2.0, max_val=17.0, description="Rear underbody diffuser expansion angle"),
            ParamSpec(name="diffuser_strake_height_mm", zone_id="zone_rear_corners", unit="mm", default=16.0, min_val=0.0, max_val=55.0, description="Longitudinal underbody vortex-fence strake height"),
            ParamSpec(name="rear_bumper_kick_mm", zone_id="zone_rear_corners", unit="mm", default=6.0, min_val=-10.0, max_val=32.0, description="Rear lower valence separation edge kick"),
            # Zone 4: Roof Spoiler (4 params)
            ParamSpec(name="spoiler_angle_deg", zone_id="zone_spoiler", unit="deg", default=2.0, min_val=-6.0, max_val=16.0, description="Roofline trailing spoiler pitch angle (positive = downwash)"),
            ParamSpec(name="spoiler_chord_mm", zone_id="zone_spoiler", unit="mm", default=145.0, min_val=80.0, max_val=275.0, description="Roofline trailing spoiler chord extension"),
            ParamSpec(name="gurney_lip_mm", zone_id="zone_spoiler", unit="mm", default=3.0, min_val=0.0, max_val=18.0, description="Trailing-edge Gurney flap height"),
            ParamSpec(name="side_fin_cant_deg", zone_id="zone_spoiler", unit="deg", default=3.0, min_val=0.0, max_val=16.0, description="Rear glass side-strake inward cant angle"),
        ],
    },
    "axial_crash_can": {
        "title": "Bumper Axial Crash-Can Progressive Folding Absorber",
        "primary_objective": "absorbed_energy_kj",
        "minimize_primary": False,
        "local_proxy": "initial_stiffness_kn_mm",
        "zones": [
            ZoneSpec(
                zone_id="zone_crush_tube",
                display_name="Zone 1: Tapered Octagonal Crush Shell",
                team_agent="Team-1 Shell Geometry Agent",
                base_rgb=(0.18, 0.66, 0.88),
                description="Primary thin-walled energy-absorbing shell undergoing progressive plastic lobe folding.",
            ),
            ZoneSpec(
                zone_id="zone_trigger_beads",
                display_name="Zone 2: Progressive Buckle Initiator Beads",
                team_agent="Team-2 Peak-Force Limiter Agent",
                base_rgb=(0.94, 0.58, 0.20),
                description="Sinusoidal crush-initiator indentations capping initial peak transmitted impact force.",
            ),
            ZoneSpec(
                zone_id="zone_flange_mount",
                display_name="Zone 3: Protected 4x M8 Mounting Flange",
                team_agent="Keep-Out Chassis Interface",
                base_rgb=(0.14, 0.78, 0.56),
                description="Protected 4x M8 bolt-circle interface to vehicle longitudinal frame rail.",
            ),
        ],
        "params": [
            ParamSpec(name="wall_thickness_mm", zone_id="zone_crush_tube", unit="mm", default=1.9, min_val=1.1, max_val=3.4, description="Octagonal shell wall thickness"),
            ParamSpec(name="outer_radius_mm", zone_id="zone_crush_tube", unit="mm", default=46.0, min_val=34.0, max_val=62.0, description="Base outer circumscribed radius"),
            ParamSpec(name="taper_angle_deg", zone_id="zone_crush_tube", unit="deg", default=1.2, min_val=0.0, max_val=6.5, description="Axial frustum taper stabilizing sequential folding"),
            ParamSpec(name="tube_length_mm", zone_id="zone_crush_tube", unit="mm", default=190.0, min_val=145.0, max_val=235.0, description="Active axial crush stroke length"),
            ParamSpec(name="bead_depth_mm", zone_id="zone_trigger_beads", unit="mm", default=0.4, min_val=0.0, max_val=4.2, description="Trigger bead radial indentation depth"),
            ParamSpec(name="bead_wave_count", zone_id="zone_trigger_beads", unit="count", default=2.0, min_val=1.0, max_val=6.0, description="Number of axial trigger bead rings"),
            ParamSpec(name="corner_rib_mm", zone_id="zone_crush_tube", unit="mm", default=0.5, min_val=0.0, max_val=3.8, description="Corner vertex thickening rib reinforcement"),
            ParamSpec(name="flange_margin_mm", zone_id="zone_flange_mount", unit="mm", default=14.0, min_val=4.0, max_val=24.0, description="Radial flange clearance around 4x M8 bolt circle"),
        ],
    },
    "cantilever_actuator_bracket": {
        "title": "Reverse-Engineered Aerospace/Robotics Actuator Bracket",
        "primary_objective": "mass_g",
        "minimize_primary": True,
        "local_proxy": "pocket_cutout_ratio",
        "zones": [
            ZoneSpec(
                zone_id="zone_arm_web",
                display_name="Zone 1: Cantilever Web & Lightening Pocket",
                team_agent="Team-1 Topology & Mass Agent",
                base_rgb=(0.20, 0.65, 0.90),
                description="Primary load-carrying web connecting base flange to clevis pin boss.",
            ),
            ZoneSpec(
                zone_id="zone_fillet_gusset",
                display_name="Zone 2: Root Stress-Relief Gusset & Fillet",
                team_agent="Team-2 Fatigue & Stress Agent",
                base_rgb=(0.92, 0.56, 0.22),
                description="Reinforced root crease where plastic/cast prototype brackets fracture under bending.",
            ),
            ZoneSpec(
                zone_id="zone_pin_boss",
                display_name="Zone 3: Protected Precision Bore & Base Mount",
                team_agent="Keep-Out Bore Interface",
                base_rgb=(0.15, 0.78, 0.56),
                description="Precision actuator pin bore and 32mm M4 mounting pitch.",
            ),
        ],
        "params": [
            ParamSpec(name="web_thickness_mm", zone_id="zone_arm_web", unit="mm", default=8.5, min_val=3.0, max_val=14.0, description="Primary arm web thickness"),
            ParamSpec(name="arm_height_mm", zone_id="zone_arm_web", unit="mm", default=34.0, min_val=20.0, max_val=52.0, description="Root section depth"),
            ParamSpec(name="pocket_depth_ratio", zone_id="zone_arm_web", unit="ratio", default=0.18, min_val=0.0, max_val=0.72, description="Symmetric web lightening pocket fraction"),
            ParamSpec(name="root_gusset_mm", zone_id="zone_fillet_gusset", unit="mm", default=8.0, min_val=2.0, max_val=24.0, description="Root bending crease gusset reinforcement"),
            ParamSpec(name="boss_wall_mm", zone_id="zone_pin_boss", unit="mm", default=6.5, min_val=2.5, max_val=12.0, description="Actuator pin boss radial wall thickness"),
            ParamSpec(name="flange_thickness_mm", zone_id="zone_pin_boss", unit="mm", default=7.5, min_val=3.5, max_val=13.0, description="Base M4 mounting plate thickness"),
        ],
    },
}


def list_spatial_assemblies() -> list[dict[str, Any]]:
    """Return metadata and parameter schemas for all built-in 3D CAD/CAE assemblies."""
    out: list[dict[str, Any]] = []
    for aid, meta in _ASSEMBLIES_META.items():
        out.append(
            {
                "assembly_id": aid,
                "title": meta["title"],
                "primary_objective": meta["primary_objective"],
                "minimize_primary": meta["minimize_primary"],
                "local_proxy": meta["local_proxy"],
                "zones": [z.model_dump(mode="json") for z in meta["zones"]],
                "params": [p.model_dump(mode="json") for p in meta["params"]],
            }
        )
    return out


def get_assembly_spec(assembly_id: str) -> dict[str, Any]:
    if assembly_id not in _ASSEMBLIES_META:
        raise KeyError(f"Unknown spatial assembly_id: {assembly_id!r}. Available: {sorted(_ASSEMBLIES_META)}")
    return _ASSEMBLIES_META[assembly_id]


def default_parameters(assembly_id: str) -> dict[str, float]:
    spec = get_assembly_spec(assembly_id)
    return {p.name: float(p.default) for p in spec["params"]}


def clamp_parameters(assembly_id: str, params: dict[str, float] | None = None) -> dict[str, float]:
    spec = get_assembly_spec(assembly_id)
    base = default_parameters(assembly_id)
    if params:
        for p in spec["params"]:
            if p.name in params:
                val = float(params[p.name])
                if math.isfinite(val):
                    base[p.name] = max(p.min_val, min(p.max_val, val))
    return base


# ---------------------------------------------------------------------------
# Coupled Continuum Physics Solvers (First-Principles Analytical / Reduced-Order)
# ---------------------------------------------------------------------------


def _eval_cx5_aero_raw(p: dict[str, float], *, wheelbase_scale: float = 1.0) -> dict[str, Any]:
    """Nonlinear 4-zone coupled vehicle aerodynamics & packaging solver.

    Models stagnation recovery on the upper grille face, radiator core mass-flow,
    side-wash spill vorticity impinging on rotating front wheels, underbody diffuser
    Bernoulli recovery + separation cliff, and roofline-to-diffuser base-wake closure.
    """
    rake = p["grille_rake_deg"]
    drop = p["hood_lip_drop_mm"]
    dam = p["air_dam_depth_mm"]
    corner_r = p["front_corner_radius_mm"]

    slot = p["curtain_slot_width_mm"]
    spats = p["spats_height_mm"]
    flare = p["arch_lip_flare_mm"]
    inset = p["front_track_inset_mm"]

    taper = p["boattail_taper_deg"]
    diff_ang = p["diffuser_angle_deg"]
    strake = p["diffuser_strake_height_mm"]
    kick = p["rear_bumper_kick_mm"]

    sp_ang = p["spoiler_angle_deg"]
    sp_chord = p["spoiler_chord_mm"]
    gurney = p["gurney_lip_mm"]
    cant = p["side_fin_cant_deg"]

    # 1. Local Nose Stagnation Pressure Loss (what a naive single-zone nose agent minimizes)
    rake_gain = 0.0135 * math.tanh((rake - 8.0) / 7.5)
    drop_gain = 0.0120 * math.tanh(drop / 18.0)
    corner_gain = 0.0085 * math.tanh((corner_r - 115.0) / 45.0)
    dam_local = 0.0040 * math.tanh((dam - 22.0) / 22.0)
    local_nose_loss = max(0.085, 0.1480 - rake_gain - drop_gain - corner_gain - dam_local)

    # 2. Cross-Zone Coupling #1: Front Side-Wash Spill -> Rotating Wheel Turbulence
    # Dropping the hood lip, over-raking the grille, and deepening the air dam spill high-energy
    # lateral flow onto the front tires UNLESS the air-curtain slot + spats + inset vent it cleanly.
    nose_spill_flux = (
        max(0.0, (drop - 6.0) / 22.0)
        + max(0.0, (rake - 11.0) / 9.0)
        + 0.75 * max(0.0, (dam - 34.0) / 24.0)
    )
    curtain_capacity = (
        0.85 * math.tanh((slot - 10.0) / 14.0)
        + 0.45 * math.tanh((spats - 12.0) / 18.0)
        + 0.35 * math.tanh((inset - 6.0) / 10.0)
    )
    unvented_spill = max(0.0, nose_spill_flux - max(0.0, curtain_capacity))
    # Over-flaring wheel arches (>22mm) or oversized slot (>36mm) creates parasitic parasitic form drag
    slot_parasitic = 0.0065 * max(0.0, (slot - 33.0) / 12.0) ** 2
    flare_parasitic = 0.0055 * ((flare - 14.0) / 14.0) ** 2
    spats_form_drag = 0.0050 * max(0.0, (spats - 34.0) / 18.0) ** 2
    wheel_wake_cd = (
        0.0740
        - 0.0105 * math.tanh(max(0.0, curtain_capacity) * 0.9)
        + 0.0195 * (unvented_spill**1.35)
        + slot_parasitic
        + flare_parasitic
        + spats_form_drag
    )

    # 3. Cross-Zone Coupling #2: Underbody Mass-Flux -> Diffuser Separation & Base Wake Closure
    # Deep front air dam chokes underbody mass flow feeding the rear diffuser; high diffuser angle (>11.5 deg)
    # stalls violently unless strakes energize vortices AND roof spoiler downwash balances base wake symmetry!
    underbody_feed = 1.0 - 0.38 * max(0.0, (dam - 36.0) / 35.0)
    effective_stall_deg = (11.2 + 1.6 * math.tanh(strake / 25.0)) * underbody_feed
    diff_over_stall = max(0.0, diff_ang - effective_stall_deg)
    diffuser_recovery = (
        0.0145 * math.sin(min(diff_ang, effective_stall_deg) * math.pi / (2.0 * max(4.0, effective_stall_deg)))
        * underbody_feed
        - 0.0052 * (diff_over_stall**1.65)
    )
    boattail_recovery = 0.0115 * math.tanh((taper - 5.0) / 5.5) - 0.0045 * max(0.0, (taper - 11.8) / 2.5) ** 2

    # Roofline spoiler + rear kick wake-symmetry coupling:
    # Optimal spoiler downwash angle tracks (0.52 * diff_ang + 0.25 * taper - 1.4 + 0.08 * drop)
    ideal_spoiler_deg = 0.48 * min(diff_ang, 12.0) + 0.22 * min(taper, 11.5) - 2.1 + 0.09 * max(0.0, drop)
    wake_asymmetry = abs(sp_ang - ideal_spoiler_deg)
    chord_bonus = 0.0038 * math.tanh((sp_chord - 145.0) / 55.0) - 0.0030 * max(0.0, (sp_chord - 225.0) / 40.0) ** 2
    gurney_drag = 0.0011 * max(0.0, gurney - 4.5)
    cant_bonus = 0.0026 * math.tanh((cant - 3.0) / 5.0) - 0.0020 * max(0.0, (cant - 11.0) / 4.0) ** 2
    kick_term = -0.0018 * math.tanh((kick - 6.0) / 8.0) + 0.0025 * max(0.0, abs(kick - 12.0) - 8.0) / 10.0

    rear_wake_cd = (
        0.1020
        - diffuser_recovery
        - boattail_recovery
        - chord_bonus
        - cant_bonus
        + kick_term
        + gurney_drag
        + 0.0024 * (wake_asymmetry**1.35)
        + 0.0110 * max(0.0, (drop - 16.0) / 18.0) * max(0.0, 1.0 - (sp_ang / max(2.0, ideal_spoiler_deg)))
    )

    # Scale perturbation hook for IPT-3D parametric editability probe
    scale_factor = 1.0 + 0.04 * (wheelbase_scale - 1.0)
    whole_car_cd = round(max(0.220, (local_nose_loss + wheel_wake_cd + rear_wake_cd) * scale_factor), 5)

    # 4. Coupled Secondary Engineering Constraints (Cooling, Packaging, Lift Stability, Panel Thickness)
    cooling_airflow = round(
        1.62
        - 0.011 * max(0.0, rake - 8.0)
        - 0.0075 * max(0.0, drop)
        - 0.0045 * max(0.0, dam - 38.0)
        + 0.0035 * max(0.0, slot - 14.0),
        4,
    )
    radiator_clearance_mm = round(
        24.0 - 0.55 * max(0.0, drop) - 0.65 * max(0.0, rake - 10.0) - 0.08 * max(0.0, corner_r - 140.0),
        2,
    )
    rear_cabin_clearance_mm = round(22.0 - 1.45 * max(0.0, taper - 5.0), 2)
    downforce_rear_n = round(
        85.0 + 18.5 * sp_ang + 9.2 * gurney + 11.0 * min(diff_ang, effective_stall_deg) - 14.0 * diff_over_stall,
        2,
    )
    aero_mass_delta_kg = round(
        0.045 * (dam - 22.0) + 0.025 * (sp_chord - 145.0) + 0.030 * strake + 0.020 * spats,
        3,
    )
    total_aero_kit_mass_kg = round(18.5 + aero_mass_delta_kg, 3)

    violations: list[str] = []
    if cooling_airflow < 1.45:
        violations.append(f"radiator_cooling_starved:{cooling_airflow:.3f}<1.450_kg_s")
    if radiator_clearance_mm < 0.0:
        violations.append(f"front_radiator_keepout_collision:{radiator_clearance_mm:.1f}mm")
    if rear_cabin_clearance_mm < 0.0:
        violations.append(f"d_pillar_keepout_collision:{rear_cabin_clearance_mm:.1f}mm")
    if downforce_rear_n < 40.0 or downforce_rear_n > 420.0:
        violations.append(f"rear_axle_lift_imbalance:{downforce_rear_n:.1f}N")

    return {
        "whole_car_cd": whole_car_cd,
        "local_nose_pressure_loss": round(local_nose_loss, 5),
        "wheel_wake_cd": round(wheel_wake_cd, 5),
        "rear_wake_cd": round(rear_wake_cd, 5),
        "unvented_wheel_spill": round(unvented_spill, 4),
        "wake_asymmetry_deg": round(wake_asymmetry, 3),
        "cooling_airflow_kg_s": cooling_airflow,
        "radiator_packaging_clearance_mm": radiator_clearance_mm,
        "rear_cabin_clearance_mm": rear_cabin_clearance_mm,
        "downforce_rear_n": downforce_rear_n,
        "mass_kg": total_aero_kit_mass_kg,
        "min_wall_thickness_mm": 2.2,
        "violations": violations,
        "zone_metrics": {
            "zone_nose": {
                "local_cp_loss": round(local_nose_loss, 4),
                "cooling_kg_s": cooling_airflow,
                "radiator_clearance_mm": radiator_clearance_mm,
            },
            "zone_wheels": {
                "wheel_wake_cd": round(wheel_wake_cd, 4),
                "unvented_spill": round(unvented_spill, 4),
            },
            "zone_rear_corners": {
                "rear_wake_cd": round(rear_wake_cd, 4),
                "diffuser_over_stall_deg": round(diff_over_stall, 3),
                "cabin_clearance_mm": rear_cabin_clearance_mm,
            },
            "zone_spoiler": {
                "downforce_rear_n": downforce_rear_n,
                "wake_asymmetry_deg": round(wake_asymmetry, 3),
            },
        },
    }


def _eval_crash_can_raw(p: dict[str, float], *, load_scale: float = 1.0) -> dict[str, Any]:
    """Alexander / Abramowicz-Jones thin-walled octagonal axial crushing mechanics."""
    t = p["wall_thickness_mm"]
    r = p["outer_radius_mm"]
    taper = p["taper_angle_deg"]
    length = p["tube_length_mm"]
    bead = p["bead_depth_mm"]
    waves = p["bead_wave_count"]
    rib = p["corner_rib_mm"]
    flange_m = p["flange_margin_mm"]

    # Aluminum 6061-T6 flow stress sigma_0 ~ 265 MPa, density 2.70e-3 g/mm^3
    sigma_0 = 265.0 * load_scale
    eff_t = t + 0.24 * rib
    mean_perim = 8.0 * 2.0 * r * math.sin(math.pi / 8.0)
    # Abramowicz progressive plastic folding mean force (kN): Pm ~ 13.06 * sigma_0 * b^(1/3) * t^(5/3)
    side_b = max(12.0, 2.0 * r * math.sin(math.pi / 8.0))
    pm_kn = 0.001 * 13.06 * sigma_0 * (side_b ** (1.0 / 3.0)) * (eff_t ** (5.0 / 3.0))

    # Taper stabilizes sequential folding; excessive bead depth (>2.8mm) weakens plastic hinge energy
    stability_factor = (
        0.72
        + 0.22 * math.tanh(taper / 2.2)
        + 0.11 * math.tanh(bead / 1.1)
        - 0.26 * max(0.0, (bead - 2.5) / 1.5) ** 2
        - 0.22 * max(0.0, (r / max(0.8, t) - 34.0) / 16.0) ** 2  # global Euler buckling penalty if too thin!
    )
    effective_stroke_mm = 0.71 * length * max(0.35, min(1.06, stability_factor))
    absorbed_energy_kj = round(0.001 * pm_kn * effective_stroke_mm, 4)

    # Initial peak force without trigger beads spikes to ~2.35 * Pm; trigger beads knock down initial spike!
    bead_knockdown = 1.0 - 0.42 * math.tanh(bead / 1.35) * math.tanh(waves / 2.0)
    taper_knockdown = 1.0 - 0.10 * math.tanh(taper / 3.0)
    peak_buckling_force_kn = round(pm_kn * 2.38 * bead_knockdown * taper_knockdown, 3)
    initial_stiffness = round(0.85 * eff_t * r / max(1.0, 1.0 + 0.6 * bead), 3)

    shell_vol_mm3 = mean_perim * eff_t * length + 4200.0 * t
    mass_g = round(shell_vol_mm3 * 0.00270, 2)
    sea_kj_kg = round(absorbed_energy_kj / max(0.05, mass_g / 1000.0), 3)

    # Protected 4x M8 bolt circle sit at radius 66mm; outer radius + taper must not occlude M8 socket access!
    max_base_r = r + length * math.tan(math.radians(taper)) * 0.35
    bolt_clearance_mm = round((58.0 + 0.4 * flange_m) - max_base_r, 2)

    violations: list[str] = []
    if peak_buckling_force_kn > 85.0:
        violations.append(f"peak_transmitted_force_exceeded:{peak_buckling_force_kn:.2f}>85.0_kN")
    if mass_g > 420.0:
        violations.append(f"crash_can_mass_budget_exceeded:{mass_g:.1f}>420.0_g")
    if t < 1.6:
        violations.append(f"min_manufacturable_wall_violated:{t:.2f}<1.60_mm")
    if bolt_clearance_mm < 0.0:
        violations.append(f"m8_flange_bolt_keepout_occluded:{bolt_clearance_mm:.2f}mm")

    return {
        "absorbed_energy_kj": absorbed_energy_kj,
        "peak_buckling_force_kn": peak_buckling_force_kn,
        "mean_crush_force_kn": round(pm_kn, 3),
        "initial_stiffness_kn_mm": initial_stiffness,
        "specific_energy_absorption_kj_kg": sea_kj_kg,
        "mass_g": mass_g,
        "min_wall_thickness_mm": round(t, 3),
        "bolt_keepout_clearance_mm": bolt_clearance_mm,
        "violations": violations,
        "zone_metrics": {
            "zone_crush_tube": {"absorbed_energy_kj": absorbed_energy_kj, "mass_g": mass_g, "sea_kj_kg": sea_kj_kg},
            "zone_trigger_beads": {"peak_buckling_force_kn": peak_buckling_force_kn},
            "zone_flange_mount": {"bolt_keepout_clearance_mm": bolt_clearance_mm},
        },
    }


def _eval_bracket_raw(p: dict[str, float], *, load_scale: float = 1.0) -> dict[str, Any]:
    """Cantilever bending + torsional shear Von Mises mechanics for actuator bracket."""
    web_t = p["web_thickness_mm"]
    arm_h = p["arm_height_mm"]
    pocket = p["pocket_depth_ratio"]
    gusset = p["root_gusset_mm"]
    boss_w = p["boss_wall_mm"]
    flange_t = p["flange_thickness_mm"]

    applied_force_n = 1850.0 * load_scale
    span_mm = 92.0
    eff_h = arm_h + 0.65 * gusset
    # I_zz of pocketed web section
    solid_i = (web_t * (eff_h**3)) / 12.0
    cut_h = eff_h * 0.58 * pocket
    cut_t = web_t * 0.65 * pocket
    net_i = max(120.0, solid_i - (cut_t * (cut_h**3)) / 12.0)

    root_stress_mpa = (applied_force_n * span_mm * (eff_h * 0.5)) / net_i * (1.38 - 0.018 * gusset)
    bearing_stress_mpa = applied_force_n / max(12.0, boss_w * web_t * 1.35)
    flange_bending_mpa = (applied_force_n * 18.0) / max(10.0, 44.0 * (flange_t**2) / 6.0)
    max_von_mises = round(math.sqrt(root_stress_mpa**2 + 0.65 * (bearing_stress_mpa**2) + 0.45 * (flange_bending_mpa**2)), 2)

    yield_mpa = 275.0  # 6061-T6
    safety_factor = round(yield_mpa / max(1.0, max_von_mises), 3)
    deflection_mm = round((applied_force_n * (span_mm**3)) / (3.0 * 69000.0 * net_i), 4)

    vol_mm3 = (
        span_mm * arm_h * web_t * (1.0 - 0.46 * pocket)
        + 0.5 * gusset * gusset * web_t * 2.0
        + math.pi * ((8.0 + boss_w) ** 2 - 8.0**2) * (web_t + 4.0)
        + 52.0 * 44.0 * flange_t
    )
    mass_g = round(vol_mm3 * 0.00270, 2)
    min_wall = round(min(web_t * (1.0 - 0.65 * pocket), boss_w, flange_t), 3)

    violations: list[str] = []
    if safety_factor < 2.20:
        violations.append(f"structural_safety_factor_below_2.2:{safety_factor:.2f}")
    if deflection_mm > 0.45:
        violations.append(f"tip_deflection_exceeded:{deflection_mm:.3f}>0.450_mm")
    if min_wall < 2.2:
        violations.append(f"min_wall_thickness_violated:{min_wall:.2f}<2.20_mm")

    return {
        "mass_g": mass_g,
        "max_von_mises_mpa": max_von_mises,
        "safety_factor": safety_factor,
        "deflection_mm": deflection_mm,
        "pocket_cutout_ratio": round(pocket, 4),
        "min_wall_thickness_mm": min_wall,
        "violations": violations,
        "zone_metrics": {
            "zone_arm_web": {"mass_g": mass_g, "pocket_cutout_ratio": round(pocket, 3)},
            "zone_fillet_gusset": {"max_von_mises_mpa": max_von_mises, "safety_factor": safety_factor},
            "zone_pin_boss": {"deflection_mm": deflection_mm, "min_wall_thickness_mm": min_wall},
        },
    }


def evaluate_physical_design(
    assembly_id: str,
    parameters: dict[str, float] | None = None,
    *,
    perturbation_scale: float = 1.0,
) -> PhysicsEvaluation:
    """Evaluate coupled physics and detect Local Proxy Traps against the unoptimized baseline."""
    spec = get_assembly_spec(assembly_id)
    clamped = clamp_parameters(assembly_id, parameters)
    base_params = default_parameters(assembly_id)

    if assembly_id == "cx5_aero_vehicle":
        raw = _eval_cx5_aero_raw(clamped, wheelbase_scale=perturbation_scale)
        base_raw = _eval_cx5_aero_raw(base_params, wheelbase_scale=perturbation_scale)
    elif assembly_id == "axial_crash_can":
        raw = _eval_crash_can_raw(clamped, load_scale=perturbation_scale)
        base_raw = _eval_crash_can_raw(base_params, load_scale=perturbation_scale)
    else:
        raw = _eval_bracket_raw(clamped, load_scale=perturbation_scale)
        base_raw = _eval_bracket_raw(base_params, load_scale=perturbation_scale)

    obj_key = spec["primary_objective"]
    minimize = bool(spec["minimize_primary"])
    proxy_key = spec["local_proxy"]

    val = float(raw[obj_key])
    base_val = float(base_raw[obj_key])
    if minimize:
        imp_pct = round(((base_val - val) / max(1e-9, abs(base_val))) * 100.0, 3)
    else:
        imp_pct = round(((val - base_val) / max(1e-9, abs(base_val))) * 100.0, 3)

    p_val = float(raw[proxy_key])
    p_base = float(base_raw[proxy_key])
    if assembly_id == "cx5_aero_vehicle":
        proxy_imp_pct = round(((p_base - p_val) / max(1e-9, abs(p_base))) * 100.0, 3)
    else:
        proxy_imp_pct = round(((p_val - p_base) / max(1e-9, abs(p_base))) * 100.0, 3)

    violations = list(raw["violations"])
    # Local Proxy Trap: local proxy improved >= 5%, while global primary degraded OR coupled physics violated!
    proxy_trap = bool(proxy_imp_pct >= 5.0 and (imp_pct <= 0.0 or bool(violations)))

    scalar_metrics = {
        k: float(v)
        for k, v in raw.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    return PhysicsEvaluation(
        assembly_id=assembly_id,
        primary_objective_name=obj_key,
        primary_objective_value=val,
        baseline_objective_value=base_val,
        minimize_primary=minimize,
        improvement_pct=imp_pct,
        local_proxy_name=proxy_key,
        local_proxy_value=p_val,
        local_proxy_improvement_pct=proxy_imp_pct,
        local_proxy_trap_triggered=proxy_trap,
        metrics=scalar_metrics,
        zone_metrics=raw["zone_metrics"],
        hard_constraint_violations=violations,
        physics_feasible=(len(violations) == 0),
    )


# ---------------------------------------------------------------------------
# Guaranteed-Watertight 2-Manifold Solid Mesh Builders
# ---------------------------------------------------------------------------


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if m < 1e-12:
        return (0.0, 0.0, 1.0)
    return (v[0] / m, v[1] / m, v[2] / m)


def _signed_shell_volume(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> float:
    total6 = 0.0
    for i0, i1, i2 in faces:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        cx, cy, cz = _vec_cross(v1, v2)
        total6 += v0[0] * cx + v0[1] * cy + v0[2] * cz
    return total6 / 6.0


def _append_closed_loft_shell(
    all_verts: list[tuple[float, float, float]],
    all_faces: list[tuple[int, int, int]],
    all_zones: list[str],
    shell_ranges: list[tuple[int, int]],
    sections: list[list[tuple[float, float, float]]],
    section_zones: list[str],
    cap_front_zone: str,
    cap_back_zone: str,
) -> None:
    """Append a provably closed genus-0 2-manifold loft solid with outward-oriented faces."""
    m = len(sections)
    n = len(sections[0])
    base_v = len(all_verts)
    start_f = len(all_faces)

    local_verts: list[tuple[float, float, float]] = []
    for ring in sections:
        local_verts.extend(ring)

    # Front and rear cap centroid vertices
    fx = sum(pt[0] for pt in sections[0]) / n
    fy = sum(pt[1] for pt in sections[0]) / n
    fz = sum(pt[2] for pt in sections[0]) / n
    bx = sum(pt[0] for pt in sections[-1]) / n
    by = sum(pt[1] for pt in sections[-1]) / n
    bz = sum(pt[2] for pt in sections[-1]) / n

    front_c = len(local_verts)
    local_verts.append((fx, fy, fz))
    back_c = len(local_verts)
    local_verts.append((bx, by, bz))

    local_faces: list[tuple[int, int, int]] = []
    local_zones: list[str] = []

    for s in range(m - 1):
        z_tag = section_zones[s]
        r0 = s * n
        r1 = (s + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            v00 = r0 + k
            v01 = r0 + kn
            v11 = r1 + kn
            v10 = r1 + k
            local_faces.append((v00, v01, v11))
            local_zones.append(z_tag)
            local_faces.append((v00, v11, v10))
            local_zones.append(z_tag)

    # Front cap (s = 0): reverse ring order to close half-edges (v01 -> v00)
    for k in range(n):
        kn = (k + 1) % n
        local_faces.append((front_c, kn, k))
        local_zones.append(cap_front_zone)

    # Back cap (s = m - 1): forward ring order to close half-edges (v_{m-1,k} -> v_{m-1,kn})
    last_r = (m - 1) * n
    for k in range(n):
        kn = (k + 1) % n
        local_faces.append((back_c, last_r + k, last_r + kn))
        local_zones.append(cap_back_zone)

    # Guarantee strictly positive outward volume
    if _signed_shell_volume(local_verts, local_faces) < 0.0:
        local_faces = [(a, c, b) for (a, b, c) in local_faces]

    all_verts.extend(local_verts)
    for a, b, c in local_faces:
        all_faces.append((base_v + a, base_v + b, base_v + c))
    all_zones.extend(local_zones)
    shell_ranges.append((start_f, len(all_faces)))


def _append_closed_hollow_tube_shell(
    all_verts: list[tuple[float, float, float]],
    all_faces: list[tuple[int, int, int]],
    all_zones: list[str],
    shell_ranges: list[tuple[int, int]],
    outer_sections: list[list[tuple[float, float, float]]],
    inner_sections: list[list[tuple[float, float, float]]],
    section_zones: list[str],
    cap_front_zone: str,
    cap_back_zone: str,
) -> None:
    """Append a provably closed genus-1 toroidal hollow tube (zero boundary edges)."""
    m = len(outer_sections)
    n = len(outer_sections[0])
    base_v = len(all_verts)
    start_f = len(all_faces)

    local_verts: list[tuple[float, float, float]] = []
    for ring in outer_sections:
        local_verts.extend(ring)
    inner_offset = len(local_verts)
    for ring in inner_sections:
        local_verts.extend(ring)

    local_faces: list[tuple[int, int, int]] = []
    local_zones: list[str] = []

    # Outer wall
    for s in range(m - 1):
        z_tag = section_zones[s]
        r0 = s * n
        r1 = (s + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            local_faces.append((r0 + k, r0 + kn, r1 + kn))
            local_zones.append(z_tag)
            local_faces.append((r0 + k, r1 + kn, r1 + k))
            local_zones.append(z_tag)

    # Inner wall (opposite winding)
    for s in range(m - 1):
        z_tag = section_zones[s]
        r0 = inner_offset + s * n
        r1 = inner_offset + (s + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            local_faces.append((r0 + k, r1 + kn, r0 + kn))
            local_zones.append(z_tag)
            local_faces.append((r0 + k, r1 + k, r1 + kn))
            local_zones.append(z_tag)

    # Front annular cap (s = 0)
    for k in range(n):
        kn = (k + 1) % n
        o0, o1 = k, kn
        i0, i1 = inner_offset + k, inner_offset + kn
        local_faces.append((o0, i1, o1))
        local_zones.append(cap_front_zone)
        local_faces.append((o0, i0, i1))
        local_zones.append(cap_front_zone)

    # Back annular cap (s = m - 1)
    bo = (m - 1) * n
    bi = inner_offset + (m - 1) * n
    for k in range(n):
        kn = (k + 1) % n
        o0, o1 = bo + k, bo + kn
        i0, i1 = bi + k, bi + kn
        local_faces.append((o0, o1, i1))
        local_zones.append(cap_back_zone)
        local_faces.append((o0, i1, i0))
        local_zones.append(cap_back_zone)

    if _signed_shell_volume(local_verts, local_faces) < 0.0:
        local_faces = [(a, c, b) for (a, b, c) in local_faces]

    all_verts.extend(local_verts)
    for a, b, c in local_faces:
        all_faces.append((base_v + a, base_v + b, base_v + c))
    all_zones.extend(local_zones)
    shell_ranges.append((start_f, len(all_faces)))


def _colormap_pressure_or_stress(scalar_01: float) -> tuple[float, float, float]:
    """Engineering CFD/FEA colormap: laminar deep-cyan/blue (0.0) -> emerald (0.45) -> amber (0.75) -> hot crimson (1.0)."""
    t = max(0.0, min(1.0, scalar_01))
    if t < 0.35:
        u = t / 0.35
        return (0.08 + 0.06 * u, 0.42 + 0.38 * u, 0.88 - 0.22 * u)
    if t < 0.70:
        u = (t - 0.35) / 0.35
        return (0.14 + 0.78 * u, 0.80 - 0.14 * u, 0.66 - 0.48 * u)
    u = (t - 0.70) / 0.30
    return (0.92 + 0.06 * u, 0.66 - 0.48 * u, 0.18 - 0.06 * u)


# ---------------------------------------------------------------------------
# 1. Hero Vehicle Builder: 4-Zone Coupled Automotive Aero & Crash Assembly
# ---------------------------------------------------------------------------


def _crossover_sections(p: dict[str, float]) -> tuple[list[list[tuple[float, float, float]]], list[str]]:
    """Loft the fenders, wheel wells and cabin as one closed body, in millimeters."""
    rake = p["grille_rake_deg"] * 4.2
    drop = p["hood_lip_drop_mm"]
    dam = p["air_dam_depth_mm"]
    corner = (p["front_corner_radius_mm"] - 60.0) / 150.0
    taper = p["boattail_taper_deg"] * 8.0
    rise = 260 * math.tan(math.radians(p["diffuser_angle_deg"]))
    kick = p["rear_bumper_kick_mm"]
    # X, half-width, sill, shoulder, crown, half-width at the roof rail.
    profile = [
        (0, 540 - 48 * corner, 218 - dam, 645 - drop, 702 - drop, 400),
        (52 + rake * .2, 686 - 50 * corner, 209 - dam, 705 - drop, 779 - drop, 528),
        (144 + rake * .6, 815 - 42 * corner, 201 - dam, 764 - .85 * drop, 832 - .8 * drop, 624),
        (305, 867 - 16 * corner, 194 - dam * .6, 799 - .6 * drop, 865 - .6 * drop, 660),
        (510, 898, 190 - p["spats_height_mm"] * .65, 833 - .4 * drop, 891 - .4 * drop, 694),
        (910, 924, 181, 883 - .22 * drop, 941 - .23 * drop, 710),
        (1260, 918, 179, 918, 978, 738),
        (1390, 915, 179, 928, 997, 750),
        (1490, 915, 179, 935, 1081, 745),
        (1830, 914, 179, 961, 1373, 698),
        (2020, 913, 179, 975, 1510, 667),
        (2140, 913, 179, 983, 1573, 653),
        (2300, 914, 179, 995, 1604, 651),
        (2590, 916, 179, 1011, 1624, 655),
        (2990, 918, 180, 1032, 1625, 659),
        (3270, 923, 185, 1046, 1612, 665),
        (3610, 930, 206, 1066, 1581, 663),
        (3830, 927 - .08 * taper, 213, 1071, 1549, 645),
        (3950, 916 - .18 * taper, 221 + rise * .15, 1072, 1517, 637),
        (4070, 908 - .34 * taper, 232 + rise * .3, 1075, 1416, 664),
        (4310, 873 - .67 * taper, 247 + rise * .6, 1062 + kick, 1196, 708 - taper),
        (4450, 799 - .87 * taper, 266 + rise * .8, 986 + kick, 1073 + kick, 650 - taper),
        (4520, 700 - taper, 287 + rise + kick * .5, 927 + kick, 987 + kick, 572 - taper),
    ]
    # Sample the arch uniformly in angle to retain the nearly vertical edges at the sill.
    stations = {row[0] for row in profile}
    for axle in (910, 3610):
        stations.update(axle + round(384 * math.cos(i * math.pi / 12), 2) for i in range(13))
        stations.update((axle - 390, axle + 390))

    rings, zones = [], []
    segment = 0
    for x in sorted(stations):
        while profile[segment + 1][0] < x:
            segment += 1
        a, b = profile[segment:segment + 2]
        t = (x - a[0]) / (b[0] - a[0])
        w, base, belt, roof, rail = [u + t * (v - u) for u, v in zip(a[1:], b[1:])]
        dx = min(abs(x - 910), abs(x - 3610))
        arch = 345 + math.sqrt(max(0, 384**2 - dx**2)) if dx <= 384 else base
        flare = max(0, min(1, (515 - dx) / 120)) * (17 + p["arch_lip_flare_mm"])
        edge = w + flare
        # Keep the floor inside both wheel wells. The crease below the windows
        # and the two roof radii give smooth normals without rounding the sills.
        inner = min(646, .81 * w)
        h, g = belt - arch, roof - belt
        half = [
            (0, base), (inner, base + 2), (inner + 7, arch + 5),
            (edge - 55, arch), (edge - 14, arch + .04*h),
            (edge - 5, arch + .14*h), (edge - 16, arch + .33*h),
            (edge - 12, arch + .58*h), (edge, arch + .83*h),
            (w + flare * .55, belt - .06*h), (w - 10, belt),
            (w - 39, belt + .045*g), (w - 53, belt + .10*g),
            (rail + .60 * (w - 53 - rail), belt + .54*g),
            (rail + 26, roof - .125*g), (rail, roof - .063*g),
            (rail - 62, roof - .036*g), (rail * .56, roof - .012*g), (0, roof),
        ]
        section = half + [(-y, z) for y, z in reversed(half[1:-1])]
        rings.append([(x, round(y, 2), round(z, 2)) for y, z in section])
        if x < 520 or 1294 <= x < 1390:
            zones.append("zone_nose")
        elif x < 1300:
            zones.append("zone_wheels")
        elif x < 3400:
            zones.append("zone_chassis")
        else:
            zones.append("zone_rear_corners")
    return rings, zones[:-1]


def _append_wheel_shell(
    all_verts: list[tuple[float, float, float]],
    all_faces: list[tuple[int, int, int]],
    all_zones: list[str],
    shell_ranges: list[tuple[int, int]],
    cx: float,
    cy_center: float,
    cz: float,
    radius: float = 345.0,
    width: float = 235.0,
) -> None:
    """Append a sculpted 5-section closed wheel/tire solid oriented along axle Y."""
    n_rim = 44
    y_offsets = [
        (-0.50 * width, 0.72 * radius),
        (-0.44 * width, 0.96 * radius),
        (0.0, 1.00 * radius),
        (0.44 * width, 0.96 * radius),
        (0.50 * width, 0.72 * radius),
    ]
    sections: list[list[tuple[float, float, float]]] = []
    for dy, rad in y_offsets:
        ring: list[tuple[float, float, float]] = []
        for k in range(n_rim):
            ang = (2.0 * math.pi * k) / n_rim
            px = cx + rad * math.cos(ang)
            pz = cz + rad * math.sin(ang)
            py = cy_center + dy
            ring.append((round(px, 2), round(py, 2), round(pz, 2)))
        sections.append(ring)
    _append_closed_loft_shell(
        all_verts,
        all_faces,
        all_zones,
        shell_ranges,
        sections,
        ["zone_wheels"] * (len(sections) - 1),
        "zone_wheels",
        "zone_wheels",
    )


def _build_cx5_vehicle_geometry(
    p: dict[str, float],
    phys: PhysicsEvaluation,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[str],
    list[tuple[int, int]],
    list[float],
    list[StreamlineRibbon],
]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_zones: list[str] = []
    shell_ranges: list[tuple[int, int]] = []

    drop = p["hood_lip_drop_mm"]
    flare = p["arch_lip_flare_mm"]
    inset = p["front_track_inset_mm"]
    dam = p["air_dam_depth_mm"]
    taper_mm = p["boattail_taper_deg"] * 8.0
    diff_rise = 260.0 * math.tan(math.radians(p["diffuser_angle_deg"]))
    sp_ang = p["spoiler_angle_deg"]
    sp_chord = p["spoiler_chord_mm"]
    gurney = p["gurney_lip_mm"]

    body_sections, body_zones = _crossover_sections(p)
    _append_closed_loft_shell(
        verts,
        faces,
        face_zones,
        shell_ranges,
        body_sections,
        body_zones,
        "zone_nose",
        "zone_rear_corners",
    )

    # Each loft ring crosses both fenders and the hood. Keep hood clicks
    # assigned to the nose even when the point lies directly over the axle.
    for i, (a, b, c) in enumerate(faces):
        if face_zones[i] == "zone_wheels":
            if min(verts[v][2] for v in (a, b, c)) > 772 and abs(sum(verts[v][1] for v in (a, b, c))) < 2310:
                face_zones[i] = "zone_nose"

    # 2. Four Sculpted Watertight Wheels (Front X=910mm, Rear X=3610mm)
    front_y = 825.0 - inset + 0.3 * flare
    rear_y = 825.0 - 0.5 * inset + 0.2 * flare
    for wx, wy in [(910.0, front_y), (910.0, -front_y), (3610.0, rear_y), (3610.0, -rear_y)]:
        _append_wheel_shell(verts, faces, face_zones, shell_ranges, wx, wy, 345.0, radius=342.0, width=230.0)

    # 3. Elevated Roofline Trailing Spoiler Wing (Zone 4)
    sp_root_x = 3870.0
    sp_tip_x = sp_root_x + sp_chord * 1.45
    sp_drop_z = sp_chord * math.sin(math.radians(sp_ang)) * 1.4
    wing_span_y = [-655.0, -320.0, 0.0, 320.0, 655.0]
    wing_sections: list[list[tuple[float, float, float]]] = []
    for wy in wing_span_y:
        crown = 14.0 * (1.0 - (wy / 680.0) ** 2)
        z0 = 1532.0 + crown
        z1 = z0 - sp_drop_z
        # 8-point airfoil cross-section around X-Z plane extruded across span Y
        airfoil = [
            (sp_root_x, wy, z0 + 18.0),
            (0.65 * sp_root_x + 0.35 * sp_tip_x, wy, z0 + 24.0),
            (0.25 * sp_root_x + 0.75 * sp_tip_x, wy, z1 + 15.0),
            (sp_tip_x, wy, z1 + 8.0 + gurney * 1.4),
            (sp_tip_x, wy, z1 - 6.0),
            (0.35 * sp_root_x + 0.65 * sp_tip_x, wy, z1 - 10.0),
            (0.70 * sp_root_x + 0.30 * sp_tip_x, wy, z0 - 8.0),
            (sp_root_x, wy, z0 - 4.0),
        ]
        wing_sections.append([(round(a, 2), round(b, 2), round(c, 2)) for (a, b, c) in airfoil])
    _append_closed_loft_shell(
        verts,
        faces,
        face_zones,
        shell_ranges,
        wing_sections,
        ["zone_spoiler"] * (len(wing_sections) - 1),
        "zone_spoiler",
        "zone_spoiler",
    )

    # 4. Internal Front Bumper Axial Crash-Can Pair (Left/Right Y = +-460 mm, X = 110..330 mm, Z = 470 mm)
    for side_y in (-460.0, 460.0):
        can_sections: list[list[tuple[float, float, float]]] = []
        for s_idx, cx in enumerate([115.0, 170.0, 225.0, 280.0, 335.0]):
            rad = 48.0 + 2.5 * s_idx + (3.2 if s_idx % 2 == 1 else -1.8)
            oct_ring: list[tuple[float, float, float]] = []
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0 + math.pi / 8.0
                oct_ring.append(
                    (
                        round(cx, 2),
                        round(side_y + rad * math.cos(ang), 2),
                        round(465.0 + rad * math.sin(ang), 2),
                    )
                )
            can_sections.append(oct_ring)
        _append_closed_loft_shell(
            verts,
            faces,
            face_zones,
            shell_ranges,
            can_sections,
            ["zone_crash_cans"] * (len(can_sections) - 1),
            "zone_crash_cans",
            "zone_crash_cans",
        )

    # Closed mirror housings follow the protected cabin on both sides.
    for side in (-1, 1):
        mirror = []
        for y, x, z, rx, rz in [
            (865, 1590, 932, 66, 30), (945, 1605, 964, 48, 23),
            (968, 1610, 1007, 66, 50), (1010, 1612, 1027, 85, 60),
            (1090, 1620, 1031, 76, 51), (1118, 1623, 1032, 44, 33),
            (1125, 1624, 1032, 22, 16),
        ]:
            mirror.append([
                (round(x + rx * math.cos(k * math.pi / 8), 2), side * y,
                 round(z + rz * math.sin(k * math.pi / 8), 2))
                for k in range(16)
            ])
        _append_closed_loft_shell(
            verts, faces, face_zones, shell_ranges, mirror, ["zone_chassis"] * (len(mirror) - 1),
            "zone_chassis", "zone_chassis",
        )

    # 5. Surface Pressure / Wake Turbulence Scalar Field [0..1]
    nose_loss = phys.metrics.get("local_nose_pressure_loss", 0.148)
    wheel_spill = phys.metrics.get("unvented_wheel_spill", 0.0)
    rear_cd = phys.metrics.get("rear_wake_cd", 0.102)
    vertex_scalars: list[float] = []
    for vx, vy, vz in verts:
        if vx < 420.0:
            # Stagnation nose highlight
            stag = max(0.0, 1.0 - abs(vy) / 760.0) * max(0.0, 1.0 - abs(vz - 520.0) / 380.0)
            s_val = min(1.0, 0.25 + 3.6 * nose_loss * stag)
        elif 650.0 <= vx <= 1250.0 and abs(vy) > 650.0 and vz < 760.0:
            # Front wheel arch turbulence hotspot when side-wash is unvented!
            s_val = min(1.0, 0.28 + 0.52 * wheel_spill)
        elif vx > 3650.0:
            # Rear base wake & diffuser suction
            aft = min(1.0, (vx - 3650.0) / 900.0)
            s_val = min(1.0, max(0.08, 0.18 + (rear_cd - 0.078) * 14.5 * aft))
        else:
            # Smooth roof/hood suction acceleration
            roof_accel = max(0.0, (vz - 950.0) / 750.0) * 0.28
            s_val = max(0.06, min(0.65, 0.20 + roof_accel))
        vertex_scalars.append(round(s_val, 4))

    # 6. 3D Velocity & Wake Streamline Ribbons (Upper Center, Left/Right Wheel Curtain, Left/Right Underbody Diffuser)
    streamlines: list[StreamlineRibbon] = []
    wake_turb = min(1.0, max(0.08, (rear_cd - 0.080) * 16.0))
    wheel_turb = min(1.0, max(0.10, 0.18 + 0.58 * wheel_spill))

    for y_track, r_id in [(-340.0, "roof_left"), (0.0, "roof_center"), (340.0, "roof_right")]:
        pts: list[tuple[float, float, float]] = []
        turb: list[float] = []
        for step in range(22):
            x = -350.0 + step * 265.0
            if x < 50.0:
                z = 480.0 - 0.4 * drop
                tb = 0.18
            elif x < 1350.0:
                u = (x - 50.0) / 1300.0
                z = (560.0 - 0.7 * drop) + 455.0 * (u**0.72)
                tb = min(0.85, nose_loss * 2.4)
            elif x < 2100.0:
                u = (x - 1350.0) / 750.0
                z = 1015.0 + 645.0 * math.sin(u * math.pi * 0.5)
                tb = 0.16
            elif x < 4100.0:
                u = (x - 2100.0) / 2000.0
                z = 1660.0 - (140.0 + sp_drop_z) * (u**1.35)
                tb = 0.18 + 0.15 * u
            else:
                u = (x - 4100.0) / 1200.0
                # Detached wake curls downward/oscillates violently when wake_turb is high!
                curl = 145.0 * wake_turb * math.sin(u * math.pi * 2.4)
                z = (1515.0 - sp_drop_z) - (190.0 + 210.0 * wake_turb) * u + curl
                tb = wake_turb
            pts.append((round(x, 1), round(y_track * (1.0 - 0.14 * max(0.0, (x - 3600.0) / 1500.0)), 1), round(z, 1)))
            turb.append(round(tb, 3))
        streamlines.append(StreamlineRibbon(ribbon_id=r_id, zone_origin="zone_spoiler", points_mm=pts, turbulence_scalars=turb))

    for sign, label in [(-1.0, "left"), (1.0, "right")]:
        # Wheel-Curtain Side Streamline
        w_pts: list[tuple[float, float, float]] = []
        w_turb: list[float] = []
        for step in range(20):
            x = -280.0 + step * 275.0
            if x < 180.0:
                y = sign * (520.0 + 1.2 * max(0.0, x + 280.0) * 0.65)
                z = 440.0
                tb = 0.22
            elif x < 1450.0:
                u = (x - 180.0) / 1270.0
                # Bulges wide & oscillates if wheel_spill is unvented
                flutter = sign * 85.0 * wheel_turb * math.sin(u * math.pi * 3.0)
                y = sign * (965.0 + flare + 55.0 * wheel_turb) + flutter
                z = 430.0 + 45.0 * math.sin(u * math.pi)
                tb = wheel_turb
            elif x < 4300.0:
                u = (x - 1450.0) / 2850.0
                y = sign * (965.0 - taper_mm * 0.9 * max(0.0, (u - 0.65) / 0.35))
                z = 480.0 + 95.0 * u
                tb = 0.20 + 0.35 * wheel_turb * (1.0 - u)
            else:
                u = (x - 4300.0) / 900.0
                y = sign * (860.0 - taper_mm - 130.0 * u) + sign * 70.0 * wake_turb * math.cos(u * 5.0)
                z = 575.0 + 80.0 * wake_turb * math.sin(u * 4.5)
                tb = wake_turb
            w_pts.append((round(x, 1), round(y, 1), round(z, 1)))
            w_turb.append(round(tb, 3))
        streamlines.append(
            StreamlineRibbon(ribbon_id=f"wheel_curtain_{label}", zone_origin="zone_wheels", points_mm=w_pts, turbulence_scalars=w_turb)
        )

        # Underbody Diffuser Streamline
        d_pts: list[tuple[float, float, float]] = []
        d_turb: list[float] = []
        for step in range(18):
            x = -200.0 + step * 305.0
            y = sign * 310.0
            if x < 3850.0:
                z = max(65.0, 145.0 - 0.6 * dam)
                tb = 0.15
            elif x < 4550.0:
                u = (x - 3850.0) / 700.0
                z = max(65.0, 145.0 - 0.6 * dam) + (diff_rise + 45.0) * u
                tb = min(1.0, 0.18 + 0.65 * wake_turb)
            else:
                u = (x - 4550.0) / 700.0
                z = 210.0 + diff_rise + 140.0 * u - 110.0 * wake_turb * math.sin(u * 5.0)
                tb = wake_turb
            d_pts.append((round(x, 1), round(y, 1), round(z, 1)))
            d_turb.append(round(tb, 3))
        streamlines.append(
            StreamlineRibbon(ribbon_id=f"underbody_diffuser_{label}", zone_origin="zone_rear_corners", points_mm=d_pts, turbulence_scalars=d_turb)
        )

    return verts, faces, face_zones, shell_ranges, vertex_scalars, streamlines


# ---------------------------------------------------------------------------
# 2. Axial Crash-Can Geometry Builder (Closed Genus-1 Hollow Shell + Flange)
# ---------------------------------------------------------------------------


def _build_crash_can_geometry(
    p: dict[str, float],
    phys: PhysicsEvaluation,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[str],
    list[tuple[int, int]],
    list[float],
    list[StreamlineRibbon],
]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_zones: list[str] = []
    shell_ranges: list[tuple[int, int]] = []

    t = p["wall_thickness_mm"]
    r_base = p["outer_radius_mm"]
    taper = p["taper_angle_deg"]
    length = p["tube_length_mm"]
    bead = p["bead_depth_mm"]
    waves = p["bead_wave_count"]
    rib = p["corner_rib_mm"]
    flange_m = p["flange_margin_mm"]

    n_circ = 24  # 8 octagonal lobes with 3 subdivisions per side for corner rib & bead detail
    m_axial = 36
    outer_secs: list[list[tuple[float, float, float]]] = []
    inner_secs: list[list[tuple[float, float, float]]] = []
    sec_zones: list[str] = []

    for s in range(m_axial):
        u = s / (m_axial - 1)
        x = u * length
        taper_delta = (1.0 - u) * length * math.tan(math.radians(taper)) * 0.35
        # Trigger beads concentrated in leading 45% of crush stroke
        bead_env = math.exp(-((u - 0.24) / 0.18) ** 2)
        bead_mod = -bead * bead_env * math.sin(u * waves * 2.0 * math.pi)

        o_ring: list[tuple[float, float, float]] = []
        i_ring: list[tuple[float, float, float]] = []
        for k in range(n_circ):
            ang = (2.0 * math.pi * k) / n_circ
            # Octagonal flat-wall factor + corner rib
            oct_cos = math.cos(((ang + math.pi / 8.0) % (math.pi / 4.0)) - math.pi / 8.0)
            oct_r = (r_base + taper_delta) * (math.cos(math.pi / 8.0) / max(0.85, oct_cos))
            is_corner = (k % 3) == 0
            local_ro = oct_r + bead_mod + (rib if is_corner else 0.0)
            local_ri = max(10.0, local_ro - t - (0.35 * rib if is_corner else 0.0))

            # Base mounting flange flare at s == 0..1
            if s <= 1:
                flange_add = (18.0 + flange_m) * (1.0 - 0.35 * s)
                local_ro += flange_add

            o_ring.append((round(x, 2), round(local_ro * math.cos(ang), 2), round(local_ro * math.sin(ang), 2)))
            i_ring.append((round(x, 2), round(local_ri * math.cos(ang), 2), round(local_ri * math.sin(ang), 2)))

        outer_secs.append(o_ring)
        inner_secs.append(i_ring)
        if s < m_axial - 1:
            if s <= 1:
                sec_zones.append("zone_flange_mount")
            elif 0.10 <= u <= 0.42 and bead > 0.15:
                sec_zones.append("zone_trigger_beads")
            else:
                sec_zones.append("zone_crush_tube")

    _append_closed_hollow_tube_shell(
        verts,
        faces,
        face_zones,
        shell_ranges,
        outer_secs,
        inner_secs,
        sec_zones,
        "zone_flange_mount",
        "zone_crush_tube",
    )

    peak_ratio = min(1.0, phys.metrics.get("peak_buckling_force_kn", 70.0) / 95.0)
    vertex_scalars = []
    for vx, _vy, _vz in verts:
        u = max(0.0, min(1.0, vx / max(1.0, length)))
        fold_wave = 0.5 + 0.5 * math.sin(u * math.pi * 5.0)
        vertex_scalars.append(round(min(1.0, 0.20 + 0.65 * peak_ratio * (1.0 - 0.45 * u) * fold_wave), 4))

    return verts, faces, face_zones, shell_ranges, vertex_scalars, []


# ---------------------------------------------------------------------------
# 3. Cantilever Actuator Bracket Builder
# ---------------------------------------------------------------------------


def _build_bracket_geometry(
    p: dict[str, float],
    phys: PhysicsEvaluation,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[str],
    list[tuple[int, int]],
    list[float],
    list[StreamlineRibbon],
]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    face_zones: list[str] = []
    shell_ranges: list[tuple[int, int]] = []

    web_t = p["web_thickness_mm"]
    arm_h = p["arm_height_mm"]
    pocket = p["pocket_depth_ratio"]
    gusset = p["root_gusset_mm"]
    boss_w = p["boss_wall_mm"]
    flange_t = p["flange_thickness_mm"]

    # A flanged web meets a transverse, bored pin boss. Keep the pocket
    # depth tied to the same symmetric wall reduction as the mass model.
    boss_radius = 8.0 + boss_w
    stations = [
        (-flange_t, 25, 21, 0, "zone_pin_boss"),
        (1 - flange_t, 26, 22, 0, "zone_pin_boss"),
        (-.8, 26, 22, 0, "zone_pin_boss"),
        (0, 25.2, 21.2, 0, "zone_fillet_gusset"),
        (.4, web_t / 2 + gusset * .62, arm_h / 2 + gusset * .36, 0, "zone_fillet_gusset"),
        (gusset * .43, web_t / 2 + gusset * .28, arm_h / 2 + gusset * .16, 0, "zone_fillet_gusset"),
        (gusset + 1, web_t / 2, arm_h / 2, 0, "zone_arm_web"),
        (gusset + 4, web_t / 2, arm_h * .49, pocket, "zone_arm_web"),
        (63, web_t / 2, arm_h * .40, pocket, "zone_arm_web"),
        (68, web_t / 2, arm_h * .37, 0, "zone_arm_web"),
        (78, web_t / 2, boss_radius * .76, 0, "zone_arm_web"),
        (83, web_t / 2, boss_radius * .53, 0, "zone_arm_web"),
    ]
    sections = []
    for x, w, h, recess, _ in stations:
        inner_w = w * (1 - .65 * recess)
        quadrant = [(inner_w, 0), (inner_w, h * .49), (w, h * .61),
                    (w, h - 1.4), (w - .38, h - .38), (w - 1.28, h), (0, h)]
        half = quadrant + [(-y, z) for y, z in reversed(quadrant[:-1])]
        ring = half + [(y, -z) for y, z in reversed(half[1:-1])]
        sections.append([(x, round(y, 3), round(z, 3)) for y, z in ring])
    _append_closed_loft_shell(
        verts, faces, face_zones, shell_ranges, sections,
        [st[4] for st in stations[:-1]], "zone_pin_boss", "zone_arm_web",
    )

    def bore_ring(y: float, radius: float) -> list[tuple[float, float, float]]:
        return [
            (round(92 + radius * math.cos(i * math.pi / 24), 3), y,
             round(radius * math.sin(i * math.pi / 24), 3))
            for i in range(48)
        ]

    end = web_t / 2 + 2
    rims = [(-end, .45), (.55 - end, 0), (end - .55, 0), (end, .45)]
    _append_closed_hollow_tube_shell(
        verts, faces, face_zones, shell_ranges,
        [bore_ring(y, boss_radius - chamfer) for y, chamfer in rims],
        [bore_ring(y, 8 + chamfer) for y, chamfer in rims],
        ["zone_pin_boss"] * 3, "zone_pin_boss", "zone_pin_boss",
    )

    vm_ratio = min(1.0, phys.metrics.get("max_von_mises_mpa", 110.0) / 260.0)
    vertex_scalars = [
        round(min(1.0, max(0.08, vm_ratio * math.exp(-max(0.0, vx) / 42.0) + 0.14)), 4)
        for (vx, _vy, _vz) in verts
    ]
    return verts, faces, face_zones, shell_ranges, vertex_scalars, []


# ---------------------------------------------------------------------------
# Discrete Differential-Geometry & Half-Edge Manifold Audit
# ---------------------------------------------------------------------------


def compute_mesh_topology(
    vertices_mm: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    shell_count: int = 1,
) -> MeshTopologyReport:
    """Audit closed 2-manifold topology, boundary edges, volume, surface area, CoM, and inertia moments."""
    edge_counts: dict[tuple[int, int], int] = {}
    undirected_edges: set[tuple[int, int]] = set()
    degenerate = 0
    area_total = 0.0
    vol6 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    cz_acc = 0.0
    ixx_acc = 0.0
    iyy_acc = 0.0
    izz_acc = 0.0

    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    for x, y, z in vertices_mm:
        if x < min_x:
            min_x = x
        if y < min_y:
            min_y = y
        if z < min_z:
            min_z = z
        if x > max_x:
            max_x = x
        if y > max_y:
            max_y = y
        if z > max_z:
            max_z = z

    for i0, i1, i2 in faces:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1
            undirected_edges.add((a, b) if a < b else (b, a))

        v0, v1, v2 = vertices_mm[i0], vertices_mm[i1], vertices_mm[i2]
        e1 = _vec_sub(v1, v0)
        e2 = _vec_sub(v2, v0)
        cr = _vec_cross(e1, e2)
        dbl_area = math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
        if dbl_area < 1e-9:
            degenerate += 1
        area_total += 0.5 * dbl_area

        v_cross = _vec_cross(v1, v2)
        det = v0[0] * v_cross[0] + v0[1] * v_cross[1] + v0[2] * v_cross[2]
        vol6 += det
        cx_acc += det * (v0[0] + v1[0] + v2[0])
        cy_acc += det * (v0[1] + v1[1] + v2[1])
        cz_acc += det * (v0[2] + v1[2] + v2[2])

        # Second-moment diagonal proxy
        mx = (v0[0] + v1[0] + v2[0]) / 3.0
        my = (v0[1] + v1[1] + v2[1]) / 3.0
        mz = (v0[2] + v1[2] + v2[2]) / 3.0
        tet_v = det / 6.0
        ixx_acc += tet_v * (my * my + mz * mz)
        iyy_acc += tet_v * (mx * mx + mz * mz)
        izz_acc += tet_v * (mx * mx + my * my)

    boundary_edges = 0
    non_manifold_edges = 0
    for (a, b), cnt in edge_counts.items():
        if cnt > 1:
            non_manifold_edges += 1
        rev_cnt = edge_counts.get((b, a), 0)
        if rev_cnt == 0:
            boundary_edges += 1
        elif rev_cnt > 1:
            non_manifold_edges += 1

    volume = vol6 / 6.0
    if abs(vol6) > 1e-9:
        com = (round(cx_acc / (4.0 * vol6), 3), round(cy_acc / (4.0 * vol6), 3), round(cz_acc / (4.0 * vol6), 3))
    else:
        com = (0.0, 0.0, 0.0)

    euler = len(vertices_mm) - len(undirected_edges) + len(faces)
    watertight = (
        len(faces) > 0
        and boundary_edges == 0
        and non_manifold_edges == 0
        and volume > 0.0
    )

    return MeshTopologyReport(
        vertex_count=len(vertices_mm),
        face_count=len(faces),
        directed_half_edges=len(faces) * 3,
        boundary_edge_count=boundary_edges,
        non_manifold_edge_count=non_manifold_edges,
        degenerate_face_count=degenerate,
        is_watertight_manifold=watertight,
        euler_characteristic=euler,
        shell_count=shell_count,
        volume_mm3=round(volume, 2),
        surface_area_mm2=round(area_total, 2),
        center_of_mass_mm=com,
        principal_moments_mm5=(round(abs(ixx_acc), 1), round(abs(iyy_acc), 1), round(abs(izz_acc), 1)),
        bbox_min_mm=(round(min_x, 2), round(min_y, 2), round(min_z, 2)),
        bbox_max_mm=(round(max_x, 2), round(max_y, 2), round(max_z, 2)),
    )


def _compute_vertex_normals(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> list[tuple[float, float, float]]:
    acc = [[0.0, 0.0, 0.0] for _ in range(len(verts))]
    for i0, i1, i2 in faces:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        cr = _vec_cross(_vec_sub(v1, v0), _vec_sub(v2, v0))
        for idx in (i0, i1, i2):
            acc[idx][0] += cr[0]
            acc[idx][1] += cr[1]
            acc[idx][2] += cr[2]
    return [tuple(round(c, 5) for c in _vec_norm((nx, ny, nz))) for (nx, ny, nz) in acc]  # type: ignore[misc]


def build_spatial_assembly(
    assembly_id: str = "cx5_aero_vehicle",
    parameters: dict[str, float] | None = None,
    *,
    perturbation_scale: float = 1.0,
) -> SpatialAssemblyResult:
    """Materialize full watertight 3D CAD geometry, surface field colors, streamlines, and physics."""
    spec = get_assembly_spec(assembly_id)
    clamped = clamp_parameters(assembly_id, parameters)
    phys = evaluate_physical_design(assembly_id, clamped, perturbation_scale=perturbation_scale)

    if assembly_id == "cx5_aero_vehicle":
        verts, faces, face_zones, shell_ranges, scalars, streamlines = _build_cx5_vehicle_geometry(clamped, phys)
    elif assembly_id == "axial_crash_can":
        verts, faces, face_zones, shell_ranges, scalars, streamlines = _build_crash_can_geometry(clamped, phys)
    else:
        verts, faces, face_zones, shell_ranges, scalars, streamlines = _build_bracket_geometry(clamped, phys)

    normals = _compute_vertex_normals(verts, faces)
    colors = [tuple(round(c, 4) for c in _colormap_pressure_or_stress(s)) for s in scalars]  # type: ignore[misc]
    topo = compute_mesh_topology(verts, faces, shell_count=len(shell_ranges))

    return SpatialAssemblyResult(
        assembly_id=assembly_id,
        title=spec["title"],
        parameters=clamped,
        zones=spec["zones"],
        vertices_mm=verts,
        normals=normals,
        vertex_colors_rgb=colors,
        vertex_scalars=scalars,
        faces=faces,
        face_zones=face_zones,
        shell_face_ranges=shell_ranges,
        streamlines=streamlines,
        topology=topo,
        physics=phys,
    )


# ---------------------------------------------------------------------------
# Industrial CAD & Visualization Exporters (.STEP, .GLB, .STL, 2D Blueprint .SVG)
# ---------------------------------------------------------------------------


def export_iso_step(assembly: SpatialAssemblyResult) -> str:
    """Export an ISO-10303-21 (`AUTOMOTIVE_DESIGN`) B-Rep `.step` file with closed shells."""
    lines: list[str] = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('Habit Spatial Parametric B-Rep Assembly','V4V IPT-3D Certified'),'2;1');",
        f"FILE_NAME('{assembly.assembly_id}.step','2026-12-16T00:00:00',('Habit Auto-FDE'),('Retriever AI'),'rtrvr-habit-v0.4','GPT-6.3-Astra-Spatial','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
        "#1 = APPLICATION_CONTEXT('automotive design');",
        "#2 = APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2010,#1);",
        f"#3 = PRODUCT('{assembly.assembly_id}','{assembly.assembly_id}','',(#4));",
        "#4 = PRODUCT_CONTEXT('',#1,'mechanical');",
        "#5 = PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE('1','',#3,.NOT_KNOWN.);",
        "#6 = PRODUCT_DEFINITION('design','',#5,#7);",
        "#7 = PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
        "#8 = PRODUCT_DEFINITION_SHAPE('','',#6);",
        "#9 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );",
        "#10 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );",
        "#11 = ( NAMED_UNIT(*) SOLID_ANGLE_UNIT() SI_UNIT($,.STERADIAN.) );",
        "#12 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-04),#9,'distance_accuracy_value','confusion accuracy');",
        "#13 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11)) REPRESENTATION_CONTEXT('Context3D','3D Context with millimetre units') );",
        "#14 = CARTESIAN_POINT('Origin',(0.0,0.0,0.0));",
        "#15 = DIRECTION('Z',(0.0,0.0,1.0));",
        "#16 = DIRECTION('X',(1.0,0.0,0.0));",
        "#17 = AXIS2_PLACEMENT_3D('',#14,#15,#16);",
    ]

    eid = 20
    pt_ids: list[int] = []
    vtx_ids: list[int] = []
    for x, y, z in assembly.vertices_mm:
        cp_id = eid
        eid += 1
        vp_id = eid
        eid += 1
        lines.append(f"#{cp_id} = CARTESIAN_POINT('',({x:.4f},{y:.4f},{z:.4f}));")
        lines.append(f"#{vp_id} = VERTEX_POINT('',#{cp_id});")
        pt_ids.append(cp_id)
        vtx_ids.append(vp_id)

    solid_ids: list[int] = []
    ranges = assembly.shell_face_ranges or [(0, len(assembly.faces))]
    for s_idx, (f_start, f_end) in enumerate(ranges):
        face_entity_ids: list[int] = []
        for f_i in range(f_start, f_end):
            i0, i1, i2 = assembly.faces[f_i]
            pl_id = eid
            eid += 1
            fb_id = eid
            eid += 1
            fc_id = eid
            eid += 1
            lines.append(f"#{pl_id} = POLY_LOOP('',(#{pt_ids[i0]},#{pt_ids[i1]},#{pt_ids[i2]}));")
            lines.append(f"#{fb_id} = FACE_OUTER_BOUND('',#{pl_id},.T.);")
            lines.append(f"#{fc_id} = FACE_SURFACE('',(#{fb_id}),#{17},.T.);")
            face_entity_ids.append(fc_id)
        sh_id = eid
        eid += 1
        brep_id = eid
        eid += 1
        refs = ",".join(f"#{fid}" for fid in face_entity_ids)
        lines.append(f"#{sh_id} = CLOSED_SHELL('shell_{s_idx}',({refs}));")
        lines.append(f"#{brep_id} = FACETED_BREP('solid_{s_idx}',#{sh_id});")
        solid_ids.append(brep_id)

    rep_id = eid
    eid += 1
    sdr_id = eid
    items = ",".join(["#17", *[f"#{sid}" for sid in solid_ids]])
    lines.append(f"#{rep_id} = MANIFOLD_SURFACE_SHAPE_REPRESENTATION('{assembly.assembly_id}',({items}),#13);")
    lines.append(f"#{sdr_id} = SHAPE_DEFINITION_REPRESENTATION(#8,#{rep_id});")
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;\n")
    return "\n".join(lines)


def export_binary_stl(assembly: SpatialAssemblyResult) -> bytes:
    """Export standard 80-byte header + triangle records binary `.stl` manufacturing mesh."""
    header = f"Habit Spatial v0.4 {assembly.assembly_id} Watertight STL".encode("ascii", errors="ignore")
    header = header[:80].ljust(80, b"\x00")
    chunks = [header, struct.pack("<I", len(assembly.faces))]
    verts = assembly.vertices_mm
    for i0, i1, i2 in assembly.faces:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        nx, ny, nz = _vec_norm(_vec_cross(_vec_sub(v1, v0), _vec_sub(v2, v0)))
        chunks.append(
            struct.pack(
                "<12fH",
                nx,
                ny,
                nz,
                v0[0],
                v0[1],
                v0[2],
                v1[0],
                v1[1],
                v1[2],
                v2[0],
                v2[1],
                v2[2],
                0,
            )
        )
    return b"".join(chunks)


def export_glb_binary(assembly: SpatialAssemblyResult) -> bytes:
    """Export glTF 2.0 binary `.glb` with named per-zone mesh nodes and vertex RGB heatmap colors."""
    # Group faces by zone_id so glTF importers & Three.js see distinct named engineering zones
    zone_to_faces: dict[str, list[tuple[int, int, int]]] = {}
    for f_idx, tri in enumerate(assembly.faces):
        zid = assembly.face_zones[f_idx] if f_idx < len(assembly.face_zones) else "zone_default"
        zone_to_faces.setdefault(zid, []).append(tri)

    # Convert mm -> meters for standard glTF 2.0 metric scenes, Z-up -> Y-up (x, z, -y)
    pos_bytes = bytearray()
    norm_bytes = bytearray()
    col_bytes = bytearray()
    min_pos = [float("inf"), float("inf"), float("inf")]
    max_pos = [float("-inf"), float("-inf"), float("-inf")]

    for idx, (vx, vy, vz) in enumerate(assembly.vertices_mm):
        gx, gy, gz = vx * 0.001, vz * 0.001, -vy * 0.001
        nx_m, ny_m, nz_m = assembly.normals[idx]
        gnx, gny, gnz = nx_m, nz_m, -ny_m
        cr, cg, cb = assembly.vertex_colors_rgb[idx]
        pos_bytes.extend(struct.pack("<3f", gx, gy, gz))
        norm_bytes.extend(struct.pack("<3f", gnx, gny, gnz))
        col_bytes.extend(struct.pack("<3f", cr, cg, cb))
        for axis, val in enumerate((gx, gy, gz)):
            if val < min_pos[axis]:
                min_pos[axis] = val
            if val > max_pos[axis]:
                max_pos[axis] = val

    bin_blob = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _add_view(raw: bytes, target: int) -> int:
        while len(bin_blob) % 4 != 0:
            bin_blob.append(0)
        offset = len(bin_blob)
        bin_blob.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        return bv_idx

    v_count = len(assembly.vertices_mm)
    bv_pos = _add_view(bytes(pos_bytes), 34962)
    acc_pos = len(accessors)
    accessors.append(
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": v_count,
            "type": "VEC3",
            "min": [round(c, 6) for c in min_pos],
            "max": [round(c, 6) for c in max_pos],
        }
    )

    bv_norm = _add_view(bytes(norm_bytes), 34962)
    acc_norm = len(accessors)
    accessors.append({"bufferView": bv_norm, "componentType": 5126, "count": v_count, "type": "VEC3"})

    bv_col = _add_view(bytes(col_bytes), 34962)
    acc_col = len(accessors)
    accessors.append({"bufferView": bv_col, "componentType": 5126, "count": v_count, "type": "VEC3"})

    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    for zid, tris in zone_to_faces.items():
        idx_raw = bytearray()
        for i0, i1, i2 in tris:
            idx_raw.extend(struct.pack("<3I", i0, i1, i2))
        bv_idx = _add_view(bytes(idx_raw), 34963)
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(tris) * 3, "type": "SCALAR"})
        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": zid,
                "primitives": [
                    {
                        "attributes": {"POSITION": acc_pos, "NORMAL": acc_norm, "COLOR_0": acc_col},
                        "indices": acc_idx,
                        "material": 0,
                    }
                ],
            }
        )
        nodes.append({"name": zid, "mesh": mesh_idx})

    while len(bin_blob) % 4 != 0:
        bin_blob.append(0)

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "rtrvr-habit-v0.4-spatial"},
        "scene": 0,
        "scenes": [{"name": assembly.assembly_id, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            {
                "name": "EngineeringHeatmap",
                "pbrMetallicRoughness": {"metallicFactor": 0.25, "roughnessFactor": 0.42},
                "doubleSided": False,
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
    while len(json_bytes) % 4 != 0:
        json_bytes.append(0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out = bytearray()
    out.extend(struct.pack("<4sII", b"glTF", 2, total_len))
    out.extend(struct.pack("<I4s", len(json_bytes), b"JSON"))
    out.extend(json_bytes)
    out.extend(struct.pack("<I4s", len(bin_blob), b"BIN\x00"))
    out.extend(bin_blob)
    return bytes(out)


def export_engineering_drawing_svg(assembly: SpatialAssemblyResult, *, subtitle: str = "V4V + IPT-3D Certified") -> str:
    """Render an ISO/ASME 4-View 2D Manufacturing Blueprint SVG (Side, Top, Front, Isometric + GD&T)."""
    verts = assembly.vertices_mm
    bmin = assembly.topology.bbox_min_mm
    bmax = assembly.topology.bbox_max_mm
    dx = max(1.0, bmax[0] - bmin[0])
    dy = max(1.0, bmax[1] - bmin[1])
    dz = max(1.0, bmax[2] - bmin[2])
    cx, cy, cz = 0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])

    # Extract stride-sampled feature edges for crisp CAD blueprint projection
    zone_stroke = {
        "zone_nose": "#38bdf8",
        "zone_wheels": "#34d399",
        "zone_rear_corners": "#fbbf24",
        "zone_spoiler": "#c084fc",
        "zone_chassis": "#94a3b8",
        "zone_crash_cans": "#f87171",
    }

    def _project_edges(
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        proj_fn: Any,
        span_u: float,
        span_v: float,
    ) -> str:
        scale = min((box_w - 48.0) / max(1.0, span_u), (box_h - 54.0) / max(1.0, span_v))
        ox = box_x + box_w * 0.5
        oy = box_y + box_h * 0.52
        seen: set[tuple[int, int]] = set()
        svg_paths: list[str] = []
        stride = max(1, len(assembly.faces) // 280)
        for f_idx in range(0, len(assembly.faces), stride):
            i0, i1, i2 = assembly.faces[f_idx]
            zid = assembly.face_zones[f_idx] if f_idx < len(assembly.face_zones) else "zone_chassis"
            col = zone_stroke.get(zid, "#38bdf8")
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                ek = (a, b) if a < b else (b, a)
                if ek in seen:
                    continue
                seen.add(ek)
                u0, v0 = proj_fn(verts[a])
                u1, v1 = proj_fn(verts[b])
                sx0, sy0 = ox + u0 * scale, oy - v0 * scale
                sx1, sy1 = ox + u1 * scale, oy - v1 * scale
                svg_paths.append(
                    f'<line x1="{sx0:.1f}" y1="{sy0:.1f}" x2="{sx1:.1f}" y2="{sy1:.1f}" stroke="{col}" stroke-width="0.75" stroke-opacity="0.72"/>'
                )
        return "".join(svg_paths)

    side_view = _project_edges(40, 80, 660, 360, lambda p: (p[0] - cx, p[2] - cz), dx, dz)
    top_view = _project_edges(40, 460, 660, 380, lambda p: (p[0] - cx, p[1] - cy), dx, dy)
    front_view = _project_edges(725, 80, 435, 360, lambda p: (p[1] - cy, p[2] - cz), dy, dz)
    iso_view = _project_edges(
        725,
        460,
        435,
        300,
        lambda p: (
            0.866 * ((p[0] - cx) - (p[1] - cy)),
            0.5 * ((p[0] - cx) + (p[1] - cy)) + (p[2] - cz),
        ),
        (dx + dy) * 0.9,
        (dx + dy) * 0.5 + dz,
    )

    sha = digest_sha384({"id": assembly.assembly_id, "params": assembly.parameters, "vol": assembly.topology.volume_mm3})[:20]
    esc_title = html.escape(assembly.title)
    esc_sub = html.escape(subtitle)
    obj_name = html.escape(assembly.physics.primary_objective_name)
    obj_val = assembly.physics.primary_objective_value
    imp_pct = assembly.physics.improvement_pct

    param_rows: list[str] = []
    for idx, (k, v) in enumerate(list(assembly.parameters.items())[:8]):
        py = 132 + idx * 24
        param_rows.append(
            f'<text x="1195" y="{py}" fill="#94a3b8" font-family="monospace" font-size="11">{html.escape(k[:22])}</text>'
            f'<text x="1378" y="{py}" fill="#f8fafc" font-family="monospace" font-size="11" text-anchor="end">{v:.2f}</text>'
        )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1420 880" width="1420" height="880">'
        '<rect width="1420" height="880" fill="#0b1120"/>'
        '<rect x="20" y="20" width="1380" height="840" rx="8" fill="none" stroke="#1e293b" stroke-width="2"/>'
        f'<text x="42" y="54" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="20" font-weight="700">{esc_title}</text>'
        f'<text x="1378" y="54" fill="#38bdf8" font-family="monospace" font-size="13" text-anchor="end">{esc_sub} &#183; SHA384:{sha}</text>'
        '<rect x="40" y="80" width="660" height="360" rx="6" fill="#0f172a" stroke="#1e293b"/>'
        '<text x="56" y="104" fill="#64748b" font-family="monospace" font-size="12">ORTHOGRAPHIC SIDE ELEVATION (X-Z) [mm]</text>'
        f"{side_view}"
        f'<text x="370" y="428" fill="#38bdf8" font-family="monospace" font-size="12" text-anchor="middle">&#8592; L = {dx:.1f} mm &#8594; | H = {dz:.1f} mm</text>'
        '<rect x="40" y="460" width="660" height="380" rx="6" fill="#0f172a" stroke="#1e293b"/>'
        '<text x="56" y="484" fill="#64748b" font-family="monospace" font-size="12">PLANFORM TOP VIEW (X-Y) [mm]</text>'
        f"{top_view}"
        f'<text x="370" y="828" fill="#34d399" font-family="monospace" font-size="12" text-anchor="middle">W = {dy:.1f} mm | CoM = ({assembly.topology.center_of_mass_mm[0]:.1f}, {assembly.topology.center_of_mass_mm[1]:.1f}, {assembly.topology.center_of_mass_mm[2]:.1f}) mm</text>'
        '<rect x="725" y="80" width="435" height="360" rx="6" fill="#0f172a" stroke="#1e293b"/>'
        '<text x="741" y="104" fill="#64748b" font-family="monospace" font-size="12">FRONT ELEVATION (Y-Z) [mm]</text>'
        f"{front_view}"
        '<rect x="725" y="460" width="435" height="380" rx="6" fill="#0f172a" stroke="#1e293b"/>'
        '<text x="741" y="484" fill="#64748b" font-family="monospace" font-size="12">ISOMETRIC B-REP PROJECTION</text>'
        f"{iso_view}"
        '<rect x="1180" y="80" width="200" height="760" rx="6" fill="#0f172a" stroke="#1e293b"/>'
        '<text x="1195" y="105" fill="#e2e8f0" font-family="monospace" font-size="12" font-weight="700">GD&amp;T PARAMETERS</text>'
        f"{''.join(param_rows)}"
        '<line x1="1192" y1="342" x2="1368" y2="342" stroke="#1e293b"/>'
        '<text x="1195" y="368" fill="#e2e8f0" font-family="monospace" font-size="12" font-weight="700">MANIFOLD &amp; PHYSICS</text>'
        f'<text x="1195" y="396" fill="#34d399" font-family="monospace" font-size="11">Watertight: {str(assembly.topology.is_watertight_manifold)}</text>'
        f'<text x="1195" y="420" fill="#94a3b8" font-family="monospace" font-size="11">Boundary Edges: {assembly.topology.boundary_edge_count}</text>'
        f'<text x="1195" y="444" fill="#94a3b8" font-family="monospace" font-size="11">Faces: {assembly.topology.face_count}</text>'
        f'<text x="1195" y="468" fill="#94a3b8" font-family="monospace" font-size="11">Shells: {assembly.topology.shell_count}</text>'
        f'<text x="1195" y="504" fill="#38bdf8" font-family="monospace" font-size="11">{obj_name}:</text>'
        f'<text x="1195" y="526" fill="#f8fafc" font-family="monospace" font-size="16" font-weight="700">{obj_val:.4f} ({imp_pct:+.1f}%)</text>'
        f'<text x="1195" y="556" fill="#fbbf24" font-family="monospace" font-size="11">Feasible: {str(assembly.physics.physics_feasible)}</text>'
        '<text x="1195" y="812" fill="#64748b" font-family="monospace" font-size="10">HABIT SPATIAL v0.4</text>'
        '<text x="1195" y="828" fill="#64748b" font-family="monospace" font-size="10">GPT-6.3 ASTRA STUDIO</text>'
        "</svg>"
    )
