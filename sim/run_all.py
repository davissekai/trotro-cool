"""CLI orchestration entrypoint for Milestone M2 TrotroCool-48 simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import CoolProp

from sim.duct_airflow import run_duct_airflow
from sim.plotting import generate_all_figures
from sim.power_duty_cycle import run_power_duty_cycle
from sim.psychrometrics import run_psychrometrics
from sim.stripdown import run_stripdown_analysis
from sim.thermal_load import run_thermal_load
from sim.trade_study import run_trade_study
from sim.transient_cabin import run_transient_cabin
from spec.schema import DEFAULT_SPEC_PATH, load_system_params

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "sim"


def run_all_simulations(
    spec_path: Path | str = DEFAULT_SPEC_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    render_plots: bool = True,
) -> dict[str, Any]:
    """Execute F02-F07 simulation pipeline deterministically and persist outputs."""
    params = load_system_params(spec_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"

    psychro = run_psychrometrics(params)
    thermal = run_thermal_load(params, psychro)
    trade = run_trade_study(params, psychro, thermal)
    transient = run_transient_cabin(params, psychro, thermal)
    ducts = run_duct_airflow(params, psychro)
    power = run_power_duty_cycle(params)
    stripdown = run_stripdown_analysis(params)

    summary_path = out_dir / "simulation_summary.json"
    summary: dict[str, Any] = {
        "metadata": {
            "project_name": params.metadata.project_name,
            "ssot_version": params.metadata.version,
            "schema_version": params.metadata.schema_version,
            "hero_sku": params.metadata.hero_sku,
            "coolprop_version": str(CoolProp.__version__),
            "generated_by": "sim.run_all",
        },
        "f02_psychrometrics": psychro.to_dict(),
        "f03_thermal_load": thermal.to_dict(),
        "f04_trade_study": trade.to_dict(),
        "f05_transient_cabin": transient.to_dict(),
        "f06_duct_airflow": ducts.to_dict(),
        "f07_power_duty_cycle": power.to_dict(),
        "stripdown_variants": stripdown,
        "artifacts": {
            "summary_json_path": str(summary_path),
            "figures": [],
        },
    }

    if render_plots:
        fig_paths = generate_all_figures(summary, figures_dir)
        summary["artifacts"]["figures"] = fig_paths

    # Strict finite-number JSON dump (zero NaN/Inf permitted)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    summary_path.write_text(payload, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`python -m sim.run_all`)."""
    parser = argparse.ArgumentParser(
        description="Run TrotroCool-48 M2 physics, thermal, airflow, and power simulations."
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_SPEC_PATH,
        help="Path to system_params.json (default: spec/system_params.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for simulation_summary.json and figures/",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip rendering matplotlib PNG/SVG figures for fast JSON-only runs.",
    )
    args = parser.parse_args(argv)

    summary = run_all_simulations(
        spec_path=args.spec,
        output_dir=args.output_dir,
        render_plots=not args.no_plots,
    )
    hero_key = summary["metadata"]["hero_sku"]
    f03_hero = summary["f03_thermal_load"]["skus"][hero_key]["cases"]["a1"]["passive_plus_erv"]
    f05_hero = summary["f05_transient_cabin"]["skus"][hero_key]["case_a1"]["metrics"]
    f06_hero = summary["f06_duct_airflow"]["skus"][hero_key]
    f07_hero = summary["f07_power_duty_cycle"]["skus"][hero_key]
    print(
        f"[PASS] TrotroCool-48 M2 Simulations complete -> {summary['artifacts']['summary_json_path']}\n"
        f"  Hero ({hero_key}): Case A1 load {f03_hero['total_load_kw']:.2f} kW (-{f03_hero['reduction_pct']:.1f}%), "
        f"60-min T={f05_hero['t_60min_c']:.2f} C (SET {f05_hero['set_60min_c']:.2f} C), "
        f"CO2={f05_hero['peak_co2_ppm']:.0f} ppm, cond={f05_hero['steady_condensate_l_hr']:.2f} L/hr\n"
        f"  Ducts: maldist={f06_hero['balanced']['maldistribution_pct']:.2f}%, "
        f"v_head={f06_hero['balanced']['mean_head_jet_v_m_s']:.2f} m/s, "
        f"dBA={f06_hero['cabin_acoustic_dba']:.1f}\n"
        f"  Power: Engine-OFF={f07_hero['engine_off_jam_endurance_min']:.1f} min, "
        f"Tier-1 min SoC={f07_hero['tier1_min_soc_pct']:.1f}%, "
        f"Figures={len(summary['artifacts']['figures'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
