"""TrotroCool-48 Milestone M2 Physics, Thermal, Airflow, and Power Simulation Suite."""

from __future__ import annotations

from sim.duct_airflow import DuctAirflowResult, run_duct_airflow
from sim.power_duty_cycle import PowerDutyCycleResult, run_power_duty_cycle
from sim.psychrometrics import PsychrometricsResult, run_psychrometrics
from sim.thermal_load import ThermalLoadResult, run_thermal_load
from sim.trade_study import TradeStudyResult, run_trade_study
from sim.transient_cabin import TransientCabinResult, run_transient_cabin

__all__ = [
    "DuctAirflowResult",
    "PowerDutyCycleResult",
    "PsychrometricsResult",
    "ThermalLoadResult",
    "TradeStudyResult",
    "TransientCabinResult",
    "run_duct_airflow",
    "run_power_duty_cycle",
    "run_psychrometrics",
    "run_thermal_load",
    "run_trade_study",
    "run_transient_cabin",
]
