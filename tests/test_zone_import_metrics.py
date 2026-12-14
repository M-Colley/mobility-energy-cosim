"""Observed feeder-cap diagnostics and headroom forecasts across energy backends."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest

from mecosim.adapters.citylearn.backend import CityLearnBackend, CityLearnDriver
from mecosim.core.protocols import ChargerTarget
from mecosim.energy.reference import ChargerSpec, EVSpec, ReferenceEnergyModel, ZoneProfile
from mecosim.scenarios.spec import OutageWindow

STEP_SECONDS = 900
STEP_HOURS = STEP_SECONDS / 3600
EAST_BASE_KW = np.array([6.0, 12.0, -4.0, 9.0, 3.0, 1000.0])
EAST_FLEET_KW = np.array([4.0, -8.0, 3.0, 3.0, 0.0, 1000.0])
EAST_CAP_KW = np.array([8.0, 8.0, 0.0, 8.0, math.inf])
WEST_BASE_KW = np.array([-3.0, 2.0, 7.0, 4.0, 2.0, 1000.0])
N_STEPS = len(EAST_CAP_KW)
EXPECTED = {
    "peak_raw_import_kw_east": 12.0,
    "import_excess_kwh_east": 1.5,
    "import_excess_hours_east": 0.5,
    "import_excess_baseline_kwh_east": 1.25,
    "import_excess_fleet_kwh_east": 1.25,
    "peak_raw_import_kw_west": 7.0,
    "import_excess_kwh_west": 0.0,
    "import_excess_hours_west": 0.0,
    "import_excess_baseline_kwh_west": 0.0,
    "import_excess_fleet_kwh_west": 0.0,
}


@pytest.mark.parametrize("field", ["start_s", "end_s", "max_import_kw"])
def test_limits_reject_nonfinite_input(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        OutageWindow(**{field: math.nan})


def test_exact_cap_roundoff_does_not_count_as_overload() -> None:
    baseline, cap = 9.956448355104628, 15.232371567702032
    profile = ZoneProfile(np.array([baseline]), np.zeros(1), max_import_kw=cap)
    model = ReferenceEnergyModel({"z": profile}, {"c": ChargerSpec("z")}, {"v": EVSpec(60)}, 60, 1)
    model.connect("c", "v")
    power = cap - baseline
    model.step({"c": ChargerTarget(power / 60, 60, power, "test")})
    assert model.kpis()["import_excess_hours_z"] == 0
    assert model.kpis()["import_excess_fleet_kwh_z"] == 0


def _reference_model() -> ReferenceEnergyModel:
    return ReferenceEnergyModel(
        {
            "east": ZoneProfile(
                np.maximum(EAST_BASE_KW, 0.0), np.maximum(-EAST_BASE_KW, 0.0), max_import_kw=EAST_CAP_KW
            ),
            "west": ZoneProfile(np.maximum(WEST_BASE_KW, 0.0), np.maximum(-WEST_BASE_KW, 0.0)),
        },
        {"charger": ChargerSpec("east", charge_efficiency=1.0, discharge_efficiency=1.0)},
        {"ev": EVSpec(50.0, 0.5)},
        step_seconds=STEP_SECONDS,
        n_steps=N_STEPS,
    )


def _citylearn_driver() -> CityLearnDriver:
    def building(name: str, baseline_kw: np.ndarray, fleet_kw: np.ndarray) -> SimpleNamespace:
        load = np.maximum(baseline_kw, 0.0) * STEP_HOURS
        pv = np.maximum(-baseline_kw, 0.0) * STEP_HOURS
        zeros = np.zeros_like(load)
        return SimpleNamespace(
            name=name,
            energy_simulation=SimpleNamespace(
                non_shiftable_load=load,
                solar_generation=pv,
                cooling_demand=zeros,
                heating_demand=zeros,
                dhw_demand=zeros,
            ),
            pv=SimpleNamespace(get_generation=lambda irradiance: irradiance),
            carbon_intensity=SimpleNamespace(carbon_intensity=zeros),
            pricing=SimpleNamespace(electricity_pricing=zeros),
            net_electricity_consumption=(baseline_kw + fleet_kw) * STEP_HOURS,
            solar_generation=-pv,
            electric_vehicle_chargers=[
                SimpleNamespace(charger_id=f"{name}_charger", electricity_consumption=fleet_kw * STEP_HOURS)
            ],
        )

    east = building("east1", EAST_BASE_KW, EAST_FLEET_KW)
    west = building("west1", WEST_BASE_KW, np.zeros_like(WEST_BASE_KW))
    env = SimpleNamespace(
        seconds_per_time_step=STEP_SECONDS,
        time_step=0,
        buildings=[east, west],
        electric_vehicles=[],
        net_electricity_consumption=east.net_electricity_consumption + west.net_electricity_consumption,
    )
    driver = CityLearnDriver.__new__(CityLearnDriver)
    driver.env = env
    driver.zone_buildings = {"east": ["east1"], "west": ["west1"]}
    driver.zone_import_caps_kw = {"east": EAST_CAP_KW}
    driver.deficit_zones = ("east",)
    driver.backend = CityLearnBackend(env, driver.zone_buildings, zone_import_caps_kw=driver.zone_import_caps_kw)
    return driver


@pytest.mark.parametrize("build_driver", [_reference_model, _citylearn_driver])
def test_zone_headroom_forecast_uses_signed_nonfleet_power(
    build_driver: Callable[[], ReferenceEnergyModel | CityLearnDriver],
) -> None:
    backend = build_driver().backend
    east = backend.zone_state("east", 0, N_STEPS)
    assert east.import_headroom_forecast_kw == (2.0, 0.0, 4.0, 0.0, math.inf)
    assert east.deficit_forecast_kwh == (1.5, 3.0, 0.0, 2.25, 0.75)
    assert east.surplus_forecast_kwh == (0.0, 0.0, 1.0, 0.0, 0.0)
    assert backend.zone_state("west", 0, N_STEPS).import_headroom_forecast_kw == (math.inf,) * N_STEPS
    assert backend.zone_state("east", 0, 0).import_headroom_forecast_kw == (2.0,)


def test_reference_zone_import_metrics() -> None:
    model = _reference_model()
    initial = model.kpis()
    assert {key: initial[key] for key in EXPECTED} == dict.fromkeys(EXPECTED, 0.0)
    model.connect("charger", "ev")
    for power in EAST_FLEET_KW[:N_STEPS]:
        model.step({"charger": ChargerTarget(power * STEP_HOURS, STEP_SECONDS, power, "test")})

    observed = model.kpis()
    assert {key: observed[key] for key in EXPECTED} == pytest.approx(EXPECTED)
    assert observed["import_kwh_east"] == pytest.approx(5.75)
    assert observed["unserved_energy_kwh"] == pytest.approx(1.5)
    assert observed["unserved_baseline_kwh"] == pytest.approx(1.25)
    model.reset(None)
    reset = model.kpis()
    assert {key: reset[key] for key in EXPECTED} == dict.fromkeys(EXPECTED, 0.0)


@pytest.mark.parametrize("west_has_inf_caps", [False, True])
def test_citylearn_zone_import_metrics(west_has_inf_caps: bool) -> None:
    driver = _citylearn_driver()
    if west_has_inf_caps:
        driver.zone_import_caps_kw["west"] = np.full(N_STEPS, math.inf)
    initial = driver.kpis_light()
    assert {key: initial[key] for key in EXPECTED} == dict.fromkeys(EXPECTED, 0.0)

    driver.env.time_step = N_STEPS
    observed = driver.kpis_light()
    assert {key: observed[key] for key in EXPECTED} == pytest.approx(EXPECTED)
    assert observed["import_kwh_east"] == pytest.approx(5.75)
    assert observed["unserved_energy_kwh"] == pytest.approx(1.5)
    assert observed["unserved_baseline_kwh"] == pytest.approx(1.25)
