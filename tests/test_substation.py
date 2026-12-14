"""Substation forecasts, shared charging budgets, passenger dispatch and the paired demo."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples.substation_demo.compare import compare
from mecosim.core.entities import RideRequest
from mecosim.core.protocols import DispatchTaxi, EnergyStop
from mecosim.policies.substation import SubstationCharging
from tests.test_orchestrator import make
from tests.test_policies import context, obs, vstate


def test_wait_or_relocate_without_solar_and_respect_arrival_time() -> None:
    state = obs([vstate("av0", "0,0", soc=0.24)])
    # East is a two-minute drive away and will have 7 kW spare upon arrival.
    state.zones["west"].import_headroom_forecast_kw = (0.0,) * 60
    state.zones["east"].import_headroom_forecast_kw = (0.0, 0.0) + (7.0,) * 58
    fixed = SubstationCharging(fixed_hub="rich", recharge_target_soc=0.31)
    fixed.reset(context())
    assert fixed.decide(state) == []
    flexible = SubstationCharging(recharge_target_soc=0.31)
    flexible.reset(context())
    (cmd,) = flexible.decide(state)
    assert isinstance(cmd, EnergyStop) and cmd.hub_id == "poor" and cmd.power_kw == 7.0
    assert cmd.energy_kwh == pytest.approx(((0.31 - 0.24) * 60 + 1.2 * 0.24) / 0.95)
    state.zones["west"].import_headroom_forecast_kw = (11.0,) * 60
    assert fixed.decide(state)[0].hub_id == "rich"
    assert flexible.decide(state)[0].hub_id == "rich"


def test_two_hubs_on_same_substation_share_one_budget() -> None:
    ctx = context()
    hubs = {name: replace(hub, zone="west", plugs=1, charger_ids=()) for name, hub in ctx.hubs.items()}
    policy = SubstationCharging(recharge_target_soc=0.31)
    policy.reset(replace(ctx, hubs=hubs))
    state = obs([vstate("av0", "0,0", soc=0.23), vstate("av1", "6,0", soc=0.24)])
    for hub in state.hubs.values():
        hub.free_plugs = 1
    state.zones["west"].import_headroom_forecast_kw = (15.0,) * 60
    commands = policy.decide(state)
    assert [(c.hub_id, c.power_kw) for c in commands] == [("rich", 11.0), ("poor", 4.0)]
    state.zones["west"].import_headroom_forecast_kw = (11.0,) * 60
    assert len(policy.decide(state)) == 1


def test_partial_charge_ends_before_cap_falls_and_avoids_unreachable_depot() -> None:
    state = obs([vstate("av0", "0,0", soc=0.24)])
    state.zones["west"].import_headroom_forecast_kw = (8.0,) * 5 + (0.0,) * 55
    state.zones["east"].import_headroom_forecast_kw = (0.0,) * 60
    policy = SubstationCharging(min_start_kw=1.4)
    policy.reset(context())
    (cmd,) = policy.decide(state)
    assert cmd.energy_kwh == pytest.approx(policy.context.session_model.deliverable_energy_kwh(300, 8))
    state.zones["west"].import_headroom_forecast_kw = (1.0,) * 60
    state.zones["east"].import_headroom_forecast_kw = (11.0,) * 60
    state.vehicles["av0"].soc = 0.001
    assert policy.decide(state) == []


def test_accessible_request_stays_open_without_blocking_others() -> None:
    policy = SubstationCharging(accessible_vehicles=["av1"], accessible_requests=["p0"])
    policy.reset(context())
    requests = [RideRequest(f"r{i}", (f"p{i}",), "0,0", "1,0", i, i) for i in range(2)]
    state = obs([vstate("av0", "0,0")], requests=requests)
    assert policy.decide(state) == [DispatchTaxi("av0", ("r1",))]
    state = obs([vstate("av0", "0,0"), vstate("av1", "5,0")], requests=requests)
    assert policy.decide(state) == [DispatchTaxi("av1", ("r0",)), DispatchTaxi("av0", ("r1",))]


def test_recheck_falling_cap_before_transfer_and_reconcile_realised_soc() -> None:
    # Two independently scheduled sessions arrive on different plugs behind one substation.
    commands = [EnergyStop("av0", "rich", 2, "charge"), EnergyStop("av1", "poor", 2, "charge")]
    orch, mob, model = make({0.0: commands}, n_steps=15, soc=0.4)
    orch.hubs["poor"] = replace(orch.hubs["poor"], zone="west")
    model.chargers["poor_c0"] = replace(model.chargers["poor_c0"], zone="west")
    model.zones["west"].load_kw[:] = 10
    model.zones["west"].pv_kw[:] = 0
    model.zones["west"].max_import_kw = np.array([32.0] * 4 + [15.0] * 4 + [10.0] * 7)
    orch.config.enforce_import_limits = True
    orch.run(model)
    rows = model.history
    assert rows[3]["west_ev_kwh"] == pytest.approx(22 / 60)
    assert rows[4]["west_ev_kwh"] == pytest.approx(5 / 60)
    assert all(row["west_ev_kwh"] == 0 for row in rows[8:])
    assert model.kpis()["import_excess_fleet_kwh_west"] == pytest.approx(0)
    assert orch.log.of_kind("charging_limited")
    for session in orch.sessions.values():
        assert 0 < session.measured_terminal_kwh < 2
        assert mob.v[session.vehicle_id].soc == pytest.approx(session.soc_arrival + session.measured_battery_kwh / 60)


@pytest.mark.sumo
@pytest.mark.parametrize("citylearn", [False, pytest.param(True, marks=pytest.mark.citylearn)])
def test_paired_substation_runs(tmp_path: Path, citylearn: bool) -> None:
    if citylearn:
        pytest.importorskip("citylearn.mobility")
    comparison = compare(tmp_path, citylearn=citylearn)
    assert (comparison["teleports"] == 0).all()
    assert (comparison["requests"] == 12).all()
    assert (comparison["accessible_requests"] == 3).all()
    assert (comparison["incompatible"] == 0).all()
    assert (comparison.filter(like="import_excess_fleet_kwh_") < 1e-6).all().all()
    assert (comparison[["early", "late", "on_time", "incompatible", "missed"]].sum(axis=1) == 12).all()
    for arm, depot in (("fixed", "home"), ("flexible", "alternative")):
        first = pd.read_csv(tmp_path / arm / "sessions.csv").iloc[0]
        assert first.hub_id == depot and first.measured_terminal_kwh > 0
        assert (first.command_time_s >= 900) == (arm == "fixed")
        pickups = pd.read_csv(tmp_path / arm / "pickups.csv")
        accessible = pickups[pickups.requires_accessible]
        assert set(accessible.vehicle_id.dropna()) <= {"wav_0"}


@pytest.mark.sumo
def test_extra_route_queries_do_not_change_unconstrained_pickups(tmp_path: Path) -> None:
    comparison = compare(tmp_path, unconstrained=True)
    for arm in ("fixed", "flexible"):
        assert pd.read_csv(tmp_path / arm / "sessions.csv").iloc[0].hub_id == "home"
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "fixed" / "pickups.csv"),
        pd.read_csv(tmp_path / "flexible" / "pickups.csv"),
    )
    assert comparison.driving_energy_kwh.nunique() == 1
