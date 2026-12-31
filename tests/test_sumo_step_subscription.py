"""Verify that subscriber and polling paths observe the same SUMO time steps."""

from unittest.mock import Mock

import pytest
import traci.constants as tc
from traci.exceptions import TraCIException

from mecosim.adapters.sumo import SumoFederate, SumoFederateConfig
from mecosim.adapters.sumo.connection import SumoConnection


def connection(monkeypatch, backend="traci", owned=True, clients=1, rejected=False):
    api = Mock()
    api.getVersion.return_value = (22, "SUMO 1.29.0")
    sim = api.simulation
    sim.getTime.return_value = 0.0
    api.simulationStep.side_effect = lambda: setattr(sim.getTime, "return_value", sim.getTime.return_value + 0.05)
    if rejected:
        sim.subscribe.side_effect = TraCIException("unsupported variable")
    sim.getStopEndingVehiclesIDList.return_value = ("av",)
    sim.getStopStartingVehiclesIDList.return_value = ("av",)
    sim.getArrivedPersonIDList.return_value = ("rider",)
    sim.getStartingTeleportNumber.return_value = 2
    api.vehicle.getStops.return_value = [Mock(stoppingPlaceID="next")]
    api.vehicle.getParameter.return_value = "1000"
    api.vehicle.getDistance.return_value = 100
    api.vehicle.getPersonIDList.return_value = ("passenger",)
    conn = SumoConnection(api, backend, None, tc, (TraCIException,), owned)
    monkeypatch.setattr("mecosim.adapters.sumo.federate.open_connection", lambda _: conn)
    cfg = SumoFederateConfig()
    cfg.connection.num_clients = clients
    fed = SumoFederate(cfg, {"av": Mock()}, {})
    fed.start()
    return fed, sim


def test_step_subscription_matches_polling_across_reload(monkeypatch):
    fed, sim = connection(monkeypatch)
    values = {
        tc.VAR_TIME: 0.05,
        tc.VAR_STOP_ENDING_VEHICLES_IDS: ("av",),
        tc.VAR_STOP_STARTING_VEHICLES_IDS: ("av",),
        tc.VAR_ARRIVED_PERSONS_IDS: ("rider",),
        tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER: 2,
    }
    assert set(sim.subscribe.call_args.args[0]) == set(values)
    sim.getSubscriptionResults.return_value = values
    events = fed.advance(1, stop_on_event=True)
    assert len(events) == 3 and fed.teleports == 2 and fed.arrived_persons == [(0.05, "rider")]
    sim.getStopEndingVehiclesIDList.assert_not_called()
    sim.getStopStartingVehiclesIDList.assert_not_called()
    sim.getArrivedPersonIDList.assert_not_called()
    sim.getStartingTeleportNumber.assert_not_called()
    for incomplete in (None, {}, {tc.VAR_TIME: 99.0}):
        fed.rewind()
        sim.getTime.return_value = 0.0
        sim.getSubscriptionResults.return_value = incomplete
        assert fed.advance(1, stop_on_event=True) == events
        assert fed.teleports == 2 and fed.arrived_persons == [(0.05, "rider")]
    assert sim.subscribe.call_count == 4
    assert sim.getSubscriptionResults.call_count == 4
    assert sim.getArrivedPersonIDList.call_count == 3


def test_missing_step_polls_once_then_resumes_subscription(monkeypatch):
    fed, sim = connection(monkeypatch)
    sim.getStopEndingVehiclesIDList.return_value = ()
    sim.getStopStartingVehiclesIDList.return_value = ()
    sim.getSubscriptionResults.side_effect = [
        {
            tc.VAR_TIME: 0.05,
            tc.VAR_STOP_ENDING_VEHICLES_IDS: (),
            tc.VAR_STOP_STARTING_VEHICLES_IDS: (),
            tc.VAR_ARRIVED_PERSONS_IDS: ("first",),
            tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER: 1,
        },
        {tc.VAR_TIME: 99.0, tc.VAR_ARRIVED_PERSONS_IDS: ("stale",)},
        {
            tc.VAR_TIME: 0.15,
            tc.VAR_STOP_ENDING_VEHICLES_IDS: (),
            tc.VAR_STOP_STARTING_VEHICLES_IDS: (),
            tc.VAR_ARRIVED_PERSONS_IDS: ("last",),
            tc.VAR_TELEPORT_STARTING_VEHICLES_NUMBER: 4,
        },
    ]
    events = fed.advance(0.15)
    assert [event.persons for event in events] == [("first",), ("rider",), ("last",)]
    assert fed.arrived_persons == [(0.05, "first"), (0.1, "rider"), (0.15, "last")]
    assert fed.teleports == 7
    assert sim.getSubscriptionResults.call_count == 3
    sim.subscribe.assert_called_once()
    sim.getStopEndingVehiclesIDList.assert_called_once()
    sim.getStopStartingVehiclesIDList.assert_called_once()
    sim.getArrivedPersonIDList.assert_called_once()
    sim.getStartingTeleportNumber.assert_called_once()


@pytest.mark.parametrize("config", [{"backend": "libsumo"}, {"clients": 2}, {"owned": False}, {"rejected": True}])
def test_other_connections_keep_polling(monkeypatch, config):
    fed, sim = connection(monkeypatch, **config)
    assert len(fed.advance(0.1)) == 6
    assert sim.subscribe.call_count == int(config.get("rejected", False))
    sim.getSubscriptionResults.assert_not_called()
    assert fed.teleports == 4
    assert fed.arrived_persons == [(0.05, "rider"), (0.1, "rider")]
