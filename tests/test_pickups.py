from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from mecosim.adapters.sumo.connection import SumoConnectionConfig, open_connection
from mecosim.metrics.pickups import evaluate_pickups
from tests.sumo_helpers import tiny_built


def _write_inputs(tmp_path: Path, persons: str, output: str) -> tuple[Path, Path]:
    person_file = tmp_path / "persons.rou.xml"
    tripinfo = tmp_path / "tripinfo.xml"
    person_file.write_text(f"<routes>{persons}</routes>", encoding="utf-8")
    tripinfo.write_text(f"<tripinfos>{output}</tripinfos>", encoding="utf-8")
    return person_file, tripinfo


def test_pickups_cover_scheduled_requests_and_inclusive_window(tmp_path: Path) -> None:
    ids = ["start", "end", "early", "late", "wrong_taxi", "waiting", "absent", "no_ride"]
    person_file, tripinfo = _write_inputs(
        tmp_path,
        "".join(f'<person id="{person_id}" depart="0.10"><ride lines="taxi"/></person>' for person_id in ids),
        """
        <personinfo id="late" depart="0.10"><ride vehicle="av0" depart="0.81"/></personinfo>
        <personinfo id="end" depart="0.12"><ride vehicle="av1" depart="0.80" arrival="-1"/></personinfo>
        <personinfo id="early" depart="0.09"><ride vehicle="av0" depart="0.09"/></personinfo>
        <personinfo id="wrong_taxi" depart="0.10"><ride vehicle="av0" depart="0.81"/></personinfo>
        <personinfo id="start" depart="0.10"><ride vehicle="av0" depart="0.10"/></personinfo>
        <personinfo id="waiting" depart="0.10"><ride vehicle="NULL" depart="-1" arrival="-1"/></personinfo>
        <personinfo id="no_ride" depart="0.10"><walk depart="0.10" arrival="0.20"/></personinfo>
        <personinfo id="unrelated" depart="0.10"><ride vehicle="av1" depart="0.20"/></personinfo>
        <tripinfo id="av0" depart="0.10"/>
        """,
    )
    pickups = evaluate_pickups(
        person_file,
        tripinfo,
        window_s=0.7,
        accessible_vehicles={"av1"},
        accessible_requests={"end", "wrong_taxi", "absent"},
    ).set_index("person_id")

    assert pickups.index.tolist() == ids
    assert pickups["window_end_s"].tolist() == [0.8] * len(ids)
    assert pickups["status"].tolist() == [
        "on_time",
        "on_time",
        "early",
        "late",
        "incompatible",
        "missed",
        "missed",
        "missed",
    ]
    assert pickups["requires_accessible"].tolist() == [False, True, False, False, True, False, True, False]
    assert pickups.loc["end", "pickup_s"] == 0.8
    assert pickups.loc["end", "vehicle_id"] == "av1"
    assert pickups.loc[["waiting", "absent", "no_ride"], ["pickup_s", "vehicle_id"]].isna().all().all()


@pytest.mark.parametrize("window", [-1.0, float("nan"), float("inf")])
def test_pickups_reject_invalid_windows(tmp_path: Path, window: float) -> None:
    with pytest.raises(ValueError, match="window_s"):
        evaluate_pickups(*_write_inputs(tmp_path, "", ""), window_s=window)


@pytest.mark.parametrize(
    ("persons", "output", "error"),
    [
        ('<person depart="0"/>', "", "Invalid person ID"),
        ('<person id="p" depart="0"/><person id="p" depart="1"/>', "", "Duplicate <person> ID"),
        ('<person id="p" depart="triggered"/>', "", "person 'p' depart"),
        ('<person id="p" depart="0"/>', '<personinfo id="p"/><personinfo id="p"/>', "Duplicate <personinfo> ID"),
        ('<person id="p" depart="0"/>', '<personinfo id="p"><ride depart="nan"/></personinfo>', "ride depart"),
        ('<person id="p" depart="0"/>', '<personinfo id="p"><ride depart="1"/></personinfo>', "pickup vehicle ID"),
    ],
)
def test_pickups_reject_invalid_xml_fields(tmp_path: Path, persons: str, output: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        evaluate_pickups(*_write_inputs(tmp_path, persons, output), window_s=0.0)


def test_pickups_reject_unknown_accessible_request_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown accessible_requests person IDs"):
        evaluate_pickups(*_write_inputs(tmp_path, "", ""), window_s=0.0, accessible_requests={"unknown"})


@pytest.mark.sumo
def test_pickups_use_sumo_ride_departure_before_dropoff(tmp_path: Path) -> None:
    built = tiny_built(tmp_path, **{"demand.ride_period_s": 5000})
    person_file = next(path for path in built.route_files if path.name == "persons.rou.xml")
    output = tmp_path / "sumo"
    args = built.sumo_args(output, ["--tripinfo-output.write-unfinished", "true"])
    conn = open_connection(SumoConnectionConfig(args=args, backend="traci"))
    try:
        dispatched = False
        for _ in range(1200):
            conn.api.simulationStep()
            if "av0" not in conn.api.vehicle.getIDList():
                continue
            if not dispatched and (requests := conn.api.person.getTaxiReservations(0)):
                conn.api.vehicle.dispatchTaxi("av0", [requests[0].id])
                dispatched = True
            if conn.api.vehicle.getPersonIDList("av0") and not conn.api.vehicle.isStopped("av0"):
                break
        else:
            pytest.fail("SUMO did not depart with the generated rider")
    finally:
        conn.close()

    tripinfo = output / "tripinfo.xml"
    ride = ET.parse(tripinfo).find("personinfo/ride")
    assert ride is not None and float(ride.attrib["arrival"]) == -1.0
    pickup = evaluate_pickups(person_file, tripinfo, window_s=1200.0).iloc[0]
    assert pickup["status"] == "on_time"
    assert pickup["vehicle_id"] == "av0"
    assert pickup["pickup_s"] == float(ride.attrib["depart"]) > pickup["scheduled_depart_s"]
