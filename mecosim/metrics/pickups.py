"""Pickup reliability for SUMO's generated taxi requests."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Collection
from decimal import Decimal, InvalidOperation
from math import isfinite, nan
from pathlib import Path

import pandas as pd

_COLUMNS = {
    "person_id": "string",
    "scheduled_depart_s": "float64",
    "window_end_s": "float64",
    "pickup_s": "float64",
    "vehicle_id": "string",
    "requires_accessible": "bool",
    "status": "string",
}


def _require_id(value: str | None, field: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ValueError(f"Invalid {field} ID: {value!r}")
    return value


def _id_set(values: Collection[str], field: str) -> set[str]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{field} must be a collection of IDs")
    return {_require_id(value, field) for value in values}


def _records(path: Path, root_tag: str, tag: str) -> dict[str, ET.Element]:
    root = ET.parse(path).getroot()
    if root.tag != root_tag:
        raise ValueError(f"{path} must contain a <{root_tag}> root, found <{root.tag}>")
    records = {}
    for node in root.iterfind(tag):
        person_id = _require_id(node.get("id"), tag)
        if person_id in records:
            raise ValueError(f"Duplicate <{tag}> ID {person_id!r} in {path}")
        records[person_id] = node
    return records


def _seconds(value: str | float | None, field: str) -> Decimal:
    try:
        seconds = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{field} must be finite numeric seconds, got {value!r}") from exc
    if not seconds.is_finite() or not isfinite(float(seconds)):
        raise ValueError(f"{field} must be finite numeric seconds, got {value!r}")
    return seconds


def evaluate_pickups(
    person_file: Path,
    tripinfo: Path,
    *,
    window_s: float,
    accessible_vehicles: Collection[str] = (),
    accessible_requests: Collection[str] = (),
) -> pd.DataFrame:
    """Evaluate one pickup per scheduled person, in route-file order.

    The inclusive window starts at the scheduled person departure. SUMO records
    a departure when the taxi leaves the pickup stop. The first ride's departure
    in tripinfo is the pickup-time proxy. Enable
    ``--tripinfo-output.write-unfinished`` to retain active rides. Requests without
    a recorded ride departure are marked ``missed``. Use ``window_end_s`` and
    the run end to select requests with full follow-up.
    Accessibility requirements use the original person IDs. A recorded boarding
    in an incompatible vehicle takes precedence over timing in ``status``.
    """
    window = _seconds(window_s, "window_s")
    if window < 0:
        raise ValueError("window_s must be nonnegative")
    persons = _records(person_file, "routes", "person")
    observed = _records(tripinfo, "tripinfos", "personinfo")
    required = _id_set(accessible_requests, "accessible_requests")
    accessible = _id_set(accessible_vehicles, "accessible_vehicles")
    if unknown := required.difference(persons):
        raise ValueError(f"Unknown accessible_requests person IDs: {sorted(unknown)}")

    rows = []
    for person_id, person in persons.items():
        scheduled = _seconds(person.get("depart"), f"person {person_id!r} depart")
        if scheduled < 0:
            raise ValueError(f"person {person_id!r} depart must be nonnegative")
        window_end = scheduled + window
        if not isfinite(float(window_end)):
            raise ValueError(f"person {person_id!r} pickup window end must be finite")
        requires_accessible = person_id in required
        status, pickup_s, vehicle_id = "missed", nan, None
        ride = observed[person_id].find("ride") if person_id in observed else None
        if ride is not None:
            pickup = _seconds(ride.get("depart"), f"person {person_id!r} ride depart")
            if pickup < 0 and pickup != -1:
                raise ValueError(f"person {person_id!r} ride depart must be nonnegative or -1")
            if pickup >= 0:
                pickup_s = float(pickup)
                vehicle_id = _require_id(ride.get("vehicle"), f"person {person_id!r} pickup vehicle")
                if requires_accessible and vehicle_id not in accessible:
                    status = "incompatible"
                elif pickup < scheduled:
                    status = "early"
                elif pickup > window_end:
                    status = "late"
                else:
                    status = "on_time"
        rows.append((person_id, float(scheduled), float(window_end), pickup_s, vehicle_id, requires_accessible, status))

    return pd.DataFrame(rows, columns=list(_COLUMNS)).astype(_COLUMNS)
