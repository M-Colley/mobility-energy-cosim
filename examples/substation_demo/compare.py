"""Paired SUMO runs with the same requests, fleet, charging rule and local import limits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mecosim.metrics.pickups import evaluate_pickups
from mecosim.runner import run_scenario
from mecosim.scenarios.build import build_scenario
from mecosim.scenarios.spec import ScenarioSpec


def compare(
    out: Path, *, citylearn: bool = False, backend: str = "libsumo", unconstrained: bool = False
) -> pd.DataFrame:
    """Run both arms against one generated scenario and save per-request outcomes and grid KPIs."""
    spec = ScenarioSpec.from_yaml(Path(__file__).with_name("scenario.yaml"))
    if citylearn:
        spec = spec.with_overrides({"energy.backend": "citylearn"})
    if unconstrained:
        spec = spec.with_overrides({"energy.outages": []})
    built = build_scenario(spec, out / "scenario")
    # Assumed mobility requirements, indexed by passenger ID in the shared input file.
    access = {"accessible_vehicles": ["wav_0"], "accessible_requests": ["p3", "p6", "p9"]}
    rows = []
    for arm, fixed in (("fixed", "home"), ("flexible", None)):
        params = dict(access, fixed_hub=fixed, min_start_kw=1.4, recharge_below_soc=0.25, recharge_target_soc=0.27)
        result = run_scenario(built, "substation", params, out_dir=out / arm, sumo_backend=backend)
        pickups = evaluate_pickups(
            built.out_dir / "persons.rou.xml",
            result.output_dir / "sumo" / "tripinfo.xml",
            window_s=spec.demand.max_passenger_delay_s,
            **access,
        )
        if (pickups.window_end_s >= spec.simulation.episode_begin_s + spec.simulation.duration_s).any():
            raise ValueError("Some pickup windows extend beyond follow-up. End requests earlier or allow more time.")
        pickups.to_csv(result.output_dir / "pickups.csv", index=False)
        on_time = pickups.status == "on_time"
        rows.append(
            {
                "arm": arm,
                "requests": len(pickups),
                "on_time": int(on_time.sum()),
                "early": int((pickups.status == "early").sum()),
                "late": int((pickups.status == "late").sum()),
                "missed": int((pickups.status == "missed").sum()),
                "incompatible": int((pickups.status == "incompatible").sum()),
                "accessible_requests": int(pickups.requires_accessible.sum()),
                "accessible_on_time": int((pickups.requires_accessible & on_time).sum()),
                **{
                    key: value
                    for key, value in result.metrics.items()
                    if key.startswith(("peak_raw_import_kw_", "import_excess_"))
                    or key in ("driving_energy_kwh", "ev_charged_kwh", "fleet_energy_change_kwh", "teleports")
                },
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "comparison.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/substation"))
    parser.add_argument("--citylearn", action="store_true", help="Use CityLearn building demand")
    parser.add_argument("--backend", choices=("libsumo", "traci"), default="libsumo")
    parser.add_argument("--unconstrained", action="store_true", help="Remove both substation limits for a control run")
    args = parser.parse_args()
    print(compare(**vars(args)).to_string(index=False))
