# Can a second depot keep a pickup on time?

One electric taxi can carry a wheelchair user. It needs to charge before it can take the next request. The home depot shares a substation with other local demand. When that demand leaves too little capacity to start charging, the taxi can wait or travel to a depot on a different substation.

Run these commands from the repository root after [installation](../../README.md#quick-start).

```bash
python examples/substation_demo/compare.py --out output/reference
python examples/substation_demo/compare.py --citylearn --out output/citylearn
python examples/substation_demo/compare.py --citylearn --unconstrained --out output/control
```

All three commands run SUMO. The first uses the reference energy model. The second uses CityLearn building data. The third removes the two import limits for a control run. Add `--backend traci` to run SUMO in a separate process.

## What changes between runs?

The script generates the road network, fleet, passenger requests and background traffic once. The fixed arm sets `fixed_hub="home"`. The flexible arm allows both depots. Both use the same `substation` policy, demand profiles, import limits, charging thresholds and passenger dispatch rule.

The example sets `simulation.isolate_routing: true`. SUMO constructs a temporary vehicle for each [route query](https://github.com/eclipse-sumo/sumo/blob/v1_29_0/src/libsumo/Simulation.cpp). A separate routing type with zero speed deviation prevents extra queries from drawing random speed factors. The simulated fleet retains its usual speed variation. With limits removed, both arms in this example select the home depot and produce identical pickup records.

The [scenario](scenario.yaml) and [script](compare.py) define a synthetic test. All fleet settings, accessibility requirements, pickup windows, depot locations and network limits are illustrative assumptions. The three vehicles start at the home depot. Requests p3, p6 and p9 require vehicle wav_0. Only wav_0 starts below the 25% service threshold. It aims for 27% charge. Both depots have 11 kW plugs and zero solar generation. The home substation has a gross import limit of 4 kW for the first 15 minutes and 40 kW thereafter. The other substation has a 32 kW limit. The assumed minimum power to start a session is 1.4 kW.

## How charging works

Treat each zone as a substation. Put every depot and building supplied by that substation in the same zone. The model represents the network constraint as a time series of real-power limits. Voltage, phase imbalance and transformer temperatures would require an electrical network model.

For each interval, the charging budget in kW is `max(0, import limit - building load + local generation)`. Provide gross import limits in `energy.outages`. Overlapping windows use the lowest limit. Intervals outside all windows have unlimited import. The energy clock starts at `simulation.begin_s + simulation.warmup_s`. Use zero random mobility offset for time-aligned studies.

The [policy](../../mecosim/policies/substation.py) assigns open requests to the nearest compatible available vehicle in request order. It then considers idle vehicles in ascending battery state of charge. It estimates travel time, driving energy, charging efficiency and connection overhead. Each depot competes for the remaining budget on its substation after reservations for existing sessions and earlier assignments. The policy prefers the earliest predicted completion. When the target lies beyond the available forecast or charging window, it favours the largest net battery gain. It retries at the next decision if no feasible charge exists. It cannot anticipate future bookings.

Before each energy step the orchestrator proportionally reduces charging commands that together exceed forecast headroom. This check activates automatically for `substation`. Other policies can opt in with `energy.enforce_import_limits: true`. The example uses `timing_owner: mecosim` to control interval energy. With CityLearn session dynamics the check limits power setpoints. Ramps and differences between forecast and actual building load can produce residual excess. Stops retain their departure time after curtailment. The next decision uses the realised battery charge.

## Read the results

`comparison.csv` contains one row per arm. Each arm also writes `pickups.csv`, `sessions.csv`, `metrics.json` and a detailed event log. The following definitions apply to both energy models.

| Measure | Definition |
| --- | --- |
| `peak_raw_import_kw_*` | Highest interval-average net demand before clipping the import meter, after charging control, by substation. |
| `import_excess_kwh_*`, `import_excess_hours_*` | Total energy above the limit and duration of intervals above the limit. |
| `import_excess_baseline_kwh_*` | Energy above the limit from non-fleet demand alone. |
| `import_excess_fleet_kwh_*` | Sum of positive increases in excess due to the fleet, calculated separately in each interval. |
| `on_time` | Compatible pickups within 240 seconds of the original request, including the deadline. All scheduled requests enter the denominator. |
| `accessible_on_time` | On-time compatible pickups among requests requiring the wheelchair-accessible taxi. |
| `driving_energy_kwh`, `fleet_energy_change_kwh` | Energy spent driving and change in stored fleet energy. Check both when comparing depot choices. |

The [pickup evaluator](../../mecosim/metrics/pickups.py) uses SUMO's first ride departure from the pickup stop as a proxy for pickup time. It records early, late, incompatible and missed pickups separately. A missing ride departure counts as missed. `demand.write_unfinished: true` retains journeys in progress at the end of the run. The script checks that every pickup window has elapsed.

In a one-hour example with seed 7, SUMO 1.29.0 and the pinned CityLearn revision, the second command above gave the following results.

| Depot choice | On time | Accessible on time | West peak (kW) | East peak (kW) | Driving (kWh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Home | 11/12 | 2/3 | 14.11 | 5.14 | 1.62 |
| Both | 12/12 | 3/3 | 3.11 | 16.14 | 1.73 |

Both runs stayed within the simulated limits. The alternative depot moved demand to the east and added about 0.11 kWh of driving energy. The accessible taxi departed with passenger p3 after 96 seconds when both depots were available and after 830 seconds with the home depot alone. These values describe a single constructed case. Estimating service effects requires independent demand scenarios and locally calibrated load and capacity profiles.
