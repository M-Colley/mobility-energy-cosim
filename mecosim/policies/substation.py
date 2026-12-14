"""Dispatch low-charge vehicles using a shared import budget at each substation."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass

from mecosim.core.entities import Hub, RideRequest, VehicleState
from mecosim.core.planning import estimate_stop
from mecosim.core.protocols import Command, EnergyStop, FleetObservation, PolicyContext
from mecosim.policies.base import BasePolicy


@dataclass(frozen=True)
class _Candidate:
    stop: EnergyStop
    first: int
    end: int
    ready_s: float
    gain_kwh: float
    complete: bool

    def rank(self) -> tuple[float, ...]:
        # Reach the target soonest. For partial charges, maximise gain net of the drive to the hub.
        return (0, self.ready_s) if self.complete else (1, -self.gain_kwh, self.ready_s)


class SubstationCharging(BasePolicy):
    """Compare a fixed depot with a choice of depots under identical import limits.

    Each zone represents one substation. All hubs on it share a forecast charging budget. Idle
    vehicles below the recharge threshold retry at the next decision if no stop is feasible.
    Accessible requests are SUMO person IDs. An empty list leaves passenger dispatch unchanged.
    """

    name = "substation"
    enforce_import_limits = True

    def __init__(
        self,
        *,
        fixed_hub: str | None = None,
        accessible_vehicles: Collection[str] = (),
        accessible_requests: Collection[str] = (),
        min_start_kw: float = 0.0,
        min_service_soc: float = 0.25,
        recharge_below_soc: float = 0.3,
        recharge_target_soc: float = 0.8,
    ) -> None:
        if not (0 <= min_service_soc <= recharge_below_soc <= recharge_target_soc <= 1):
            raise ValueError("require 0 <= min_service_soc <= recharge_below_soc <= recharge_target_soc <= 1")
        super().__init__(
            min_service_soc=min_service_soc,
            recharge_below_soc=recharge_below_soc,
            recharge_target_soc=recharge_target_soc,
        )
        self.fixed_hub = fixed_hub
        if not math.isfinite(min_start_kw) or min_start_kw < 0:
            raise ValueError("min_start_kw must be finite and nonnegative")
        if isinstance(accessible_vehicles, str) or isinstance(accessible_requests, str):
            raise ValueError("use lists of vehicle and passenger IDs")
        self.min_start_kw = min_start_kw
        self.accessible_vehicles = frozenset(accessible_vehicles)
        self.accessible_requests = frozenset(accessible_requests)

    def reset(self, context: PolicyContext) -> None:
        super().reset(context)
        if self.fixed_hub is not None and self.fixed_hub not in context.hubs:
            raise ValueError(f"unknown fixed_hub {self.fixed_hub!r}")
        unknown = self.accessible_vehicles.difference(context.vehicles)
        if unknown:
            raise ValueError(f"unknown accessible vehicles: {sorted(unknown)}")

    def can_serve(self, vehicle: VehicleState, request: RideRequest) -> bool:
        return self.accessible_requests.isdisjoint(request.persons) or vehicle.id in self.accessible_vehicles

    def recharge(self, obs: FleetObservation, busy: set[str], free: dict[str, int]) -> list[Command]:
        ctx = self.context
        clock = ctx.clock
        dt = clock.master_step_s
        origin = clock.time_of(obs.step)
        remaining = {
            z: list(
                state.import_headroom_forecast_kw
                or (state.import_headroom_kw,) * max(1, len(state.deficit_forecast_kwh))
            )
            for z, state in obs.zones.items()
        }
        for session in obs.sessions.values():
            if session.direction != "charge":
                continue
            budget = remaining[ctx.hubs[session.hub_id].zone]
            arrival = session.arrival_s
            if arrival is None:
                arrival = max(obs.time_s, float(session.meta.get("eta_s", obs.time_s)))
            first = max(0, clock.step_of(arrival) - obs.step)
            end = math.ceil((arrival + session.planned_duration_s - origin) / dt)
            for k in range(first, min(end, len(budget))):
                budget[k] -= session.power_kw

        hubs = [ctx.hubs[self.fixed_hub]] if self.fixed_hub is not None else list(ctx.hubs.values())
        commands: list[Command] = []
        for vehicle in sorted(self.available(obs, busy), key=lambda v: (v.soc, v.id)):
            if vehicle.soc >= self.recharge_below_soc:
                continue
            candidates = (
                self._plan(vehicle, hub, remaining[hub.zone], obs.time_s - origin)
                for hub in hubs
                if free.get(hub.id, 0) > 0
            )
            best = min((c for c in candidates if c is not None), key=_Candidate.rank, default=None)
            if best is None:
                continue
            cmd = best.stop
            commands.append(cmd)
            busy.add(vehicle.id)
            free[cmd.hub_id] -= 1
            assert cmd.power_kw is not None
            budget = remaining[ctx.hubs[cmd.hub_id].zone]
            for k in range(best.first, best.end):
                budget[k] -= cmd.power_kw
        return commands

    def _plan(self, v: VehicleState, hub: Hub, budget: list[float], offset_s: float) -> _Candidate | None:
        """Try constant-power stops ending within successive forecast intervals, starting on arrival."""
        ctx = self.context
        est = estimate_stop(v, hub, ctx.hubs, ctx.zones, ctx.routing, ctx.consumption, ctx.reserve)
        if not math.isfinite(est.travel_s) or est.soc_arrival <= ctx.reserve.min_soc:
            return None
        dt = ctx.clock.master_step_s
        arrival = offset_s + est.travel_s
        first = math.floor(arrival / dt)
        power = min(hub.power_kw, ctx.vehicles[v.id].max_power_kw)
        needed = (self.recharge_target_soc - est.soc_arrival) * v.capacity_kwh
        drive = (v.soc - est.soc_arrival) * v.capacity_kwh
        best = None
        for k in range(first, len(budget)):
            power = min(power, budget[k])
            if power <= 0 or power < self.min_start_kw:
                break
            duration = (k + 1) * dt - arrival
            available = ctx.session_model.deliverable_energy_kwh(duration, power)
            eta = ctx.efficiency(hub.id, v.id, power, "charge")
            energy = min(needed / eta, available)
            gain = energy * eta - drive
            if energy < 0.05 or gain <= 0:
                continue
            stop = EnergyStop(v.id, hub.id, energy, direction="charge", power_kw=power)
            ready = est.travel_s + ctx.session_model.stop_duration_s(energy, power)
            candidate = _Candidate(stop, first, k + 1, ready, gain, available * eta >= needed)
            if candidate.complete:
                return candidate
            if best is None or candidate.rank() < best.rank():
                best = candidate
        return best
