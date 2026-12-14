"""Observed pre-cap grid import diagnostics for one zone."""

from dataclasses import dataclass

# Same kW tolerance as the feeder forecasts. Convert to interval energy before comparing.
IMPORT_TOLERANCE_KW = 1e-9


@dataclass
class ZoneImportMetrics:
    """Observed feeder demand over the simulated intervals.

    Raw import is positive net demand before applying the cap. Excess hours count each interval that exceeds the
    cap. Fleet excess accumulates positive differences from the corresponding nonfleet excess in each interval.
    """

    peak_raw_import_kw: float = 0.0
    import_excess_kwh: float = 0.0
    import_excess_hours: float = 0.0
    import_excess_baseline_kwh: float = 0.0
    import_excess_fleet_kwh: float = 0.0

    def kpis(self, zone: str) -> dict[str, float]:
        return {
            f"peak_raw_import_kw_{zone}": self.peak_raw_import_kw,
            f"import_excess_kwh_{zone}": self.import_excess_kwh,
            f"import_excess_hours_{zone}": self.import_excess_hours,
            f"import_excess_baseline_kwh_{zone}": self.import_excess_baseline_kwh,
            f"import_excess_fleet_kwh_{zone}": self.import_excess_fleet_kwh,
        }
