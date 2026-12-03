from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum


class DayCountConvention(str, Enum):
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubType(str, Enum):
    REGULAR = "REGULAR"
    FIRST_SHORT = "FIRST_SHORT"
    FIRST_LONG = "FIRST_LONG"
    LAST_SHORT = "LAST_SHORT"
    LAST_LONG = "LAST_LONG"


@dataclass(frozen=True)
class YieldCurve:
    """Continuously compounded spot zero-rate curve."""
    tenors: tuple[float, ...]
    spot_rates: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.tenors) == 0 or len(self.tenors) != len(self.spot_rates):
            raise ValueError("YieldCurve requires non-empty equal-length tenors and spot_rates.")
        if any(t <= 0.0 for t in self.tenors):
            raise ValueError("All curve tenors must be strictly positive.")
        if list(self.tenors) != sorted(set(self.tenors)):
            raise ValueError("Curve tenors must be strictly increasing.")


@dataclass(frozen=True)
class BondTermSheet:
    """Institutional fixed-income instrument specification."""
    bond_id: str
    face_value: float
    coupon_rate: float
    issue_date: date
    maturity_date: date
    settlement_date: date
    frequency: int  # 1=Annual, 2=Semi-Annual, 4=Quarterly, 12=Monthly, 0=Zero-Coupon
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.REGULAR
    step_up_schedule: tuple[tuple[date, float], ...] = ()
    amortization_schedule: tuple[tuple[date, float], ...] = ()
    credit_spread: float = 0.0
    base_demand_units: float = 1_000_000.0
    reference_price: float = 100.0
    demand_elasticity_param: float = 1.85

    def __post_init__(self) -> None:
        if self.face_value <= 0.0:
            raise ValueError("face_value must be positive.")
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must precede maturity_date.")
        if not (self.issue_date <= self.settlement_date < self.maturity_date):
            raise ValueError("settlement_date must satisfy issue_date <= settlement_date < maturity_date.")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError("frequency must be one of {0, 1, 2, 4, 12}.")
        if self.demand_elasticity_param < 0.0:
            raise ValueError("demand_elasticity_param must be non-negative.")


@dataclass(frozen=True)
class CashFlow:
    """Single scheduled coupon and/or principal cash flow."""
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: float
    coupon_rate: float
    coupon_amount: float
    principal_amount: float
    total_cash_flow: float


@dataclass(frozen=True)
class PricingResult:
    """Complete deterministic valuation, risk, and demand-elasticity output."""
    bond_id: str
    clean_price: float
    accrued_interest: float
    dirty_price: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    price_elasticity_of_demand: float
    arc_price_elasticity_of_demand: float
    yield_elasticity_of_price: float
    demand_quantity: float
