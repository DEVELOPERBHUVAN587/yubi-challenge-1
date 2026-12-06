from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from src.errors import InvalidTermSheetError


class DayCountConvention(str, Enum):
    THIRTY_360_US = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT"
    ACT_ACT_SEBI = "ACT/ACT-SEBI"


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
    maturity_bdc: BusinessDayConvention | None = None
    ex_interest_days: int = 0
    rating: str = "UNRATED"
    call_schedule: tuple[tuple[date, float], ...] = ()

    def __post_init__(self) -> None:
        errs: list[str] = []
        if self.face_value <= 0.0:
            errs.append("face_value must be positive.")
        if self.coupon_rate < 0.0:
            errs.append("coupon_rate cannot be negative.")
        if self.maturity_date <= self.issue_date:
            errs.append("maturity_date must be strictly after issue_date.")
        if self.settlement_date < self.issue_date or self.settlement_date >= self.maturity_date:
            errs.append("settlement_date must lie in [issue_date, maturity_date).")
        if self.frequency not in (0, 1, 2, 4, 12):
            errs.append("frequency must be one of {0, 1, 2, 4, 12}.")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            errs.append("Zero-coupon bonds (frequency=0) must have coupon_rate=0.")
        if self.ex_interest_days < 0:
            errs.append("ex_interest_days cannot be negative.")
        if errs:
            raise InvalidTermSheetError("; ".join(errs), errors=tuple(errs))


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
class DemandBid:
    """Institutional order-book bid observation (price, quantity)."""
    price: float
    quantity: float

    def __post_init__(self) -> None:
        if self.price <= 0.0 or self.quantity <= 0.0:
            raise ValueError("DemandBid price and quantity must be strictly positive.")


@dataclass(frozen=True)
class DemandElasticityReport:
    """Empirical log-log demand curve fit and issue clearing price."""
    intercept_a: float
    elasticity_b: float
    r_squared: float
    issue_size: float
    clearing_price: float
    predicted_demand_at_par: float
    std_error: float = 0.0
    ci_95_low: float = 0.0
    ci_95_high: float = 0.0


@dataclass(frozen=True)
class AuctionClearingReport:
    """Discrete primary-issuance / EBP Dutch auction clearing result."""
    clearing_price: float
    total_demand: float
    issue_size: float
    bid_to_cover: float
    marginal_allocation_ratio: float
    local_arc_elasticity: float


@dataclass(frozen=True)
class PricingResult:
    """Complete deterministic valuation, curve risk, and demand-elasticity output."""
    bond_id: str
    clean_price: float
    accrued_interest: float
    dirty_price: float
    ytm: float
    z_spread: float
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    effective_convexity: float
    dv01: float
    price_elasticity_of_demand: float
    arc_price_elasticity_of_demand: float
    yield_elasticity_of_price: float
    demand_quantity: float
    yield_to_worst: float = 0.0
    g_spread: float = 0.0


@dataclass(frozen=True)
class CarryRollDownReport:
    """Horizon carry (coupon + pull-to-par) and curve roll-down attribution."""
    bond_id: str
    horizon_days: int
    initial_dirty_price: float
    horizon_dirty_price_unchanged_yield: float
    horizon_dirty_price_rolled_curve: float
    coupon_income: float
    pull_to_par_carry: float
    total_carry: float
    roll_down_pnl: float
    total_expected_pnl: float
    annualized_carry_and_roll_bps: float

