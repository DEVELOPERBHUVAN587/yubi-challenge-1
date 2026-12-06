from __future__ import annotations


class BondEngineError(ValueError):
    """Base domain exception for deterministic fixed-income engine errors."""


class InvalidTermSheetError(BondEngineError):
    """Raised when bond term-sheet dates, coupons, or conventions are invalid."""


class CurveCalibrationError(BondEngineError):
    """Raised when yield-curve nodes or par-yield bootstrap inputs are invalid."""


class ConvergenceError(BondEngineError):
    """Raised when a numerical solver fails to bracket or converge within tolerance."""


class QuoteRejectedError(BondEngineError):
    """Raised when a market quote fails stale, crossed-market, or outlier screening."""
