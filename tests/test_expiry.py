"""Unit tests for expiry countdowns and configurable urgency colors."""

from datetime import date

from utils.database import classify_expiry_status, compute_days_remaining


def test_compute_days_remaining() -> None:
    ref = date(2026, 12, 19)
    assert compute_days_remaining("2026-12-25", today=ref) == 6
    assert compute_days_remaining("2026-12-19", today=ref) == 0
    assert compute_days_remaining("2026-12-16", today=ref) == -3


def test_classify_expiry_status_default_threshold() -> None:
    code, label, color = classify_expiry_status(5, warning_days=3)
    assert (code, color) == ("safe", "green")
    assert "5 days" in label

    code, label, color = classify_expiry_status(3, warning_days=3)
    assert (code, color) == ("expiring_soon", "orange")

    code, label, color = classify_expiry_status(0, warning_days=3)
    assert (code, color) == ("expiring_soon", "orange")
    assert "today" in label.lower()

    code, label, color = classify_expiry_status(-2, warning_days=3)
    assert (code, color) == ("expired", "red")
    assert "2 days" in label


def test_classify_expiry_status_custom_threshold() -> None:
    code, _, color = classify_expiry_status(5, warning_days=7)
    assert (code, color) == ("expiring_soon", "orange")
