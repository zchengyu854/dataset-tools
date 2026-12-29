"""Shared finding types used by analysis, conversion, and reports."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class Finding(BaseModel):
    code: str
    severity: Severity
    category: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class Findings(list[Finding]):
    """Collect structured audit messages in their original reporting order."""

    def warn(self, category: str, code: str, message: str, *, detail: dict | None = None) -> None:
        self.append(Finding(
            category=category, code=code, severity=Severity.WARN, message=message, detail=detail or {},
        ))

    def fail(self, category: str, code: str, message: str, *, detail: dict | None = None) -> None:
        self.append(Finding(
            category=category, code=code, severity=Severity.FAIL, message=message, detail=detail or {},
        ))
