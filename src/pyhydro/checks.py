"""QA gate shared by every step (ported from gauge_pipeline/master_final/build.py).

A check is PASS, WARN (warn_only and failed), FAIL, or INFO. FAILs never raise at the
point of the check: the step finishes its diagnostics, writes them, and only then
`raise_on_fail` stops the run, so the report always shows everything that went wrong.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

CHECK_COLS = ["step", "gauge_id", "check", "status", "detail"]


class CheckFailed(AssertionError):
    pass


class Gate:
    def __init__(self, step: str = ""):
        self.step = step
        self.rows: list[dict] = []

    def check(self, name: str, passed, detail="", gauge_id: int = 0, warn_only: bool = False) -> bool:
        status = "PASS" if passed else ("WARN" if warn_only else "FAIL")
        self._add(gauge_id, name, status, detail)
        return bool(passed)

    def info(self, name: str, detail="", gauge_id: int = 0) -> None:
        self._add(gauge_id, name, "INFO", detail)

    def _add(self, gauge_id, name, status, detail):
        level = {"FAIL": logging.ERROR, "WARN": logging.WARNING}.get(status, logging.DEBUG)
        log.log(level, "[%s] %s g%s %s: %s", status, self.step, gauge_id, name, detail)
        self.rows.append({"step": self.step, "gauge_id": int(gauge_id), "check": name,
                          "status": status, "detail": str(detail)})

    def failures(self) -> list[dict]:
        return [r for r in self.rows if r["status"] == "FAIL"]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=CHECK_COLS)

    def raise_on_fail(self) -> None:
        fails = self.failures()
        if fails:
            lines = "; ".join(f"g{r['gauge_id']} {r['check']}: {r['detail']}" for r in fails[:10])
            raise CheckFailed(f"{self.step}: {len(fails)} FAIL check(s): {lines}")
