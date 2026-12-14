"""Native pytest plugin (`pytest --twins ./twins/ --pass-k 4`) for zero-judge CI gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest

from .compiler import load_twin
from .receipts import verify_receipt
from .twin import ForkableTwinEnv
from .verifier import certify_verifier_ipt, verify_twin_episode


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("habit", "Habit zero-judge OpenEnv twin regression testing")
    group.addoption(
        "--twins",
        action="store",
        default=None,
        help="Directory or file path containing compiled *.twin.json artifacts.",
    )
    group.addoption(
        "--pass-k",
        action="store",
        type=int,
        default=4,
        help="Number of deterministic multi-seed trials required for Strict Pass^k (default: 4).",
    )


class TwinYamlItem(pytest.Item):
    def __init__(self, name: str, parent: pytest.Collector, twin_path: Path, pass_k: int) -> None:
        super().__init__(name, parent)
        self.twin_path = twin_path
        self.pass_k = pass_k

    def runtest(self) -> None:
        spec = load_twin(self.twin_path)
        ipt = certify_verifier_ipt(spec)
        if not ipt.certified:
            failed = [p.family for p in ipt.probes if not p.rejected]
            raise AssertionError(
                f"Twin {spec.twin_id} failed IPT verifier certification (score={ipt.mutation_score}, unblocked={failed})"
            )

        for trial in range(self.pass_k):
            env = ForkableTwinEnv(spec)
            try:
                env.reset()
                for act in spec.reference_actions:
                    env.step(act)
                verdict = verify_twin_episode(env)
                if not verdict.strict_pass:
                    raise AssertionError(
                        f"Twin {spec.twin_id} failed on trial {trial + 1}/{self.pass_k}: {verdict.failed_assertions}"
                    )
                if not verify_receipt(verdict.receipt):
                    raise AssertionError(f"Twin {spec.twin_id} produced invalid SHA-256 receipt")
            finally:
                env.close()

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException], style: Any = None) -> str:
        return f"Habit Twin Regression Failure ({self.twin_path.name}): {excinfo.value}"

    def reportinfo(self) -> tuple[Path, int, str]:
        return self.twin_path, 0, f"habit-twin: {self.name}"


class TwinFileCollector(pytest.File):
    def collect(self) -> Iterator[TwinYamlItem]:
        pass_k = int(self.config.getoption("--pass-k") or 4)
        yield TwinYamlItem.from_parent(
            self,
            name=self.path.stem,
            twin_path=self.path,
            pass_k=pass_k,
        )


def pytest_collect_file(file_path: Path, parent: pytest.Collector) -> pytest.Collector | None:
    twins_opt = parent.config.getoption("--twins")
    if file_path.name.endswith(".twin.json"):
        if twins_opt is None:
            return TwinFileCollector.from_parent(parent, path=file_path)
        target = Path(twins_opt).resolve()
        resolved = file_path.resolve()
        if resolved == target or target in resolved.parents:
            return TwinFileCollector.from_parent(parent, path=file_path)
    return None
