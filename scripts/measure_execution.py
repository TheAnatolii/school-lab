"""Сравнить последовательную и конкурентную запись результатов анализа в SQLite."""

import argparse
import asyncio
import json
import platform
import statistics
import time
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from school_lab.ai.analyzers import create_model_stub_analyzer
from school_lab.ai.model import LocalModelStub
from school_lab.analysis import AnalysisService
from school_lab.assignments import load_assignments
from school_lab.execution import ExecutionLimits, JobExecutor
from school_lab.job import JobStatus
from school_lab.parsing import parse_submission_line
from school_lab.registry import default_registry
from school_lab.state import SQLiteState


_COUNT = 20
_CORPUS = Path("examples/corpus")


class LatencyModel(LocalModelStub):
    def __init__(self, delay: float):
        self.delay = delay

    def generate(self, payload):
        time.sleep(self.delay)
        return super().generate(payload)


async def sample(submissions, assignments, concurrency, delay):
    registry = default_registry()
    registry.register("model-stub", lambda cfg: create_model_stub_analyzer(cfg, model=LatencyModel(delay)), replace=True)
    analysis = AnalysisService(registry, assignments, ["model-stub"])
    with TemporaryDirectory() as directory, closing(SQLiteState(Path(directory) / "measure.sqlite3")) as state:
        for submission in submissions:
            state.add(submission)
        executor = JobExecutor(state, analysis, ExecutionLimits(concurrency, _COUNT, 10))
        try:
            start = time.perf_counter()
            ids = [executor.enqueue(sub, "model-stub", "measure", sub.submission_id).job_id for sub in submissions]
            while True:
                statuses = [state.get_job(job_id).status for job_id in ids]
                if all(status not in (JobStatus.QUEUED, JobStatus.RUNNING) for status in statuses):
                    break
                await asyncio.sleep(0.01)
            wall = time.perf_counter() - start
        finally:
            await executor.close()
    succeeded = statuses.count(JobStatus.SUCCEEDED)
    return {"wall_seconds": wall, "reports_per_second": succeeded / wall, "errors": len(ids) - succeeded}


async def measure(repeats):
    assignments = load_assignments(_CORPUS / "assignments.json")
    with (_CORPUS / "submissions.jsonl").open(encoding="utf-8") as handle:
        submissions = [parse_submission_line(line) for line in islice(handle, _COUNT)]
    measurements = []
    for delay in (0, 0.2):
        for workers in (1, 3):
            samples = [await sample(submissions, assignments, workers, delay) for _ in range(repeats)]
            measurements.append({
                "provider_delay_seconds": delay,
                "concurrency_limit": workers,
                "median_wall_seconds": statistics.median(row["wall_seconds"] for row in samples),
                "median_reports_per_second": statistics.median(row["reports_per_second"] for row in samples),
                "total_errors": sum(row["errors"] for row in samples),
                "samples": samples,
            })
    return {"python": platform.python_version(), "platform": platform.platform(),
            "submissions": [sub.submission_id for sub in submissions], "batch_size": 1, "repeats": repeats,
            "timing": "enqueue, process spawn, model stub, report validation and SQLite commit",
            "measurements": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/execution.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    result = asyncio.run(measure(args.repeats))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
