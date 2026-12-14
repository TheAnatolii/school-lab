import asyncio
import json
import multiprocessing
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from school_lab.contracts import AnalysisProvenance
from school_lab.errors import ConfigError, StateError
from school_lab.execution import ExecutionLimits, JobExecutor
from school_lab.job import JobErrorCode, JobStatus
from school_lab.state import SQLiteState, diagnostics, worker_lease
from tests.helpers import submission
from tests.test_execution import ControlledAdapter, analysis_service, until


def crash(path, committed):
    with worker_lease(path), closing(SQLiteState(path)) as store:
        item = submission()
        store.add(item)
        prepared = analysis_service().prepare("requirements-baseline", item, AnalysisProvenance())
        job = store.enqueue(prepared, "owner", "request")
        store.start(job.job_id)
        report = prepared.run()
        if committed:
            store.succeed(job.job_id, report)
        # Ни finally, ни штатное закрытие исполнителя не выполняются.
        os._exit(73)


class RecoveryTests(unittest.TestCase):
    def test_existing_database_without_attempts_or_criteria(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.sqlite3"
            item = submission()
            prepared = analysis_service().prepare("length", item, AnalysisProvenance())
            with closing(SQLiteState(path)) as store:
                store.add(item)
                job = store.enqueue(prepared, "owner", "request")
                store.start(job.job_id)
                report = prepared.run()
                store.succeed(job.job_id, report)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP TABLE teacher_decisions")
                db.execute("DROP TABLE job_attempts")
                old_report = report.to_dict()
                for finding in old_report["findings"]:
                    del finding["criteria"]
                db.execute("UPDATE analysis_reports SET body = ?", (json.dumps(old_report),))
            with closing(SQLiteState(path)) as store:
                store.recover_interrupted()
                self.assertEqual(store.reports(item.submission_id), [(job.job_id, report)])
                self.assertEqual(store.attempts(job.job_id), [])
                self.assertEqual(store.decisions(report.report_id), [])

    def test_crash_before_commit_and_after_commit_before_acknowledgement(self):
        for committed in (False, True):
            with self.subTest(committed=committed), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "state.sqlite3"
                process = multiprocessing.get_context("spawn").Process(target=crash, args=(path, committed))
                process.start()
                process.join(15)
                if process.is_alive():
                    process.kill()
                    process.join()
                self.assertEqual(process.exitcode, 73)
                process.close()
                with worker_lease(path), closing(SQLiteState(path)) as store:
                    store.recover_interrupted()
                    store.recover_interrupted()
                    item = submission()
                    executor = JobExecutor(store, analysis_service(), ExecutionLimits())
                    job = executor.enqueue(item, "requirements-baseline", "owner", "request")
                    reports = store.reports(item.submission_id)
                    self.assertEqual(len(reports), int(committed))
                    [attempt] = store.attempts(job.job_id)
                    self.assertEqual(attempt["status"], job.status)
                    self.assertIsNotNone(attempt["finished_at"])
                    if committed:
                        self.assertEqual(job.status, JobStatus.SUCCEEDED)
                        report = reports[0][1]
                        self.assertEqual(store.succeed(job.job_id, report), job)
                        with self.assertRaises(StateError):
                            store.succeed(job.job_id, replace(report, report_id="different"))
                        self.assertEqual(store.reports(item.submission_id), reports)
                    else:
                        self.assertEqual((job.status, job.error_code), (JobStatus.FAILED, JobErrorCode.INTERRUPTED))
                        self.assertEqual(attempt["error_code"], "interrupted")

    def test_bounded_jitter_and_invalid_limits(self):
        limits = ExecutionLimits(backoff_seconds=1)
        self.assertEqual([limits.delay(n, lambda: 0.5) for n in (1, 2, 3, 10)], [0.75, 1.5, 3, 22.5])
        for options in ({"max_attempts": 0}, {"max_attempts": True}, {"backoff_seconds": -1},
                        {"backoff_seconds": float("nan")}):
            with self.assertRaises(ConfigError):
                ExecutionLimits(**options)


class RetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "state.sqlite3"
        self.store = SQLiteState(self.path)
        self.addCleanup(self.store.close)
        self.item = submission(code="private-code-sentinel")
        self.store.add(self.item)

    def launch(self, service, **options):
        executor = JobExecutor(self.store, service, ExecutionLimits(**options), jitter=lambda: 0)
        self.addAsyncCleanup(executor.close)
        job = executor.enqueue(self.item, "model-stub", "owner", "private-key-sentinel")
        return executor, job

    async def test_too_long_is_permanent_and_baseline_remains_available(self):
        item = submission(submission_id="long", text="a" * 40000)
        self.store.add(item)
        executor = JobExecutor(self.store, analysis_service(), ExecutionLimits())
        self.addAsyncCleanup(executor.close)
        job = executor.enqueue(item, "model-stub", "owner", "long")
        other = executor.enqueue(item, "requirements-baseline", "owner", "local")
        await until(lambda: len(self.store.reports("long")) == 2)
        self.assertEqual(self.store.get_job(job.job_id).error_code, JobErrorCode.INPUT_TOO_LONG)
        self.assertEqual(len(self.store.attempts(job.job_id)), 1)
        self.assertEqual(self.store.get_job(other.job_id).status, JobStatus.SUCCEEDED)
        self.assertTrue(dict(self.store.reports("long"))[job.job_id].review_required)

    async def test_transient_then_success_diagnostics(self):
        service = analysis_service()
        report = service.prepare("model-stub", self.item, AnalysisProvenance()).run()
        run = AsyncMock(side_effect=[JobErrorCode.MODEL_UNAVAILABLE, report])
        with patch("school_lab.execution._run_process", run):
            _, job = self.launch(service, backoff_seconds=0)
            await until(lambda: self.store.get_job(job.job_id).status == "succeeded")
        self.assertEqual(run.await_count, 2)
        self.assertEqual(self.store.reports(self.item.submission_id), [(job.job_id, report)])
        result = diagnostics(self.path)
        self.assertEqual((result["retries"], result["jobs"]), (1, {"succeeded": 1}))
        self.assertGreaterEqual(result["mean_duration_ms"], 0)

    async def test_cancel_during_backoff_does_not_launch_retry(self):
        with patch("school_lab.execution._run_process", return_value=JobErrorCode.MODEL_UNAVAILABLE) as run:
            executor, job = self.launch(analysis_service(), backoff_seconds=20)
            await until(lambda: any(a["status"] == "failed" for a in self.store.attempts(job.job_id)))
            result = await asyncio.wait_for(executor.cancel(job), 1)
            self.assertEqual(result.status, JobStatus.CANCELLED)
            self.assertEqual(run.await_count, 1)

    async def test_job_timeout_includes_retry_delay(self):
        with patch("school_lab.execution._run_process", return_value=JobErrorCode.MODEL_UNAVAILABLE) as run:
            _, job = self.launch(analysis_service(), backoff_seconds=20, timeout_seconds=0.1)
            await until(lambda: self.store.get_job(job.job_id).status == JobStatus.TIMED_OUT, timeout=2)
        self.assertEqual(run.await_count, 1)
        self.assertEqual(self.store.get_job(job.job_id).error_code, JobErrorCode.TIMEOUT)
        self.assertEqual(self.store.attempts(job.job_id)[0]["error_code"], "model_unavailable")
        self.assertEqual(diagnostics(self.path)["retries"], 0)

    async def test_exhaustion_and_sanitized_event_log(self):
        service = analysis_service(ControlledAdapter(actions={self.item.submission_id: "unavailable"}))
        with self.assertLogs("school_lab.state", level="INFO") as events:
            _, job = self.launch(service, max_attempts=2, backoff_seconds=0)
            await until(lambda: self.store.get_job(job.job_id).status == "failed")
        self.assertNotIn("sentinel", str(events.output))
        entries = [json.loads(e.getMessage()) for e in events.records]
        self.assertTrue(all(set(e) == {"correlation_id", "job_id", "attempt_no", "status",
                                       "duration_ms", "error_code", "analyzer_version"} for e in entries))
        self.assertEqual([e["status"] for e in entries], ["running", "retrying", "running", "failed"])
        self.assertTrue(all(e["job_id"] == e["correlation_id"] == job.job_id for e in entries))
        self.assertEqual(entries[-1]["error_code"], "model_unavailable")
        self.assertEqual(entries[-1]["attempt_no"], 2)
        _, report = self.store.reports(self.item.submission_id)[0]
        self.store.fail(job.job_id, JobErrorCode.MODEL_UNAVAILABLE, report)
        self.assertEqual(len(self.store.reports(self.item.submission_id)), 1)
