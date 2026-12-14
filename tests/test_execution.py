import asyncio
import multiprocessing
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from school_lab.ai.analyzers import create_model_stub_analyzer
from school_lab.ai.model import LocalModelStub
from school_lab.analysis import AnalysisService
from school_lab.assignments import InMemoryAssignmentProvider
from school_lab.contracts import AnalysisProvenance
from school_lab.errors import IdempotencyConflictError, ModelUnavailableError, QueueFullError, StateError
from school_lab.execution import ExecutionLimits, JobExecutor
from school_lab.intake import IntakeService, IntakeStatus
from school_lab.job import JobErrorCode, JobStatus
from school_lab.registry import default_registry
from school_lab.repository import InMemorySubmissionRepository
from school_lab.state import SQLiteState, worker_lease
from tests.helpers import context, submission


_SPAWN = multiprocessing.get_context("spawn")
_TERMINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.TIMED_OUT, JobStatus.CANCELLED}


class ControlledAdapter:
    def __init__(self, *, gate=None, started=None, counts=None, actions=None):
        self.gate = gate
        self.started = started
        self.counts = counts
        self.actions = actions or {}

    def generate(self, payload):
        if self.counts is not None:
            with self.counts.get_lock():
                self.counts[0] += 1
                self.counts[1] = max(self.counts[1], self.counts[0])
        if self.started is not None:
            self.started.set()
        try:
            if self.gate is not None:
                self.gate.acquire()
            match self.actions.get(payload["submission_id"]):
                case "unavailable":
                    raise ModelUnavailableError("private-provider-sentinel")
                case "invalid":
                    return {"schema_version": 1}
                case "error":
                    raise RuntimeError("private-provider-sentinel")
            return LocalModelStub().generate(payload)
        finally:
            if self.counts is not None:
                with self.counts.get_lock():
                    self.counts[0] -= 1


def analysis_service(adapter=None):
    registry = default_registry()
    if adapter is not None:
        registry.register("model-stub", lambda config: create_model_stub_analyzer(config, model=adapter), replace=True)
    return AnalysisService(registry, InMemoryAssignmentProvider([context().assignment]), registry.ids())


async def until(predicate, timeout=10):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "state.sqlite3"
        self.store = SQLiteState(self.path)
        self.addCleanup(self.store.close)
        self.initial_children = {child.pid for child in multiprocessing.active_children()}

    def executor(self, adapter, *, concurrency=1, queue=1, timeout=8):
        executor = JobExecutor(self.store, analysis_service(adapter), ExecutionLimits(concurrency, queue, timeout))
        self.addAsyncCleanup(executor.close)
        return executor

    def add_submission(self, submission_id):
        item = submission(submission_id=submission_id)
        self.store.add(item)
        return item

    def assert_no_children(self):
        self.assertEqual(self.initial_children, {child.pid for child in multiprocessing.active_children()})

    async def test_twenty_model_calls_peak_at_three(self):
        gate = _SPAWN.Semaphore(0)
        counts = _SPAWN.Array("i", [0, 0])
        executor = self.executor(ControlledAdapter(gate=gate, counts=counts), concurrency=3, queue=17)
        jobs = [
            executor.enqueue(self.add_submission(f"s-{i}"), "model-stub", "alice", f"key-{i}")
            for i in range(20)
        ]
        await until(lambda: counts[0] == 3)
        self.assertEqual([self.store.get_job(job.job_id).status for job in jobs],
                         [JobStatus.RUNNING] * 3 + [JobStatus.QUEUED] * 17)
        for _ in jobs:
            gate.release()
        await until(lambda: all(self.store.get_job(job.job_id).status in _TERMINAL for job in jobs))
        self.assertEqual(list(counts), [0, 3])
        for job in jobs:
            self.assertEqual(self.store.get_job(job.job_id).status, JobStatus.SUCCEEDED)
            self.assertEqual(len(self.store.reports(job.submission_id)), 1)
        self.assert_no_children()

    async def test_overflow_replay_and_cancel_before_and_during_execution(self):
        gate, entered = _SPAWN.Semaphore(0), _SPAWN.Event()
        executor = self.executor(ControlledAdapter(gate=gate, started=entered))
        first = self.add_submission("first")
        second = self.add_submission("second")
        third = self.add_submission("third")
        active = executor.enqueue(first, "model-stub", "alice", "1")
        await until(entered.is_set)
        queued = executor.enqueue(second, "model-stub", "alice", "2")
        with self.assertRaises(QueueFullError):
            executor.enqueue(third, "model-stub", "alice", "3")
        self.assertEqual(self.store.get("third"), third)
        self.assertIsNone(self.store.find_request("alice", "3"))
        self.assertEqual(executor.enqueue(first, "model-stub", "alice", "1").job_id, active.job_id)
        with self.assertRaises(IdempotencyConflictError):
            executor.enqueue(third, "model-stub", "alice", "1")

        before_start = await executor.cancel(queued)
        self.assertEqual(before_start.status, JobStatus.CANCELLED)
        self.assertIsNone(before_start.started_at)
        during_execution = await executor.cancel(active)
        self.assertEqual(during_execution.status, JobStatus.CANCELLED)
        self.assertIsNotNone(during_execution.started_at)
        self.assertEqual(await executor.cancel(active), during_execution)
        self.assert_no_children()
        self.assertEqual(self.store.reports("first"), [])
        self.assertEqual(self.store.reports("second"), [])

        gate.release()
        accepted = executor.enqueue(third, "model-stub", "alice", "3")
        await until(lambda: self.store.get_job(accepted.job_id).status == JobStatus.SUCCEEDED)

    async def test_timeout_recovers_slot_and_cancelled_shutdown_joins_active_processes(self):
        gate, entered = _SPAWN.Semaphore(0), _SPAWN.Event()
        executor = self.executor(ControlledAdapter(gate=gate, started=entered), timeout=2)
        item = self.add_submission("hanging")
        hanging = executor.enqueue(item, "model-stub", "alice", "1")
        await until(entered.is_set)
        await until(lambda: self.store.get_job(hanging.job_id).status == JobStatus.TIMED_OUT)
        self.assertEqual(self.store.get_job(hanging.job_id).error_code, JobErrorCode.TIMEOUT)
        self.assertTrue(self.store.reports("hanging")[0][1].review_required)
        self.assertEqual(len(self.store.attempts(hanging.job_id)), 1)
        self.assert_no_children()

        entered.clear()
        again = executor.enqueue(item, "model-stub", "alice", "2")
        queued = executor.enqueue(item, "model-stub", "alice", "3")
        self.assertEqual(again.attempt_no, 2)
        await until(entered.is_set)
        await executor.close()
        for job in (again, queued):
            self.assertEqual(self.store.get_job(job.job_id).status, JobStatus.CANCELLED)
        self.assert_no_children()

    async def test_model_failures_are_distinct_and_remaining_jobs_succeed(self):
        executor = self.executor(ControlledAdapter(actions={
            "offline": "unavailable", "malformed": "invalid", "unexpected": "error",
        }), concurrency=3, queue=2)
        jobs = {
            sid: executor.enqueue(self.add_submission(sid), "model-stub", "alice", sid)
            for sid in ("offline", "malformed", "unexpected", "healthy")
        }
        await until(lambda: all(self.store.get_job(job.job_id).status in _TERMINAL for job in jobs.values()))
        for sid, code in {"offline": JobErrorCode.MODEL_UNAVAILABLE, "malformed": JobErrorCode.INVALID_MODEL_RESPONSE,
                          "unexpected": JobErrorCode.ANALYZER_ERROR}.items():
            job = self.store.get_job(jobs[sid].job_id)
            self.assertEqual((job.status, job.error_code), (JobStatus.FAILED, code))
            self.assertNotIn("private-provider-sentinel", str(job.to_dict()))
            [(job_id, report)] = self.store.reports(sid)
            self.assertEqual(job_id, job.job_id)
            self.assertTrue(report.review_required)
            self.assertEqual(report.findings[0].kind, "processing_error")
            self.assertIsNone(report.findings[0].score)
            self.assertNotIn("private-provider-sentinel", str(report))
            self.assertEqual(len(self.store.attempts(job_id)), 3 if sid == "offline" else 1)
        self.assertEqual(len(self.store.reports("healthy")), 1)
        replay = executor.enqueue(self.store.get("offline"), "model-stub", "alice", "offline")
        self.assertEqual(replay.job_id, jobs["offline"].job_id)
        retry = executor.enqueue(self.store.get("offline"), "model-stub", "alice", "offline-retry")
        self.assertNotEqual(retry.job_id, replay.job_id)
        self.assertEqual(retry.attempt_no, 2)

    async def test_failed_report_insert_rolls_back_then_records_storage_error(self):
        executor = self.executor(None)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TRIGGER reject_report BEFORE INSERT ON analysis_reports
                          BEGIN SELECT RAISE(ABORT, 'injected database error'); END""")
        item = self.add_submission("rollback")
        job = executor.enqueue(item, "requirements-baseline", "alice", "1")
        await until(lambda: self.store.get_job(job.job_id).status in _TERMINAL)
        saved = self.store.get_job(job.job_id)
        self.assertEqual((saved.status, saved.error_code), (JobStatus.FAILED, JobErrorCode.STORAGE_ERROR))
        self.assertEqual(self.store.reports("rollback"), [])
        self.assertEqual(self.store.get("rollback"), item)


class StateTests(unittest.TestCase):
    def test_submission_repository_contract(self):
        with tempfile.TemporaryDirectory() as folder, closing(SQLiteState(Path(folder) / "state.sqlite3")) as sql:
            for repository in (InMemorySubmissionRepository(), sql):
                with self.subTest(repository=type(repository).__name__):
                    service = IntakeService(repository)
                    original = submission(text="оригинал\r\nс пробелами ")
                    self.assertEqual(service.submit(original).status, IntakeStatus.ACCEPTED)
                    self.assertEqual(service.submit(original).status, IntakeStatus.DUPLICATE)
                    self.assertEqual(service.submit(submission(text="исправлено")).status, IntakeStatus.CONFLICT)
                    self.assertEqual((repository.all(), len(repository)), ([original], 1))

    def test_restart_recovers_only_unfinished_attempts_and_keeps_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.sqlite3"
            original = submission()
            prepared = analysis_service().prepare("length", original, AnalysisProvenance())
            with worker_lease(path):
                with self.assertRaises(StateError), worker_lease(path):
                    self.fail("worker lease was acquired twice")
                store = SQLiteState(path)
                try:
                    store.add(original)
                    done = store.enqueue(prepared, "alice", "a")
                    store.start(done.job_id)
                    report = prepared.run()
                    store.succeed(done.job_id, report)
                    running = store.enqueue(prepared, "alice", "b")
                    store.start(running.job_id)
                    queued = store.enqueue(prepared, "alice", "c")
                finally:
                    store.close()
            with worker_lease(path):
                reopened = SQLiteState(path)
                try:
                    reopened.recover_interrupted()
                    self.assertEqual(reopened.get(original.submission_id), original)
                    self.assertEqual(reopened.reports(original.submission_id), [(done.job_id, report)])
                    self.assertEqual(reopened.find_request("alice", "a").status, JobStatus.SUCCEEDED)
                    for job in (running, queued):
                        saved = reopened.get_job(job.job_id)
                        self.assertEqual((saved.status, saved.error_code), (JobStatus.FAILED, JobErrorCode.INTERRUPTED))
                    self.assertEqual(reopened.enqueue(prepared, "alice", "retry").attempt_no, 4)
                finally:
                    reopened.close()
