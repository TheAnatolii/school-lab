"""SQLite-репозиторий исходных сдач, попыток и отчётов."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .analysis import PreparedAnalysis
from .contracts import AnalysisProvenance, AnalysisReport, Outcome, TeacherDecision
from .errors import StateError
from .hashing import canonical_json
from .job import AnalysisJob, JobErrorCode, JobStatus, utc_now
from .models import Submission
from .parsing import parse_submission
from .repository import DuplicateSubmissionError


_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY NOT NULL,
    submission_hash TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE (submission_id, submission_hash)
);
CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id TEXT PRIMARY KEY NOT NULL,
    submission_id TEXT NOT NULL,
    submission_hash TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'timed_out')),
    attempt_no INTEGER NOT NULL CHECK (attempt_no > 0),
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    error_code TEXT,
    mode TEXT NOT NULL,
    config_version TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    prompt_template_version TEXT,
    provenance TEXT NOT NULL,
    requester TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    FOREIGN KEY (submission_id, submission_hash) REFERENCES submissions(submission_id, submission_hash),
    UNIQUE (requester, idempotency_key),
    UNIQUE (submission_id, submission_hash, analyzer_id, config_hash, attempt_no)
);
CREATE TABLE IF NOT EXISTS analysis_reports (
    job_id TEXT PRIMARY KEY NOT NULL REFERENCES analysis_jobs(job_id),
    report_id TEXT NOT NULL UNIQUE,
    body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_attempts (
    job_id TEXT NOT NULL REFERENCES analysis_jobs(job_id),
    attempt_no INTEGER NOT NULL CHECK (attempt_no > 0),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    error_code TEXT,
    PRIMARY KEY (job_id, attempt_no)
);
CREATE TABLE IF NOT EXISTS teacher_decisions (
    decision_id TEXT PRIMARY KEY NOT NULL,
    report_id TEXT NOT NULL REFERENCES analysis_reports(report_id),
    teacher_id TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('no_issue', 'needs_clarification', 'policy_violation')),
    rationale TEXT NOT NULL CHECK (outcome != 'policy_violation' OR length(trim(rationale)) > 0),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_by_report ON teacher_decisions(report_id);
"""


def _log(job: AnalysisJob, attempt: int, status: str, started_at: str | None,
         error: JobErrorCode | None = None) -> None:
    end = datetime.fromisoformat(job.finished_at or utc_now())
    elapsed = (end - datetime.fromisoformat(started_at)).total_seconds() if started_at else 0
    logging.getLogger(__name__).info(canonical_json({
        "correlation_id": job.job_id, "job_id": job.job_id, "attempt_no": attempt,
        "status": status, "duration_ms": round(max(0, elapsed) * 1000, 3),
        "error_code": error, "analyzer_version": job.provenance.analyzer_version,
    }))


def diagnostics(path: str | Path) -> dict:
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        counts = dict(db.execute("SELECT status, count(*) FROM analysis_jobs GROUP BY status"))
        timed, mean_ms = db.execute(
            """SELECT count(*), round(avg(max(0, (julianday(finished_at) - julianday(started_at)) * 86400000)), 3)
               FROM analysis_jobs WHERE started_at IS NOT NULL AND finished_at IS NOT NULL"""
        ).fetchone()
        retries = db.execute("SELECT count(*) FROM job_attempts WHERE attempt_no > 1").fetchone()[0]
        return {"jobs": counts, "retries": retries, "timed_jobs": timed, "mean_duration_ms": mean_ms}


@contextmanager
def worker_lease(path: str | Path) -> Iterator[None]:
    """Эксклюзивно зарезервировать БД за одним исполнителем на время работы."""
    database = Path(path).resolve()
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database.with_name(f"{database.name}.worker.sqlite3"), timeout=0)) as lease:
        try:
            lease.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise StateError("для этой базы уже запущен исполнитель") from exc
            raise
        yield


def _job(row: sqlite3.Row) -> AnalysisJob:
    data = dict(row)
    del data["requester"], data["idempotency_key"]
    data["provenance"] = AnalysisProvenance(**json.loads(data["provenance"]))
    data["status"] = JobStatus(data["status"])
    data["error_code"] = JobErrorCode(data["error_code"]) if data["error_code"] is not None else None
    return AnalysisJob(**data)


class SQLiteState:
    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(path)
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(_SCHEMA)
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def get(self, submission_id: str) -> Submission | None:
        row = self._db.execute("SELECT body FROM submissions WHERE submission_id = ?", (submission_id,)).fetchone()
        return parse_submission(json.loads(row["body"])) if row is not None else None

    def add(self, submission: Submission) -> None:
        with self._db:
            insert = self._db.execute(
                "INSERT INTO submissions VALUES (?, ?, ?) ON CONFLICT(submission_id) DO NOTHING",
                (submission.submission_id, submission.content_hash, canonical_json(asdict(submission))),
            )
            if insert.rowcount != 1:
                raise DuplicateSubmissionError(f"submission_id {submission.submission_id!r} уже существует")

    def all(self) -> list[Submission]:
        rows = self._db.execute("SELECT body FROM submissions ORDER BY rowid")
        return [parse_submission(json.loads(row["body"])) for row in rows]

    def __len__(self) -> int:
        return self._db.execute("SELECT count(*) FROM submissions").fetchone()[0]

    def get_job(self, job_id: str) -> AnalysisJob | None:
        row = self._db.execute("SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _job(row) if row is not None else None

    def find_request(self, requester: str, key: str) -> AnalysisJob | None:
        row = self._db.execute(
            "SELECT * FROM analysis_jobs WHERE requester = ? AND idempotency_key = ?", (requester, key),
        ).fetchone()
        return _job(row) if row is not None else None

    def enqueue(self, analysis: PreparedAnalysis, requester: str, key: str) -> AnalysisJob:
        context = analysis.context
        submission = analysis.submission
        if context.execution is None:
            raise StateError("для фонового анализа необходима конфигурация исполнения")
        identity = (submission.submission_id, submission.content_hash, analysis.analyzer.analyzer_id, context.config_hash)
        with self._db:
            row = self._db.execute(
                """INSERT INTO analysis_jobs (
                       job_id, submission_id, submission_hash, analyzer_id, config_hash, status, attempt_no,
                       created_at, mode, config_version, feature_schema_version, prompt_template_version,
                       provenance, requester, idempotency_key
                   )
                   SELECT ?, ?, ?, ?, ?, 'queued', coalesce(max(attempt_no), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ?
                     FROM analysis_jobs
                    WHERE submission_id = ? AND submission_hash = ? AND analyzer_id = ? AND config_hash = ?
                   RETURNING *""",
                (str(uuid4()), *identity, utc_now(), context.mode, context.config_version,
                 context.feature_schema_version, context.prompt_template_version if context.mode == "llm" else None,
                 canonical_json(asdict(context.execution)), requester, key, *identity),
            ).fetchone()
            return _job(row)

    def start(self, job_id: str) -> AnalysisJob:
        with self._db:
            row = self._db.execute(
                """UPDATE analysis_jobs SET status = 'running', started_at = ?
                    WHERE job_id = ? AND status = 'queued' RETURNING *""",
                (utc_now(), job_id),
            ).fetchone()
            if row is None:
                raise StateError("запустить можно только задание в очереди")
            job = _job(row)
            self._start_attempt(job_id, 1, job.started_at)
        _log(job, 1, "running", None)
        return job

    def _start_attempt(self, job_id: str, number: int, started: str) -> None:
        self._db.execute("INSERT INTO job_attempts VALUES (?, ?, ?, NULL, 'running', NULL)",
                         (job_id, number, started))

    def attempts(self, job_id: str) -> list[dict]:
        return [dict(row) for row in self._db.execute(
            "SELECT * FROM job_attempts WHERE job_id = ? ORDER BY attempt_no", (job_id,))]

    def retry(self, job_id: str, code: JobErrorCode) -> None:
        if not code.transient:
            raise StateError("постоянная ошибка не допускает повтора")
        with self._db:
            row = self._db.execute(
                """UPDATE job_attempts SET status = 'failed', finished_at = ?, error_code = ?
                   WHERE job_id = ? AND status = 'running' RETURNING *""", (utc_now(), code, job_id)
            ).fetchone()
            if row is None:
                raise StateError("нет активной попытки")
            job = self.get_job(job_id)
        _log(job, row["attempt_no"], "retrying", row["started_at"], code)

    def resume(self, job_id: str) -> None:
        with self._db:
            job = self.get_job(job_id)
            attempts = self.attempts(job_id)
            if not job or job.status != JobStatus.RUNNING or not attempts or attempts[-1]["status"] != "failed":
                raise StateError("нет ожидающего повтора")
            number = len(attempts) + 1
            self._start_attempt(job_id, number, utc_now())
        _log(job, number, "running", None)

    def _finish(self, job_id: str, status: JobStatus, error_code: JobErrorCode | None,
                report: AnalysisReport | None = None) -> AnalysisJob:
        with self._db:
            row = self._db.execute(
                """UPDATE analysis_jobs SET status = ?, error_code = ?, finished_at = ?
                   WHERE job_id = ? AND (status = 'running' OR
                       (status = 'queued' AND (? = 'cancelled' OR ? = 'interrupted')))
                   RETURNING *""",
                (status, error_code, utc_now(), job_id, status, error_code),
            ).fetchone()
            if row is None:
                saved = self.get_job(job_id)
                if report and saved and (saved.status, saved.error_code) == (status, error_code):
                    previous = self._db.execute(
                        "SELECT body FROM analysis_reports WHERE job_id = ?", (job_id,)
                    ).fetchone()
                    if previous and AnalysisReport.from_dict(json.loads(previous["body"])) == report:
                        return saved
                raise StateError("переход из текущего состояния задания недопустим")
            job = _job(row)
            self._db.execute(
                """UPDATE job_attempts SET status = ?, error_code = ?, finished_at = ?
                   WHERE job_id = ? AND status = 'running'""", (status, error_code, job.finished_at, job_id),
            )
            if report is not None:
                if (
                    report.submission_id != job.submission_id or report.submission_hash != job.submission_hash
                    or report.analyzer_id != job.analyzer_id or report.config_hash != job.config_hash
                    or report.analyzer_version != job.provenance.analyzer_version
                ):
                    raise StateError("отчёт относится к другому анализу")
                self._db.execute("INSERT INTO analysis_reports VALUES (?, ?, ?)",
                                 (job_id, report.report_id, canonical_json(report.to_dict())))
            attempts = self.attempts(job_id)
        started = attempts[-1]["started_at"] if attempts else job.started_at
        _log(job, len(attempts), status, started, error_code)
        return job

    def cancel(self, job_id: str) -> AnalysisJob:
        return self._finish(job_id, JobStatus.CANCELLED, None)

    def fail(self, job_id: str, code: JobErrorCode, report: AnalysisReport | None = None) -> AnalysisJob:
        if report and (not report.review_required or not report.findings or
                       any(f.kind != "processing_error" or f.score is not None for f in report.findings)):
            raise StateError("при отказе допустим только отчёт об ошибке для ручного разбора")
        status = JobStatus.TIMED_OUT if code == JobErrorCode.TIMEOUT else JobStatus.FAILED
        return self._finish(job_id, status, code, report)

    def succeed(self, job_id: str, report: AnalysisReport) -> AnalysisJob:
        return self._finish(job_id, JobStatus.SUCCEEDED, None, report)

    def reports(self, submission_id: str) -> list[tuple[str, AnalysisReport]]:
        rows = self._db.execute(
            """SELECT job_id, body FROM analysis_jobs JOIN analysis_reports USING (job_id)
                WHERE submission_id = ? ORDER BY finished_at, job_id""",
            (submission_id,),
        )
        return [(row["job_id"], AnalysisReport.from_dict(json.loads(row["body"]))) for row in rows]

    def report_submission(self, report_id: str) -> Submission | None:
        row = self._db.execute(
            "SELECT submission_id FROM analysis_reports JOIN analysis_jobs USING (job_id) WHERE report_id = ?",
            (report_id,),
        ).fetchone()
        return self.get(row["submission_id"]) if row else None

    def decide(self, report_id: str, teacher_id: str, outcome: Outcome, rationale: str) -> TeacherDecision:
        decision = TeacherDecision(str(uuid4()), report_id, teacher_id, outcome, rationale.strip(), utc_now())
        with self._db:
            self._db.execute(
                """INSERT INTO teacher_decisions VALUES
                   (:decision_id, :report_id, :teacher_id, :outcome, :rationale, :created_at)""", asdict(decision),
            )
        return decision

    def decisions(self, report_id: str) -> list[TeacherDecision]:
        rows = self._db.execute("SELECT * FROM teacher_decisions WHERE report_id = ? ORDER BY rowid", (report_id,))
        return [TeacherDecision(**{**row, "outcome": Outcome(row["outcome"])}) for row in rows]

    def recover_interrupted(self) -> None:
        pending = self._db.execute(
            "SELECT job_id FROM analysis_jobs WHERE status IN ('queued', 'running')"
        ).fetchall()
        for row in pending:
            self.fail(row["job_id"], JobErrorCode.INTERRUPTED)
