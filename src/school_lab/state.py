"""SQLite-репозиторий исходных сдач, попыток и отчётов."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from .analysis import PreparedAnalysis
from .contracts import AnalysisProvenance, AnalysisReport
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
"""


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
            return _job(row)

    def _finish(self, job_id: str, status: JobStatus, error_code: JobErrorCode | None) -> AnalysisJob:
        row = self._db.execute(
            """UPDATE analysis_jobs SET status = ?, error_code = ?, finished_at = ?
                WHERE job_id = ? AND (status = 'running' OR (status = 'queued' AND ? = 'cancelled'))
                RETURNING *""",
            (status, error_code, utc_now(), job_id, status),
        ).fetchone()
        if row is None:
            raise StateError("переход из текущего состояния задания недопустим")
        return _job(row)

    def cancel(self, job_id: str) -> AnalysisJob:
        with self._db:
            return self._finish(job_id, JobStatus.CANCELLED, None)

    def fail(self, job_id: str, code: JobErrorCode) -> AnalysisJob:
        status = JobStatus.TIMED_OUT if code == JobErrorCode.TIMEOUT else JobStatus.FAILED
        with self._db:
            return self._finish(job_id, status, code)

    def succeed(self, job_id: str, report: AnalysisReport) -> AnalysisJob:
        with self._db:
            job = self._finish(job_id, JobStatus.SUCCEEDED, None)
            if (
                report.submission_id != job.submission_id or report.submission_hash != job.submission_hash
                or report.analyzer_id != job.analyzer_id or report.config_hash != job.config_hash
                or report.analyzer_version != job.provenance.analyzer_version
            ):
                raise StateError("отчёт относится к другому анализу")
            self._db.execute("INSERT INTO analysis_reports VALUES (?, ?, ?)",
                             (job_id, report.report_id, canonical_json(report.to_dict())))
            return job

    def reports(self, submission_id: str) -> list[tuple[str, AnalysisReport]]:
        rows = self._db.execute(
            """SELECT job_id, body FROM analysis_jobs JOIN analysis_reports USING (job_id)
                WHERE submission_id = ? AND status = 'succeeded' ORDER BY finished_at, job_id""",
            (submission_id,),
        )
        return [(row["job_id"], AnalysisReport.from_dict(json.loads(row["body"]))) for row in rows]

    def recover_interrupted(self) -> None:
        with self._db:
            self._db.execute(
                """UPDATE analysis_jobs SET status = 'failed', error_code = 'interrupted', finished_at = ?
                    WHERE status IN ('queued', 'running')""",
                (utc_now(),),
            )
