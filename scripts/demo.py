"""Сквозной HTTP-сценарий с одноразовыми профилями и собственной временной БД."""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@contextmanager
def server(directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "school_lab", "serve", "--assignments", str(EXAMPLES / "assignments.json"),
               "--auth", "auth.json", "--db", "demo.sqlite3", "--port", str(port)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SCHOOL_MODEL_", "SCHOOL_STUB_"))}
    process = subprocess.Popen(command, cwd=directory, env=env)
    try:
        for _ in range(150):
            if process.poll() is not None:
                raise RuntimeError("API завершился при запуске")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except ConnectionRefusedError:
                time.sleep(0.1)
        else:
            raise TimeoutError("API не запустился")

        def request(token, path, body=None, key=None):
            headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
            if key:
                headers["Idempotency-Key"] = key
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                data = json.dumps(body).encode() if body is not None else None
                connection.request("POST" if data else "GET", path, data, headers)
                result = connection.getresponse()
                if not 200 <= result.status < 300:
                    raise RuntimeError(f"{path} вернул HTTP {result.status}")
                return json.loads(result.read())
            finally:
                connection.close()
        yield request
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)


def demo(directory):
    student, teacher = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    profiles = {student: {"role": "student", "id": "student-001"},
                teacher: {"role": "teacher", "id": "teacher-001", "assignments": ["assignment-01"]}}
    (directory / "auth.json").write_text(json.dumps(profiles), encoding="utf-8")
    item = json.loads((EXAMPLES / "submissions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    item["ai_declaration"] = {"used": True, "tool": "demo", "purpose": "разбор условия", "verified_by_student": True}
    root = "/submissions/" + item["submission_id"]
    with server(directory) as request:
        request(student, "/submissions", item)
        for analyzer in ("requirements-baseline", "model-stub"):
            job = request(student, root + "/analysis", {"analyzer_id": analyzer}, analyzer)
            for _ in range(300):
                job = request(student, "/jobs/" + job["job_id"])
                if job["status"] not in ("queued", "running"):
                    break
                time.sleep(0.05)
            if job["status"] != "succeeded":
                raise RuntimeError(f"{analyzer}: {job['status']}")
        source = request(teacher, root + "/source")
        reports = request(teacher, root + "/reports")
        report = next(r for r in reports if r["job_id"] == job["job_id"])
        route = f"/reports/{report['report_id']}/decisions"
        if request(teacher, route) or source != item or not report["findings"][0]["evidence"]:
            raise RuntimeError("неожиданный результат до ручного разбора")
        print(json.dumps({"declaration": source["ai_declaration"], "findings": report["findings"]},
                         ensure_ascii=False, indent=2))
        # Фиксированные реплики преподавателя в сценарии, независимо от score.
        request(teacher, route, {"outcome": "needs_clarification", "rationale": "Почему отбрасываются x < 0?"})
        request(teacher, route, {"outcome": "no_issue", "rationale": "Условие x >= 0 соответствует заданию."})
    with server(directory) as request:
        feedback = request(student, route)
        if (request(student, root + "/reports") != reports
                or [row["outcome"] for row in feedback] != ["needs_clarification", "no_issue"]
                or any("teacher_id" in row for row in feedback)):
            raise RuntimeError("ошибка чтения истории после перезапуска")
        print(json.dumps({"reports": len(reports), "feedback_after_restart": feedback}, ensure_ascii=False, indent=2))
    subprocess.run([sys.executable, "-m", "school_lab", "diagnostics", "--db", "demo.sqlite3"],
                   cwd=directory, check=True)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        demo(Path(work))
