import asyncio
import importlib.util
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote
from unittest.mock import patch

from school_lab.ai.analyzers import create_model_stub_analyzer
from school_lab.auth import Principal, load_principals
from school_lab.cli import main
from school_lab.contracts import AnalysisProvenance
from school_lab.errors import ConfigError
from school_lab.execution import ExecutionLimits
from school_lab.registry import default_registry
from tests.helpers import ASSIGNMENT, payload, provider
from tests.test_execution import ControlledAdapter, until

if importlib.util.find_spec("fastapi"):
    from school_lab.api import create_app
else:
    create_app = None


async def http(app, method, path, *, token="owner", body=None, key=None):
    headers = []
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    if key is not None:
        headers.append((b"idempotency-key", key.encode()))
    data = b""
    if body is not None:
        headers.append((b"content-type", b"application/json"))
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "method": method,
        "path": unquote(path), "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "http_version": "1.1", "scheme": "http", "headers": headers,
    }

    async def receive():
        return {"type": "http.request", "body": data}

    messages = []

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m["body"] for m in messages if "body" in m))


@unittest.skipIf(create_app is None, "требуется extra api")
class HttpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.database = Path(folder.name) / "state.sqlite3"
        self.auth = {
            "owner": Principal("student", "st-1"),
            "peer": Principal("student", "st-2"),
            "teacher": Principal("teacher", "teacher-1", frozenset({ASSIGNMENT.assignment_id})),
            "other-teacher": Principal("teacher", "teacher-2", frozenset({"other"})),
        }

    def app(self, **options):
        return create_app(self.database, provider(), self.auth, **options)

    async def test_server_links_each_analyzer_to_its_own_run(self):
        config = {"SCHOOL_MODEL_URL": "https://provider.invalid/chat", "SCHOOL_MODEL_NAME": "external-v1",
                  "SCHOOL_MODEL_RUN_URI": "runs:/external/model", "SCHOOL_STUB_RUN_URI": "runs:/local"}
        with (patch.dict(os.environ, config), patch("school_lab.auth.load_principals", return_value=self.auth),
              patch("school_lab.cli.load_assignments", return_value=provider()), patch("uvicorn.run") as run):
            self.assertEqual(main(["serve", "--auth", "profiles", "--assignments", "tasks",
                                   "--db", str(self.database)]), 0)
        app = run.call_args.args[0]
        async with app.router.lifespan_context(app):
            await http(app, "POST", "/submissions", body=payload())
            with patch("school_lab.execution._run_process", return_value=None):
                for name, uri in (("model-http", "runs:/external/model"), ("model-stub", "runs:/local")):
                    status, job = await http(app, "POST", "/submissions/s-1/analysis",
                                             body={"analyzer_id": name}, key=name)
                    self.assertEqual(status, 202)
                    self.assertEqual(job["provenance"]["mlflow_run_uri"], uri)
                    await http(app, "POST", f"/jobs/{job['job_id']}/cancel")

    async def test_teacher_history_and_student_feedback_survive_restart(self):
        app = self.app()
        item = payload(ai_declaration={"used": True, "tool": "demo", "purpose": "объяснение",
                                       "verified_by_student": True})
        async with app.router.lifespan_context(app):
            self.assertEqual((await http(app, "POST", "/submissions", body=item))[0], 201)
            _, job = await http(app, "POST", "/submissions/s-1/analysis",
                                body={"analyzer_id": "requirements-baseline"}, key="demo")
            await until(lambda: app.state.store.get_job(job["job_id"]).status == "succeeded")
            _, [report] = await http(app, "GET", "/submissions/s-1/reports", token="teacher")
            self.assertTrue(report["findings"][0]["evidence"])
            source = "/submissions/s-1/source"
            self.assertEqual(await http(app, "GET", source, token="teacher"), (200, item))
            route = f"/reports/{report['report_id']}/decisions"
            self.assertEqual(await http(app, "GET", route, token="teacher"), (200, []))
            body = {"outcome": "needs_clarification", "rationale": "Объясните выбор алгоритма"}
            for token in ("peer", "other-teacher"):
                for url in (source, route):
                    self.assertEqual((await http(app, "GET", url, token=token))[0], 404)
                self.assertEqual((await http(app, "POST", route, token=token, body=body))[0], 404)
            self.assertEqual((await http(app, "POST", route, body=body))[0], 403)
            for invalid in ({"outcome": "policy_violation"}, {"outcome": "policy_violation", "rationale": "  "},
                            {"outcome": "automatic"}, {**body, "teacher_id": "spoof"}):
                self.assertEqual((await http(app, "POST", route, token="teacher", body=invalid))[0], 422)
            history = []
            for decision in (body, {"outcome": "no_issue", "rationale": "Ответ принят"}):
                status, saved = await http(app, "POST", route, token="teacher", body=decision)
                self.assertEqual((status, saved["teacher_id"]), (201, "teacher-1"))
                history.append(saved)
            self.assertNotEqual(history[0]["decision_id"], history[1]["decision_id"])
        reopened = self.app()
        async with reopened.router.lifespan_context(reopened):
            self.assertEqual(await http(reopened, "GET", route, token="teacher"), (200, history))
            self.assertEqual(await http(reopened, "GET", "/submissions/s-1/reports"), (200, [report]))
            _, feedback = await http(reopened, "GET", route)
            self.assertEqual([d["outcome"] for d in feedback], ["needs_clarification", "no_issue"])
            self.assertTrue(all(set(d) == {"outcome", "rationale", "created_at"} for d in feedback))

    async def test_access_submission_idempotency_report_and_restart(self):
        sid = "student/work"
        url = "/submissions/student%2Fwork"
        item = payload(submission_id=sid)
        app = self.app(configs={"model-stub": {"mode": "llm", "prompt_template_version": "classroom-v2"}})
        async with app.router.lifespan_context(app):
            self.assertEqual((await http(app, "POST", "/submissions", token="peer", body=item))[0], 404)
            self.assertEqual((await http(app, "POST", "/submissions", token="teacher", body=item))[0], 403)
            self.assertEqual((await http(app, "POST", "/submissions", token=None, body=item))[0], 401)
            self.assertEqual((await http(app, "POST", "/submissions", body=b'{"text":1,"text":2}'))[0], 422)
            self.assertEqual((await http(app, "POST", "/submissions", body={**item, "text": "\ud800"}))[0], 422)
            created, accepted = await http(app, "POST", "/submissions", body=item)
            self.assertEqual((created, accepted["status"]), (201, "accepted"))
            self.assertEqual((await http(app, "POST", "/submissions", body=item))[0], 200)
            self.assertEqual((await http(app, "POST", "/submissions", body={**item, "code": "changed"}))[0], 409)
            self.assertEqual((await http(app, "POST", "/submissions", token="peer",
                                         body={**item, "student_id": "st-2"}))[0], 404)
            self.assertEqual((await http(app, "POST", url + "/analysis", body={"analyzer_id": "length"}))[0], 422)
            analysis = {"analyzer_id": "model-stub"}
            a, b = await asyncio.gather(
                http(app, "POST", url + "/analysis", body=analysis, key="key-1"),
                http(app, "POST", url + "/analysis", body=analysis, key="key-1"),
            )
            (status_a, job), (status_b, replay) = a, b
            self.assertEqual((status_a, status_b), (202, 202))
            self.assertEqual(job["job_id"], replay["job_id"])
            self.assertEqual(job["submission_hash"], accepted["submission_hash"])
            self.assertEqual(job["prompt_template_version"], "classroom-v2")
            self.assertEqual(job["provenance"]["model_version"], "local-stub-v1")
            self.assertEqual(job["provenance"]["batch_size"], 1)
            self.assertNotIn("idempotency_key", job)
            job_url = f"/jobs/{job['job_id']}"
            conflict = await http(app, "POST", url + "/analysis", body={"analyzer_id": "requirements-baseline"},
                                  key="key-1")
            self.assertEqual(conflict[0], 409)
            await until(lambda: app.state.store.get_job(job["job_id"]).status == "succeeded")
            own_status, own_reports = await http(app, "GET", url + "/reports")
            self.assertEqual(own_status, 200)
            self.assertEqual(len(own_reports), 1)
            self.assertEqual(own_reports[0]["config_hash"], job["config_hash"])
            self.assertEqual(own_reports[0]["submission_hash"], job["submission_hash"])
            self.assertEqual(await http(app, "GET", url + "/reports", token="teacher"), (200, own_reports))
            for token in ("peer", "other-teacher"):
                with self.subTest(token=token):
                    self.assertEqual((await http(app, "GET", url + "/reports", token=token))[0], 404)
                    self.assertEqual((await http(app, "GET", job_url, token=token))[0], 404)
                    self.assertEqual((await http(app, "POST", job_url + "/cancel", token=token))[0], 404)
                    self.assertEqual((await http(app, "POST", url + "/analysis", token=token,
                                                 body=analysis, key="key-1"))[0], 404)

        reopened = self.app()
        async with reopened.router.lifespan_context(reopened):
            self.assertEqual(await http(reopened, "GET", url + "/reports"), (200, own_reports))
            state, stored_job = await http(reopened, "GET", job_url)
            self.assertEqual((state, stored_job["status"]), (200, "succeeded"))
            self.assertEqual(stored_job["prompt_template_version"], "classroom-v2")
            self.assertEqual((await http(reopened, "POST", url + "/analysis", body=analysis, key="key-1"))[0], 409)

    async def test_http_overflow_and_running_cancellation(self):
        spawn = multiprocessing.get_context("spawn")
        started = spawn.Event()
        adapter = ControlledAdapter(gate=spawn.Semaphore(0), started=started)
        registry = default_registry()
        registry.register("model-stub", lambda config: create_model_stub_analyzer(config, model=adapter), replace=True)
        provenance = AnalysisProvenance(model_version="demo-v2", index_version="idx-v1",
                                        mlflow_run_uri="runs:/fixture-run/model")
        app = self.app(limits=ExecutionLimits(1, 0), registry=registry, provenance={"model-stub": provenance})
        async with app.router.lifespan_context(app):
            for sid in ("one", "two"):
                self.assertEqual((await http(app, "POST", "/submissions", body=payload(submission_id=sid)))[0], 201)
            analysis = {"analyzer_id": "model-stub"}
            code, job = await http(app, "POST", "/submissions/one/analysis", body=analysis, key="one")
            self.assertEqual(code, 202)
            self.assertEqual(job["provenance"]["mlflow_run_uri"], provenance.mlflow_run_uri)
            self.assertEqual(job["provenance"]["index_version"], provenance.index_version)
            await until(started.is_set)
            self.assertEqual((await http(app, "POST", "/submissions/two/analysis", body=analysis, key="two"))[0], 429)
            self.assertEqual((await http(app, "POST", "/submissions", body=payload(submission_id="two")))[0], 200)
            code, stopped = await http(app, "POST", f"/jobs/{job['job_id']}/cancel", token="teacher")
            self.assertEqual((code, stopped["status"]), (200, "cancelled"))
            self.assertIsNotNone(stopped["started_at"])
            self.assertEqual(await http(app, "GET", "/submissions/one/reports"), (200, []))

    async def test_model_error_response_contains_only_public_code(self):
        adapter = ControlledAdapter(actions={"s-1": "unavailable"})
        registry = default_registry()
        registry.register("model-stub", lambda config: create_model_stub_analyzer(config, model=adapter), replace=True)
        app = self.app(registry=registry)
        async with app.router.lifespan_context(app):
            await http(app, "POST", "/submissions", body=payload())
            _, job = await http(app, "POST", "/submissions/s-1/analysis",
                                body={"analyzer_id": "model-stub"}, key="one")
            await until(lambda: app.state.store.get_job(job["job_id"]).status == "failed")
            status, failed = await http(app, "GET", f"/jobs/{job['job_id']}")
            self.assertEqual((status, failed["error_code"]), (200, "model_unavailable"))
            self.assertNotIn("private-provider-sentinel", json.dumps(failed))
            self.assertEqual(len(failed["attempts"]), 3)
            _, [report] = await http(app, "GET", "/submissions/s-1/reports")
            self.assertTrue(report["review_required"])
            self.assertEqual(report["findings"][0]["kind"], "processing_error")
            self.assertEqual(await http(app, "GET", f"/reports/{report['report_id']}/decisions"), (200, []))


class AuthTests(unittest.TestCase):
    def test_load_roles_and_reject_invalid_auth_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "auth.json"
            path.write_text('{"a":{"role":"student","id":"st-1"},'
                            '"b":{"role":"teacher","id":"t-1","assignments":["lab-1"]}}', encoding="utf-8")
            self.assertEqual(load_principals(path)["a"], Principal("student", "st-1"))
            self.assertEqual(load_principals(path)["b"].assignments, frozenset({"lab-1"}))
            for text in ('[1]', '{"a":{"role":"teacher","id":"t-1"}}', '{"x y":{"role":"student","id":"st-1"}}'):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        load_principals(path)
