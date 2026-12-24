"""Exercise the upload language and extraction feedback through the UI."""

import io
import json
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import urlsplit

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize(
    ("selected_language", "query"),
    [("Auto-detect", ""), ("Hindi", "expected_language=hi")],
)
def test_ui_upload_passes_language_and_shows_extraction_failure(
    monkeypatch, selected_language, query
):
    uploaded_queries = []
    message = "The PDF text failed extraction quality checks."
    action = "Upload a Unicode export from the source document."

    def respond(request, timeout):
        path = urlsplit(request.full_url)
        if path.path == "/whoami":
            result = {"actor_id": "reader", "roles": ["ingestor"]}
        elif path.path == "/documents":
            result = []
        elif path.path == "/uploads/jobs":
            assert request.get_method() == "POST"
            assert b"%PDF-1.4 fixture" in request.data
            uploaded_queries.append(path.query)
            result = {"job_id": "job-1"}
        elif path.path == "/ingest/jobs/job-1":
            result = {
                "status": "failed",
                "error_detail": {"message": message, "action": action},
            }
        else:
            pytest.fail(f"Unexpected route: {path.path}")
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    app = AppTest.from_string(
        "from docmind.ui_remote import render\nrender()", default_timeout=15
    )
    app.session_state["personal_access_key"] = "test-key"
    app.run()
    app.sidebar.file_uploader[0].set_value(
        ("sample.pdf", b"%PDF-1.4 fixture", "application/pdf")
    ).run()
    app.sidebar.selectbox[0].set_value(selected_language)
    next(
        button for button in app.sidebar.button if button.label == "Upload document"
    ).click().run()
    next(
        button for button in app.sidebar.button if button.label == "Check upload status"
    ).click().run()

    assert not app.exception
    assert uploaded_queries == [query]
    assert message in [widget.value for widget in app.sidebar.warning]
    assert action in [widget.value for widget in app.sidebar.caption]


def test_an_outage_says_when_to_retry_and_keeps_the_person_and_their_question(monkeypatch):
    service = {"status": 503, "detail": "The database is not answering"}

    def respond(request, timeout):
        assert request.get_header("X-api-key") == "test-key"
        if service["status"] != 200:
            headers = Message()
            if service["status"] == 503:
                headers["Retry-After"] = "5"
            body = io.BytesIO(json.dumps({"detail": service["detail"]}).encode())
            raise HTTPError(request.full_url, service["status"], "", headers, body)
        if urlsplit(request.full_url).path == "/whoami":
            return io.BytesIO(b'{"actor_id": "reader", "roles": []}')
        return io.BytesIO(b"[]")

    monkeypatch.setattr("urllib.request.urlopen", respond)
    app = AppTest.from_string("from docmind.ui_remote import render\nrender()", default_timeout=15).run()
    app.text_input[0].set_value("test-key").run()
    assert [error.value for error in app.error] == ["The database is not answering. Try again in 5 seconds."]

    service["status"] = 200
    app.button[0].click().run()
    assert not app.error and not app.exception
    assert any("reader" in caption.value for caption in app.sidebar.caption)

    service["status"] = 503
    app.text_input[0].set_value("Why?")
    next(button for button in app.button if button.label == "Ask").click().run()
    assert app.error and not app.text_input
    service["status"] = 200
    app.button[0].click().run()
    assert app.text_input[0].value == "Why?"

    service.update(status=401, detail="Invalid or missing X-API-Key")
    app.run()
    assert [error.value for error in app.error] == ["That key was not accepted."]
    assert "access_key" not in app.session_state


@pytest.mark.parametrize(("error", "asked"), [(ConnectionResetError(), 2), (TimeoutError(), 1)])
def test_a_question_whose_connection_breaks_is_asked_once_more(monkeypatch, error, asked):
    questions = []

    def respond(request, timeout):
        path = urlsplit(request.full_url).path
        if path == "/query":
            questions.append(json.loads(request.data)["question"])
            if len(questions) == 1:
                raise error
            return io.BytesIO(b'{"response_id": "r1"}')
        if path == "/responses/r1":
            draft = {"question": "Why?", "answer": "Because.", "review_status": "unreviewed", "sources": []}
            return io.BytesIO(json.dumps(draft).encode())
        return io.BytesIO(b'{"actor_id": "reader", "roles": []}' if path == "/whoami" else b"[]")

    monkeypatch.setattr("urllib.request.urlopen", respond)
    monkeypatch.setattr("docmind.ui_remote.PAUSE_SECONDS", 0)
    app = AppTest.from_string("from docmind.ui_remote import render\nrender()", default_timeout=15).run()
    app.text_input[0].set_value("test-key").run()
    app.text_input[0].set_value("Why?")
    next(button for button in app.button if button.label == "Ask").click().run()
    assert questions == ["Why?"] * asked
    assert [message.value for message in app.error] == ([] if asked == 2 else ["The document service is unavailable"])
