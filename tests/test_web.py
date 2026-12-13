import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from psc.__main__ import EXAMPLE_SPANS, SENTENCE
from psc.adapter import load_profile
from psc.llm import chat_model
from psc.pipeline import run_attempt
from psc.web.__main__ import MAX_BYTES, SENTENCES, handler


@pytest.fixture
def serve():
    servers = []

    def start(kind):
        server = HTTPServer(("127.0.0.1", 0), kind)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def post(url, body=b"x" * 100, **headers):
    request = urllib.request.Request(f"{url}/attempt", body, headers)
    try:
        with urllib.request.urlopen(request) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


class FakeCoach:
    def attempt(self, sentence, wav):
        if wav.startswith(b"bad"):
            raise ValueError("/private/path should not reach the browser")
        if wav.startswith(b"mfa"):
            raise FileNotFoundError("mfa")
        return {"sentence": sentence}


def test_attempts_need_a_known_sentence_and_a_sane_size(serve):
    url = serve(handler(FakeCoach()))
    assert post(url, **{"X-Sentence": "1"}) == (200, {"sentence": SENTENCES[1]})
    assert post(url)[0] == 404
    assert post(url, **{"X-Sentence": "-1"})[0] == 404
    assert post(url, **{"X-Sentence": str(len(SENTENCES))})[0] == 404
    assert post(url, b"", **{"X-Sentence": "1"})[0] == 413
    assert post(url, b"x", **{"X-Sentence": "1", "Content-Length": str(MAX_BYTES + 1)})[0] == 413


def test_failed_analysis_hides_server_details(serve):
    code, body = post(serve(handler(FakeCoach())), b"bad" * 50, **{"X-Sentence": "1"})
    assert code == 422 and "private" not in json.dumps(body)
    assert post(serve(handler(FakeCoach())), b"mfa" * 50, **{"X-Sentence": "1"})[0] == 422


def test_page_is_served(serve):
    with urllib.request.urlopen(serve(handler(FakeCoach()))) as r:
        assert b"Record" in r.read()


def endpoint(content):
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Endpoint


def coached(llm):
    return run_attempt(SENTENCE, SENTENCE, EXAMPLE_SPANS, load_profile(), llm=llm).reply


def test_llm_reply_is_used_without_its_hidden_reasoning(serve):
    url = serve(endpoint("<think>hmm</think>Nice try! Add a puff of air, like blowing a candle."))
    assert coached(chat_model(url, "m")) == "Nice try! Add a puff of air, like blowing a candle."


def test_learner_still_gets_a_tip_when_the_llm_is_down(serve):
    tip = load_profile()["aspiration"].fallback
    assert coached(chat_model("http://127.0.0.1:1", "m")) == tip
    assert coached(chat_model(serve(endpoint(None)), "m")) == tip

    def broken(system, user):
        raise TypeError("a reply without choices")

    assert coached(broken) == tip
