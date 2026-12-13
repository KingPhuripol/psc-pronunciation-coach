"""Local practice page: python -m psc.web, then open http://localhost:8770

ponytail: the standard library's server, one recording at a time, for demos on this machine only.
There is no login and no rate limit, so put a real web server in front before sharing it.
"""

import argparse
import json
import tempfile
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..adapter import load_profile
from ..llm import from_environment
from ..pipeline import run_attempt

PAGE = Path(__file__).parent / "index.html"
MAX_BYTES = 2_000_000  # about a minute of 16 kHz, 16-bit mono
SENTENCES = [
    "Please pack the blue bag today.",
    "I think the ship will stop at night.",
    "The class can play in the park.",
    "Take the cup back to the kitchen.",
]


class Coach:
    def __init__(self, device: str, asr: str):
        from transformers import pipeline

        from ..speech.diagnose import Diagnoser

        self.diagnose = Diagnoser(device)
        self.listen = pipeline("automatic-speech-recognition", asr, device=device)
        self.profile, self.llm, self.lock = load_profile(), from_environment(), threading.Lock()

    def attempt(self, sentence: str, wav: bytes) -> dict:
        from ..speech.features import RATE, read_audio

        # The recording lives in a temporary folder and is deleted before the reply is sent.
        with self.lock, tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "attempt.wav"
            path.write_bytes(wav)
            audio = read_audio(path)
            if not 0.5 <= len(audio) / RATE <= 30:
                raise ValueError("Record between half a second and 30 seconds.")
            transcript = self.listen({"raw": audio, "sampling_rate": RATE})["text"].strip()
            # Semantic gate first: wrong content is not worth aligning (section 2.4).
            feedback = run_attempt(sentence, transcript, [], self.profile)
            if feedback.status != "retry_content":
                spans = self.diagnose(path, sentence)
                feedback = run_attempt(sentence, transcript, spans, self.profile, llm=self.llm)
        return {"transcript": transcript, **asdict(feedback)}


def handler(coach):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/sentences":
                self.reply(200, json.dumps(SENTENCES).encode())
            else:
                self.reply(404, b"{}")

        def do_POST(self) -> None:
            # A custom header forces a CORS preflight, so other websites cannot post here.
            choice = self.headers.get("X-Sentence", "")
            size = self.headers.get("Content-Length", "")
            if self.path != "/attempt" or not (choice.isascii() and choice.isdigit()):
                return self.reply(404, b"{}")
            if int(choice) >= len(SENTENCES):
                return self.reply(404, b"{}")
            if not (size.isascii() and size.isdigit()) or not 44 < int(size) <= MAX_BYTES:
                self.close_connection = True
                return self.reply(413, json.dumps({"error": "Recording too long."}).encode())
            wav = self.rfile.read(int(size))
            try:
                body, code = coach.attempt(SENTENCES[int(choice)], wav), 200
            except (ValueError, RuntimeError, OSError) as error:  # bad audio, or MFA failed
                self.log_error("%s", error)
                body, code = {"error": "That recording could not be analysed. Try again."}, 422
            self.reply(code, json.dumps(body).encode())

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--asr", default="openai/whisper-small.en")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(Coach(args.device, args.asr)))
    print(f"Open http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
