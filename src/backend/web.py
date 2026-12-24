"""Browser interface and API for Vibe's local models."""

import io
import json
import logging
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from local.constants import Srv

LOGGER = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "web"
MAX_BODY = 2 * 1024 * 1024
MAX_TEXT = 4000


class ModelUnavailableError(Exception):
    pass


class WebAssistant:
    def __init__(self, app):
        self.app = app
        self.lock = threading.Lock()
        self.stt = None
        self.voice = None
        self.vehicle_intents = None
        self.generation_provider = (
            os.getenv("VIBE_WEB_GENERATION_PROVIDER", "local").strip().lower()
        )
        if self.generation_provider not in ("local", "gateway"):
            raise ValueError("VIBE_WEB_GENERATION_PROVIDER must be local or gateway")
        rag = app.services[Srv.RAG]
        rag.add_qa_pair(rag.qa_dataset)

    def chat(self, mode, message, history, vehicle_source=None):
        if mode not in ("generative", "qa", "intent"):
            raise ValueError("Choose generative, qa, or intent mode.")
        if (
            not isinstance(message, str)
            or not message.strip()
            or len(message) > MAX_TEXT
        ):
            raise ValueError("Message must contain 1 to 4000 characters.")
        if not isinstance(history, list) or len(history) > 10:
            raise ValueError("History must contain at most 10 messages.")
        for item in history:
            if (
                not isinstance(item, dict)
                or item.get("role") not in ("user", "assistant")
                or not isinstance(item.get("content"), str)
                or len(item["content"]) > MAX_TEXT
            ):
                raise ValueError("Invalid conversation history.")
        with self.lock:
            rag = self.app.services[Srv.RAG]
            if mode == "qa":
                return rag.retrieve_similar_qa_pair_with_relevant_scores(
                    message.strip()
                )
            if mode == "intent":
                if self.vehicle_intents is None:
                    from local.ir_service import VehicleIrService

                    self.vehicle_intents = VehicleIrService(self.app.root)
                return self.vehicle_intents.answer(message.strip(), vehicle_source)
            if self.app.services[Srv.TEXT_GEN] is None:
                if self.generation_provider == "gateway":
                    from local.cloud_text_gen import GatewayTextGenService

                    self.app.services[Srv.TEXT_GEN] = GatewayTextGenService()
                else:
                    from local.text_gen import TextGenService

                    self.app.services[Srv.TEXT_GEN] = TextGenService(self.app.root)
            # Keep the prompt bounded for the model's 4096-token context.
            previous = "\n".join(
                f"{item['role']}: {item['content']}" for item in history
            )[-4000:]
            prompt = (
                f"Conversation so far:\n{previous}\n\nUser: {message.strip()}"
                if previous
                else message.strip()
            )
            context = rag.retrieve_similar_entries(message.strip())[:4000]
            tokens = self.app.services[Srv.TEXT_GEN].generate(prompt, context)
            answer = "".join(tokens).strip()
            if not answer:
                raise RuntimeError("The language model returned an empty response.")
            return answer

    def transcribe(self, data):
        import numpy as np

        try:
            with wave.open(io.BytesIO(data), "rb") as audio:
                if (
                    audio.getnchannels() != 1
                    or audio.getsampwidth() != 2
                    or audio.getframerate() != 16000
                    or audio.getnframes() > 16000 * 30
                ):
                    raise ValueError(
                        "Audio must be mono 16-bit PCM at 16 kHz, up to 30 seconds."
                    )
                samples = np.frombuffer(
                    audio.readframes(audio.getnframes()), dtype="<i2"
                ).astype(np.float32)
        except (wave.Error, EOFError) as exc:
            raise ValueError("Invalid WAV audio.") from exc
        if not len(samples) or samples.std() == 0:
            raise ValueError("No speech was recorded.")
        with self.lock:
            if self.stt is None:
                from local.stt import SpeechToTextService

                model_dir = Path(self.app.root) / os.environ["MODEL_FOLDER"]
                if (
                    not (model_dir / os.environ["ONNX_MODEL"]).is_file()
                    or not (model_dir / os.environ["PROCESSOR"]).is_dir()
                ):
                    raise ModelUnavailableError(
                        "Speech models are not installed; see the README."
                    )
                service = SpeechToTextService(self.app.root)
                if not hasattr(service, "processor") or not hasattr(
                    service, "ort_session"
                ):
                    raise ModelUnavailableError(
                        "Speech model could not be loaded; check the server logs."
                    )
                self.stt = service
            return self.stt.transcribe(samples)

    def speak(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise ValueError("Text must contain 1 to 4000 characters.")
        with self.lock:
            if self.voice is None:
                from piper.voice import PiperVoice

                model = (
                    Path(self.app.root)
                    / os.environ["MODEL_FOLDER"]
                    / os.environ["TTS_MODEL"]
                )
                if not model.is_file() or not Path(str(model) + ".json").is_file():
                    raise ModelUnavailableError(
                        "Speech models are not installed; see the README."
                    )
                self.voice = PiperVoice.load(model)
            output = io.BytesIO()
            with wave.open(output, "wb") as audio:
                self.voice.synthesize(text, audio)
            return output.getvalue()


def make_handler(assistant):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, status, payload):
            self.respond(
                status, json.dumps(payload).encode(), "application/json; charset=utf-8"
            )

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/healthz":
                return self.json_response(200, {"status": "ok"})
            if path == "/api/config":
                return self.json_response(
                    200, {"generation_provider": assistant.generation_provider}
                )
            files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
            }
            if path not in files:
                return self.json_response(404, {"error": "Not found."})
            filename, content_type = files[path]
            self.respond(200, (STATIC / filename).read_bytes(), content_type)

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in ("/api/chat", "/api/transcribe", "/api/speech"):
                return self.json_response(404, {"error": "Not found."})
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.json_response(
                    403, {"error": "Cross-origin requests are not allowed."}
                )
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_BODY:
                    return self.json_response(
                        413, {"error": "Request is empty or too large."}
                    )
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete request.")
                if path == "/api/transcribe":
                    return self.json_response(200, {"text": assistant.transcribe(body)})
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object.")
                if path == "/api/chat":
                    answer = assistant.chat(
                        payload.get("mode"),
                        payload.get("message"),
                        payload.get("history", []),
                        payload.get("vehicle_source"),
                    )
                    return self.json_response(200, {"answer": answer})
                return self.respond(
                    200, assistant.speak(payload.get("text")), "audio/wav"
                )
            except (ValueError, UnicodeDecodeError) as exc:
                return self.json_response(400, {"error": str(exc)})
            except ModelUnavailableError as exc:
                LOGGER.warning("Web model unavailable: %s", exc)
                return self.json_response(503, {"error": str(exc)})
            except Exception:
                LOGGER.exception("Web request failed")
                return self.json_response(
                    500,
                    {
                        "error": "Request failed. Check the server logs and model installation."
                    },
                )

    return Handler


def run_web(app):
    assistant = WebAssistant(app)
    host = os.getenv("WEB_HOST", "0.0.0.0")
    port = int(os.getenv("WEB_PORT", "8080"))
    server = ThreadingHTTPServer((host, port), make_handler(assistant))
    LOGGER.info("Web interface listening on %s:%s", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
