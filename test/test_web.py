import io
import json
import threading
import wave
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from local.constants import Srv
from web import WebAssistant, make_handler


@pytest.fixture
def assistant(tmp_path):
    rag = MagicMock()
    rag.qa_dataset = "qa"
    rag.retrieve_similar_entries.return_value = "document context"
    rag.retrieve_similar_qa_pair_with_relevant_scores.return_value = "stored answer"
    model = MagicMock()
    model.generate.return_value = iter(["generated ", "answer"])
    app = SimpleNamespace(root=tmp_path, services={Srv.RAG: rag, Srv.TEXT_GEN: model})
    return WebAssistant(app)


def test_chat_routes_both_modes_and_passes_history(assistant):
    rag = assistant.app.services[Srv.RAG]
    rag.add_qa_pair.assert_called_once_with("qa")
    assert assistant.chat("qa", "question", []) == "stored answer"
    rag.retrieve_similar_qa_pair_with_relevant_scores.assert_called_once_with(
        "question"
    )
    assert (
        assistant.chat(
            "generative", "follow-up", [{"role": "assistant", "content": "earlier"}]
        )
        == "generated answer"
    )
    prompt, context = assistant.app.services[Srv.TEXT_GEN].generate.call_args.args
    assert "assistant: earlier" in prompt
    assert "follow-up" in prompt
    assert context == "document context"


def test_imports_configured_nordea_dataset(tmp_path):
    rag = MagicMock()
    rag.qa_dataset = "qa_nordea"
    WebAssistant(SimpleNamespace(root=tmp_path, services={Srv.RAG: rag}))
    rag.add_qa_pair.assert_called_once_with("qa_nordea")


def test_initializes_generative_model_lazily(assistant):
    module = MagicMock()
    module.TextGenService.return_value.generate.return_value = iter(["answer"])
    assistant.app.services[Srv.TEXT_GEN] = None
    with patch.dict("sys.modules", {"local.text_gen": module}):
        assert assistant.chat("generative", "question", []) == "answer"
    module.TextGenService.assert_called_once_with(assistant.app.root)


def test_gateway_generation_is_explicit_and_lazy(assistant, monkeypatch):
    module = MagicMock()
    module.GatewayTextGenService.return_value.generate.return_value = iter(["answer"])
    monkeypatch.setenv("VIBE_WEB_GENERATION_PROVIDER", "gateway")
    assistant.app.services[Srv.TEXT_GEN] = None
    with patch.dict("sys.modules", {"local.cloud_text_gen": module}):
        cloud_assistant = WebAssistant(assistant.app)
        assert cloud_assistant.chat("qa", "question", []) == "stored answer"
        module.GatewayTextGenService.assert_not_called()
        assert cloud_assistant.chat("generative", "question", []) == "answer"
    module.GatewayTextGenService.assert_called_once_with()
    assert (
        module.GatewayTextGenService.return_value.generate.call_args.args[1]
        == "document context"
    )


def test_vehicle_intent_mode_is_local_and_does_not_change_qa(assistant):
    service = MagicMock()
    service.answer.return_value = "vehicle example"
    module = MagicMock()
    module.VehicleIrService.return_value = service
    with patch.dict("sys.modules", {"local.ir_service": module}):
        assert assistant.chat("intent", "question", [], "car") == "vehicle example"
        assert (
            assistant.chat("intent", "another question", [], "car") == "vehicle example"
        )
    module.VehicleIrService.assert_called_once_with(assistant.app.root)
    service.answer.assert_any_call("question", "car")
    assert assistant.chat("qa", "question", []) == "stored answer"
    assistant.app.services[Srv.TEXT_GEN].generate.assert_not_called()


def test_vehicle_intent_mode_uses_bundled_examples(monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("DOC_FOLDER", "documents")
    root = Path(__file__).parent.parent
    rag = MagicMock()
    rag.qa_dataset = "qa_nordea"
    model = MagicMock()
    assistant = WebAssistant(
        SimpleNamespace(root=root, services={Srv.RAG: rag, Srv.TEXT_GEN: model})
    )
    assert "Mitsubishi" in assistant.chat(
        "intent", "Mikä on auton sähköajotila?", [], "car"
    )
    assert "Fordson" in assistant.chat(
        "intent", "Montako vaihdetta traktorissa on?", [], "tractor"
    )
    assert "En tunnistanut" in assistant.chat(
        "intent", "Mikä on kuorma-auton teho?", [], "tractor"
    )
    with pytest.raises(ValueError, match="vehicle manual"):
        assistant.chat("intent", "Mikä on moottorin teho?", [])
    model.generate.assert_not_called()


def test_invalid_generation_provider_is_rejected(assistant, monkeypatch):
    monkeypatch.setenv("VIBE_WEB_GENERATION_PROVIDER", "invalid")
    with pytest.raises(ValueError, match="VIBE_WEB_GENERATION_PROVIDER"):
        WebAssistant(assistant.app)


@pytest.mark.parametrize(
    "mode,message,history",
    [
        ("bad", "hello", []),
        ("qa", " ", []),
        ("qa", "a" * 4001, []),
        ("qa", "hello", [{"role": "system", "content": "bad"}]),
    ],
)
def test_invalid_chat_requests(assistant, mode, message, history):
    with pytest.raises(ValueError):
        assistant.chat(mode, message, history)


def wav_data(samples, rate=16000):
    result = io.BytesIO()
    with wave.open(result, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return result.getvalue()


def test_transcription_validates_and_uses_local_stt(assistant):
    assistant.stt = MagicMock()
    assistant.stt.transcribe.return_value = "spoken words"
    assert assistant.transcribe(wav_data([1, 2, 3])) == "spoken words"
    assert assistant.stt.transcribe.call_args.args[0].tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        assistant.transcribe(wav_data([1, 2], rate=44100))
    with pytest.raises(ValueError):
        assistant.transcribe(wav_data([0, 0]))


def test_speech_returns_wav(assistant):
    def synthesize(text, output):
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x00\x00")

    assistant.voice = MagicMock()
    assistant.voice.synthesize.side_effect = synthesize
    with wave.open(io.BytesIO(assistant.speak("hello")), "rb") as audio:
        assert audio.getnframes() == 1


@pytest.fixture
def server(assistant):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(assistant))
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    yield httpd
    httpd.shutdown()
    thread.join()
    httpd.server_close()


def test_http_api_and_static_page(server, assistant):
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request("GET", "/")
    response = connection.getresponse()
    assert response.status == 200
    assert b"Conversation" in response.read()
    connection.request("GET", "/healthz")
    response = connection.getresponse()
    assert json.loads(response.read()) == {"status": "ok"}
    connection.request("GET", "/api/config")
    response = connection.getresponse()
    assert json.loads(response.read()) == {"generation_provider": "local"}
    connection.request("POST", "/api/chat", json.dumps({"mode": "qa", "message": "hi"}))
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"answer": "stored answer"}
    assistant.vehicle_intents = MagicMock()
    assistant.vehicle_intents.answer.return_value = "vehicle example"
    connection.request(
        "POST",
        "/api/chat",
        json.dumps({"mode": "intent", "message": "hi", "vehicle_source": "car"}),
    )
    response = connection.getresponse()
    assert response.status == 200
    assert json.loads(response.read()) == {"answer": "vehicle example"}
    connection.request(
        "POST", "/api/chat", json.dumps({"mode": "bad", "message": "hi"})
    )
    response = connection.getresponse()
    assert response.status == 400
    response.read()
    connection.request("POST", "/api/chat", "{}", {"Origin": "https://example.com"})
    response = connection.getresponse()
    assert response.status == 403
    response.read()
    connection.close()


@pytest.mark.int
def test_http_chat_supports_customer_follow_up_turn(server, assistant):
    model = assistant.app.services[Srv.TEXT_GEN]
    model.generate.side_effect = [
        iter(["The first answer."]),
        iter(["The follow-up answer."]),
    ]
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

    try:
        first_message = "How does this work?"
        connection.request(
            "POST",
            "/api/chat",
            json.dumps(
                {"mode": "generative", "message": first_message, "history": []}
            ),
        )
        response = connection.getresponse()
        assert response.status == 200
        first_answer = json.loads(response.read())["answer"]
        assert first_answer == "The first answer."

        follow_up = "Can you explain that another way?"
        connection.request(
            "POST",
            "/api/chat",
            json.dumps(
                {
                    "mode": "generative",
                    "message": follow_up,
                    "history": [
                        {"role": "user", "content": first_message},
                        {"role": "assistant", "content": first_answer},
                    ],
                }
            ),
        )
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["answer"] == "The follow-up answer."

        first_prompt = model.generate.call_args_list[0].args[0]
        follow_up_prompt = model.generate.call_args_list[1].args[0]
        assert first_prompt == first_message
        assert f"user: {first_message}" in follow_up_prompt
        assert f"assistant: {first_answer}" in follow_up_prompt
        assert follow_up in follow_up_prompt
        assert model.generate.call_count == 2
    finally:
        connection.close()
