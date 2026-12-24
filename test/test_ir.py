import json

import pytest

from pathlib import Path
from unittest.mock import MagicMock, patch, call
from src.backend.local.ir_service import IrService, VehicleIrService
from abstract_classes import IntentRecognitionInterface


class MockIntent:
    def __init__(self):
        self.name = None


class MockRecognizeResult:
    def __init__(self):
        self.intent = MockIntent()
        self.entities = {"aika": MagicMock(), "sijainti": MagicMock()}


@pytest.fixture()
def mockRecognizeResult():
    mockRecognizeResult = MockRecognizeResult()
    return mockRecognizeResult


class TestIrService:

    def setup_method(self):
        """Setup method to run before each test."""
        self.app = MagicMock()
        self.root = Path(__file__).parent.parent / "src" / "backend"
        with patch("pathlib.Path.__new__", return_value=self.root):
            self.ir_service = IrService(self.app)

    def teardown_method(self):
        """ """
        pass

    @pytest.mark.unit()
    def test_irservice_init(self):
        assert isinstance(self.ir_service, IntentRecognitionInterface)
        assert self.ir_service.app is not None
        assert self.ir_service.logger is not None
        assert self.ir_service.intents is not None

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("kerro päivän uutiset", "GetNews"),
            ("kerro tämän päivän uutiset", "GetNews"),
            ("kerro lisää", "GetNews"),
            ("lue uutinen kotimaasta", "GetNews"),
            ("kerro uutinen ulkomaasta", "GetNews"),
        ],
    )
    def test_recognize_intent_news(self, text, expected_intent):
        """Test intent recognition for news requests."""
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("millainen sää on", "GetCurrentWeather"),
            ("millainen sää on nyt", "GetCurrentWeather"),
        ],
    )
    def test_recognize_intent_current_weather(self, text, expected_intent):
        """
        Test intent recognition for current weather requests with multiple inputs.
        """
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("millainen sää on nyt Tamperella", "GetCurrentWeatherAtLocation"),
            ("millainen sää on nyt Helsingissä", "GetCurrentWeatherAtLocation"),
            ("millainen sää on nyt Espanja", "GetCurrentWeatherAtLocation"),
            ("millainen sää on nyt Parisissa Ranska", "GetCurrentWeatherAtLocation"),
        ],
    )
    def test_recognize_intent_current_weather_at_location(self, text, expected_intent):
        """
        Test intent recognition for current weather at location requests with multiple inputs.
        """
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("millainen sää on ylihuomenna", "GetForecast"),
            ("millainen sää on tällä viikolla", "GetForecast"),
        ],
    )
    def test_recognize_intent_forecast(self, text, expected_intent):
        """
        Test intent recognition for forecast requests with multiple inputs.
        """
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("millainen sää on huomenna Helsingissä", "GetForecastAtLocation"),
            ("millainen sää on tällä viikolla Espanja", "GetForecastAtLocation"),
            ("millainen sää on tänään Parisissa Ranska", "GetForecastAtLocation"),
        ],
    )
    def test_recognize_intent_forecast_at_location(self, text, expected_intent):
        """
        Test intent recognition for forecast at location requests with multiple inputs.
        """
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "text, expected_intent",
        [
            ("paljonko kello on", "GetTime"),
            ("kuinka paljon kello on", "GetTime"),
            ("mitä kello on", "GetTime"),
        ],
    )
    def test_recognize_intent_time(self, text, expected_intent):
        """Test intent recognition for time requests with multiple inputs."""
        result = self.ir_service.recognize_intent(text, "fi")
        assert result.intent.name == expected_intent

    @pytest.mark.unit()
    @pytest.mark.parametrize("name", [None, "GetIncorrect"])
    def test_process_intent_incorrect_intent_name(self, name, mockRecognizeResult):
        mockRecognizeResult.intent.name = name
        result = self.ir_service.process_intent(mockRecognizeResult)
        assert result == f"Tuntematon intent havaittu: {name}"

    @pytest.mark.unit()
    def test_process_intent_news(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetNews"
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("news"),
            "parse_user_input",
            return_value=["pääuutiset"],
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "pääuutiset"
            assert self.ir_service.logger.info.call_count == 2
            calls = [
                call("PERF : [News] Fetching news"),
                call("PERF : [News] Done fetching news"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    def test_process_intent_news_input(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetNews"
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("news"),
            "parse_user_input",
            return_value=["news"],
        ):
            result = self.ir_service.process_intent(mockRecognizeResult, "Moi")
            assert result == "news"
            assert self.ir_service.logger.info.call_count == 2
            calls = [
                call("PERF : [News] Fetching news"),
                call("PERF : [News] Done fetching news"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    def test_process_intent_news_except(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetNews"
        errorMsg = "Test Error"
        with patch.object(
            self.ir_service.logger, "info", side_effect=Exception(errorMsg)
        ), pytest.raises(Exception, match=errorMsg) as exc_info:
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "Uutisten hakeminen epäonnistui."
            self.ir_service.logger.error.assert_called_once_with(
                f"Uutisten hakeminen epäonnistui: {errorMsg}"
            )

    @pytest.mark.unit()
    def test_process_intent_current_weather(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetCurrentWeather"
        with patch.object(self.ir_service.logger, "info", return_value=None):
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == self.app.get_service("service").get_current_weather()
            self.ir_service.logger.info.call_count == 2
            calls = [
                call("PERF : [Weather] Fetching current weather"),
                call("PERF : [Weather] Done fetching current weather"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    def test_process_intent_current_weather_value_error(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetCurrentWeather"
        valueErrorMsg = "Säädataa ei ole (None)"
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.logger, "error", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("weather"),
            "get_current_weather",
            return_value=None,
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "Sään hakeminen epäonnistui."
            calls = [
                call("PERF : [Weather] Fetching current weather"),
                call("PERF : [Weather] Done fetching current weather"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)
            self.ir_service.logger.error.assert_called_once_with(
                f"Sään hakeminen epäonnistui: {valueErrorMsg}"
            )

    @pytest.mark.unit()
    def test_process_intent_current_weather_except(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetCurrentWeather"
        errorMsg = "Test Error"
        with patch.object(
            self.ir_service.logger, "info", side_effect=Exception(errorMsg)
        ), pytest.raises(Exception, match=errorMsg) as exc_info:
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "Sään hakeminen epäonnistui."
            self.ir_service.logger.error.assert_called_once_with(
                f"Sään hakeminen epäonnistui: {errorMsg}"
            )
            self.ir_service.logger.info.assert_called_once_with(
                "PERF : [Weather] Done fetching current weather"
            )

    @pytest.mark.unit()
    def test_process_intent_current_weather_at_location(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetCurrentWeatherAtLocation"
        result = self.ir_service.process_intent(mockRecognizeResult)
        assert (
            result == self.ir_service.app.get_service("weather").get_current_weather()
        )

    @pytest.mark.unit()
    def test_process_intent_current_weather_at_location_value_error(
        self, mockRecognizeResult
    ):
        mockRecognizeResult.intent.name = "GetCurrentWeatherAtLocation"
        valueError = "Säädataa ei ole (None)"
        with patch.object(
            self.ir_service.logger, "error", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("weather"),
            "get_current_weather",
            return_value=None,
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            location_baseform = self.ir_service.app.get_service(
                "weather"
            ).get_baseform()
            assert result == f"Sään hakeminen epäonnistui paikasta {location_baseform}"
            self.ir_service.logger.error.assert_called_once_with(
                f"Sään hakeminen paikasta {location_baseform} epäonnistui: {valueError}"
            )

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "time", ["tänään", "huomenna", "ylihuomenna", "tällä viikolla"]
    )
    def test_process_intent_forecast(self, time, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetForecast"
        mockRecognizeResult.entities["aika"].value = time
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("weather"),
            "get_baseform",
            return_value="Tampere",
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            location_baseform = self.ir_service.app.get_service(
                "weather"
            ).get_baseform()
            assert result == f"Sääennuste {time} paikassa {location_baseform}: "
            calls = [
                call("PERF : [Weather] Fetching forecast"),
                call("PERF : [Weather] Done fetching forecast"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    @pytest.mark.parametrize("intentName", ["GetForecast", "GetForecastAtLocation"])
    def test_process_intent_forecast_value_error(self, intentName, mockRecognizeResult):
        mockRecognizeResult.intent.name = intentName
        time = "tänään"
        mockRecognizeResult.entities["aika"].value = time
        valueErrorMsg = "'NoneType' object is not iterable"
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.logger, "error", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("weather"),
            "get_forecast",
            return_value=None,
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "Sääennusteen hakeminen epäonnistui."
            self.ir_service.logger.error.assert_called_once_with(
                f"Sään hakeminen epäonnistui: {valueErrorMsg}"
            )
            if intentName == "GetForecast":
                calls = [
                    call("PERF : [Weather] Fetching forecast"),
                    call("PERF : [Weather] Done fetching forecast"),
                ]
                self.ir_service.logger.info.assert_has_calls(calls)
            elif intentName == "GetForecastAtLocation":
                calls = [
                    call("PERF : [Weather] fetching forecast @ location"),
                    call("PERF : [Weather] Done fetching forecast @ location"),
                ]
                self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "intentName",
        [
            "GetForecast",
            "GetForecastAtLocation",
        ],
    )
    def test_process_intent_forecast_no_time(self, intentName, mockRecognizeResult):
        mockRecognizeResult.intent.name = intentName
        with patch.object(self.ir_service.logger, "info", return_value=None):
            result = self.ir_service.process_intent(mockRecognizeResult)
            assert result == "Haettua aikaa ei tunnistettu"
            if intentName == "GetForecast":
                calls = [
                    call("PERF : [Weather] Fetching forecast"),
                    call("PERF : [Weather] Done fetching forecast"),
                ]
                self.ir_service.logger.info.assert_has_calls(calls)
            elif intentName == "GetForecastAtLocation":
                calls = [
                    call("PERF : [Weather] fetching forecast @ location"),
                    call("PERF : [Weather] Done fetching forecast @ location"),
                ]
                self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    @pytest.mark.parametrize(
        "time", ["tänään", "huomenna", "ylihuomenna", "tällä viikolla"]
    )
    def test_process_intent_forecast(self, time, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetForecastAtLocation"
        mockRecognizeResult.entities["aika"].value = time
        with patch.object(
            self.ir_service.logger, "info", return_value=None
        ), patch.object(
            self.ir_service.app.get_service("weather"),
            "get_baseform",
            return_value="Tampere",
        ):
            result = self.ir_service.process_intent(mockRecognizeResult)
            location_baseform = self.ir_service.app.get_service(
                "weather"
            ).get_baseform()
            assert result == f"Sääennuste {time} paikassa {location_baseform}: "
            calls = [
                call("PERF : [Weather] fetching forecast @ location"),
                call("PERF : [Weather] Done fetching forecast @ location"),
            ]
            self.ir_service.logger.info.assert_has_calls(calls)

    @pytest.mark.unit()
    def test_process_intent_time(self, mockRecognizeResult):
        mockRecognizeResult.intent.name = "GetTime"
        result = self.ir_service.process_intent(mockRecognizeResult)
        assert result == "Ajan hakemista ei ole vielä toteutettu."


@pytest.fixture
def vehicle_intents(monkeypatch):
    monkeypatch.setenv("DOC_FOLDER", "documents")
    return VehicleIrService(Path(__file__).parent.parent)


@pytest.mark.parametrize(
    "question, expected_intent, source",
    [
        ("Kuinka auton ovet avataan kauko-ohjaimella?", "CarLocks", "Mitsubishi"),
        ("Mitä auton sähköajotila tarkoittaa?", "CarElectricMode", "Mitsubishi"),
        ("Miten auton sarjahybriditila toimii?", "CarSeriesHybrid", "Mitsubishi"),
        ("Mikä on auton rinnakkaishybriditila?", "CarParallelHybrid", "Mitsubishi"),
        ("Kuinka monta vaihdetta traktorilla on?", "TractorGears", "Fordson"),
        ("Montako hevosvoimaa traktorissa on?", "TractorPower", "Fordson"),
        (
            "Mikä on traktorin moottorin sytytysjärjestys?",
            "TractorFiringOrder",
            "Fordson",
        ),
    ],
)
def test_vehicle_intents_route_to_expected_example(
    vehicle_intents, question, expected_intent, source
):
    from hassil import recognize

    match = recognize(question, vehicle_intents.intents)
    assert match is not None
    assert match.intent.name == expected_intent
    filename, answer_id, _ = vehicle_intents.ANSWERS[expected_intent]
    vehicle_source = "car" if filename == "answer_data_test.json" else "tractor"
    answer = vehicle_intents.answer(question, vehicle_source)
    assert source in answer
    assert vehicle_intents.answers[filename][answer_id] in answer


@pytest.mark.parametrize(
    "question",
    [
        "Mikä on auton moottorin teho?",
        "Miten traktorin ovet avataan kauko-ohjaimella?",
        "Mikä on kuorma-auton moottorin teho?",
        "Kerro päivän uutiset.",
        "Montako vaihdetta traktorilla ja autolla on?",
        "How many gears does the tractor have?",
        "Miten auton akku korjataan?",
    ],
)
@pytest.mark.parametrize("vehicle_source", ["car", "tractor"])
def test_vehicle_intents_do_not_guess(vehicle_intents, question, vehicle_source):
    assert vehicle_intents.answer(question, vehicle_source) == vehicle_intents.UNKNOWN


def test_vehicle_intents_require_the_selected_manual(vehicle_intents):
    question = "Mikä on auton sähköajotila?"
    assert vehicle_intents.answer(question, "tractor") == vehicle_intents.UNKNOWN
    for source in (None, "truck", []):
        with pytest.raises(ValueError, match="vehicle manual"):
            vehicle_intents.answer(question, source)


def test_vehicle_intents_reject_ambiguous_matches(vehicle_intents):
    results = [MockRecognizeResult(), MockRecognizeResult()]
    results[0].intent.name = "CarElectricMode"
    results[1].intent.name = "CarSeriesHybrid"
    with patch("src.backend.local.ir_service.recognize_all", return_value=results):
        assert vehicle_intents.answer("ambiguous", "car") == vehicle_intents.UNKNOWN


@pytest.mark.parametrize(
    "filename, dataset",
    [
        ("question_data.json", "answer_data.json"),
        ("question_data_test.json", "answer_data_test.json"),
    ],
)
def test_vehicle_intents_do_not_misroute_bundled_questions(
    vehicle_intents, filename, dataset
):
    path = Path(__file__).parent.parent / "documents" / filename
    with path.open(encoding="utf-8") as file:
        questions = json.load(file)
    vehicle_source = "car" if dataset == "answer_data_test.json" else "tractor"
    for question in questions:
        answer = vehicle_intents.answer(question["page_content"], vehicle_source)
        if answer != vehicle_intents.UNKNOWN:
            assert vehicle_intents.answers[dataset][question["answer_id"]] in answer
