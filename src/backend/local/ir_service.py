import json
import logging
import os
from typing import Optional
from abstract_classes import IntentRecognitionInterface
from pathlib import Path
from hassil import RecognizeResult, recognize, recognize_all
from hassil import Intents

from local.constants import Srv


class IrService(IntentRecognitionInterface):
    def __init__(self, app):
        """
        Load supported intents. hassil has multiple different options, ie. from_files, from_yaml, from_dict. from_yaml is used for simplicity for starter. In that case all intents are defined in the same YAML file.

        :param app: app
        """
        self.app = app
        self.logger = logging.getLogger(__name__)

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        filepath = Path(project_root) / "local" / "intents" / "fi.yaml"

        with open(filepath, "r", encoding="utf-8") as f:
            self.intents = Intents.from_yaml(f)

    def recognize_intent(self, text: str, lang="fi") -> Optional[RecognizeResult]:
        """
        Uses recognize() to return first match. recognize() has a bunch of optional params which could be used to fine tune the process.

        Discards most contents of a RecognizeResult and returns only the essential information.

        :param str text: User input text
        :param str lang: The language of the user input text

        :return Optional[RecognizeResult]: The intent recognized result from the user input text
        """

        return recognize(text, self.intents)

    def process_intent(self, result: RecognizeResult, input=None) -> str:
        """
        Matches the intents with fi.yaml by string and cal  s the related
        class methods to provide response for each intent.

        :param RecognizeResult result: Whole recognized intent result from hassil library

        :return str: The processed intent
        """
        if result.intent.name == "GetNews":
            self.logger.info("PERF : [News] Fetching news")
            try:

                if input is None:
                    page_data = self.app.get_service(Srv.NEWS).parse_user_input(
                        "pääuutiset"
                    )
                    page_data = [data.strip() for data in page_data]
                    page_data_str = " ".join(page_data)

                    self.logger.info("PERF : [News] Done fetching news")
                    return page_data_str
                else:
                    page_data = self.app.get_service(Srv.NEWS).parse_user_input(input)

                    page_data = [data.strip() for data in page_data]
                    page_data_str = " ".join(page_data)
                    self.logger.info("PERF : [News] Done fetching news")

                    return page_data_str

            except Exception as e:
                self.logger.error(f"Uutisten hakeminen epäonnistui: {e}")
                return "Uutisten hakeminen epäonnistui."

        elif result.intent.name == "GetCurrentWeather":
            self.logger.info("PERF : [Weather] Fetching current weather")
            try:

                weather_data = self.app.get_service(Srv.WEATHER).get_current_weather(
                    location="Tampere"
                )

                if weather_data is None:
                    raise ValueError("Säädataa ei ole (None)")

                self.logger.info("PERF : [Weather] Done fetching current weather")

                return weather_data
            except Exception as e:
                self.logger.error(f"Sään hakeminen epäonnistui: {e}")
                self.logger.info("PERF : [Weather] Done fetching current weather")

                return "Sään hakeminen epäonnistui."

        elif result.intent.name == "GetCurrentWeatherAtLocation":
            try:
                location = result.entities["sijainti"].value

                location_baseform = self.app.get_service(Srv.BASEFORM).get_baseform(
                    location
                )

                weather_data = self.app.get_service(Srv.WEATHER).get_current_weather(
                    location=location_baseform
                )

                if weather_data is None:
                    raise ValueError("Säädataa ei ole (None)")

                return weather_data
            except Exception as e:
                self.logger.error(
                    f"Sään hakeminen paikasta {location_baseform} epäonnistui: {e}"
                )

                return f"Sään hakeminen epäonnistui paikasta {location_baseform}"
        elif result.intent.name == "GetForecast":
            self.logger.info("PERF : [Weather] Fetching forecast")
            try:

                time = result.entities["aika"].value

                if time == "tänään":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location="Tampere", days=1, skip_days=0, frequency=3
                    )
                elif time == "huomenna":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location="Tampere", days=2, skip_days=1, frequency=3
                    )
                elif time == "ylihuomenna":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location="Tampere", days=3, skip_days=2, frequency=3
                    )
                elif time == "tällä viikolla":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location="Tampere", days=7, skip_days=0, frequency=12
                    )
                else:
                    self.logger.info("PERF : [Weather] Done fetching forecast")

                    return "Haettua aikaa ei tunnistettu"

                weather_data = [data.strip() for data in weather_data]

                weather_data_str = (
                    f"Sääennuste {time} paikassa Tampere: {' '.join(weather_data)}"
                )

                self.logger.info("PERF : [Weather] Done fetching forecast")

                return weather_data_str

            except Exception as e:
                self.logger.error(f"Sään hakeminen epäonnistui: {e}")
                self.logger.info("PERF : [Weather] Done fetching forecast")

                return "Sääennusteen hakeminen epäonnistui."

        elif result.intent.name == "GetForecastAtLocation":
            self.logger.info("PERF : [Weather] fetching forecast @ location")
            try:

                time = result.entities["aika"].value
                location = result.entities["sijainti"].value

                location_baseform = self.app.get_service(Srv.BASEFORM).get_baseform(
                    location
                )

                if time == "tänään":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location=location_baseform, days=1, skip_days=0, frequency=3
                    )
                elif time == "huomenna":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location=location_baseform, days=2, skip_days=1, frequency=3
                    )
                elif time == "ylihuomenna":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location=location_baseform, days=3, skip_days=2, frequency=3
                    )
                elif time == "tällä viikolla":
                    weather_data = self.app.get_service(Srv.WEATHER).get_forecast(
                        location=location_baseform, days=7, skip_days=0, frequency=12
                    )
                else:
                    self.logger.info(
                        "PERF : [Weather] Done fetching forecast @ location"
                    )

                    return "Haettua aikaa ei tunnistettu"

                weather_data = [data.strip() for data in weather_data]

                if weather_data is None:
                    raise ValueError("Säädataa ei ole (None)")

                weather_data_str = f"Sääennuste {time} paikassa {location_baseform}: {' '.join(weather_data)}"

                self.logger.info("PERF : [Weather] Done fetching forecast @ location")

                return weather_data_str
            except Exception as e:
                self.logger.error(f"Sään hakeminen epäonnistui: {e}")
                self.logger.info("PERF : [Weather] Done fetching forecast @ location")

                return "Sääennusteen hakeminen epäonnistui."

        elif result.intent.name == "GetTime":
            return "Ajan hakemista ei ole vielä toteutettu."

        self.logger.info(f"Tuntematon intent havaittu: {result.intent.name}")
        return f"Tuntematon intent havaittu: {result.intent.name}"


class VehicleIrService:
    """Recognize a limited set of questions about the bundled vehicle examples."""

    ANSWERS = {
        "CarLocks": ("answer_data_test.json", 1, "Mitsubishi OGGL18E2 (2018)"),
        "CarElectricMode": ("answer_data_test.json", 2, "Mitsubishi OGGL18E2 (2018)"),
        "CarSeriesHybrid": ("answer_data_test.json", 3, "Mitsubishi OGGL18E2 (2018)"),
        "CarParallelHybrid": ("answer_data_test.json", 4, "Mitsubishi OGGL18E2 (2018)"),
        "TractorGears": ("answer_data.json", 3, "Fordson-traktorin vanha käsikirja"),
        "TractorPower": ("answer_data.json", 4, "Fordson-traktorin vanha käsikirja"),
        "TractorFiringOrder": (
            "answer_data.json",
            6,
            "Fordson-traktorin vanha käsikirja",
        ),
    }
    SOURCES = {"car": "answer_data_test.json", "tractor": "answer_data.json"}
    UNKNOWN = (
        "En tunnistanut kysymystä näiden esimerkkikäsikirjojen aiheista. "
        "Kokeile toista kysymystä tai valitse toinen keskustelutila."
    )

    def __init__(self, root):
        intent_file = Path(__file__).parent / "intents" / "vehicle_fi.yaml"
        with intent_file.open(encoding="utf-8") as file:
            self.intents = Intents.from_yaml(file)

        documents = Path(root) / os.environ["DOC_FOLDER"]
        self.answers = {}
        for filename, answer_id, _ in self.ANSWERS.values():
            if filename not in self.answers:
                with (documents / filename).open(encoding="utf-8") as file:
                    records = json.load(file)
                self.answers[filename] = {
                    record["id"]: record["page_content"] for record in records
                }
            if not self.answers[filename].get(answer_id):
                raise ValueError(f"Missing vehicle answer {answer_id} in {filename}")

    def answer(self, text, vehicle_source):
        if not isinstance(vehicle_source, str) or vehicle_source not in self.SOURCES:
            raise ValueError("Choose a supported vehicle manual.")
        matches = {
            result.intent.name
            for result in recognize_all(text, self.intents)
            if self.ANSWERS[result.intent.name][0] == self.SOURCES[vehicle_source]
        }
        if len(matches) != 1:
            return self.UNKNOWN
        filename, answer_id, source = self.ANSWERS[matches.pop()]
        return (
            f"Esimerkkiaineisto: {source}. "
            "Tieto ei välttämättä koske omaa ajoneuvoasi; tarkista sen käsikirja.\n\n"
            f"{self.answers[filename][answer_id]}"
        )
