"""Current weather: Open-Meteo's model, corrected by what the Bregenz weather station measures.

Open-Meteo (the service the caelestia shell uses) is a forecast: it often has rain falling on a
dry afternoon. GeoSphere Austria's station settles rain, temperature, humidity and wind; clouds,
visibility, CAPE, snow depth, fog and thunder stay with the model, the station has none of them.
"""

import json
import math
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

CACHE = Path.home() / ".cache" / "skyscape"
SHELL_CONFIG = Path.home() / ".config" / "caelestia" / "shell.json"
WEATHER_TTL = 9 * 60  # just under the daemon's 10 min, so every render gets fresh readings
WEATHER_STALE = 3 * 3600

STATION = "11101"  # Bregenz
STATION_AT = (47.4992, 9.7461)
STATION_RANGE = 15  # km: farther away its rain says nothing about ours
STATION_STALE = 45 * 60  # readings come every 10 min, some minutes late


@dataclass
class Weather:
    cloud_cover: float = 10  # %
    code: int = 1  # WMO weather code
    precipitation: float = 0  # mm in the last 10 min (15 from the model)
    snow_depth: float = 0  # m
    temperature: float = 10  # deg C
    wind_speed: float = 5  # km/h
    wind_direction: float = 270  # deg, where it blows from
    visibility: float = 30000  # m: hazy days fade the distance, clear ones show Fuji sharp
    cape: float = 0  # J/kg: how unstable the air is; high on summer afternoons, thunderheads
    humidity: float = 60  # %
    dew_point: float = 0  # deg C: near the temperature on a misty morning

    @property
    def rain(self) -> bool:
        return self.code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82) or self.storm

    @property
    def snow(self) -> bool:
        return self.code in (71, 73, 75, 77, 85, 86)

    @property
    def storm(self) -> bool:
        return self.code in (95, 96, 99)

    @property
    def fog(self) -> bool:
        return self.code in (45, 48)

    @property
    def intensity(self) -> float:
        """Precipitation strength 0..1 from the WMO code, which is steadier than the mm reading."""
        light = (51, 56, 61, 66, 71, 77, 80, 85)
        heavy = (55, 57, 65, 67, 75, 82, 86, 95, 96, 99)
        if not (self.rain or self.snow):
            return 0.0
        return 0.3 if self.code in light else 1.0 if self.code in heavy else 0.6


PRESETS = {
    "clear": Weather(cloud_cover=0, code=0),
    "fair": Weather(cloud_cover=30, code=1),
    "cloudy": Weather(cloud_cover=65, code=2),
    "overcast": Weather(cloud_cover=100, code=3),
    "fog": Weather(cloud_cover=100, code=45),
    "drizzle": Weather(cloud_cover=95, code=51),
    "rain": Weather(cloud_cover=100, code=63),
    "storm": Weather(cloud_cover=100, code=95),
    "snow": Weather(cloud_cover=100, code=73, snow_depth=0.1, temperature=-2),
    "snowy": Weather(cloud_cover=20, code=1, snow_depth=0.15, temperature=-4),
    "hazy": Weather(cloud_cover=15, code=1, visibility=6000, temperature=24),
    "crisp": Weather(cloud_cover=0, code=0, visibility=70000, temperature=3),
    "hot": Weather(cloud_cover=10, code=1, visibility=15000, temperature=35),
    "frost": Weather(cloud_cover=0, code=0, visibility=60000, temperature=-7),  # hoarfrost, no snow
    "showers": Weather(cloud_cover=60, code=80, precipitation=0.3, temperature=18),  # rain in sunshine
    "thin": Weather(cloud_cover=40, code=2),  # thin high cloud
    "breezy": Weather(cloud_cover=25, code=1, wind_speed=22, temperature=20),
    "thunderheads": Weather(cloud_cover=40, code=2, cape=1800, temperature=31, humidity=55, dew_point=20),
    "misty": Weather(cloud_cover=5, code=0, temperature=8, humidity=97, dew_point=7.6, wind_speed=3, visibility=4000),
}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "skyscape"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.load(resp)


def location() -> tuple[float, float]:
    """Latitude and longitude of the shell's weatherLocation (a city name or "lat,lon")."""
    try:
        name = json.loads(SHELL_CONFIG.read_text())["services"]["weatherLocation"]
    except (OSError, KeyError, json.JSONDecodeError):
        name = ""

    if "," in name:
        try:
            lat, lon = (float(p) for p in name.split(",", 1))
            return lat, lon
        except ValueError:
            pass

    cache = CACHE / "location.json"
    try:
        cached = json.loads(cache.read_text())
        if cached["name"] == name:
            return cached["lat"], cached["lon"]
    except (OSError, KeyError, json.JSONDecodeError):
        pass

    if not name:
        raise SystemExit("No services.weatherLocation in caelestia shell.json; pass --lat/--lon")

    query = urllib.parse.urlencode({"name": name, "count": 1, "format": "json"})
    result = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{query}")["results"][0]
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"name": name, "lat": result["latitude"], "lon": result["longitude"]}))
    return result["latitude"], result["longitude"]


def _station(lat: float, lon: float) -> dict[str, float] | None:
    """The station's latest 10-minute readings, or None if it is too far away, down or outdated."""
    north = (lat - STATION_AT[0]) * 111.2
    east = (lon - STATION_AT[1]) * 111.2 * math.cos(math.radians(lat))
    if math.hypot(north, east) > STATION_RANGE:
        return None
    query = urllib.parse.urlencode({"parameters": "TL,TP,RF,RR,RRM,FF,DD,SO", "station_ids": STATION})
    try:
        data = _get_json(f"https://dataset.api.hub.geosphere.at/v1/station/current/tawes-v1-10min?{query}")
        if time.time() - datetime.fromisoformat(data["timestamps"][-1]).timestamp() > STATION_STALE:
            return None
        params = data["features"][0]["properties"]["parameters"]
        return {k: v["data"][-1] for k, v in params.items() if v["data"][-1] is not None}
    except Exception as exc:
        print(f"skyscape: weather station: {exc}", file=sys.stderr, flush=True)
        return None


def _measured(model: Weather, obs: dict[str, float]) -> Weather:
    """The model's weather with the station's readings (GeoSphere's parameter names) in place."""
    w = replace(
        model,
        temperature=obs.get("TL", model.temperature),
        dew_point=obs.get("TP", model.dew_point),
        humidity=obs.get("RF", model.humidity),
        wind_speed=obs["FF"] * 3.6 if "FF" in obs else model.wind_speed,  # m/s
        wind_direction=obs.get("DD", model.wind_direction),
    )
    # Sunshine proves gaps in the clouds. No sunshine proves nothing: the mountains shade the station.
    w.cloud_cover = min(w.cloud_cover, 100 - 60 * min(1.0, obs.get("SO", 0) / 600))

    if "RR" not in obs and "RRM" not in obs:
        return w
    amount, minutes = obs.get("RR", 0), obs.get("RRM", 0)  # mm and wet minutes, of the last 10
    # a single wet minute without a measurable amount is a stray drop
    if amount > 0 or minutes >= 2:
        w.precipitation = amount
        if not model.storm:
            step = 0 if amount < 0.4 else 1 if amount < 1.7 else 2  # 2.5 and 10 mm/h
            # the model tells rain from snow, unless the thermometer rules its answer out
            snow = w.temperature < 3 if model.snow else w.temperature < 0.5 and not model.rain
            w.code = ((71, 73, 75) if snow else (61, 63, 65))[step]
    else:
        w.precipitation = 0
        if model.rain or model.snow:
            w.code = 3 if w.cloud_cover > 85 else 2 if w.cloud_cover > 40 else 1
    return w


def current(lat: float, lon: float) -> Weather:
    cache = CACHE / "weather.json"
    cached = None
    try:
        cached = json.loads(cache.read_text())
        if time.time() - cached["fetched"] < WEATHER_TTL:
            return Weather(**cached["weather"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        cached = None

    fields = ("temperature_2m,weather_code,cloud_cover,precipitation,snow_depth,wind_speed_10m,"
              "wind_direction_10m,visibility,cape,relative_humidity_2m,dew_point_2m")
    query = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "current": fields})
    try:
        cur = _get_json(f"https://api.open-meteo.com/v1/forecast?{query}")["current"]
    except Exception:
        if cached and time.time() - cached["fetched"] < WEATHER_STALE:
            return Weather(**cached["weather"])
        return Weather()

    weather = Weather(
        cloud_cover=cur.get("cloud_cover") or 0,
        code=cur.get("weather_code") or 0,
        precipitation=cur.get("precipitation") or 0,
        snow_depth=cur.get("snow_depth") or 0,
        temperature=cur.get("temperature_2m") or 0,
        wind_speed=cur.get("wind_speed_10m") or 0,
        wind_direction=cur.get("wind_direction_10m") or 0,
        visibility=cur.get("visibility") or 30000,
        cape=cur.get("cape") or 0,
        humidity=cur.get("relative_humidity_2m") or 60,
        dew_point=cur.get("dew_point_2m") if cur.get("dew_point_2m") is not None else -20,
    )
    obs = _station(lat, lon)
    if obs:
        weather = _measured(weather, obs)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"fetched": time.time(), "weather": asdict(weather)}))
    return weather
