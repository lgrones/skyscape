"""Sun and moon positions, low precision (after suncalc / Meeus). Good to ~0.5 deg."""

from dataclasses import dataclass
from datetime import datetime
from math import acos, asin, atan2, cos, degrees, pi, radians, sin, tan

RAD = pi / 180
OBLIQUITY = RAD * 23.4397


@dataclass
class Body:
    elevation: float  # degrees above horizon
    azimuth: float  # degrees from north, clockwise (east = 90)


@dataclass
class Moon(Body):
    fraction: float  # illuminated fraction, 0..1
    phase: float  # 0 new, 0.25 first quarter, 0.5 full, 0.75 last quarter


def _days(when: datetime) -> float:
    return when.timestamp() / 86400 + 2440587.5 - 2451545


def _ra(lon: float, lat: float) -> float:
    return atan2(sin(lon) * cos(OBLIQUITY) - tan(lat) * sin(OBLIQUITY), cos(lon))


def _dec(lon: float, lat: float) -> float:
    return asin(sin(lat) * cos(OBLIQUITY) + cos(lat) * sin(OBLIQUITY) * sin(lon))


def _sun_coords(d: float) -> tuple[float, float]:
    m = RAD * (357.5291 + 0.98560028 * d)
    c = RAD * (1.9148 * sin(m) + 0.02 * sin(2 * m) + 0.0003 * sin(3 * m))
    lon = m + c + RAD * 102.9372 + pi
    return _dec(lon, 0), _ra(lon, 0)


def _moon_coords(d: float) -> tuple[float, float, float]:
    ecl_lon = RAD * (218.316 + 13.176396 * d)
    anomaly = RAD * (134.963 + 13.064993 * d)
    dist_arg = RAD * (93.272 + 13.229350 * d)
    lon = ecl_lon + RAD * 6.289 * sin(anomaly)
    lat = RAD * 5.128 * sin(dist_arg)
    dist = 385001 - 20905 * cos(anomaly)
    return _dec(lon, lat), _ra(lon, lat), dist


def _horizontal(d: float, lat: float, lon: float, dec: float, ra: float) -> tuple[float, float]:
    phi = RAD * lat
    sidereal = RAD * (280.16 + 360.9856235 * d) + RAD * lon
    h = sidereal - ra
    alt = asin(sin(phi) * sin(dec) + cos(phi) * cos(dec) * cos(h))
    az = atan2(sin(h), cos(h) * sin(phi) - tan(dec) * cos(phi))  # from south, westward
    return degrees(alt), (degrees(az) + 180) % 360


def sun(when: datetime, lat: float, lon: float) -> Body:
    d = _days(when)
    dec, ra = _sun_coords(d)
    alt, az = _horizontal(d, lat, lon, dec, ra)
    return Body(alt, az)


def moon(when: datetime, lat: float, lon: float) -> Moon:
    d = _days(when)
    dec, ra, dist = _moon_coords(d)
    alt, az = _horizontal(d, lat, lon, dec, ra)
    alt += 0.017 / tan(RAD * (alt + 10.26 / (alt + 5.10))) if alt > -1 else 0  # refraction

    s_dec, s_ra = _sun_coords(d)
    sun_dist = 149598000
    phi = acos(sin(s_dec) * sin(dec) + cos(s_dec) * cos(dec) * cos(s_ra - ra))
    inc = atan2(sun_dist * sin(phi), dist - sun_dist * cos(phi))
    angle = atan2(
        cos(s_dec) * sin(s_ra - ra),
        sin(s_dec) * cos(dec) - cos(s_dec) * sin(dec) * cos(s_ra - ra),
    )
    fraction = (1 + cos(inc)) / 2
    phase = 0.5 + 0.5 * inc * (-1 if angle < 0 else 1) / pi
    return Moon(alt, az, fraction, phase)
