"""Sun and moon positions, low precision (after suncalc / Meeus). Good to ~0.5 deg."""

from dataclasses import dataclass
from datetime import datetime
from math import acos, asin, atan2, cos, degrees, pi, radians, sin, sqrt, tan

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


# Planets from JPL's approximate Keplerian elements (Standish, valid 1800-2050): a (au),
# e, i, L, long. perihelion, long. ascending node (deg) at J2000 and their rates per century.
_ELEMENTS = {
    "earth": ((1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
              (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0)),
    "venus": ((0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
              (0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418)),
    "mars": ((1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
             (0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343)),
    "jupiter": ((5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
                (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106)),
    "saturn": ((9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
               (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794)),
}


def _helio(name: str, centuries: float) -> tuple[float, float, float]:
    """Heliocentric ecliptic x, y, z (au) of a planet."""
    el, rate = _ELEMENTS[name]
    a, e, i, mean_lon, peri, node = (v + r * centuries for v, r in zip(el, rate))
    m = RAD * ((mean_lon - peri + 180) % 360 - 180)
    ecc = m
    for _ in range(8):  # Kepler's equation
        ecc -= (ecc - e * sin(ecc) - m) / (1 - e * cos(ecc))
    xp, yp = a * (cos(ecc) - e), a * sqrt(1 - e * e) * sin(ecc)
    w, o, i = RAD * (peri - node), RAD * node, RAD * i
    x = (cos(w) * cos(o) - sin(w) * sin(o) * cos(i)) * xp + (-sin(w) * cos(o) - cos(w) * sin(o) * cos(i)) * yp
    y = (cos(w) * sin(o) + sin(w) * cos(o) * cos(i)) * xp + (-sin(w) * sin(o) + cos(w) * cos(o) * cos(i)) * yp
    z = sin(w) * sin(i) * xp + cos(w) * sin(i) * yp
    return x, y, z


@dataclass
class Planet:
    name: str
    elevation: float
    azimuth: float
    magnitude: float  # rough brightness: lower is brighter


_MAG = {"venus": -4.2, "jupiter": -2.3, "mars": 0.5, "saturn": 0.6}


def planets(when: datetime, lat: float, lon: float) -> list[Planet]:
    """Where Venus, Mars, Jupiter and Saturn stand in the sky."""
    d = _days(when)
    t = d / 36525
    ex, ey, ez = _helio("earth", t)
    out = []
    for name in ("venus", "mars", "jupiter", "saturn"):
        x, y, z = _helio(name, t)
        gx, gy, gz = x - ex, y - ey, z - ez
        ecl_lon, ecl_lat = atan2(gy, gx), atan2(gz, sqrt(gx * gx + gy * gy))
        alt, az = _horizontal(d, lat, lon, _dec(ecl_lon, ecl_lat), _ra(ecl_lon, ecl_lat))
        out.append(Planet(name, alt, az, _MAG[name]))
    return out
