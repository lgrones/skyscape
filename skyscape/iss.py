"""The International Space Station crossing the sky on its real passes.

Its orbit comes from the current two-line elements on Celestrak (fetched at most once a
day; nothing about the viewer is sent). The orbit is propagated with Kepler's equation
plus the secular drift Earth's flattening (J2) gives the node and perigee: a few km over
a day, plenty for a dot on a wallpaper. A pass is visible when the station is high
enough, in sunlight, and the viewer's sky is dark.
"""

import math
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from . import astro
from .weather import CACHE

TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
TLE_TTL = 86400
MU = 398600.4418  # km^3/s^2
RE = 6378.137  # km
J2 = 1.08262668e-3


@dataclass
class Elements:
    epoch: datetime
    inc: float  # rad
    raan: float
    ecc: float
    argp: float
    mean_anomaly: float
    n: float  # rad/s


def _tle() -> list[str] | None:
    cache = CACHE / "iss.tle"
    try:
        if time.time() - cache.stat().st_mtime < TLE_TTL:
            return cache.read_text().splitlines()
    except OSError:
        pass
    try:
        req = urllib.request.Request(TLE_URL, headers={"User-Agent": "skyscape-wallpaper"})
        with urllib.request.urlopen(req, timeout=10) as r:
            text = r.read().decode()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
            CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text("\n".join(lines[:3]))
            return lines[:3]
    except Exception:
        pass
    try:  # stale is better than nothing for a few days
        return cache.read_text().splitlines()
    except OSError:
        return None


def elements() -> Elements | None:
    lines = _tle()
    if not lines or len(lines) < 3:
        return None
    l1, l2 = lines[1], lines[2]
    yy, doy = int(l1[18:20]), float(l1[20:32])
    epoch = datetime(2000 + yy if yy < 57 else 1900 + yy, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)
    rad = math.radians
    return Elements(epoch, rad(float(l2[8:16])), rad(float(l2[17:25])), float("0." + l2[26:33].strip()),
                    rad(float(l2[34:42])), rad(float(l2[43:51])), float(l2[52:63]) * 2 * math.pi / 86400)


def _eci(el: Elements, when: datetime) -> tuple[float, float, float]:
    """Position (km) in an Earth-centred inertial frame."""
    dt = (when - el.epoch).total_seconds()
    a = (MU / el.n ** 2) ** (1 / 3)
    p = a * (1 - el.ecc ** 2)
    k = 1.5 * J2 * (RE / p) ** 2 * el.n
    raan = el.raan - k * math.cos(el.inc) * dt
    argp = el.argp + 0.5 * k * (5 * math.cos(el.inc) ** 2 - 1) * dt
    m = el.mean_anomaly + el.n * dt
    e = m
    for _ in range(8):
        e -= (e - el.ecc * math.sin(e) - m) / (1 - el.ecc * math.cos(e))
    nu = 2 * math.atan2(math.sqrt(1 + el.ecc) * math.sin(e / 2), math.sqrt(1 - el.ecc) * math.cos(e / 2))
    r = a * (1 - el.ecc * math.cos(e))
    u = argp + nu
    cr, sr, ci, si = math.cos(raan), math.sin(raan), math.cos(el.inc), math.sin(el.inc)
    return (r * (cr * math.cos(u) - sr * math.sin(u) * ci),
            r * (sr * math.cos(u) + cr * math.sin(u) * ci),
            r * math.sin(u) * si)


def _gmst(when: datetime) -> float:
    d = when.timestamp() / 86400 + 2440587.5 - 2451545.0
    return math.radians((280.46061837 + 360.98564736629 * d) % 360)


def _sun_eci(when: datetime) -> tuple[float, float, float]:
    d = when.timestamp() / 86400 + 2440587.5 - 2451545.0
    g = math.radians(357.529 + 0.98560028 * d)
    lon = math.radians(280.459 + 0.98564736 * d + 1.915 * math.sin(g) + 0.02 * math.sin(2 * g))
    eps = math.radians(23.439)
    return math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)


def look(el: Elements, when: datetime, lat: float, lon: float) -> tuple[float, float, bool]:
    """Elevation, azimuth (deg) of the station from the viewer, and whether it is sunlit."""
    x, y, z = _eci(el, when)
    g = _gmst(when)
    xe, ye = x * math.cos(g) + y * math.sin(g), -x * math.sin(g) + y * math.cos(g)  # Earth-fixed
    phi, lam = math.radians(lat), math.radians(lon)
    ox, oy, oz = RE * math.cos(phi) * math.cos(lam), RE * math.cos(phi) * math.sin(lam), RE * math.sin(phi)
    dx, dy, dz = xe - ox, ye - oy, z - oz
    s = math.sin(phi) * math.cos(lam) * dx + math.sin(phi) * math.sin(lam) * dy - math.cos(phi) * dz
    e = -math.sin(lam) * dx + math.cos(lam) * dy
    zen = math.cos(phi) * math.cos(lam) * dx + math.cos(phi) * math.sin(lam) * dy + math.sin(phi) * dz
    rng = math.sqrt(dx * dx + dy * dy + dz * dz)
    elev = math.degrees(math.asin(zen / rng))
    az = math.degrees(math.atan2(e, -s)) % 360
    sx, sy, sz = _sun_eci(when)  # in Earth's shadow: behind Earth from the sun, within its radius
    along = x * sx + y * sy + z * sz
    perp = math.sqrt(max(0.0, x * x + y * y + z * z - along * along))
    return elev, az, not (along < 0 and perp < RE)


def next_pass(when: datetime, lat: float, lon: float, ahead: float = 12 * 60):
    """The visible part of a pass within `ahead` seconds: a list of (seconds from `when`,
    elevation, azimuth) every 10 s, or None."""
    el = elements()
    if el is None:
        return None
    pts = []
    for k in range(int(ahead // 10) + 1):
        t = when + timedelta(seconds=10 * k)
        elev, az, lit = look(el, t, lat, lon)
        dark = astro.sun(t, lat, lon).elevation < -6
        if elev > 10 and lit and dark:
            pts.append((10.0 * k, elev, az))
        elif pts:
            break
    return pts or None


def find_passes(when: datetime, lat: float, lon: float, days: float = 3):
    """Start times of visible passes over the next few days (for `skyscape iss`)."""
    el = elements()
    out = []
    if el is None:
        return out
    t, end, inside = when, when + timedelta(days=days), False
    while t < end:
        elev, az, lit = look(el, t, lat, lon)
        vis = elev > 10 and lit and astro.sun(t, lat, lon).elevation < -6
        if vis and not inside:
            out.append(t)
        inside = vis
        t += timedelta(seconds=20)
    return out
