"""skyscape: a pixel-art town whose sky follows the real sun, moon and weather.

  skyscape preview [--at TIME] [--weather PRESET] [-o FILE]   render one panorama to a file
  skyscape apply   [--at TIME] [--weather PRESET]             render and set it as wallpaper + theme
  skyscape daemon                                             apply every few minutes while enabled
  skyscape on | off | status                                  enable, or disable and restore the old wallpaper
"""

import argparse
import sys
import time
from datetime import datetime

from . import apply as wall
from . import weather as wx
from .render import render, to_image

SCALE = 5
INTERVAL_MIN = 10


def parse_when(text: str | None) -> datetime:
    if not text:
        return datetime.now().astimezone()
    try:
        t = datetime.fromisoformat(text)
    except ValueError:
        hh, mm = text.split(":")
        t = datetime.now().replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
    return t.astimezone()


def conditions(args) -> tuple[float, float, wx.Weather]:
    lat, lon = (args.lat, args.lon) if args.lat is not None else wx.location()
    if args.weather:
        return lat, lon, wx.PRESETS[args.weather]
    return lat, lon, wx.current(lat, lon)


def panorama(args, layout):
    lat, lon, weather = conditions(args)
    when = parse_when(args.at)
    width = layout.width // SCALE
    height = layout.height // SCALE
    return to_image(render(when, lat, lon, weather, width, height), SCALE)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skyscape", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preview", "apply", "daemon", "on", "off", "status"])
    ap.add_argument("--at", help="local time, HH:MM or ISO date-time (default now)")
    ap.add_argument("--weather", choices=sorted(wx.PRESETS), help="ignore the real weather")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("-o", "--output", default="skyscape.png")
    args = ap.parse_args(argv)
    if (args.lat is None) != (args.lon is None):
        ap.error("--lat and --lon go together")

    if args.command == "preview":
        layout = wall.Layout.detect(SCALE)
        panorama(args, layout).save(args.output)
        print(args.output)
    elif args.command == "apply":
        layout = wall.Layout.detect(SCALE)
        wall.apply(panorama(args, layout), layout)
    elif args.command == "on":
        wall.set_enabled(True)
        layout = wall.Layout.detect(SCALE)
        wall.apply(panorama(args, layout), layout)
        print("skyscape on; run `skyscape daemon` (started from Hyprland) to keep it updating")
    elif args.command == "off":
        wall.set_enabled(False)
        wall.restore()
        print("skyscape off; previous wallpapers restored")
    elif args.command == "status":
        print("on" if wall.enabled() else "off")
    elif args.command == "daemon":
        daemon(args)


def daemon(args):
    with wall.single_instance():
        last = None
        while True:
            now = datetime.now()
            slot = (now.date(), now.hour, now.minute // INTERVAL_MIN)
            if wall.enabled() and slot != last:
                last = slot  # on failure, wait for the next slot instead of retrying every tick
                try:
                    layout = wall.Layout.detect(SCALE)
                    wall.apply(panorama(args, layout), layout)
                except Exception as exc:
                    print(f"skyscape: {exc}", file=sys.stderr, flush=True)
            time.sleep(20)


if __name__ == "__main__":
    main()
