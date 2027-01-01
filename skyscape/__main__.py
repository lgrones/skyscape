"""skyscape: a pixel-art town whose sky follows the real sun, moon and weather.

  skyscape preview [--at TIME] [--weather PRESET] [-o FILE]   render one panorama to a file
  skyscape apply   [--at TIME] [--weather PRESET]             render and set it as wallpaper + theme
  skyscape daemon                                             apply every few minutes while enabled
  skyscape on | off | status                                  enable, or disable and restore the old wallpaper
  skyscape debug [next | prev | NAME | list | off]            pin a test scene on the screens (default: next);
                                                              the daemon pauses until `skyscape debug off`
  skyscape art [procedural|original|master|init|edit|check]  which scene is on screen; init makes
                                                              art/master.png, edit opens it in Aseprite
                                                              (and shows it, live on every save),
                                                              check marks lone pixels in art/check.png
  skyscape gif     [-o FILE]                                  film the README's scenes into docs/scenes.gif
  skyscape houses [detailed|simple]                           the town: hand-drawn, or generated
"""

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import apply as wall
from . import artwork
from . import frontrow
from . import weather as wx
from . import live
from .render import composite, precip, render_layers, sky_colours, sky_state, to_image

# The painted panorama in art/ is the scene when present (SKYSCAPE_PROCEDURAL=1 forces the
# procedural one, drawn at 8x). The painting's scale depends on `skyscape art`.
def use_art() -> bool:
    """The painting is the scene unless `skyscape art procedural` (or SKYSCAPE_PROCEDURAL=1)."""
    return artwork.available() and artwork.source() != "procedural" and not os.environ.get("SKYSCAPE_PROCEDURAL")



def scale() -> int:
    return artwork.scale() if use_art() else 8

INTERVAL_MIN = 10

# test scenes for `skyscape debug`: (name, month-day and time, weather preset)
SCENES = [
    ("dawn", "12-20T07:55", "fair"),
    ("spring-morning", "04-05T09:30", "fair"),
    ("summer-noon", "06-20T13:30", "fair"),
    ("summer-golden-hour", "06-20T20:15", "fair"),
    ("summer-storm", "07-15T18:00", "storm"),
    ("autumn-afternoon", "10-25T15:30", "fair"),
    ("fog-morning", "11-05T08:30", "fog"),
    ("winter-noon", "12-20T12:30", "cloudy"),
    ("winter-sunset", "12-20T16:30", "fair"),
    ("concept", "12-20T16:42", "clear"),  # the sun where GPT's concept painting has it
    ("dusk", "12-20T16:55", "clear"),
    ("rainy-evening", "12-20T17:00", "rain"),
    ("night", "12-20T22:00", "clear"),
    ("snowy-day", "01-15T11:00", "snowy"),
    ("snowfall-night", "01-15T21:00", "snow"),
    ("hazy-day", "05-20T14:00", "hazy"),
    ("crisp-winter", "01-10T10:30", "crisp"),
    ("heatwave", "08-05T14:00", "hot"),
    ("frost-morning", "01-20T08:30", "frost"),
    ("hanabi", "07-25T21:50", "clear"),  # a summer weekend evening, once dark: fireworks
    ("obon", "08-14T19:45", "clear"),  # lanterns between the poles
    ("new-year", "12-31T23:59", "clear"),  # fireworks at midnight
    ("geminids", "12-14T02:00", "clear"),  # a meteor shower's night: many shooting stars
    ("diamond-fuji", "03-16T17:56", "clear"),  # the sun sets into Fuji's summit
    ("rainbow", "06-10T19:30", "showers"),  # rain in evening sun
    ("moon-halo", "01-02T22:00", "thin"),  # thin cloud, bright moon
    ("laundry-day", "05-16T11:00", "clear"),  # a sunny Saturday: futons and washing out
    ("koinobori", "05-03T13:00", "breezy"),  # carp streamers flying for Children's Day
    ("iss", "12-20T22:00", "clear"),  # jumps to the next real visible pass of the ISS
    ("thunderheads", "07-28T16:30", "thunderheads"),  # cumulonimbus on a hot afternoon
    ("misty-morning", "10-12T07:45", "misty"),  # mist lying between the rows of the city
    ("tanabata", "07-05T15:00", "breezy"),  # bamboo with wish slips
    ("christmas", "12-24T21:00", "clear"),  # the tower and houses in Christmas lights
    ("pink-ribbon", "10-01T21:00", "clear"),  # the tower lit pink
    ("summer-night", "08-20T22:00", "clear"),  # the tower's white summer light, fireflies off by then
    ("fox-girl", "10-25T15:30", "fair"),  # the fox girl and her fox walk by, over and over
    ("fox-girl-night", "10-25T21:30", "clear"),  # with lantern and foxfire
    ("cat", "10-25T15:30", "fair"),  # the calico comes, sits on the railing and leaves
    ("cat-night", "10-25T21:30", "clear"),  # the black one
    ("cat-and-fox-girl", "10-25T21:30", "clear"),  # both: the cat watches them pass
]

# debug scenes that call a passer-by right away; otherwise they come every few hours
VISITS = {"fox-girl": "girl", "fox-girl-night": "girl", "cat": "cat", "cat-night": "cat", "cat-and-fox-girl": "both"}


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
    scene = wall.debug_scene() if args.command in ("daemon", "debug") else None
    if scene:
        _, at, preset = next(sc for sc in SCENES if sc[0] == scene)
        args.at, args.weather = f"{datetime.now().year}-{at}", preset
        if scene == "iss":  # the next real visible pass, from half a minute before
            from . import iss
            lat, lon = (args.lat, args.lon) if args.lat is not None else wx.location()
            ps = iss.find_passes(datetime.now().astimezone(), lat, lon, days=5)
            if ps:
                args.at = (ps[0] - timedelta(seconds=30)).isoformat()
    lat, lon, weather = conditions(args)
    when = parse_when(args.at)
    width = layout.width // scale()
    height = layout.height // scale()
    if use_art():
        layers = artwork.render_layers(width, height)
        flat = composite(layers)
    else:
        layers = render_layers(when, lat, lon, weather, width, height)
        flat = composite(layers)
        precip(flat, sky_state(when, lat, lon, weather), when, 11)
    layers.params["visit"] = VISITS.get(scene, "")
    return to_image(np.clip(flat, 0, 1), scale()), layers


def show(args, layout):
    """Render once: static wallpaper + theme through caelestia, layers for the live wallpaper."""
    image, layers = panorama(args, layout)
    sky = sky_colours(layers)
    wall.apply(image, None if sky is None else to_image(sky, 1), layout)
    live.write(layers, layout, scale())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skyscape", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preview", "apply", "daemon", "on", "off", "status", "debug", "art", "houses", "gif"])
    ap.add_argument("scene", nargs="?", help="for debug: next, prev, a scene name, list or off; "
                                             "for art: original, master, init, edit or check; "
                                             "for houses: detailed or simple")
    ap.add_argument("--at", help="local time, HH:MM or ISO date-time (default now)")
    ap.add_argument("--weather", choices=sorted(wx.PRESETS), help="ignore the real weather")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("-o", "--output", help="default skyscape.png, for gif docs/scenes.gif")
    args = ap.parse_args(argv)
    if (args.lat is None) != (args.lon is None):
        ap.error("--lat and --lon go together")

    if args.command == "preview":
        layout = wall.Layout.detect(scale())
        output = args.output or "skyscape.png"
        panorama(args, layout)[0].save(output)
        print(output)
    elif args.command == "apply":
        show(args, wall.Layout.detect(scale()))
    elif args.command == "on":
        wall.set_enabled(True)
        show(args, wall.Layout.detect(scale()))
        print("skyscape on; run `skyscape daemon` (started from Hyprland) to keep it updating")
    elif args.command == "off":
        wall.set_enabled(False)
        live.clear()
        wall.restore()
        print("skyscape off; previous wallpapers restored")
    elif args.command == "status":
        print("on" if wall.enabled() else "off")
    elif args.command == "daemon":
        daemon(args)
    elif args.command == "debug":
        debug(args)
    elif args.command == "art":
        art(args)
    elif args.command == "houses":
        houses(args)
    elif args.command == "gif":
        from . import showcase
        print(showcase.make(SCENES, VISITS, Path(args.output) if args.output else showcase.OUTPUT))


def houses(args):
    if not args.scene:
        print(frontrow.style())
        return
    if args.scene not in frontrow.STYLES:
        raise SystemExit("skyscape houses [detailed | simple]")
    frontrow.set_style(args.scene)
    show(args, wall.Layout.detect(scale()))
    print(f"front row: {args.scene}")


def notify(text: str) -> None:
    import subprocess
    subprocess.run(["notify-send", "-a", "skyscape", "-t", "2500", "skyscape", text], check=False)


def debug(args):
    names = [sc[0] for sc in SCENES]
    cur = wall.debug_scene()
    what = args.scene or "next"
    if what == "list":
        for n, at, preset in SCENES:
            print(f"{'*' if n == cur else ' '} {n:20} {at.replace('T', ' ')}  {preset}")
        return
    if what == "off":
        wall.set_debug_scene(None)
        show(args, wall.Layout.detect(scale()))
        notify("debug off: following the real sky again")
        print("debug off")
        return
    if what in ("next", "prev"):
        i = names.index(cur) if cur in names else (-1 if what == "next" else 0)
        name = names[(i + (1 if what == "next" else -1)) % len(names)]
    elif what in names:
        name = what
    else:
        raise SystemExit(f"unknown scene {what!r}; try `skyscape debug list`")
    wall.set_debug_scene(name)
    show(args, wall.Layout.detect(scale()))
    n = names.index(name) + 1
    notify(f"debug {n}/{len(names)}: {name}")
    print(f"{n}/{len(names)} {name}")


def art(args):
    from . import artprep
    what = args.scene or "status"
    if what == "init":
        print(artprep.init())
    elif what == "check":
        print(artprep.check())
    elif what == "edit":
        if not artwork.MASTER.exists():
            artprep.init()
        if not artwork.MASTER_ASE.exists():
            artwork.make_aseprite()
        artwork.set_source("master")
        show(args, wall.Layout.detect(scale()))
        subprocess.Popen(["aseprite", str(artwork.MASTER_ASE)], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"editing {artwork.MASTER_ASE}; every save shows on the screens. "
              "`skyscape art original` shows GPT's painting again")
    elif what in artwork.SCALES or what == "procedural":
        if what == "master" and not artwork.MASTER.exists():
            raise SystemExit("no art/master.png yet; run `skyscape art init`")
        artwork.set_source(what)
        show(args, wall.Layout.detect(scale()))
        print("showing the procedural scene" if what == "procedural" else f"showing the {what} painting")
    elif what == "status":
        print(artwork.source())
    else:
        raise SystemExit("skyscape art [original | master | init | edit | check]")


QML = Path(__file__).resolve().parent.parent / "qml"


def _die_with_parent():
    """Runs in the child: get SIGTERM when the daemon goes away, so no orphan wallpaper."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


class LiveLayer:
    """Keeps the animated wallpaper (qs -p qml/) running while skyscape is on."""

    def __init__(self):
        self.proc = None
        self.next_try = 0.0

    def tick(self, wanted: bool):
        alive = self.proc is not None and self.proc.poll() is None
        if wanted and not alive and time.monotonic() >= self.next_try:
            log = open(Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "skyscape-qs.log", "w")
            self.proc = subprocess.Popen(["qs", "-p", str(QML)], stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, preexec_fn=_die_with_parent)
            self.next_try = time.monotonic() + 30  # if it keeps dying, don't spin
        elif not wanted and alive:
            self.proc.terminate()


def daemon(args):
    with wall.single_instance():
        last = None
        art_seen = artwork.stamp()
        layer = LiveLayer()
        while True:
            layer.tick(wall.enabled())
            now = datetime.now()
            slot = (now.date(), now.hour, now.minute // INTERVAL_MIN)
            due = not wall.debug_scene() and slot != last
            if use_art():
                # a saved edit of the painting shows up within a couple of seconds
                try:
                    artwork.export_master()
                except Exception as exc:
                    print(f"skyscape: export: {exc}", file=sys.stderr, flush=True)
                stamp = artwork.stamp()
                due |= stamp != art_seen
                art_seen = stamp
            if wall.enabled() and due:
                last = slot  # on failure, wait for the next slot instead of retrying every tick
                try:
                    show(args, wall.Layout.detect(scale()))
                except Exception as exc:
                    print(f"skyscape: {exc}", file=sys.stderr, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
