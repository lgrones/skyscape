# skyscape

![The town through the year: cherry blossom, carp streamers, summer, a storm, fireworks, autumn, fog, a winter dusk, Christmas and snow](docs/scenes.gif)

A pixel-art Japanese town spread across all monitors, whose sky follows the real
sun, moon and weather. Every 10 minutes it re-renders and hands the result to
caelestia, so the colour scheme (shell, kitty, Spotify, Zen, Discord, fan RGB)
shifts with the sky: blue at noon, orange at sunset, navy at night.

```
skyscape preview --at 16:40 --weather snow -o test.png   # try a moment
skyscape on       # apply now and keep updating (needs the daemon)
skyscape off      # stop, restore the previous wallpapers
skyscape daemon   # started from Hyprland's execs.lua
skyscape houses simple   # the generated town instead of the hand-drawn one (detailed)
```

Weather presets: clear, fair, cloudy, overcast, fog, drizzle, rain, storm, snow, snowy.

## The GIF

`skyscape gif` films it again (about 15 s) after a change to the art. It plays fixed dates and
weather through the wallpaper's own shader, off-screen, so without a change the file stays the
same. The scenes are listed in `REEL` in `skyscape/showcase.py`.

## How it fits caelestia

- Each monitor gets its slice via the fork's per-monitor override
  (`~/.config/caelestia/monitors/<name>/shell.json` → `background.wallpaper`).
- The whole panorama is set as the global wallpaper with `caelestia wallpaper -N`, which
  keeps dark mode. The scheme comes from a thumbnail of the sky alone, or at night a lit
  window could become the accent.
- Location: the shell's `services.weatherLocation`. Weather: Open-Meteo, with rain,
  temperature, humidity and wind measured by GeoSphere Austria's Bregenz station (used
  within 15 km of it; without it, Open-Meteo alone).
- Renders live in `~/.local/state/skyscape/renders`; only the last two are kept,
  together with caelestia's cached copies of them.
- The art is drawn at 1/5 resolution (1536 x 288 for 3 x 2560) and upscaled with
  nearest neighbour.

## Layout

`astro.py` sun and moon, `weather.py` Open-Meteo and the station, `canvas.py` paint buffers,
`scene.py` the scene, `city.py` the hand-drawn city, landmarks, tower, train and konbini (`art/city.json`, `tower.json`, `train.json`, `konbini.json`), `frontrow.py` the front houses (`art/front-row.json`), `gardentrees.py` their trees (`art/garden-trees.json`), `poles.py` the power poles and street lamps (`art/poles.json`), `foreground.py` fence, edge house, bins and drinks machine (`art/foreground.json`), `render.py` lighting, `apply.py` caelestia hand-off.
