#version 440
// One frame of the live wallpaper for one monitor, at art resolution (one fragment
// per art pixel; the window scales the result up with nearest filtering).

layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix;
    float qt_Opacity;
    float time;        // shared clock, seconds, wraps hourly
    float elapsed;     // seconds since the layers were rendered
    vec2 artSize;      // this monitor's art size
    vec2 panoSize;     // whole panorama's art size
    float offsetX;     // this monitor's x in the panorama
    float cloudWidth;
    float cloudMargin;
    float cloudSpeed;  // art px per hour
    float wind;        // km/h
    float rain;        // 0..1
    float snow;        // 0..1
    float storm;       // 0 or 1
    float slant;       // -1 or 1
    float darkness;    // 0 day .. 1 night
    vec4 trunks;       // x of framing-tree roots, -1000 when unused
    vec2 trainSize;    // sprite size
    float trainY;      // sprite top in the panorama
    float trainOn;     // 0 at night when the line sleeps
    float trainPeriod; // seconds between trains (divides an hour)
    float trainSpeed;  // art px per second
    float month;       // 1..12
    float cloudiness;  // 0 clear .. 1 overcast
    float pathY;       // top of the path, where falling things land
    vec2 chimney;      // top of the bathhouse chimney, -1 when there is none
    float hour;        // local hour when the layers were rendered
    float temperature; // deg C
    float horizonY;    // the horizon's row
    float fireworks;   // 1 on a festival evening or at New Year's midnight
    float meteors;     // shooting-star rate: 1, or 4 on a meteor shower's night
    vec4 koiA;         // carp-streamer pole tops 1 and 2 (x, y), -1 when unused
    vec2 koiB;         // and 3
    vec4 issA;         // ISS pass: start and end (s after the render), first point x, y
    vec4 issB;         // its middle and last points x, y
    vec2 sheetSize;    // figures.png
    vec2 cellSize;     // one figure in it
    vec4 girl;         // passers-by: top left of the cell in the panorama, column and row in the sheet
    vec4 fox;
    vec4 cat;
    vec2 lantern;      // centre of the girl's lantern, -1000 when unlit
    vec4 fires;        // two foxfires, x y x y, -1000 when there are none
    float lampsFrom;   // when the street lamps come on, s after the render; long ago mostly
    float lampsX;      // the first column they light; the drinks machine's light is left of it
    vec2 schoolClock;  // middle of the school clock's face, -1000 when there is none
};

layout(binding = 1) uniform sampler2D base;
layout(binding = 2) uniform sampler2D clouds;
layout(binding = 3) uniform sampler2D leaves;
layout(binding = 4) uniform sampler2D fx;
layout(binding = 5) uniform sampler2D alt;
layout(binding = 6) uniform sampler2D train;
layout(binding = 7) uniform sampler2D figures;
layout(binding = 8) uniform sampler2D lamps;

vec4 texel(sampler2D t, vec2 size, vec2 p) {
    return texture(t, (floor(p) + 0.5) / size);
}

// what a pixel is: kind, random, light level, and depth 0..1 (packed by live.py)
vec4 fxAt(vec2 p) {
    vec4 t = texel(fx, panoSize, p);
    float code = floor(t.r * 255.0 + 0.5);
    float depth = floor(code / 16.0);
    return vec4(code - 16.0 * depth, t.g, t.b, depth / 3.0);
}

float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

// per pixel and moment; hash() above is too regular for this and drew whole rows of splashes
float sparkle(vec2 p, float tick) {
    vec2 q = p + vec2(mod(tick, 97.0) * 13.0, mod(tick, 89.0) * 7.0);
    return fract(sin(mod(dot(q, vec2(12.9898, 78.233)), 6.2831853)) * 43758.5453);
}

// streaks falling along slanted columns; returns coverage 0..1
float fall(vec2 p, float speed, float lean, float cell, float len, float density, float seed) {
    float col = floor(p.x - lean * p.y);
    float v = floor(p.y - speed * time);
    float c = floor(v / cell);
    float start = floor(hash(vec2(col, c + seed)) * (cell - len));
    float present = step(hash(vec2(col + seed * 7.0, c)), density);
    float within = v - c * cell - start;
    return present * step(0.0, within) * step(within, len - 0.5);
}

// snowflakes of size x size px, at most one per cell. Each drifts from side to side on a path
// of its own that depends on how far it has fallen, so it only ever moves when it steps down.
// speed: px per second, a divisor of the 20 fps clock (shell.qml), or the steps are uneven.
float flakes(vec2 p, float speed, float size, vec2 cell, float wander, float bend, float density, float seed) {
    float lean = 0.12 * slant;
    float fallen = floor(speed * time + 0.25);  // off the whole numbers, where rounding would flicker
    float row = floor((p.y - fallen) / cell.y);
    float lane = floor((p.x - lean * p.y) / cell.x);
    for (int i = -1; i <= 1; i++) {
        vec2 id = vec2(lane + float(i), row);
        if (sparkle(id, seed) >= density) continue;
        float top = row * cell.y + floor(sparkle(id, seed + 1.0) * (cell.y - size + 1.0)) + fallen;
        float path = wander * sin(top * bend + 6.2831853 * sparkle(id, seed + 2.0));
        float left = floor((id.x + sparkle(id, seed + 3.0)) * cell.x + lean * top + path);
        vec2 d = floor(p) - vec2(left, top);
        if (min(d.x, d.y) > -0.5 && max(d.x, d.y) < size - 0.5) return 1.0;
    }
    return 0.0;
}

// a flock now and then: 4-9 birds in a loose group crossing the whole panorama,
// 3 px each, wings beating between a v and a ^, sometimes gliding; none at night or
// in heavy rain. Same flock on every monitor: it's keyed to the shared clock.
float birdAt(vec2 p) {
    if (darkness > 0.85 || rain > 0.3) return 0.0;
    float period = 144.0;  // divides an hour, so the wrapping clock never skips a flock
    float k = floor(time / period);
    float t = time - k * period;
    if (hash(vec2(k, 7.1)) > 0.55) return 0.0;
    float dir = hash(vec2(k, 3.3)) < 0.5 ? 1.0 : -1.0;
    float speed = 22.0 + 14.0 * hash(vec2(k, 5.7));
    float y0 = 16.0 + 46.0 * hash(vec2(k, 9.2));
    float x0 = dir > 0.0 ? -60.0 + speed * t : panoSize.x + 60.0 - speed * t;
    float n = 4.0 + floor(hash(vec2(k, 2.9)) * 6.0);
    float cover = 0.0;
    for (int i = 0; i < 9; i++) {
        float fi = float(i);
        if (fi >= n) break;
        float hx = hash(vec2(k + fi * 1.7, 11.0));
        float hy = hash(vec2(fi * 3.1, k + 4.0));
        vec2 b = vec2(x0 - dir * hx * 36.0, y0 + (hy - 0.5) * 16.0 + 1.5 * sin(time * 0.8 + fi * 2.1));
        vec2 d = floor(p) - floor(b);
        if (abs(d.x) > 1.0 || abs(d.y) > 1.0) continue;
        float glide = step(0.7, hash(vec2(floor(time * 0.5 + fi), fi + k)));
        // wings beat between up (a v) and down (a ^); a glider holds the v
        float down = (1.0 - glide) * step(0.5, fract(time * (3.5 + hx * 2.0) + hy));
        float wy = down > 0.5 ? 1.0 : -1.0;
        if ((d.x == 0.0 && d.y == 0.0) || (abs(d.x) == 1.0 && d.y == wy)) cover = 1.0;
    }
    return cover;
}

// a plane now and then, high and slow (two minutes across). By day a lit body and a
// contrail that thins out behind it (solid, then every other pixel, then every fourth);
// after dark only its lights: a blinking red and a white strobe.
vec4 planeAt(vec2 p) {
    float period = 450.0;  // divides an hour
    float k = floor(time / period);
    float t = time - k * period;
    if (hash(vec2(k, 2.2)) > 0.7) return vec4(0.0);
    float dir = hash(vec2(k, 4.4)) < 0.5 ? 1.0 : -1.0;
    float speed = 7.0 + 3.0 * hash(vec2(k, 6.6));
    float y = floor(34.0 + 36.0 * hash(vec2(k, 8.8)));  // below the power lines, so a contrail never reads as a wire
    float x = floor(dir > 0.0 ? -10.0 + speed * t : panoSize.x + 10.0 - speed * t);
    vec2 d = floor(p) - vec2(x, y);
    if (d.y != 0.0) return vec4(0.0);
    if (darkness < 0.55) {
        if (abs(d.x) <= 1.0) return vec4(0.88, 0.89, 0.92, 1.0);
        float behind = -d.x * dir;
        if (behind > 1.0 && behind < 90.0) {
            float keep = behind < 30.0 ? 1.0 : (behind < 60.0 ? step(mod(floor(p.x), 2.0), 0.5) : step(mod(floor(p.x), 4.0), 0.5));
            return vec4(0.95, 0.96, 1.0, 0.6 * (1.0 - behind / 90.0) * keep);
        }
        return vec4(0.0);
    }
    if (d.x == 0.0) return vec4(1.0, 0.25, 0.2, 0.45 + 0.55 * step(fract(time * 0.9 + k), 0.15));
    if (d.x == -dir * 2.0) return vec4(1.0, 1.0, 1.0, step(fract(time * 0.75 + 0.5), 0.06));
    return vec4(0.0);
}

// petals in spring, leaves in autumn: a few drift down through the whole picture on the
// wind, swaying, from above the top edge to below the bottom; a third of them nearer
// (2 px), the rest 1 px; leaves tumble between two shades. In front of everything.
vec4 fallingAt(vec2 p) {
    bool spring = month > 2.5 && month < 4.5;
    bool autumn = month > 9.5 && month < 11.5;
    if (!(spring || autumn) || rain > 0.5) return vec4(0.0);
    float drift = slant * (1.0 + wind / 6.0);
    for (int i = 0; i < 24; i++) {
        float fi = float(i);
        if (autumn && i >= 16) break;
        float period = 16.0 + 10.0 * hash(vec2(fi, 1.3));
        float ofs = hash(vec2(fi, 2.1)) * period;
        float cyc = floor((time + ofs) / period);
        float t = time + ofs - cyc * period;
        float speed = 11.0 + 6.0 * hash(vec2(fi, cyc + 0.7));
        float y = -4.0 + speed * t;
        if (y > panoSize.y + 2.0) continue;
        float x = hash(vec2(cyc, fi)) * panoSize.x + drift * t + 4.0 * sin(t * (1.1 + hash(vec2(cyc, fi + 3.0))) + fi);
        vec2 d = floor(p) - floor(vec2(x, y));
        bool big = mod(fi, 3.0) < 0.5;
        bool hit = big ? (d.x >= 0.0 && d.x <= 1.0 && d.y >= 0.0 && d.y <= (spring ? 0.0 : 1.0))
                       : (d.x == 0.0 && d.y == 0.0);
        if (!hit) continue;
        float flip = step(0.5, fract(t * 1.4 + hash(vec2(fi, 5.0))));
        vec3 pc;
        if (spring) {
            pc = flip > 0.5 ? vec3(0.98, 0.8, 0.86) : vec3(0.9, 0.64, 0.75);
        } else {
            float pick = hash(vec2(fi, cyc + 9.0));
            pc = pick < 0.4 ? vec3(0.86, 0.46, 0.18) : (pick < 0.75 ? vec3(0.72, 0.28, 0.16) : vec3(0.88, 0.68, 0.28));
            pc *= flip > 0.5 ? 1.0 : 0.8;
        }
        return vec4(pc * (1.0 - 0.7 * darkness), 1.0);
    }
    return vec4(0.0);
}

// fireflies on summer nights: a few soft dots drifting around the near trees, each
// pulsing on and off, a yellow-green pixel with a faint glow around it
vec4 firefliesAt(vec2 p) {
    if (month < 5.5 || month > 7.5 || darkness < 0.7 || rain > 0.1) return vec4(0.0);
    float cw = 14.0;
    float best = 0.0;
    for (int dc = -1; dc <= 1; dc++) {
        float c = floor(p.x / cw) + float(dc);
        if (hash(vec2(c, 4.7)) > 0.45) continue;
        float ph = hash(vec2(c, 8.1)) * 6.283;
        vec2 home = vec2(c * cw + cw * 0.5, 130.0 + 30.0 * hash(vec2(c, 6.2)));
        vec2 f = home + vec2(6.0 * sin(time * 0.31 + ph), 3.0 * sin(time * 0.23 + ph * 1.7));
        float glow = pow(max(0.0, sin(time * (0.7 + 0.5 * hash(vec2(c, 9.9))) + ph)), 2.0);
        vec2 d = abs(floor(p) - floor(f));
        if (d.x == 0.0 && d.y == 0.0) best = max(best, glow);
        else if (d.x + d.y == 1.0) best = max(best, glow * 0.3);
    }
    return vec4(0.82, 1.0, 0.45, best);
}

// smoke from the bathhouse chimney while it's open (15:00 to midnight): puffs rise,
// swell, thin out and drift with the wind; flat inside, a checker at the edge and as
// they thin (codixel's smoke), light by day, dim at night
vec4 smokeAt(vec2 p) {
    if (chimney.x < 0.0 || hour < 15.0 || rain > 0.5) return vec4(0.0);
    float drift = slant * (0.3 + wind / 15.0);
    float dens = 0.0;
    for (int i = 0; i < 16; i++) {
        float a = mod(time - float(i) * 0.55, 8.8);  // this puff's age, seconds
        vec2 c = chimney + vec2(drift * a + 0.7 * sin(a * 0.8 + float(i)), -2.6 * a);
        float r = 1.1 + 0.4 * a;
        float d = length(floor(p) + 0.5 - c);
        if (d > r) continue;
        float thin = 1.0 - a / 8.8;
        float chk = mod(p.x + p.y, 2.0);
        float inside = (d < r * 0.6 && thin > 0.45) ? 1.0 : chk;
        dens = max(dens, inside * (thin > 0.15 ? 1.0 : 0.0) * (0.35 + 0.4 * thin));
    }
    vec3 sc = mix(vec3(0.86, 0.86, 0.88), vec3(0.32, 0.33, 0.4), darkness);
    return vec4(sc, dens);
}

// fireworks: two shows overlapping, a burst every 3.2 s each. A rocket climbs from the
// horizon with a short tail, then 20 sparks spread, slow, sink and fade, each with a
// trail, dithered as they die; a flash lights the sky around the burst
vec4 fireworksAt(vec2 p, out float flash) {
    flash = 0.0;
    vec4 res = vec4(0.0);
    if (fireworks < 0.5) return res;
    for (int s = 0; s < 2; s++) {
        float fs = float(s);
        float k = floor((time + fs * 1.6) / 3.2);
        float t = time + fs * 1.6 - k * 3.2;
        float cx = 150.0 + hash(vec2(k, fs + 0.1)) * 660.0;
        float cy = 22.0 + 40.0 * hash(vec2(k + 0.3, fs));
        float pick = hash(vec2(k, fs + 7.0));
        vec3 hue = pick < 0.25 ? vec3(1.0, 0.82, 0.45) : pick < 0.45 ? vec3(1.0, 0.38, 0.32)
                 : pick < 0.65 ? vec3(0.5, 1.0, 0.55) : pick < 0.85 ? vec3(0.75, 0.85, 1.0) : vec3(1.0, 0.55, 0.85);
        if (t < 0.9) {  // the rocket
            vec2 r = vec2(cx, horizonY - (horizonY - cy) * t / 0.9);
            vec2 d = floor(p) - floor(r);
            if (d.x == 0.0 && d.y >= 0.0 && d.y <= 2.0)
                res = max(res, vec4(vec3(1.0, 0.9, 0.7), d.y == 0.0 ? 1.0 : 0.45));
            continue;
        }
        float tb = t - 0.9;
        float life = 1.0 - tb / 2.3;
        flash = max(flash, step(tb, 0.25) * (1.0 - tb / 0.25) * max(0.0, 1.0 - length(p - vec2(cx, cy)) / 130.0));
        float size = 0.7 + 0.5 * hash(vec2(k, fs + 3.0));
        float rad = 20.0 * size * (1.0 - exp(-2.2 * tb));
        float fall = 2.5 * tb * tb;
        for (int i = 0; i < 20; i++) {
            float ang = float(i) * 0.3142 + hash(vec2(k, fs)) * 0.4;
            vec2 dir = vec2(cos(ang), sin(ang) * 0.9);
            vec2 head = vec2(cx, cy + fall) + dir * rad;
            vec2 tail = vec2(cx, cy + fall * 0.8) + dir * rad * 0.8;
            vec2 dh = floor(p) - floor(head);
            vec2 dt = floor(p) - floor(tail);
            float show = life > 0.35 ? 1.0 : step(0.5, mod(p.x + p.y + floor(time * 8.0), 2.0)) * step(0.0, life);
            if (dh.x == 0.0 && dh.y == 0.0) res = max(res, vec4(hue, show));
            else if (dt.x == 0.0 && dt.y == 0.0 && tb < 1.3) res = max(res, vec4(hue * 0.75, 0.6 * show));
        }
    }
    return res;
}

// shooting stars on a clear night: now and then (several a minute on shower nights) a
// white head streaks down across the upper sky in about half a second, its tail fading
// and dithered toward the end
vec4 meteorAt(vec2 p) {
    if (darkness < 0.85 || cloudiness > 0.5) return vec4(0.0);
    float period = 40.0 / meteors;
    float k = floor(time / period);
    float t = time - k * period;
    if (hash(vec2(k, 1.9)) > 0.32 * min(meteors, 2.0)) return vec4(0.0);
    float dur = 0.4 + 0.3 * hash(vec2(k, 3.7));
    if (t > dur) return vec4(0.0);
    float dir = hash(vec2(k, 5.3)) < 0.5 ? -1.0 : 1.0;
    vec2 v = normalize(vec2(dir, 0.35 + 0.4 * hash(vec2(k, 6.1))));
    vec2 start = vec2(80.0 + hash(vec2(k, 7.7)) * (panoSize.x - 160.0), 6.0 + 34.0 * hash(vec2(k, 8.3)));
    vec2 head = start + v * 170.0 * t;
    float len = 12.0 + 8.0 * hash(vec2(k, 9.1));
    vec2 rel = floor(p) + 0.5 - head;
    float along = -dot(rel, v);  // how far behind the head
    float across = abs(rel.x * v.y - rel.y * v.x);
    if (across > 0.6 || along < -0.5 || along > len) return vec4(0.0);
    float fade = 1.0 - along / len;
    float keep = along < len * 0.5 ? 1.0 : step(0.5, mod(floor(p.x) + floor(p.y), 2.0));
    return vec4(vec3(1.0, 0.98, 0.92), keep * (along < 0.6 ? 1.0 : 0.25 + 0.6 * fade));
}

// one carp streamer hanging from (px, py): it flies downwind, droops in still air, a
// ripple running along it; a white eye, scales in a checker, a forked tail
vec4 carp(vec2 p, vec2 top, float len, vec3 body) {
    float amp = clamp(wind / 18.0, 0.12, 1.0);
    float droop = mix(1.35, 0.12, amp);  // radians below the horizontal
    float dir = -slant;  // downwind
    vec2 d = floor(p) + 0.5 - top;
    float along = d.x * dir * cos(droop) + d.y * sin(droop);
    float across = -d.x * dir * sin(droop) + d.y * cos(droop);
    across -= sin(time * 5.0 - along * 0.7) * amp * 0.9 * (along / len);
    if (along < 0.0 || along > len) return vec4(0.0);
    float hw = 1.6 * (1.0 - 0.55 * along / len);
    bool tail = along > len - 2.0 && abs(across) < 0.5;  // the fork
    if (abs(across) > hw || tail) return vec4(0.0);
    vec3 c = body;
    if (along < 1.5 && across < -0.2 && across > -1.2) c = vec3(0.96);  // the eye
    else if (mod(floor(p.x) + floor(p.y), 2.0) < 0.5) c *= 1.18;  // scales
    return vec4(c * (1.0 - 0.7 * darkness), 1.0);
}

vec4 koinoboriAt(vec2 p) {
    vec4 res = vec4(0.0);
    for (int i = 0; i < 3; i++) {
        vec2 top = i == 0 ? koiA.xy : (i == 1 ? koiA.zw : koiB);
        if (top.x < 0.0) continue;
        if (abs(p.x - top.x) > 18.0 || p.y < top.y - 2.0 || p.y > top.y + 30.0) continue;
        vec4 k = carp(p, top, 14.0, vec3(0.16, 0.17, 0.24));
        if (k.a < 0.5) k = carp(p, top + vec2(0.0, 6.0), 11.0, vec3(0.84, 0.24, 0.2));
        if (k.a < 0.5) k = carp(p, top + vec2(0.0, 12.0), 9.0, vec3(0.24, 0.43, 0.82));
        if (k.a > 0.5) res = k;
    }
    return res;
}

// the ISS on a real pass: a steady white dot gliding along its path (a curve through
// three points), easing in and out at the ends
vec4 issAt(vec2 p) {
    if (issA.y <= issA.x) return vec4(0.0);
    float u = (elapsed - issA.x) / (issA.y - issA.x);
    if (u < 0.0 || u > 1.0) return vec4(0.0);
    vec2 p0 = issA.zw, p1 = issB.xy, p2 = issB.zw;
    vec2 c = 2.0 * p1 - 0.5 * (p0 + p2);  // control point so the curve runs through p1
    vec2 pos = (1.0 - u) * (1.0 - u) * p0 + 2.0 * (1.0 - u) * u * c + u * u * p2;
    vec2 d = abs(floor(p) - floor(pos));
    float ease = clamp(min(u, 1.0 - u) * 12.0, 0.0, 1.0);
    if (d.x == 0.0 && d.y == 0.0) return vec4(vec3(1.0, 0.99, 0.95), ease);
    if (d.x + d.y == 1.0) return vec4(vec3(0.9, 0.92, 1.0), 0.25 * ease);
    return vec4(0.0);
}

// the passers-by, see Visitors.qml
vec4 figureAt(vec2 p, vec4 who) {
    vec2 d = p - who.xy;
    if (d.x < 0.0 || d.y < 0.0 || d.x >= cellSize.x || d.y >= cellSize.y) return vec4(0.0);
    return texel(figures, sheetSize, d + who.zw * cellSize);
}

// a soft light in stepped rings, checkered only where two rings meet (as steps() in render.py)
float ringGlow(vec2 p, vec2 c, float radius, float n) {
    float q = pow(clamp(1.0 - length(p - c) / radius, 0.0, 1.0), 1.5) * n;
    float b = floor(q);
    float edge = clamp((q - b - 0.5) * 3.0 + 0.5, 0.0, 1.0);
    float chk = mod(p.x + p.y, 2.0) < 0.5 ? 0.3 : 0.7;
    return (b + step(chk, edge)) / n;
}

vec3 screen(vec3 a, vec3 b) { return 1.0 - (1.0 - a) * (1.0 - b); }

// a small blue flame, 3 x 5 px, its tip licking left and right
vec4 foxfireAt(vec2 p, vec2 c, float seed) {
    vec2 d = p - c;
    if (abs(d.x) > 1.0 || abs(d.y) > 2.0) return vec4(0.0);
    float f = mod(floor(time * 6.0) + seed, 3.0);
    vec4 blue = vec4(0.45, 0.75, 1.0, 1.0);
    if (d.y == -2.0) return d.x == (f < 0.5 ? 0.0 : (f < 1.5 ? 1.0 : -1.0)) ? blue : vec4(0.0);
    if (d.y == -1.0 || d.y == 2.0) return d.x == 0.0 ? blue : vec4(0.0);
    return d.x == 0.0 ? vec4(0.92, 0.98, 1.0, 1.0) : blue;
}

// twigs of bare trees are marked in the leaves layer by an alpha of 254
// 1 once the street lamp on this side of the town is lit: the right one follows the left
// 1.5 s later, and each blinks three times before it stays on
float streetLamp(vec2 p) {
    if (p.x < lampsX) return 1.0;
    float t = elapsed - lampsFrom - (p.x > panoSize.x * 0.5 ? 1.5 : 0.0);
    if (t < 0.0) return 0.0;
    return t > 0.9 ? 1.0 : step(0.5, fract(t / 0.3));
}

bool isTwig(vec4 c) { return c.a > 0.5 && c.a < 0.998; }
vec4 crown(vec4 c) { return isTwig(c) ? vec4(0.0) : c; }

// how much of its light the school clock's face keeps under the hands (as city.clock_hands)
float clockHands(vec2 d) {
    if (max(abs(d.x), abs(d.y)) > 2.0) return 1.0;
    float now = hour + elapsed / 3600.0;
    float a = 6.2831853 * floor(fract(now) * 12.0 + 0.5) / 12.0;
    vec2 minuteDir = vec2(sin(a), -cos(a));
    a = 6.2831853 * now / 12.0;
    vec2 hourDir = vec2(sin(a), -cos(a));
    if (d == vec2(0.0) || d == floor(hourDir * 1.2 + 0.5)) return 0.2;
    return d == floor(minuteDir * 2.0 + 0.5) || d == floor(minuteDir * 0.9 + 0.5) ? 0.5 : 1.0;
}

void main() {
    vec2 sp = floor(qt_TexCoord0 * artSize);
    vec2 p = sp + vec2(offsetX, 0.0);
    vec3 col = texel(base, panoSize, p).rgb;
    // heat shimmer: on a hot day the far rows around the horizon wobble a pixel sideways in
    // slow waves, like the air over hot roofs
    float heat = clamp((temperature - 28.0) / 6.0, 0.0, 1.0) * clamp(1.0 - darkness / 0.35, 0.0, 1.0);
    float band = 1.0 - abs(p.y - horizonY - 2.0) / 16.0;
    // only the distance shimmers (the sky and the city behind the train line): poles, trees
    // and near houses stay still, and a pixel only borrows from a neighbour that's far too
    if (heat > 0.0 && band > 0.0 && fxAt(p).a > 0.6) {
        float w = sin(p.y * 0.9 + time * 2.6 + 2.0 * sin(p.y * 0.37 + time * 0.7));
        float dx = floor(w * heat * band * 0.8 + 0.5);
        if (dx != 0.0 && fxAt(p + vec2(dx, 0.0)).a > 0.6)
            col = texel(base, panoSize, p + vec2(dx, 0.0)).rgb;
    }
    vec4 f = fxAt(p);
    bool sky = f.a > 0.9;          // depth levels: 1 sky, .67 behind the train, .33 behind the trees
    bool behindTrain = f.a > 0.6;
    bool behindTrees = f.a > 0.25;
    int kind = int(f.r + 0.5);
    float rnd = f.g;
    float lvl = f.b;
    vec3 other = texel(alt, panoSize, p).rgb;

    if (kind == 6) {  // stars twinkle against the sky beside them
        vec3 bg = texel(base, panoSize, p + vec2(0.0, 2.0)).rgb;
        float tw = 0.55 + 0.45 * sin(time * (1.3 + rnd * 2.5) + rnd * 60.0);
        col = mix(bg, col, clamp(tw, 0.0, 1.0));
    }

    if (sky) {  // shooting stars
        vec4 me = meteorAt(p);
        col = mix(col, me.rgb, me.a);
    }

    if (sky) {  // fireworks over the city
        float flash;
        vec4 fw = fireworksAt(p, flash);
        col += vec3(1.0, 0.9, 0.75) * 0.12 * flash;
        col = mix(col, fw.rgb, fw.a);
    }

    if (sky) {  // the space station on a real pass, behind the clouds
        vec4 st = issAt(p);
        col = mix(col, st.rgb, st.a);
    }

    if (sky) {  // a plane, high up: the clouds pass in front of it
        vec4 pl = planeAt(p);
        col = mix(col, pl.rgb, pl.a);
    }

    if (sky) {  // clouds drift on a strip that wraps around
        float cx = mod(p.x + cloudMargin - cloudSpeed * elapsed / 3600.0, cloudWidth);
        vec4 c = texel(clouds, vec2(cloudWidth, panoSize.y), vec2(cx, p.y));
        // the halo of lights stays in front of the clouds: alt holds the sky without it
        vec3 glow = max(texel(base, panoSize, p).rgb - other, vec3(0.0));
        col = mix(col - glow, c.rgb, c.a) + glow;
    }

    if (behindTrain) {  // smoke, over the sky and the city behind the train line
        vec4 sm = smokeAt(p);
        col = mix(col, sm.rgb, sm.a);
    }

    if (behindTrain) {  // birds: in front of the sky and the far city, behind trees and train
        float bird = birdAt(p);
        col = mix(col, col * 0.35 + vec3(0.05, 0.045, 0.08), bird);
    }

    // lights: windows switch on and off around the city, old lamps flicker, signs and
    // beacons hum. The glow of a light is part of the base image and stays when it goes out,
    // so only small, far ones may: the front houses, the konbini and the tower burn steadily.
    if (kind == 1 && behindTrain && darkness > 0.45) {
        float period = 70.0 + rnd * 260.0;
        float slot = floor((time + rnd * 977.0) / period);
        if (hash(vec2(rnd * 311.0, slot)) < 0.05)
            col = other;
    } else if (kind == 2 && !behindTrees && abs(rnd - 0.8) < 0.01) {  // a street lamp's glass
        if (lvl > 0.5) col = mix(other, col, streetLamp(p));
    } else if (kind == 2 && lvl > 0.5) {
        float tick = floor(time * 14.0);
        float dip = step(0.985, hash(vec2(tick, rnd * 91.0))) * step(rnd, 0.35);
        col = mix(col, other, dip * 0.8);
    } else if ((kind == 4 || kind == 5) && behindTrain && lvl > 0.5) {
        col *= 1.0 + 0.035 * sin(time * 9.0) + 0.02 * sin(time * 23.0);
    } else if (kind == 7) {  // river: glints sliding along the surface
        float g = hash(vec2(floor(p.x / 2.0) + floor(time * 1.5), p.y));
        col *= g > 0.94 ? 1.22 : 1.0;
    }

    col *= clockHands(p - schoolClock);

    // the train runs along the viaduct, alternating direction (same timetable as render.py)
    if (trainOn > 0.5 && behindTrain && p.y >= trainY && p.y < trainY + trainSize.y) {
        float tt = mod(time, trainPeriod);
        bool leftward = mod(floor(time / trainPeriod), 2.0) > 0.5;
        float x0 = leftward ? panoSize.x - trainSpeed * tt : -trainSize.x + trainSpeed * tt;
        x0 = floor(x0);
        float u = p.x - x0;
        if (u >= 0.0 && u < trainSize.x) {
            if (leftward) u = trainSize.x - 1.0 - u;  // the sprite runs right: mirrored, its headlights lead
            vec4 t = texel(train, trainSize, vec2(u, p.y - trainY));
            col = mix(col, t.rgb, t.a);
        }
    }

    // framing-tree foliage sways in blocks, more toward the branch tips
    float d = min(min(abs(p.x - trunks.x), abs(p.x - trunks.y)), min(abs(p.x - trunks.z), abs(p.x - trunks.w)));
    float reach = clamp(d / 45.0, 0.3, 1.0);
    float amp = clamp(0.35 + wind / 22.0, 0.35, 2.0) * reach;
    vec2 blk = floor(vec2(p.x / 10.0, p.y / 6.0));
    float gust = 0.65 + 0.35 * sin(time * 0.21) * sin(time * 0.33 + 1.7);
    float ph = time * (1.1 + 0.15 * sin(blk.y)) + blk.x * 0.55 + blk.y * 0.8;
    float dx = floor(amp * gust * (sin(ph) + 0.3 * sin(ph * 2.3 + 1.0)) + 0.5);
    float dy = floor(0.35 * amp * gust * sin(ph * 1.3 + 2.0) + 0.5);
    vec4 lv = crown(texel(leaves, panoSize, p - vec2(dx, dy)));
    if (lv.a < 0.5)
        lv = crown(texel(leaves, panoSize, p));  // keep the crowns whole where a block slid away
    if (lv.a < 0.5) {  // bare twigs: thin, so they move a pixel at most and leave no copy behind
        vec4 tw = texel(leaves, panoSize, p - vec2(clamp(dx, -1.0, 1.0), 0.0));
        if (isTwig(tw))
            lv = vec4(tw.rgb, 1.0);
    }
    if (behindTrees)
        col = mix(col, lv.rgb, lv.a);

    if (behindTrees) {  // carp streamers over the front houses in spring
        vec4 ko = koinoboriAt(p);
        col = mix(col, ko.rgb, ko.a);
    }
    vec4 ff = firefliesAt(p);  // fireflies
    col = mix(col, ff.rgb, ff.a);

    // passers-by on the path and the cat on the railing; petals, rain and snow fall in front
    if (lantern.x > -500.0) {
        float r = 26.0 + step(0.8, hash(vec2(floor(time * 7.0), 4.0)));  // the candle flickers
        col = screen(col, vec3(1.0, 0.62, 0.32) * 0.5 * ringGlow(p, lantern, r, 5.0));
    }
    vec4 fg = figureAt(p, cat);
    col = mix(col, fg.rgb, fg.a);
    fg = figureAt(p, fox);
    col = mix(col, fg.rgb, fg.a);
    fg = figureAt(p, girl);
    col = mix(col, fg.rgb, fg.a);
    if (fires.x > -500.0) {
        col = screen(col, vec3(0.25, 0.5, 0.75) * 0.55 * ringGlow(p, fires.xy, 11.0, 4.0));
        col = screen(col, vec3(0.25, 0.5, 0.75) * 0.55 * ringGlow(p, fires.zw, 11.0, 4.0));
        vec4 fi = foxfireAt(p, fires.xy, 0.0);
        col = mix(col, fi.rgb, fi.a);
        fi = foxfireAt(p, fires.zw, 2.0);
        col = mix(col, fi.rgb, fi.a);
    }

    vec4 fl = fallingAt(p);  // petals and leaves on the wind, nearest of all
    col = mix(col, fl.rgb, fl.a);

    // the light of the street lamps, over everyone who walks through it
    vec3 lampLight = texel(lamps, panoSize, p).rgb * streetLamp(p);
    col = screen(col, lampLight);

    // cloud shadows drift over the city on a sunny day with scattered clouds: read from
    // the cloud strip itself (so they move and are shaped like the clouds), a flat shade
    // with a checker only along its edge
    if (!sky && darkness < 0.4 && cloudiness < 0.85) {  // no clouds, no shadow: the strip decides
        float cx = mod(p.x * 0.8 + 37.0 + cloudMargin - cloudSpeed * elapsed / 3600.0, cloudWidth);
        float cy = clamp(25.0 + (p.y - 100.0) * 0.4, 0.0, panoSize.y - 1.0);
        float a = texel(clouds, vec2(cloudWidth, panoSize.y), vec2(cx, cy)).a;
        float chk = mod(p.x + p.y, 2.0);
        float shade = a > 0.6 ? 1.0 : (a > 0.4 ? chk : 0.0);
        col *= 1.0 - 0.28 * shade * (1.0 - darkness / 0.4);
    }

    // rain puddles ripple, drops splash on the path
    if (rain > 0.0) {
        if (kind == 8) {
            float r = sparkle(p, floor(time * 8.0));
            col = mix(col, vec3(0.8, 0.85, 0.95), step(1.0 - 0.05 * rain, r) * 0.55);
        } else if (kind == 9) {
            float r = sparkle(p, floor(time * 10.0));
            col = mix(col, vec3(0.75, 0.8, 0.9), step(1.0 - 0.012 * rain, r) * 0.45);
        }
        vec3 rc = vec3(0.7, 0.76, 0.88);
        float far = fall(p, 75.0, 0.22 * slant, 26.0, 3.0, 0.22 * rain, 1.0);
        float near = fall(p, 120.0, 0.32 * slant, 34.0, 5.0, 0.12 * rain, 5.0);
        float inLamp = p.y < pathY ? min(lampLight.r * 4.0, 1.0) : 0.0;  // drops shine in the cone
        rc = mix(rc, vec3(1.0, 0.9, 0.7), inLamp);
        col = mix(col, rc, far * (0.3 + 0.4 * inLamp));
        col = mix(col, rc * 1.08, near * (0.45 + 0.35 * inLamp));
    }
    if (snow > 0.0) {
        vec3 sc = vec3(0.96, 0.97, 1.0);
        float far = flakes(p, 10.0, 1.0, vec2(4.0, 18.0), 2.0, 0.12, 0.98 * snow, 2.0);
        float near = flakes(p, 20.0, 2.0, vec2(12.0, 40.0), 4.0, 0.07, 0.72 * snow, 9.0);
        col = mix(col, sc, max(far * 0.75, near * 0.9));
    }

    if (storm > 0.5) {  // lightning: a double flicker every so often
        float slotLen = 9.0;
        float s = floor(time / slotLen);
        float t = time - s * slotLen - hash(vec2(s, 3.0)) * 5.0;
        float flash = step(hash(vec2(s, 1.0)), 0.4) * (step(0.0, t) * step(t, 0.09) + step(0.2, t) * step(t, 0.3));
        col = mix(col, vec3(0.86, 0.88, 1.0), flash * (sky ? 0.45 : 0.22));
    }

    fragColor = vec4(col, 1.0) * qt_Opacity;
}
