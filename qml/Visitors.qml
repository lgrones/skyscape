import QtQuick

// The passers-by: when they come and where each one is right now. A girl with fox ears
// walks through with her fox (lantern and foxfire after dark); a cat trots in, sits on the
// railing for a few minutes and leaves. Each comes about every two and a half hours at a
// random moment, so meeting them stays a small event.
//
// One instance for all monitors: positions are in panorama art px, as [x, y, column, row]
// of a cell in figures.png (see figures.sheet). Walk frames follow the distance walked, so
// feet don't slide.
QtObject {
    id: visitors

    property var manifest: null
    property real now: 0

    readonly property var info: manifest?.figures ?? null
    readonly property real panoWidth: manifest?.width ?? 960
    readonly property string calling: manifest?.visit ?? ""  // a debug scene wants one right now

    readonly property vector4d nobody: Qt.vector4d(-1000, -1000, 0, 0)
    property vector4d girl: nobody
    property vector4d fox: nobody
    property vector4d cat: nobody
    property point lantern: Qt.point(-1000, -1000)
    property vector4d fires: nobody  // two foxfires: x, y, x, y

    // a visit keeps what it started with, whatever the next render brings
    property var walk: null
    property var sit: null

    readonly property real slot: 9000  // seconds; one visit of each kind per slot
    readonly property real pace: 18  // art px per second, 1.1 m/s
    readonly property real trot: 22

    onNowChanged: update()

    function hash(n: real, salt: real): real {
        const v = Math.sin(n * 12.9898 + salt * 78.233) * 43758.5453;
        return v - Math.floor(v);
    }

    // seconds into the current visit, or -1; `key` tells one visit from the next
    function due(salt: real, length: real, every: real, wait: real): var {
        if (calling) {
            const t = now - (manifest.rendered_at ?? now) - 1 - wait;
            return t < 0 ? { t: -1, key: 0 } : { t: t % every, key: Math.floor(t / every) + 0.5 + manifest.rendered_at };
        }
        const k = Math.floor(now / slot);
        return { t: now - k * slot - hash(k, salt) * (slot - length), key: k };
    }

    function cell(x: real, y: real, col: real, row: real): vector4d {
        return Qt.vector4d(Math.round(x) - info.anchor[0], Math.round(y) - info.anchor[1], col, row);
    }

    function update() {
        if (!info) {
            girl = fox = cat = fires = nobody;
            lantern = Qt.point(-1000, -1000);
            walk = sit = null;
            return;
        }
        updateGirl();
        updateCat();
    }

    function updateGirl() {
        const length = (panoWidth + 120) / pace;
        const v = due(1, length, calling === "both" ? 130 : length + 5, calling === "both" ? 18 : 0);
        const hour = new Date(now * 1000).getHours();
        const wet = (manifest.rain ?? 0) > 0.2 || manifest.storm;
        const wanted = calling ? calling !== "cat" : (hour >= 6 || hour < 1) && !wet;
        if (v.t < 0 || v.t > length || (walk?.key !== v.key && !wanted)) {
            walk = null;
            girl = fox = fires = nobody;
            lantern = Qt.point(-1000, -1000);
            return;
        }
        if (walk?.key !== v.key)
            walk = { key: v.key, dir: hash(v.key, 2) < 0.5 ? 1 : -1, night: (manifest.darkness ?? 0) > 0.5 };

        const d = Math.floor(v.t * pace), dir = walk.dir, left = dir < 0 ? 1 : 0;
        const x = dir > 0 ? -60 + d : panoWidth + 60 - d;
        const foxX = x + 27 * dir, y = info.path;
        girl = cell(x, y, d % 16, (walk.night ? 2 : 0) + left);
        fox = cell(foxX, y, d % 12, 4 + left);
        if (walk.night) {
            lantern = Qt.point(x + 11 * dir, y - 10);
            const fire = (ox, oy, s) => [Math.round(foxX + ox * dir + 2 * Math.sin(v.t * 0.9 + s)),
                                         Math.round(y + oy + 1.6 * Math.sin(v.t * 1.7 + 2 * s))];
            fires = Qt.vector4d(...fire(3, -20, 0), ...fire(-7, -27, 2.4));
        } else {
            lantern = Qt.point(-1000, -1000);
            fires = nobody;
        }
    }

    function updateCat() {
        const v = due(5, 460, calling === "both" ? 130 : 75, 0);
        const wet = (manifest.rain ?? 0) > 0.2 || manifest.storm;
        const wanted = calling ? calling !== "girl" : !wet;
        if (v.t < 0 || (sit?.key === v.key && sit.gone) || (sit?.key !== v.key && (!wanted || v.t > 400 || !info.spots.length))) {
            cat = nobody;
            return;
        }
        if (sit?.key !== v.key) {
            const spots = info.spots;
            const spot = spots[Math.floor(hash(v.key, 6) * spots.length)];
            sit = {
                key: v.key, spot: spot, gone: false,
                dir: spot < panoWidth / 2 ? 1 : -1,  // in from the nearer end
                out: hash(v.key, 7) < 0.5 ? 1 : -1,
                stay: calling === "both" ? 70 : calling ? 28 : 150 + 210 * hash(v.key, 8),
                row: (manifest.darkness ?? 0) > 0.5 ? 10 : 6  // the black cat after dark, the calico by day
            };
        }
        const s = sit, ground = info.path - 1, rail = info.rail;
        const inRow = s.row + (s.dir < 0 ? 1 : 0), outRow = s.row + (s.out < 0 ? 1 : 0);
        const from = s.dir > 0 ? -14 : panoWidth + 14, takeoff = s.spot - 12 * s.dir;
        const arc = (u, a, b) => a + (b - a) * u - 5 * Math.sin(Math.PI * u);
        let t = v.t;

        const arrive = Math.abs(takeoff - from) / trot;
        if (t < arrive) {
            const d = Math.floor(t * trot);
            cat = cell(from + d * s.dir, ground, d % 8, inRow);
            return;
        }
        t -= arrive;
        if (t < 0.8) {  // sizing up the jump
            cat = cell(takeoff, ground, 8, inRow);
            return;
        }
        t -= 0.8;
        if (t < 0.45) {
            const u = t / 0.45;
            cat = cell(takeoff + 12 * s.dir * u, arc(Math.sin(u * Math.PI / 2), ground, rail), 9, inRow);
            return;
        }
        t -= 0.45;
        if (t < 0.4) {
            cat = cell(s.spot, rail, 8, inRow);
            return;
        }
        t -= 0.4;
        if (t < s.stay) {
            // the tail swings, rests, swings again; an ear flicks; the head follows the girl
            const tail = t % 11 > 3 ? Math.round(2 * Math.sin(t * 1.5)) : 0;
            const e = t % 5.3, ear = e < 0.15 || (e > 0.3 && e < 0.42) ? 1 : 0;
            let head = t % 23 > 19 ? 1 : (t % 31 > 27 ? -1 : 0);
            if (walk) {
                const gx = girl.x + info.anchor[0] - s.spot;
                head = Math.abs(gx) > 130 ? 0 : (gx > 18 ? 1 : (gx < -18 ? -1 : 0));
            }
            cat = cell(s.spot, rail, (head + 1) * 5 + tail + 2, s.row + 2 + ear);
            return;
        }
        t -= s.stay;
        if (t < 0.6) {
            cat = cell(s.spot, rail, 8, outRow);
            return;
        }
        t -= 0.6;
        if (t < 0.4) {
            const u = t / 0.4;
            cat = cell(s.spot + 12 * s.out * u, arc(u * u, rail, ground), 10, outRow);
            return;
        }
        t -= 0.4;
        if (t < 0.25) {
            cat = cell(s.spot + 12 * s.out, ground, 8, outRow);
            return;
        }
        t -= 0.25;
        const d = Math.floor(t * trot), x = s.spot + (12 + d) * s.out;
        if (x < -14 || x > panoWidth + 14) {
            s.gone = true;
            cat = nobody;
            return;
        }
        cat = cell(x, ground, d % 8, outRow);
    }
}
