import QtQuick

// The animated scene: skyscape.frag fed with one rendered moment. Used by the live wallpaper
// (shell.qml) and by the GIF of the README (Showcase.qml), so both always show the same.
ShaderEffect {
    id: scene

    required property var manifest
    required property LayerSet layers
    required property Visitors visitors
    required property real now
    property real from: 0  // where in the panorama this view starts
    property bool covered: false  // hidden behind a fullscreen window: stand still

    visible: layers.ready

    property var base: layers.base
    property var clouds: layers.clouds
    property var leaves: layers.leaves
    property var fx: layers.fx
    property var alt: layers.alt

    readonly property real paused: covered ? 1 : 0
    property real frozen: now
    property real clock: covered ? frozen : now
    onPausedChanged: frozen = now

    property real time: clock % 3600
    property real elapsed: clock - (manifest?.rendered_at ?? clock)
    property point artSize: Qt.point(width, height)
    property point panoSize: Qt.point(manifest?.width ?? 320, manifest?.height ?? 180)
    property real offsetX: from
    property real cloudWidth: manifest?.cloud_width ?? 480
    property real cloudMargin: manifest?.cloud_margin ?? 80
    property real cloudSpeed: manifest?.cloud_speed ?? 0
    property real wind: manifest?.wind ?? 0
    property real rain: manifest?.rain ?? 0
    property real snow: manifest?.snow ?? 0
    property real storm: manifest?.storm ? 1 : 0
    property real slant: manifest?.slant ?? 1
    property real darkness: manifest?.darkness ?? 0
    property var train: layers.train
    property point trainSize: Qt.point(manifest?.train_width ?? 1, manifest?.train_height ?? 1)
    property real trainY: manifest?.train_y ?? -100
    property real trainOn: manifest?.train_on ? 1 : 0
    property real trainPeriod: manifest?.train_period ?? 240
    property real trainSpeed: manifest?.train_speed ?? 24
    property real month: manifest?.month ?? 0
    property real cloudiness: manifest?.cloudiness ?? 0
    property real pathY: manifest?.path_y ?? 172
    property point chimney: Qt.point(manifest?.chimney?.[0] ?? -1, manifest?.chimney?.[1] ?? -1)
    property real hour: manifest?.hour ?? 12
    property real temperature: manifest?.temperature ?? 10
    property real horizonY: manifest?.horizon ?? 108
    property real fireworks: manifest?.fireworks ? 1 : 0
    property real meteors: manifest?.meteors ?? 1
    property vector4d koiA: Qt.vector4d(manifest?.koinobori?.[0] ?? -1, manifest?.koinobori?.[1] ?? -1,
                                        manifest?.koinobori?.[2] ?? -1, manifest?.koinobori?.[3] ?? -1)
    property point koiB: Qt.point(manifest?.koinobori?.[4] ?? -1, manifest?.koinobori?.[5] ?? -1)
    readonly property var issP: manifest?.iss ?? []
    property vector4d issA: issP.length === 8 ? Qt.vector4d(issP[0], issP[1], issP[2], issP[3]) : Qt.vector4d(0, -1, 0, 0)
    property vector4d issB: issP.length === 8 ? Qt.vector4d(issP[4], issP[5], issP[6], issP[7]) : Qt.vector4d(0, 0, 0, 0)
    property var figures: layers.figures
    property var lamps: layers.lamps
    property real lampsFrom: manifest?.lamps_from ?? -1000
    property real lampsX: manifest?.lamps_x ?? 0
    property point schoolClock: Qt.point(manifest?.clock?.[0] ?? -1000, manifest?.clock?.[1] ?? -1000)
    property point sheetSize: Qt.point(manifest?.sheet_width ?? 1, manifest?.sheet_height ?? 1)
    property point cellSize: Qt.point(manifest?.figures?.cell?.[0] ?? 1, manifest?.figures?.cell?.[1] ?? 1)
    property vector4d girl: visitors.girl
    property vector4d fox: visitors.fox
    property vector4d cat: visitors.cat
    property point lantern: visitors.lantern
    property vector4d fires: visitors.fires
    property vector4d trunks: {
        const t = (manifest?.trunks ?? []).concat([-1000, -1000, -1000, -1000]);
        return Qt.vector4d(t[0], t[1], t[2], t[3]);
    }

    // Qt caches the compiled shader by URL for as long as the process lives, also
    // across config reloads: raise v with every recompile, or the old one stays
    fragmentShader: Qt.resolvedUrl("skyscape.frag.qsb?v=9")
}
