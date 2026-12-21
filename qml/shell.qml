// skyscape live wallpaper: animates the layers `skyscape` renders (clouds, swaying
// pine, city lights, rain, snow, lightning) on the layer just above caelestia's
// static wallpaper. Run with `qs -p <this folder>`; the skyscape daemon does that.

import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland
import Quickshell.Hyprland

ShellRoot {
    id: root

    property var manifest: null
    readonly property string manifestPath: Quickshell.env("HOME") + "/.local/state/skyscape/live/current.json"
    readonly property int fps: 20
    property real now: Date.now() / 1000

    FileView {
        path: root.manifestPath
        watchChanges: true
        printErrors: false
        onFileChanged: reload()
        onLoaded: {
            try {
                root.manifest = JSON.parse(text());
            } catch (e) {
                console.warn("skyscape: bad manifest", e);
            }
        }
        onLoadFailed: root.manifest = null
    }

    Timer {
        interval: 1000 / root.fps
        running: true
        repeat: true
        onTriggered: root.now = Date.now() / 1000
    }

    Visitors {
        id: visitors
        manifest: root.manifest
        now: root.now
    }

    Variants {
        model: Quickshell.screens.filter(s => root.manifest?.monitors?.[s.name] !== undefined)

        PanelWindow {
            id: win

            required property ShellScreen modelData
            readonly property var mon: root.manifest?.monitors?.[modelData.name] ?? [0, 320]
            readonly property HyprlandMonitor hmon: Hyprland.monitorFor(modelData)
            readonly property bool covered: (hmon?.activeWorkspace?.hasFullscreen ?? false)

            screen: modelData
            WlrLayershell.layer: WlrLayer.Bottom
            WlrLayershell.namespace: "skyscape"
            WlrLayershell.exclusionMode: ExclusionMode.Ignore
            anchors.top: true
            anchors.bottom: true
            anchors.left: true
            anchors.right: true
            color: "black"
            mask: Region {}
            visible: front.ready || back.ready

            // double buffer: the next moment loads in the hidden set, then takes over
            property bool useA: true
            readonly property LayerSet front: useA ? setA : setB
            readonly property LayerSet back: useA ? setB : setA
            readonly property string wanted: root.manifest?.dir ?? ""
            readonly property var shown: ({})

            onWantedChanged: {
                if (!wanted || wanted === front.dir)
                    return;
                if (!front.dir)
                    front.dir = wanted;
                else
                    back.dir = wanted;
            }

            LayerSet {
                id: setA
                onReadyChanged: if (ready && !win.useA && dir === win.wanted) win.useA = true
            }
            LayerSet {
                id: setB
                onReadyChanged: if (ready && win.useA && dir === win.wanted) win.useA = false
            }

            Item {
                id: art

                width: win.mon[1]
                height: root.manifest?.height ?? 180
                scale: win.width / width
                transformOrigin: Item.TopLeft
                layer.enabled: true
                layer.smooth: false

                ShaderEffect {
                    anchors.fill: parent
                    visible: win.front.ready

                    property var base: win.front.base
                    property var clouds: win.front.clouds
                    property var leaves: win.front.leaves
                    property var fx: win.front.fx
                    property var alt: win.front.alt

                    readonly property real paused: win.covered ? 1 : 0
                    property real frozen: root.now
                    property real clock: win.covered ? frozen : root.now
                    onPausedChanged: frozen = root.now

                    property real time: clock % 3600
                    property real elapsed: clock - (root.manifest?.rendered_at ?? clock)
                    property point artSize: Qt.point(art.width, art.height)
                    property point panoSize: Qt.point(root.manifest?.width ?? 320, root.manifest?.height ?? 180)
                    property real offsetX: win.mon[0]
                    property real cloudWidth: root.manifest?.cloud_width ?? 480
                    property real cloudMargin: root.manifest?.cloud_margin ?? 80
                    property real cloudSpeed: root.manifest?.cloud_speed ?? 0
                    property real wind: root.manifest?.wind ?? 0
                    property real rain: root.manifest?.rain ?? 0
                    property real snow: root.manifest?.snow ?? 0
                    property real storm: root.manifest?.storm ? 1 : 0
                    property real slant: root.manifest?.slant ?? 1
                    property real darkness: root.manifest?.darkness ?? 0
                    property var train: win.front.train
                    property point trainSize: Qt.point(root.manifest?.train_width ?? 1, root.manifest?.train_height ?? 1)
                    property real trainY: root.manifest?.train_y ?? -100
                    property real trainOn: root.manifest?.train_on ? 1 : 0
                    property real trainPeriod: root.manifest?.train_period ?? 240
                    property real trainSpeed: root.manifest?.train_speed ?? 24
                    property real month: root.manifest?.month ?? 0
                    property real cloudiness: root.manifest?.cloudiness ?? 0
                    property real pathY: root.manifest?.path_y ?? 172
                    property point chimney: Qt.point(root.manifest?.chimney?.[0] ?? -1, root.manifest?.chimney?.[1] ?? -1)
                    property real hour: root.manifest?.hour ?? 12
                    property real temperature: root.manifest?.temperature ?? 10
                    property real horizonY: root.manifest?.horizon ?? 108
                    property real fireworks: root.manifest?.fireworks ? 1 : 0
                    property real meteors: root.manifest?.meteors ?? 1
                    property vector4d koiA: Qt.vector4d(root.manifest?.koinobori?.[0] ?? -1, root.manifest?.koinobori?.[1] ?? -1,
                                                        root.manifest?.koinobori?.[2] ?? -1, root.manifest?.koinobori?.[3] ?? -1)
                    property point koiB: Qt.point(root.manifest?.koinobori?.[4] ?? -1, root.manifest?.koinobori?.[5] ?? -1)
                    readonly property var issP: root.manifest?.iss ?? []
                    property vector4d issA: issP.length === 8 ? Qt.vector4d(issP[0], issP[1], issP[2], issP[3]) : Qt.vector4d(0, -1, 0, 0)
                    property vector4d issB: issP.length === 8 ? Qt.vector4d(issP[4], issP[5], issP[6], issP[7]) : Qt.vector4d(0, 0, 0, 0)
                    property var figures: win.front.figures
                    property point sheetSize: Qt.point(root.manifest?.sheet_width ?? 1, root.manifest?.sheet_height ?? 1)
                    property point cellSize: Qt.point(root.manifest?.figures?.cell?.[0] ?? 1, root.manifest?.figures?.cell?.[1] ?? 1)
                    property vector4d girl: visitors.girl
                    property vector4d fox: visitors.fox
                    property vector4d cat: visitors.cat
                    property point lantern: visitors.lantern
                    property vector4d fires: visitors.fires
                    property vector4d trunks: {
                        const t = (root.manifest?.trunks ?? []).concat([-1000, -1000, -1000, -1000]);
                        return Qt.vector4d(t[0], t[1], t[2], t[3]);
                    }

                    // Qt caches the compiled shader by URL for as long as the process lives, also
                    // across config reloads: raise v with every recompile, or the old one stays
                    fragmentShader: Qt.resolvedUrl("skyscape.frag.qsb?v=2")
                }
            }
        }
    }
}
