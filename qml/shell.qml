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
        // whole ticks, so that what falls a pixel per tick never skips or repeats one; back to
        // the wall clock when more than a tick away from it
        onTriggered: {
            const wall = Date.now() / 1000, next = root.now + 1 / root.fps;
            root.now = Math.abs(wall - next) < 1 / root.fps ? next : Math.round(wall * root.fps) / root.fps;
        }
    }

    Visitors {
        id: passersBy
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

                Scene {
                    anchors.fill: parent
                    manifest: root.manifest
                    layers: win.front
                    visitors: passersBy
                    now: root.now
                    from: win.mon[0]
                    covered: win.covered
                }
            }
        }
    }
}
