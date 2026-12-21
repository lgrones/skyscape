import QtQuick

// Plays the scenes of a job file off-screen and saves every frame, for `skyscape gif`
// (skyscape/showcase.py). Time is counted in frames, not read from the clock, so the same
// job always gives the same pictures.
Window {
    id: win

    property var job: null
    property int index: 0
    property int frame: 0
    readonly property var current: job?.scenes[index] ?? null

    width: 960
    height: 180
    visible: true

    Component.onCompleted: {
        const xhr = new XMLHttpRequest();
        xhr.open("GET", "file://" + Qt.application.arguments.slice(-1)[0], false);
        xhr.send();
        job = JSON.parse(xhr.responseText);
    }

    Visitors {
        id: passersBy
        manifest: win.current?.manifest ?? null
        now: view.now
    }

    LayerSet {
        id: images
        dir: win.current?.manifest.dir ?? ""
        onReadyChanged: if (ready) settle.start()
    }

    Scene {
        id: view
        width: win.width
        height: win.height
        manifest: win.current?.manifest ?? null
        layers: images
        visitors: passersBy
        now: (win.current?.start ?? 0) + win.frame / (win.job?.fps ?? 10)
    }

    // the textures reach the graphics card a moment after the images are loaded
    Timer {
        id: settle
        interval: 200
        onTriggered: win.shoot()
    }

    function shoot() {
        view.grabToImage(shot => {
            shot.saveToFile(`${job.out}/${String(win.index).padStart(2, "0")}-${String(frame).padStart(3, "0")}.png`);
            if (frame + 1 < job.frames) {
                frame += 1;
                shoot();
            } else if (win.index + 1 < job.scenes.length) {
                frame = 0;
                win.index += 1;
            } else {
                Qt.quit();
            }
        });
    }
}
