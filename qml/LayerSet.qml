import QtQuick

// One rendered moment's textures. Loads in the background; `ready` once all are in.
Item {
    id: set

    property string dir: ""
    readonly property bool ready: dir !== "" && [base, clouds, leaves, fx, alt, train].every(i => i.status === Image.Ready)
        && (figures.status === Image.Ready || figures.status === Image.Error)  // a render without passers-by has none
        && (lamps.status === Image.Ready || lamps.status === Image.Error)  // nor street lamps

    property alias base: base
    property alias clouds: clouds
    property alias leaves: leaves
    property alias fx: fx
    property alias alt: alt
    property alias train: train
    property alias figures: figures
    property alias lamps: lamps

    component Layer: Image {
        visible: false
        smooth: false
        mipmap: false
        cache: false
        asynchronous: true
    }

    Layer { id: base; source: set.dir ? `file://${set.dir}/base.png` : "" }
    Layer { id: clouds; source: set.dir ? `file://${set.dir}/clouds.png` : "" }
    Layer { id: leaves; source: set.dir ? `file://${set.dir}/leaves.png` : "" }
    Layer { id: fx; source: set.dir ? `file://${set.dir}/fx.png` : "" }
    Layer { id: alt; source: set.dir ? `file://${set.dir}/alt.png` : "" }
    Layer { id: train; source: set.dir ? `file://${set.dir}/train.png` : "" }
    Layer { id: figures; source: set.dir ? `file://${set.dir}/figures.png` : "" }
    Layer { id: lamps; source: set.dir ? `file://${set.dir}/lamps.png` : "" }
}
