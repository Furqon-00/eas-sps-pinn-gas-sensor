import QtQuick

Item {
    id: root
    property string title: ""
    property string xLabel: ""
    property string yLabel: ""
    property string legend1: ""
    property string legend2: ""
    property string legend3: ""
    property color color1: "#64748b"
    property color color2: "#1d4ed8"
    property color color3: "#ea580c"
    property var xs: []
    property var ys1: []
    property var ys2: []
    property var ys3: []
    property var multiYs: []
    property var multiLabels: []
    property var markerXs: []
    property var markerYs: []
    property color markerColor: "#dc2626"
    property string markerLegend: ""
    property real refLineY: NaN
    property string refLineLabel: ""
    property real refLineX: NaN
    property string refLineXLabel: ""
    property var xLabelsCustom: []
    property bool yLog: false

    readonly property var palette: [
        "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4f46e5"
    ]

    onXsChanged: canvas.requestPaint()
    onYs1Changed: canvas.requestPaint()
    onYs2Changed: canvas.requestPaint()
    onYs3Changed: canvas.requestPaint()
    onMultiYsChanged: canvas.requestPaint()
    onMarkerXsChanged: canvas.requestPaint()
    onMarkerYsChanged: canvas.requestPaint()
    onRefLineYChanged: canvas.requestPaint()
    onRefLineXChanged: canvas.requestPaint()
    onXLabelsCustomChanged: canvas.requestPaint()
    onYLogChanged: canvas.requestPaint()
    onTitleChanged: canvas.requestPaint()
    onWidthChanged: canvas.requestPaint()
    onHeightChanged: canvas.requestPaint()

    Rectangle {
        anchors.fill: parent
        color: "#ffffff"
        border.color: "#cbd5e1"
        border.width: 1
        radius: 6
    }

    Canvas {
        id: canvas
        anchors.fill: parent
        anchors.margins: 4

        onPaint: {
            var ctx = getContext("2d");
            var W = width;
            var H = height;
            ctx.clearRect(0, 0, W, H);
            if (W < 40 || H < 40) return;

            var padL = 62, padR = 16, padT = 28, padB = 36;
            var plotW = Math.max(10, W - padL - padR);
            var plotH = Math.max(10, H - padT - padB);

            ctx.fillStyle = "#0f172a";
            ctx.font = "bold 12px sans-serif";
            ctx.textAlign = "left";
            ctx.fillText(root.title, padL, 17);

            var xArr = root.xs || [];
            var y1 = root.ys1 || [];
            var y2 = root.ys2 || [];
            var y3 = root.ys3 || [];
            var mYs = root.multiYs || [];
            var mxs = root.markerXs || [];
            var mys = root.markerYs || [];

            if (xArr.length < 2 && mxs.length < 1) {
                ctx.fillStyle = "#64748b";
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.fillText("Tidak ada data", padL + plotW / 2, padT + plotH / 2);
                return;
            }

            function txY(v) {
                if (!root.yLog) return v;
                return (v > 0) ? Math.log(v) / Math.LN10 : NaN;
            }

            var xMin = Infinity, xMax = -Infinity;
            for (var xi = 0; xi < xArr.length; xi++) {
                if (isFinite(xArr[xi])) {
                    if (xArr[xi] < xMin) xMin = xArr[xi];
                    if (xArr[xi] > xMax) xMax = xArr[xi];
                }
            }
            for (var mxi = 0; mxi < mxs.length; mxi++) {
                if (isFinite(mxs[mxi])) {
                    if (mxs[mxi] < xMin) xMin = mxs[mxi];
                    if (mxs[mxi] > xMax) xMax = mxs[mxi];
                }
            }
            if (!isFinite(xMin) || !isFinite(xMax)) { xMin = 0; xMax = 1; }
            if (xMax <= xMin) xMax = xMin + 1;

            var yMin = Infinity, yMax = -Infinity;
            function scan(arr) {
                for (var i = 0; i < arr.length; i++) {
                    var v = txY(arr[i]);
                    if (isFinite(v)) {
                        if (v < yMin) yMin = v;
                        if (v > yMax) yMax = v;
                    }
                }
            }
            scan(y1);
            scan(y2);
            scan(y3);
            scan(mys);
            for (var s = 0; s < mYs.length; s++) scan(mYs[s] || []);
            if (isFinite(root.refLineY)) {
                var rv = txY(root.refLineY);
                if (isFinite(rv)) {
                    if (rv < yMin) yMin = rv;
                    if (rv > yMax) yMax = rv;
                }
            }
            if (!isFinite(yMin) || !isFinite(yMax)) { yMin = -1; yMax = 1; }
            if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
            var yPad = 0.10 * (yMax - yMin);
            yMin -= yPad;
            yMax += yPad;

            function mapX(v) { return padL + ((v - xMin) / (xMax - xMin)) * plotW; }
            function mapY(v) { return padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH; }

            ctx.strokeStyle = "#e2e8f0";
            ctx.lineWidth = 1;
            ctx.fillStyle = "#475569";
            ctx.font = "10px sans-serif";

            var ticks = 5;
            for (var t = 0; t <= ticks; t++) {
                var frac = t / ticks;
                var gy = padT + plotH * (1 - frac);
                ctx.beginPath();
                ctx.moveTo(padL, gy);
                ctx.lineTo(padL + plotW, gy);
                ctx.stroke();

                var yv = yMin + frac * (yMax - yMin);
                ctx.textAlign = "right";
                var yTxt = root.yLog ? ("1e" + yv.toFixed(1)) : yv.toFixed(Math.abs(yv) >= 100 ? 0 : (Math.abs(yv) >= 1 ? 2 : 4));
                ctx.fillText(yTxt, padL - 6, gy + 3);
            }

            if (root.xLabelsCustom && root.xLabelsCustom.length > 0 && xArr.length === root.xLabelsCustom.length) {
                for (var ci = 0; ci < xArr.length; ci++) {
                    var cx = mapX(xArr[ci]);
                    ctx.beginPath();
                    ctx.moveTo(cx, padT);
                    ctx.lineTo(cx, padT + plotH);
                    ctx.stroke();
                    ctx.textAlign = "center";
                    ctx.fillText(root.xLabelsCustom[ci], cx, padT + plotH + 14);
                }
            } else {
                for (var xt = 0; xt <= ticks; xt++) {
                    var xfrac = xt / ticks;
                    var gx = padL + plotW * xfrac;
                    ctx.beginPath();
                    ctx.moveTo(gx, padT);
                    ctx.lineTo(gx, padT + plotH);
                    ctx.stroke();

                    var xv = xMin + xfrac * (xMax - xMin);
                    ctx.textAlign = "center";
                    var xDec = (Math.abs(xMax - xMin) < 0.2) ? 3 : (Math.abs(xMax - xMin) < 5 ? 2 : (Math.abs(xMax) < 20 ? 1 : 0));
                    ctx.fillText(xv.toFixed(xDec), gx, padT + plotH + 14);
                }
            }

            ctx.strokeStyle = "#94a3b8";
            ctx.strokeRect(padL, padT, plotW, plotH);

            ctx.fillStyle = "#334155";
            ctx.font = "11px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(root.xLabel, padL + plotW / 2, H - 4);

            ctx.save();
            ctx.translate(13, padT + plotH / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(root.yLabel, 0, 0);
            ctx.restore();

            function drawSeries(arr, col, lw) {
                var m = Math.min(xArr.length, arr.length);
                if (m < 2) return;
                var step = Math.max(1, Math.floor(m / 1800));
                ctx.strokeStyle = col;
                ctx.lineWidth = lw;
                ctx.beginPath();
                var started = false;
                for (var i = 0; i < m; i += step) {
                    var v = txY(arr[i]);
                    if (!isFinite(v)) { started = false; continue; }
                    var px = mapX(xArr[i]);
                    var py = mapY(v);
                    if (!started) { ctx.moveTo(px, py); started = true; }
                    else { ctx.lineTo(px, py); }
                }
                if (m - 1 > 0 && ((m - 1) % step) !== 0) {
                    var vlast = txY(arr[m - 1]);
                    if (isFinite(vlast)) {
                        ctx.lineTo(mapX(xArr[m - 1]), mapY(vlast));
                    }
                }
                ctx.stroke();
            }

            ctx.save();
            ctx.beginPath();
            ctx.rect(padL, padT, plotW, plotH);
            ctx.clip();

            for (var c = 0; c < mYs.length; c++) {
                drawSeries(mYs[c] || [], root.palette[c % root.palette.length], 1.8);
            }
            drawSeries(y1, root.color1, 1.4);
            drawSeries(y3, root.color3, 1.5);
            drawSeries(y2, root.color2, 1.8);

            if (isFinite(root.refLineY)) {
                var rvy = txY(root.refLineY);
                if (isFinite(rvy)) {
                    var pyRef = mapY(rvy);
                    ctx.save();
                    ctx.strokeStyle = "#dc2626";
                    ctx.lineWidth = 1.3;
                    ctx.setLineDash([5, 4]);
                    ctx.beginPath();
                    ctx.moveTo(padL, pyRef);
                    ctx.lineTo(padL + plotW, pyRef);
                    ctx.stroke();
                    ctx.restore();
                }
            }

            if (isFinite(root.refLineX)) {
                var pxRef = mapX(root.refLineX);
                ctx.save();
                ctx.strokeStyle = "#0f172a";
                ctx.lineWidth = 1.2;
                ctx.setLineDash([4, 4]);
                ctx.beginPath();
                ctx.moveTo(pxRef, padT);
                ctx.lineTo(pxRef, padT + plotH);
                ctx.stroke();
                ctx.restore();
            }

            var nm = Math.min(mxs.length, mys.length);
            if (nm > 0) {
                ctx.strokeStyle = root.markerColor;
                ctx.fillStyle = "#ffffff";
                ctx.lineWidth = 1.8;
                for (var mi = 0; mi < nm; mi++) {
                    var mv = txY(mys[mi]);
                    if (!isFinite(mv)) continue;
                    var mx = mapX(mxs[mi]);
                    var my = mapY(mv);
                    ctx.beginPath();
                    ctx.arc(mx, my, 4.2, 0, 2 * Math.PI);
                    ctx.fill();
                    ctx.stroke();
                }
            }
            ctx.restore();

            // Legend
            var lx = padL + plotW - 8;
            var ly = padT + 15;
            ctx.font = "11px sans-serif";
            ctx.textAlign = "right";
            if (mYs.length > 0 && root.multiLabels && root.multiLabels.length > 0) {
                if (root.refLineLabel !== "" && isFinite(root.refLineY)) {
                    var rlm = "-- " + root.refLineLabel;
                    ctx.fillStyle = "#dc2626";
                    ctx.fillText(rlm, lx, ly);
                    lx -= ctx.measureText(rlm).width + 10;
                }
                for (var ml = Math.min(mYs.length, root.multiLabels.length) - 1; ml >= 0; ml--) {
                    var lbl = "— " + root.multiLabels[ml];
                    ctx.fillStyle = root.palette[ml % root.palette.length];
                    ctx.fillText(lbl, lx, ly);
                    lx -= ctx.measureText(lbl).width + 10;
                }
            } else {
                if (root.markerLegend !== "" && nm > 0) {
                    var mkl = "o " + root.markerLegend;
                    ctx.fillStyle = root.markerColor;
                    ctx.fillText(mkl, lx, ly);
                    lx -= ctx.measureText(mkl).width + 10;
                }
                if (root.refLineLabel !== "" && isFinite(root.refLineY)) {
                    var rl = "-- " + root.refLineLabel;
                    ctx.fillStyle = "#dc2626";
                    ctx.fillText(rl, lx, ly);
                    lx -= ctx.measureText(rl).width + 10;
                }
                if (root.legend3 !== "" && y3.length > 0) {
                    var l3 = "— " + root.legend3;
                    ctx.fillStyle = root.color3;
                    ctx.fillText(l3, lx, ly);
                    lx -= ctx.measureText(l3).width + 10;
                }
                if (root.legend2 !== "" && y2.length > 0) {
                    var l2 = "— " + root.legend2;
                    ctx.fillStyle = root.color2;
                    ctx.fillText(l2, lx, ly);
                    lx -= ctx.measureText(l2).width + 10;
                }
                if (root.legend1 !== "" && y1.length > 0) {
                    ctx.fillStyle = root.color1;
                    ctx.fillText("— " + root.legend1, lx, ly);
                }
            }
        }
    }
}
