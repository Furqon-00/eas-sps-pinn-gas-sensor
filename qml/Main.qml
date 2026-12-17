import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import com.its.easpinn 1.0

ApplicationWindow {
    id: win
    visible: true
    width: 1380
    height: 880
    title: "EAS SPS — PINN Signal Lab (UCI 322 · 308 · 270)"
    color: "#f1f5f9"

    PinnBackend {
        id: backend
        Component.onCompleted: {
            tabBar.currentIndex = backend.initialTab;
        }
    }

    readonly property var part1Figures: [
        { label: "PSD Welch 100 Hz (UCI 322)", key: "part1_psd_100hz" },
        { label: "Respons FIR Anti-Aliasing", key: "part1_fir_antialiasing" },
        { label: "Respons Tangga Orde-1 + Tunda", key: "part1_step_response" },
        { label: "Spektrum & Alf/Ahf UCI 308", key: "part1_uci308_spectrum" },
        { label: "Ikhtisar UCI 322 (Warmup & Jitter)", key: "part1_uci322_overview" },
        { label: "Turunan Savitzky-Golay vs Beda Hingga", key: "part1_savgol_derivative" }
    ]

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // Header
        Rectangle {
            Layout.fillWidth: true
            height: 46
            radius: 6
            color: "#1e3a8a"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 12
                spacing: 12

                Label {
                    text: "EAS SPS — Physics-Informed Neural Network Signal Lab"
                    color: "#ffffff"
                    font.bold: true
                    font.pixelSize: 15
                }

                Item { Layout.fillWidth: true }

                Rectangle {
                    color: "#1e40af"
                    border.color: "#60a5fa"
                    radius: 4
                    implicitWidth: statusLbl.implicitWidth + 18
                    implicitHeight: 28
                    Label {
                        id: statusLbl
                        anchors.centerIn: parent
                        text: backend.statusText
                        color: "#e0f2fe"
                        font.pixelSize: 12
                    }
                }

                Button {
                    text: "Buka results/"
                    onClicked: backend.openResultsFolder()
                }
            }
        }

        // Tab Bar
        TabBar {
            id: tabBar
            Layout.fillWidth: true
            TabButton { text: "1. Dataset & DSP (Bagian 1)" }
            TabButton { text: "2. P1 Identifikasi Sistem (Bagian 2)" }
            TabButton { text: "3. P2 Masalah Balik (Bagian 3)" }
            TabButton { text: "4. P3 PINN Autograd (Bagian 4)" }
            TabButton { text: "5. Bonus Drift UCI 270 & Uji" }
        }

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: tabBar.currentIndex

            // ============================================================
            // TAB 0: Bagian 1 — Dataset & Prapemrosesan DSP
            // ============================================================
            ColumnLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    height: 50
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    radius: 6
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 8
                        Label { text: "Campuran:" }
                        ComboBox {
                            id: p1MixBox
                            model: backend.part1Mixtures
                            implicitWidth: 110
                            onCurrentTextChanged: backend.updatePart1(currentText, p1ChSpin.value, p1StartSpin.value, p1SgSpin.value)
                        }
                        Label { text: "Kanal:" }
                        SpinBox {
                            id: p1ChSpin
                            from: 1; to: 16; value: 1
                            implicitWidth: 96
                            onValueChanged: backend.updatePart1(p1MixBox.currentText, value, p1StartSpin.value, p1SgSpin.value)
                        }
                        Label { text: "t_awal (s):" }
                        SpinBox {
                            id: p1StartSpin
                            from: 1200; to: 38000; stepSize: 500; value: 14000
                            implicitWidth: 112
                            onValueChanged: backend.updatePart1(p1MixBox.currentText, p1ChSpin.value, value, p1SgSpin.value)
                        }
                        Label { text: "SavGol W:" }
                        SpinBox {
                            id: p1SgSpin
                            from: 5; to: 41; stepSize: 2; value: 21
                            implicitWidth: 96
                            onValueChanged: backend.updatePart1(p1MixBox.currentText, p1ChSpin.value, p1StartSpin.value, value)
                        }
                        Label { text: "Figur:" }
                        ComboBox {
                            id: p1FigBox
                            Layout.fillWidth: true
                            model: part1Figures.map(function(e) { return e.label; })
                            onCurrentIndexChanged: {
                                if (currentIndex >= 0) backend.selectPart1Figure(part1Figures[currentIndex].key);
                            }
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 62
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.p1CondTitle
                            xLabel: "Waktu (s)"
                            yLabel: "Konduktansi / Set point"
                            xs: backend.p1Xs
                            ys1: backend.p1Gas1
                            ys2: backend.p1Cond
                            ys3: backend.p1Gas2
                            legend1: backend.p1Gas1Label
                            legend2: "Konduktansi S (1 Hz)"
                            legend3: "C2H4 (skala)"
                            color1: "#94a3b8"
                            color2: "#1d4ed8"
                            color3: "#16a34a"
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.p1DerTitle
                            xLabel: "Waktu (s)"
                            yLabel: "d(ln G)/dt (1/s)"
                            xs: backend.p1Xs
                            ys1: backend.p1Fd
                            ys2: backend.p1Sg
                            legend1: "Beda hingga"
                            legend2: "Savitzky-Golay"
                            color1: "#cbd5e1"
                            color2: "#dc2626"
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 38
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 60
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            Image {
                                anchors.fill: parent
                                anchors.margins: 6
                                source: backend.p1FigUrl
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 40
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    text: backend.p1Summary
                                    readOnly: true
                                    wrapMode: TextEdit.Wrap
                                    font.family: "Consolas"
                                    font.pixelSize: 11
                                    background: null
                                }
                            }
                        }
                    }
                }
            }

            // ============================================================
            // TAB 1: Bagian 2 — P1 Identifikasi Sistem
            // ============================================================
            ColumnLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    height: 50
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    radius: 6
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 12
                        Label { text: "Sensor Valid:" }
                        ComboBox {
                            id: p2ChBox
                            model: backend.validChannels
                            implicitWidth: 100
                            onCurrentIndexChanged: if (currentIndex >= 0) backend.updatePart2(currentIndex, p2StartSpin.value, p2ChambChk.checked, p2TdSpin.value)
                        }
                        Label { text: "Potongan Uji t_awal (s):" }
                        SpinBox {
                            id: p2StartSpin
                            from: 24000; to: 40500; stepSize: 500; value: 25000
                            onValueChanged: backend.updatePart2(p2ChBox.currentIndex, value, p2ChambChk.checked, p2TdSpin.value)
                        }
                        CheckBox {
                            id: p2ChambChk
                            text: "Pakai Chamber (tau_c = 12 s)"
                            checked: true
                            onCheckedChanged: backend.updatePart2(p2ChBox.currentIndex, p2StartSpin.value, checked, p2TdSpin.value)
                        }
                        Label { text: "Tunda t_d (s):" }
                        SpinBox {
                            id: p2TdSpin
                            from: 0; to: 20; stepSize: 1; value: 0
                            onValueChanged: backend.updatePart2(p2ChBox.currentIndex, p2StartSpin.value, p2ChambChk.checked, value)
                        }
                        Item { Layout.fillWidth: true }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 62
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 62
                            title: backend.p2Title
                            xLabel: "Waktu uji (s)"
                            yLabel: "ln(G)"
                            xs: backend.p2Xs
                            ys1: backend.p2Meas
                            ys2: backend.p2Sim
                            legend1: "Terukur ln(G)"
                            legend2: "Simulasi P1 (ODE)"
                            color1: "#0f172a"
                            color2: "#dc2626"
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 38
                            title: "Masukan Konsentrasi Gas pada Jendela 1000 s"
                            xLabel: "Waktu uji (s)"
                            yLabel: "Konsentrasi (ppm)"
                            xs: backend.p2Xs
                            ys2: backend.p2Co
                            ys3: backend.p2Eth
                            legend2: "CO (ppm)"
                            legend3: "C2H4 x25 (ppm)"
                            color2: "#2563eb"
                            color3: "#16a34a"
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 38
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 52
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    text: backend.p2Summary + "\n\n" + backend.p2AblationText
                                    readOnly: true
                                    wrapMode: TextEdit.Wrap
                                    font.family: "Consolas"
                                    font.pixelSize: 11
                                    background: null
                                }
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 48
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            Image {
                                anchors.fill: parent
                                anchors.margins: 6
                                source: backend.p2FigUrl
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                            }
                        }
                    }
                }
            }

            // ============================================================
            // TAB 2: Bagian 3 — P2 Masalah Balik
            // ============================================================
            ColumnLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    height: 50
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    radius: 6
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 12
                        Label { text: "Fraksi Label:" }
                        ComboBox {
                            id: p3FracBox
                            model: backend.part3Fracs
                            implicitWidth: 100
                            onCurrentTextChanged: backend.updatePart3(currentText, p3LamBox.currentText)
                        }
                        Label { text: "Bobot Fisika lambda:" }
                        ComboBox {
                            id: p3LamBox
                            model: backend.part3Lambdas
                            implicitWidth: 110
                            onCurrentTextChanged: backend.updatePart3(p3FracBox.currentText, currentText)
                        }
                        Label { text: "Figur Laporan:" }
                        ComboBox {
                            id: p3FigBox
                            model: ["Heatmap RMSE (Grid 3x5)", "Estimasi vs Sebenarnya (1200 s)"]
                            implicitWidth: 260
                            onCurrentIndexChanged: backend.selectPart3Figure(currentIndex)
                        }
                        Item { Layout.fillWidth: true }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 55
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: "Uji CO: RMSE (ppm) terhadap Bobot Fisika lambda"
                            xLabel: "lambda (skala indeks)"
                            yLabel: "RMSE CO (ppm)"
                            xs: backend.p3LamIdx
                            xLabelsCustom: backend.p3LamLabels
                            multiYs: backend.p3CoMultiYs
                            multiLabels: backend.p3FracLabels
                            refLineY: backend.p3PhysCo
                            refLineLabel: "physics_only"
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: "Uji C2H4: RMSE (ppm) terhadap Bobot Fisika lambda"
                            xLabel: "lambda (skala indeks)"
                            yLabel: "RMSE C2H4 (ppm)"
                            xs: backend.p3LamIdx
                            xLabelsCustom: backend.p3LamLabels
                            multiYs: backend.p3EthMultiYs
                            multiLabels: backend.p3FracLabels
                            refLineY: backend.p3PhysEth
                            refLineLabel: "physics_only"
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 45
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 62
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            Image {
                                anchors.fill: parent
                                anchors.margins: 6
                                source: backend.p3FigUrl
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 38
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    text: backend.p3Summary
                                    readOnly: true
                                    wrapMode: TextEdit.Wrap
                                    font.family: "Consolas"
                                    font.pixelSize: 11
                                    background: null
                                }
                            }
                        }
                    }
                }
            }

            // ============================================================
            // TAB 3: Bagian 4 — P3 PINN Waktu-Kontinu UCI 308
            // ============================================================
            ColumnLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    height: 50
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    radius: 6
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 12
                        Label { text: "Sampel UCI 308:" }
                        ComboBox {
                            id: p4SampBox
                            model: backend.part4Samples
                            implicitWidth: 160
                            onCurrentTextChanged: backend.updatePart4(currentText, p4SensBox.currentIndex)
                        }
                        Label { text: "Sensor:" }
                        ComboBox {
                            id: p4SensBox
                            model: backend.part4Sensors
                            implicitWidth: 90
                            onCurrentIndexChanged: if (currentIndex >= 0) backend.updatePart4(p4SampBox.currentText, currentIndex)
                        }
                        Label { text: "Figur Laporan:" }
                        ComboBox {
                            id: p4FigBox
                            model: ["Kurva u(t) & Sensor (eth-1)", "Validasi Domain Frekuensi"]
                            implicitWidth: 240
                            onCurrentIndexChanged: backend.selectPart4Figure(currentIndex)
                        }
                        Item { Layout.fillWidth: true }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 55
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.p4SensorTitle
                            xLabel: "Waktu (s)"
                            yLabel: "dR/R0 ternormalisasi (5 Hz)"
                            xs: backend.p4T
                            ys2: backend.p4SensorY
                            legend2: backend.p4SensorLabel
                            color2: "#1d4ed8"
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.p4FreqTitle
                            xLabel: "Konstanta waktu tau_i (s)"
                            yLabel: "|Y_i(fb)| / (K_i |U(fb)|)"
                            xs: backend.p4TauGrid
                            ys2: backend.p4RatioTheory
                            legend2: "Teori 1/sqrt(1+(2*pi*fb*tau)^2)"
                            color2: "#0f172a"
                            markerXs: backend.p4MarkerTau
                            markerYs: backend.p4MarkerRatio
                            markerColor: "#dc2626"
                            markerLegend: "16 Sensor Terukur"
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 45
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 60
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            Image {
                                anchors.fill: parent
                                anchors.margins: 6
                                source: backend.p4FigUrl
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 40
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    text: backend.p4Summary
                                    readOnly: true
                                    wrapMode: TextEdit.Wrap
                                    font.family: "Consolas"
                                    font.pixelSize: 11
                                    background: null
                                }
                            }
                        }
                    }
                }
            }

            // ============================================================
            // TAB 4: Bagian Bonus — Drift 36 Bulan UCI 270 & Utilitas
            // ============================================================
            ColumnLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    height: 50
                    color: "#ffffff"
                    border.color: "#cbd5e1"
                    radius: 6
                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 12
                        Label { text: "Gas UCI 270:" }
                        ComboBox {
                            id: bGasBox
                            model: backend.bonusGases
                            implicitWidth: 150
                            onCurrentTextChanged: backend.updateBonus(currentText)
                        }
                        Label { text: "Figur Laporan:" }
                        ComboBox {
                            id: bFigBox
                            model: ["Perbandingan RMSE Drift 6 Gas", "Diagnostik UCI 270 (SVM, Hukum Pangkat, PCA)"]
                            implicitWidth: 310
                            onCurrentIndexChanged: backend.selectBonusFigure(currentIndex)
                        }
                        Item { Layout.fillWidth: true }
                        Button {
                            text: "Jalankan Verifikasi (pytest / skema)"
                            onClicked: backend.runPytest()
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 55
                        spacing: 8

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.bTitleTop
                            xLabel: "Batch (1-2 latih, 3-10 uji)"
                            yLabel: "RMSE Relatif"
                            xs: backend.bBatches
                            ys1: backend.bRelData
                            ys2: backend.bRelPhys
                            legend1: "Data-saja (batch 1-2)"
                            legend2: "Decoder fisika drift"
                            color1: "#2563eb"
                            color2: "#dc2626"
                            refLineX: 2.5
                        }

                        Plot {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            title: backend.bTitleBot
                            xLabel: "Batch"
                            yLabel: "Indikator Ambiguitas"
                            xs: backend.bBatches
                            ys2: backend.bCosAmbig
                            ys3: backend.bConcShift
                            legend2: "cos(delta(b), beta)"
                            legend3: "Pergeseran mean ln(c)"
                            color2: "#7c3aed"
                            color3: "#0891b2"
                            refLineX: 2.5
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.preferredWidth: 45
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 54
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            Image {
                                anchors.fill: parent
                                anchors.margins: 6
                                source: backend.bFigUrl
                                fillMode: Image.PreserveAspectFit
                                smooth: true
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredHeight: 46
                            color: "#ffffff"
                            border.color: "#cbd5e1"
                            radius: 6
                            ScrollView {
                                anchors.fill: parent
                                anchors.margins: 8
                                TextArea {
                                    text: backend.bSummary + "\n\n--- Log Verifikasi ---\n" + backend.utilLog
                                    readOnly: true
                                    wrapMode: TextEdit.Wrap
                                    font.family: "Consolas"
                                    font.pixelSize: 11
                                    background: null
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
