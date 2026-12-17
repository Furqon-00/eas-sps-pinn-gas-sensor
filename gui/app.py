"""Backend PySide6 + QML untuk EAS SPS — PINN Signal Lab.

Menghubungkan antarmuka QML 5-tab (`qml/Main.qml`) ke data terolah (`data/cache/`,
`data/processed/`), modul DSP mandiri (`src/dsp/`), model fisika (`eas_physics.py`),
dan hasil evaluasi (`results/`). Mendukung mode pengembangan maupun bundel `.exe`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def _resolve_paths() -> tuple[Path, Path, Path, Path]:
    """Temukan root proyek, folder QML, data, dan results baik di dev maupun PyInstaller."""
    if getattr(sys, "frozen", False):
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        exe_dir = Path(sys.executable).resolve().parent
        qml_dir = bundle_root / "qml" if (bundle_root / "qml").is_dir() else exe_dir / "qml"

        project_root = exe_dir
        for cand in [exe_dir, *exe_dir.parents]:
            if (cand / "results").is_dir() and (cand / "data").is_dir():
                project_root = cand
                break

        data_dir = project_root / "data"
        if not (data_dir / "cache").is_dir() and (bundle_root / "data").is_dir():
            data_dir = bundle_root / "data"

        results_dir = project_root / "results"
        if not results_dir.is_dir() and (bundle_root / "results").is_dir():
            results_dir = bundle_root / "results"

        return project_root, qml_dir, data_dir, results_dir

    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    env_data = os.environ.get("EAS_DATA")
    data_dir = Path(env_data) if env_data else (project_root / "data")
    return project_root, project_root / "qml", data_dir, project_root / "results"


_PROJECT_ROOT, _QML_DIR, _DATA_DIR, _RESULTS_DIR = _resolve_paths()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QmlElement
from PySide6.QtQuick import QQuickWindow

from eas_physics import MOXArray, chamber_response
from src.config import CHAMBER_TAU_C_S, GAS_SCALES, PART3_LABEL_FRACTIONS, PART3_LAMBDAS, UCI270_CLASS_MAP
from src.dsp.convolution import finite_difference, savgol_derivative

QML_IMPORT_NAME = "com.its.easpinn"
QML_IMPORT_MAJOR_VERSION = 1


def _to_file_url(path: Path) -> str:
    if path.exists():
        return QUrl.fromLocalFile(str(path.resolve())).toString()
    return ""


@QmlElement
class PinnBackend(QObject):
    """Backend QObject terpadu untuk seluruh 5 tab EAS SPS PINN Signal Lab."""

    metaChanged = Signal()
    part1Changed = Signal()
    part2Changed = Signal()
    part3Changed = Signal()
    part4Changed = Signal()
    bonusChanged = Signal()
    _utilDone = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._utilDone.connect(self._on_util_done)

        self._initial_tab = int(os.environ.get("EAS_TAB", "0") or "0")
        self._status_text = "Siap — data & hasil PINN dimuat."
        self._util_log = "Tekan 'Jalankan Verifikasi' untuk menguji seluruh skema JSON & modul."

        # Muat artifak JSON, cache, dan model
        self._p1_metrics = self._load_json("part1_metrics.json")
        self._p2_metrics = self._load_json("part2_metrics.json")
        self._p3_results = self._load_json("part3_results.json")
        self._p4_results = self._load_json("part4_results.json")
        self._p4_ablation = self._load_json("part4_tau_min_ablation.json")
        self._bonus_metrics = self._load_json("bonus_metrics.json")

        self._cache322: dict[str, dict[str, np.ndarray]] = {}
        for mix in ("CO", "methane"):
            npz_p = _DATA_DIR / "cache" / f"uci322_ethylene_{mix}_1hz.npz"
            if npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as d:
                    self._cache322[mix] = {k: d[k] for k in d.files}

        self._uci308_5hz: dict[str, np.ndarray] = {}
        p308 = _DATA_DIR / "processed" / "uci308_clean_5hz.npz"
        if p308.exists():
            with np.load(p308, allow_pickle=False) as d:
                self._uci308_5hz = {k: d[k] for k in d.files}

        p_bonus_csv = _RESULTS_DIR / "tables" / "bonus_drift_per_batch.csv"
        self._bonus_df = pd.read_csv(p_bonus_csv) if p_bonus_csv.exists() else pd.DataFrame()

        p_p4_csv = _RESULTS_DIR / "tables" / "part4_tau_stability.csv"
        self._p4_stability_df = pd.read_csv(p_p4_csv) if p_p4_csv.exists() else pd.DataFrame()

        # Muat model Part 2 untuk simulasi interaktif di Tab 1
        self._mox_model: MOXArray | None = None
        self._p2_good_1idx: list[int] = list(range(1, 17))
        ckpt_p = _RESULTS_DIR / "part2_mox_model.pt"
        if ckpt_p.exists():
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            self._p2_good_1idx = [int(c) for c in ckpt["good_channels_1idx"]]
            self._mox_model = MOXArray(
                n_sensors=len(self._p2_good_1idx),
                scale_x=GAS_SCALES["CO"],
                scale_e=GAS_SCALES["C2H4"],
                tau_min=1.0,
                symmetric_tau=False,
            )
            self._mox_model.load_state_dict(ckpt["state_dict"])
            self._mox_model.eval()

        # Daftar pilihan ComboBox
        self._valid_channels = list(self._p2_metrics.get("channels", [f"ch{c}" for c in self._p2_good_1idx]))
        self._part1_mixtures = ["CO", "methane"]
        self._part3_fracs = [str(f) for f in PART3_LABEL_FRACTIONS]
        self._part3_lambdas = [str(l) for l in PART3_LAMBDAS]
        self._part4_samples = list(self._p4_results.keys()) or ["eth-1", "ace-1", "ace-0.3-eth-0.1"]
        self._part4_sensors = [f"S{i}" for i in range(1, 17)]
        self._bonus_gases = list(UCI270_CLASS_MAP.values())

        # State Tab 0 (Part 1)
        self._p1_xs: list[float] = []
        self._p1_cond: list[float] = []
        self._p1_gas1: list[float] = []
        self._p1_gas2: list[float] = []
        self._p1_gas1_label = "CO (skala)"
        self._p1_fd: list[float] = []
        self._p1_sg: list[float] = []
        self._p1_cond_title = ""
        self._p1_der_title = ""
        self._p1_summary = ""
        self._p1_fig_url = ""

        # State Tab 1 (Part 2)
        self._p2_xs: list[float] = []
        self._p2_meas: list[float] = []
        self._p2_sim: list[float] = []
        self._p2_co: list[float] = []
        self._p2_eth: list[float] = []
        self._p2_title = ""
        self._p2_summary = ""
        self._p2_ablation_text = ""
        self._p2_fig_url = _to_file_url(_RESULTS_DIR / "figures" / "part2_sim_vs_measured_1000s.png")

        # State Tab 2 (Part 3)
        self._p3_lam_idx = [0.0, 1.0, 2.0, 3.0, 4.0]
        self._p3_lam_labels = [str(l) for l in PART3_LAMBDAS]
        self._p3_co_multi: list[list[float]] = []
        self._p3_eth_multi: list[list[float]] = []
        self._p3_frac_labels = [f"frac={f}" for f in PART3_LABEL_FRACTIONS]
        self._p3_phys_co = float("nan")
        self._p3_phys_eth = float("nan")
        self._p3_summary = ""
        self._p3_fig_url = ""

        # State Tab 3 (Part 4)
        self._p4_t: list[float] = []
        self._p4_sensor_y: list[float] = []
        self._p4_sensor_label = "S1"
        self._p4_tau_grid: list[float] = []
        self._p4_ratio_theory: list[float] = []
        self._p4_marker_tau: list[float] = []
        self._p4_marker_ratio: list[float] = []
        self._p4_sensor_title = ""
        self._p4_freq_title = ""
        self._p4_summary = ""
        self._p4_fig_url = ""

        # State Tab 4 (Bonus)
        self._b_batches: list[float] = []
        self._b_rel_data: list[float] = []
        self._b_rel_phys: list[float] = []
        self._b_cos_ambig: list[float] = []
        self._b_conc_shift: list[float] = []
        self._b_title_top = ""
        self._b_title_bot = ""
        self._b_summary = ""
        self._b_fig_url = ""

        # Inisialisasi awal semua tab
        self.updatePart1("CO", 1, 14000, 21)
        self.selectPart1Figure("part1_psd_100hz")
        self.updatePart2(0, 25000, True, 0)
        self.updatePart3(self._part3_fracs[0], self._part3_lambdas[0])
        self.selectPart3Figure(0)
        self.updatePart4(self._part4_samples[0], 0)
        self.selectPart4Figure(0)
        self.updateBonus(self._bonus_gases[0])
        self.selectBonusFigure(0)

    def _load_json(self, filename: str) -> dict[str, Any]:
        p = _RESULTS_DIR / filename
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {}

    # ------------------------------------------------------------------
    # Properti Metadata
    # ------------------------------------------------------------------
    @Property(int, notify=metaChanged)
    def initialTab(self) -> int:
        return self._initial_tab

    @Property(str, notify=metaChanged)
    def statusText(self) -> str:
        return self._status_text

    @Property(list, notify=metaChanged)
    def part1Mixtures(self) -> list[str]:
        return self._part1_mixtures

    @Property(list, notify=metaChanged)
    def validChannels(self) -> list[str]:
        return self._valid_channels

    @Property(list, notify=metaChanged)
    def part3Fracs(self) -> list[str]:
        return self._part3_fracs

    @Property(list, notify=metaChanged)
    def part3Lambdas(self) -> list[str]:
        return self._part3_lambdas

    @Property(list, notify=metaChanged)
    def part4Samples(self) -> list[str]:
        return self._part4_samples

    @Property(list, notify=metaChanged)
    def part4Sensors(self) -> list[str]:
        return self._part4_sensors

    @Property(list, notify=metaChanged)
    def bonusGases(self) -> list[str]:
        return self._bonus_gases

    # ------------------------------------------------------------------
    # Properti Tab 0 (Part 1)
    # ------------------------------------------------------------------
    @Property(list, notify=part1Changed)
    def p1Xs(self) -> list[float]:
        return self._p1_xs

    @Property(list, notify=part1Changed)
    def p1Cond(self) -> list[float]:
        return self._p1_cond

    @Property(list, notify=part1Changed)
    def p1Gas1(self) -> list[float]:
        return self._p1_gas1

    @Property(list, notify=part1Changed)
    def p1Gas2(self) -> list[float]:
        return self._p1_gas2

    @Property(str, notify=part1Changed)
    def p1Gas1Label(self) -> str:
        return self._p1_gas1_label

    @Property(list, notify=part1Changed)
    def p1Fd(self) -> list[float]:
        return self._p1_fd

    @Property(list, notify=part1Changed)
    def p1Sg(self) -> list[float]:
        return self._p1_sg

    @Property(str, notify=part1Changed)
    def p1CondTitle(self) -> str:
        return self._p1_cond_title

    @Property(str, notify=part1Changed)
    def p1DerTitle(self) -> str:
        return self._p1_der_title

    @Property(str, notify=part1Changed)
    def p1Summary(self) -> str:
        return self._p1_summary

    @Property(str, notify=part1Changed)
    def p1FigUrl(self) -> str:
        return self._p1_fig_url

    # ------------------------------------------------------------------
    # Properti Tab 1 (Part 2)
    # ------------------------------------------------------------------
    @Property(list, notify=part2Changed)
    def p2Xs(self) -> list[float]:
        return self._p2_xs

    @Property(list, notify=part2Changed)
    def p2Meas(self) -> list[float]:
        return self._p2_meas

    @Property(list, notify=part2Changed)
    def p2Sim(self) -> list[float]:
        return self._p2_sim

    @Property(list, notify=part2Changed)
    def p2Co(self) -> list[float]:
        return self._p2_co

    @Property(list, notify=part2Changed)
    def p2Eth(self) -> list[float]:
        return self._p2_eth

    @Property(str, notify=part2Changed)
    def p2Title(self) -> str:
        return self._p2_title

    @Property(str, notify=part2Changed)
    def p2Summary(self) -> str:
        return self._p2_summary

    @Property(str, notify=part2Changed)
    def p2AblationText(self) -> str:
        return self._p2_ablation_text

    @Property(str, notify=part2Changed)
    def p2FigUrl(self) -> str:
        return self._p2_fig_url

    # ------------------------------------------------------------------
    # Properti Tab 2 (Part 3)
    # ------------------------------------------------------------------
    @Property(list, notify=part3Changed)
    def p3LamIdx(self) -> list[float]:
        return self._p3_lam_idx

    @Property(list, notify=part3Changed)
    def p3LamLabels(self) -> list[str]:
        return self._p3_lam_labels

    @Property(list, notify=part3Changed)
    def p3CoMultiYs(self) -> list[list[float]]:
        return self._p3_co_multi

    @Property(list, notify=part3Changed)
    def p3EthMultiYs(self) -> list[list[float]]:
        return self._p3_eth_multi

    @Property(list, notify=part3Changed)
    def p3FracLabels(self) -> list[str]:
        return self._p3_frac_labels

    @Property(float, notify=part3Changed)
    def p3PhysCo(self) -> float:
        return self._p3_phys_co

    @Property(float, notify=part3Changed)
    def p3PhysEth(self) -> float:
        return self._p3_phys_eth

    @Property(str, notify=part3Changed)
    def p3Summary(self) -> str:
        return self._p3_summary

    @Property(str, notify=part3Changed)
    def p3FigUrl(self) -> str:
        return self._p3_fig_url

    # ------------------------------------------------------------------
    # Properti Tab 3 (Part 4)
    # ------------------------------------------------------------------
    @Property(list, notify=part4Changed)
    def p4T(self) -> list[float]:
        return self._p4_t

    @Property(list, notify=part4Changed)
    def p4SensorY(self) -> list[float]:
        return self._p4_sensor_y

    @Property(str, notify=part4Changed)
    def p4SensorLabel(self) -> str:
        return self._p4_sensor_label

    @Property(list, notify=part4Changed)
    def p4TauGrid(self) -> list[float]:
        return self._p4_tau_grid

    @Property(list, notify=part4Changed)
    def p4RatioTheory(self) -> list[float]:
        return self._p4_ratio_theory

    @Property(list, notify=part4Changed)
    def p4MarkerTau(self) -> list[float]:
        return self._p4_marker_tau

    @Property(list, notify=part4Changed)
    def p4MarkerRatio(self) -> list[float]:
        return self._p4_marker_ratio

    @Property(str, notify=part4Changed)
    def p4SensorTitle(self) -> str:
        return self._p4_sensor_title

    @Property(str, notify=part4Changed)
    def p4FreqTitle(self) -> str:
        return self._p4_freq_title

    @Property(str, notify=part4Changed)
    def p4Summary(self) -> str:
        return self._p4_summary

    @Property(str, notify=part4Changed)
    def p4FigUrl(self) -> str:
        return self._p4_fig_url

    # ------------------------------------------------------------------
    # Properti Tab 4 (Bonus)
    # ------------------------------------------------------------------
    @Property(list, notify=bonusChanged)
    def bBatches(self) -> list[float]:
        return self._b_batches

    @Property(list, notify=bonusChanged)
    def bRelData(self) -> list[float]:
        return self._b_rel_data

    @Property(list, notify=bonusChanged)
    def bRelPhys(self) -> list[float]:
        return self._b_rel_phys

    @Property(list, notify=bonusChanged)
    def bCosAmbig(self) -> list[float]:
        return self._b_cos_ambig

    @Property(list, notify=bonusChanged)
    def bConcShift(self) -> list[float]:
        return self._b_conc_shift

    @Property(str, notify=bonusChanged)
    def bTitleTop(self) -> str:
        return self._b_title_top

    @Property(str, notify=bonusChanged)
    def bTitleBot(self) -> str:
        return self._b_title_bot

    @Property(str, notify=bonusChanged)
    def bSummary(self) -> str:
        return self._b_summary

    @Property(str, notify=bonusChanged)
    def bFigUrl(self) -> str:
        return self._b_fig_url

    @Property(str, notify=bonusChanged)
    def utilLog(self) -> str:
        return self._util_log

    # ------------------------------------------------------------------
    # Slots Interaktif
    # ------------------------------------------------------------------
    @Slot(str, int, int, int)
    def updatePart1(self, mixture: str, ch1_idx: int, t_start: int, sg_win: int) -> None:
        if mixture not in self._cache322:
            return
        d = self._cache322[mixture]
        t_arr = d["t"]
        n = len(t_arr)
        i0 = max(0, min(int(t_start), n - 200))
        i1 = min(n, i0 + 1500)
        ch0 = max(0, min(int(ch1_idx) - 1, 15))
        sg_w = max(5, int(sg_win) | 1)

        s_win = d["S"][i0:i1, ch0]
        c1_win = d["c_gas1"][i0:i1]
        c2_win = d["c_c2h4"][i0:i1]

        s_max = float(np.max(np.abs(s_win))) if len(s_win) else 1.0
        c1_scale = max(float(np.max(c1_win)), 1.0)
        c2_scale = max(float(np.max(c2_win)), 1.0)

        self._p1_xs = t_arr[i0:i1].tolist()
        self._p1_cond = s_win.tolist()
        self._p1_gas1 = (c1_win * (0.45 * s_max / c1_scale)).tolist()
        self._p1_gas2 = (c2_win * (0.45 * s_max / c2_scale)).tolist()
        self._p1_gas1_label = f"{'CO' if mixture == 'CO' else 'CH4'} (skala)"

        if np.all(s_win > 0.0):
            y_ln = np.log(s_win)
            dy_fd = finite_difference(y_ln, dt=1.0)
            dy_sg = savgol_derivative(y_ln, window_length=min(sg_w, len(y_ln) - 1 | 1), polyorder=2, dt=1.0)
            self._p1_fd = dy_fd.tolist()
            self._p1_sg = dy_sg.tolist()
            self._p1_der_title = f"Turunan d(ln G_{ch0 + 1})/dt: Beda Hingga vs SavGol (W={sg_w} s)"
        else:
            self._p1_fd = [0.0] * len(s_win)
            self._p1_sg = [0.0] * len(s_win)
            self._p1_der_title = f"Kanal {ch0 + 1} mengandung nilai <= 0 (kanal rusak pada CO)"

        self._p1_cond_title = f"UCI 322 ({mixture}) 1 Hz — ch{ch0 + 1} [{i0}..{i1} s]"

        p1_co = self._p1_metrics.get("uci322_co", {})
        p1_aa = self._p1_metrics.get("part1_3_antialiasing", {})
        p1_sr = self._p1_metrics.get("part1_5_step_response", {})
        p1_308 = self._p1_metrics.get("part1_6_uci308", {})
        self._p1_summary = (
            f"=== Ringkasan Bagian 1 ===\n"
            f"UCI 322 (CO): {p1_co.get('n_rows', 0):,} baris | duplikat={p1_co.get('dt_stats', {}).get('dt_zero', 0):,} | "
            f"terlewat={p1_co.get('dt_stats', {}).get('dt_002', 0):,} | kanal rusak={p1_co.get('bad_channels_1idx', [])}\n"
            f"Welch rel.err vs SciPy : {self._p1_metrics.get('part1_2_welch_100hz', {}).get('max_rel_err_vs_scipy', 0):.2e}\n"
            f"FIR redaman 5Hz / 40Hz : {p1_aa.get('stage1_attenuation_at_5hz_db', 0):.1f} dB / "
            f"{p1_aa.get('stage1_attenuation_at_40hz_db', 0):.1f} dB\n"
            f"SavGol W=21 vs SciPy   : {self._p1_metrics.get('part1_4_derivative', {}).get('savgol_w21_max_abs_err_vs_scipy', 0):.2e} "
            f"(reduksi daya >0.1Hz: {self._p1_metrics.get('part1_4_derivative', {}).get('hf_power_gt0_1hz_finite_diff', 1) / max(self._p1_metrics.get('part1_4_derivative', {}).get('hf_power_gt0_1hz_savgol_21s', 1), 1e-18):.0f}x)\n"
            f"Step ({p1_sr.get('n_isolated_steps', 0)} transisi): median tau+={p1_sr.get('median_tau_up_across_sensors_s', 0):.2f}s, "
            f"tau-={p1_sr.get('median_tau_down_across_sensors_s', 0):.2f}s, td={p1_sr.get('median_td_step_across_sensors_s', 0):.2f}s\n"
            f"UCI 308 (exp=102): fb={p1_308.get('fb_hz', 0):.4f} Hz | r(Alf)={p1_308.get('alf_corr', 0):.4f} | r(Ahf)={p1_308.get('ahf_corr', 0):.4f}"
        )
        self.part1Changed.emit()

    @Slot(str)
    def selectPart1Figure(self, key: str) -> None:
        self._p1_fig_url = _to_file_url(_RESULTS_DIR / "figures" / f"{key}.png")
        self.part1Changed.emit()

    @Slot(int, int, bool, int)
    def updatePart2(self, ch_idx0: int, t_start: int, use_chamber: bool, td_val: int) -> None:
        if "CO" not in self._cache322 or self._mox_model is None:
            return
        d = self._cache322["CO"]
        t_arr = d["t"]
        n = len(t_arr)
        i0 = max(24000, min(int(t_start), n - 1000))
        i1 = i0 + 1000
        s_idx0 = max(0, min(int(ch_idx0), len(self._p2_good_1idx) - 1))
        ch1 = self._p2_good_1idx[s_idx0]

        c_co = d["c_gas1"]
        c_e = d["c_c2h4"]
        if use_chamber:
            cx_all = chamber_response(c_co, tau_c=CHAMBER_TAU_C_S, t_d=float(td_val), dt=1.0)
            ce_all = chamber_response(c_e, tau_c=CHAMBER_TAU_C_S, t_d=float(td_val), dt=1.0)
        else:
            cx_all = c_co
            ce_all = c_e

        good_idx0 = np.asarray([c - 1 for c in self._p2_good_1idx], dtype=np.int64)
        y_meas_all = np.log(np.maximum(d["S"][i0:i1, :][:, good_idx0], 1e-6))

        with torch.no_grad():
            cx_t = torch.tensor(cx_all[i0:i1], dtype=torch.float32)
            ce_t = torch.tensor(ce_all[i0:i1], dtype=torch.float32)
            y0_t = torch.tensor(y_meas_all[0], dtype=torch.float32)
            y_sim = self._mox_model.simulate(cx_t, ce_t, y0_t, dt=1.0).cpu().numpy()

        ym = y_meas_all[:, s_idx0]
        ys = y_sim[:, s_idx0]
        ss_res = float(np.sum((ym - ys) ** 2))
        ss_tot = float(np.sum((ym - np.mean(ym)) ** 2))
        r2_win = 1.0 - ss_res / max(ss_tot, 1e-12)

        self._p2_xs = t_arr[i0:i1].tolist()
        self._p2_meas = ym.tolist()
        self._p2_sim = ys.tolist()
        self._p2_co = cx_all[i0:i1].tolist()
        self._p2_eth = (ce_all[i0:i1] * 25.0).tolist()
        self._p2_title = (
            f"Simulasi Free-Run 1000 s — ch{ch1} "
            f"({'chamber' if use_chamber else 'tanpa chamber'}, td={td_val}s) | R2_jendela={r2_win:.3f}"
        )

        m = self._p2_metrics
        if m:
            self._p2_summary = (
                f"=== Parameter Teridentifikasi: ch{ch1} ===\n"
                f"R2_latih (full) : {m['r2_train'][s_idx0]:.4f} | R2_uji (full) : {m['r2_test'][s_idx0]:.4f}\n"
                f"g0 = {m['g0'][s_idx0]:.3f} | beta = {m['beta'][s_idx0]:.3f}\n"
                f"k_CO = {m['k_X'][s_idx0]:.5f} | k_C2H4 = {m['k_E'][s_idx0]:.5f}\n"
                f"tau+ = {m['tau_up'][s_idx0]:.2f} s | tau- = {m['tau_down'][s_idx0]:.2f} s\n"
                f"Drift nol-gas (uji - latih) = {m['zero_gas_drift_lnG'][s_idx0]:+.3f} ln(G)"
            )
            abl = m["ablation"]
            self._p2_ablation_text = (
                f"=== Ringkasan 15 Sensor & Studi Ablasi (Mean R2_uji) ===\n"
                f"Model Penuh (Asimetris, Chamber, W=300 s) : train={m['mean_r2_train']:.4f}, test={m['mean_r2_test']:.4f}\n"
                f"Ablasi (a) Tau Simetris                   : test={abl['symmetric']['mean_r2_test']:.4f}\n"
                f"Ablasi (b) Tanpa Chamber                  : test={abl['no_chamber']['mean_r2_test']:.4f}\n"
                f"Ablasi (c) W = 100 s                      : test={abl['W']['W100']['mean_r2_test']:.4f}\n"
                f"Korelasi tau vs Bagian 1.5: r(tau+)={m['tau_comparison_with_part1'].get('corr_tau_up_vs_part1', 0):.3f}, "
                f"r(tau-)={m['tau_comparison_with_part1'].get('corr_tau_down_vs_part1', 0):.3f}"
            )
        self.part2Changed.emit()

    @Slot(str, str)
    def updatePart3(self, frac_str: str, lam_str: str) -> None:
        res = self._p3_results
        if not res:
            return

        co_series: list[list[float]] = []
        eth_series: list[list[float]] = []
        for f in PART3_LABEL_FRACTIONS:
            row_co, row_eth = [], []
            for l in PART3_LAMBDAS:
                ent = res.get(f"{f}_{l}", {})
                rmse = ent.get("rmse_ppm", [np.nan, np.nan])
                row_co.append(float(rmse[0]))
                row_eth.append(float(rmse[1]))
            co_series.append(row_co)
            eth_series.append(row_eth)

        self._p3_co_multi = co_series
        self._p3_eth_multi = eth_series
        po = res.get("physics_only", {})
        self._p3_phys_co = float(po.get("rmse_ppm", [np.nan, np.nan])[0])
        self._p3_phys_eth = float(po.get("rmse_ppm", [np.nan, np.nan])[1])

        key = f"{frac_str}_{lam_str}"
        sel = res.get(key, {})
        if sel:
            rm = sel["rmse_ppm"]
            rms = sel.get("rmse_ppm_std", [0.0, 0.0])
            r2 = sel["r2"]
            lag = sel["lag_s"]
            self._p3_summary = (
                f"=== Konfigurasi Terpilih: frac={frac_str}, lambda={lam_str} ===\n"
                f"CO   : RMSE = {rm[0]:.2f} +- {rms[0]:.2f} ppm | R2 = {r2[0]:.3f} | lag = {lag[0]:.2f} s\n"
                f"C2H4 : RMSE = {rm[1]:.2f} +- {rms[1]:.2f} ppm | R2 = {r2[1]:.3f} | lag = {lag[1]:.2f} s\n"
                f"Seeds: {sel.get('seeds')} | residual_evaluated_on_test = {sel.get('residual_evaluated_on_test')}\n"
                f"Normalisasi residual: {sel.get('residual_normalization', 'r_i / std(ydot_train)')}\n\n"
                f"=== Baseline (a) Physics-Only (Tanpa Jaringan) ===\n"
                f"CO   : RMSE = {self._p3_phys_co:.2f} ppm | R2 = {po.get('r2', [0, 0])[0]:.3f} | lag = {po.get('lag_s', [0, 0])[0]:.1f} s\n"
                f"C2H4 : RMSE = {self._p3_phys_eth:.2f} ppm | R2 = {po.get('r2', [0, 0])[1]:.3f} | lag = {po.get('lag_s', [0, 0])[1]:.1f} s"
            )
        self.part3Changed.emit()

    @Slot(int)
    def selectPart3Figure(self, idx: int) -> None:
        name = "part3_heatmap_rmse.png" if int(idx) == 0 else "part3_est_vs_true_1200s.png"
        self._p3_fig_url = _to_file_url(_RESULTS_DIR / "figures" / name)
        self.part3Changed.emit()

    @Slot(str, int)
    def updatePart4(self, sample_label: str, sensor_idx0: int) -> None:
        if sample_label not in self._p4_results:
            return
        ent = self._p4_results[sample_label]
        s0 = max(0, min(int(sensor_idx0), 15))
        fb = float(ent["fb"])
        taus = np.asarray(ent["tau"], dtype=np.float64)
        ks = np.asarray(ent["K"], dtype=np.float64)
        r_meas = np.asarray(ent["ratio_measured"], dtype=np.float64)
        r_theo = np.asarray(ent["ratio_theory"], dtype=np.float64)

        tau_grid = np.linspace(1.5, max(50.0, float(np.max(taus)) * 1.1), 200)
        ratio_curve = 1.0 / np.sqrt(1.0 + (2.0 * math.pi * fb * tau_grid) ** 2)

        self._p4_tau_grid = tau_grid.tolist()
        self._p4_ratio_theory = ratio_curve.tolist()
        self._p4_marker_tau = taus.tolist()
        self._p4_marker_ratio = r_meas.tolist()
        self._p4_freq_title = f"Validasi Frekuensi ({sample_label}, fb={fb:.4f} Hz, r={np.corrcoef(r_meas, r_theo)[0, 1]:.3f})"

        if self._uci308_5hz:
            labs = self._uci308_5hz["lab"].astype(str)
            matches = np.where(labs == sample_label)[0]
            if len(matches) > 0:
                m_idx = int(matches[0])
                sig = self._uci308_5hz["X_5hz"][m_idx, s0]
                sig_norm = sig / max(float(np.max(np.abs(sig))), 1e-6)
                self._p4_t = self._uci308_5hz["t_5hz"].tolist()
                self._p4_sensor_y = sig_norm.tolist()
                self._p4_sensor_label = f"S{s0 + 1} (5 Hz)"
                self._p4_sensor_title = f"UCI 308 ({sample_label}) — S{s0 + 1} (tau={taus[s0]:.2f} s, K={ks[s0]:.3f})"

        med_cv = float(self._p4_stability_df["cv"].median()) if not self._p4_stability_df.empty else 0.0
        s_cv = float(self._p4_stability_df.loc[s0, "cv"]) if not self._p4_stability_df.empty else 0.0
        tm_lines = " | ".join(
            f"tau_min={k}: r={v['ratio_corr']:.3f}" for k, v in self._p4_ablation.items()
        )
        self._p4_summary = (
            f"=== Sampel {sample_label} — Sensor S{s0 + 1} ===\n"
            f"tau_{s0 + 1} = {taus[s0]:.2f} s | K_{s0 + 1} = {ks[s0]:.3f} | CV antar-sampel = {s_cv:.4f}\n"
            f"Rasio terukur @ fb ({fb:.4f} Hz) = {r_meas[s0]:.4f} vs teori = {r_theo[s0]:.4f}\n"
            f"Korelasi 16 sensor (terukur vs teori) = {np.corrcoef(r_meas, r_theo)[0, 1]:.3f}\n"
            f"Median CV seluruh 16 sensor antar 3 kelas = {med_cv:.4f} ({100*med_cv:.1f}%)\n"
            f"Sensitivitas tau_min (eth-1): {tm_lines}"
        )
        self.part4Changed.emit()

    @Slot(int)
    def selectPart4Figure(self, idx: int) -> None:
        name = "part4_u_and_sensors.png" if int(idx) == 0 else "part4_freq_validation.png"
        self._p4_fig_url = _to_file_url(_RESULTS_DIR / "figures" / name)
        self.part4Changed.emit()

    @Slot(str)
    def updateBonus(self, gas_name: str) -> None:
        if self._bonus_df.empty:
            return
        sub = self._bonus_df[self._bonus_df["gas"] == gas_name].sort_values("batch")
        if sub.empty:
            return

        self._b_batches = sub["batch"].astype(float).tolist()
        self._b_rel_data = sub["rel_rmse_data_only"].astype(float).tolist()
        self._b_rel_phys = sub["rel_rmse_physics"].astype(float).tolist()
        self._b_cos_ambig = sub["cos_delta_beta_ambiguity"].astype(float).tolist()
        self._b_conc_shift = sub["batch_mean_lnc_shift"].astype(float).tolist()
        self._b_title_top = f"UCI 270 ({gas_name}): RMSE Relatif per Batch (Latih 1-2 vs Uji 3-10)"
        self._b_title_bot = f"Ambiguitas Drift-Konsentrasi ({gas_name})"

        gs = self._bonus_metrics.get("bonus_b2_b3_gas_summary", {}).get(gas_name, {})
        ema = self._bonus_metrics.get("bonus_b1_ema", {}).get("time_constants", [])
        ema_txt = " | ".join(f"a={e['alpha']}: tau={e['tau_s']:.3f}s" for e in ema)
        self._b_summary = (
            f"=== Ringkasan Bonus UCI 270 ({gas_name}) ===\n"
            f"Uji Batch 3-10 Data-saja : rel_RMSE={gs.get('test_rel_rmse_data_only', 0):.3f} | "
            f"ln_RMSE={gs.get('test_ln_rmse_data_only', 0):.3f}\n"
            f"Uji Batch 3-10 Decoder   : rel_RMSE={gs.get('test_rel_rmse_physics', 0):.3f} | "
            f"ln_RMSE={gs.get('test_ln_rmse_physics', 0):.3f}\n"
            f"Batch memburuk (rel_RMSE): {gs.get('worsened_batches', [])}\n"
            f"EMA tau(alpha) @ 100 Hz  : {ema_txt}"
        )
        self.bonusChanged.emit()

    @Slot(int)
    def selectBonusFigure(self, idx: int) -> None:
        name = "bonus_drift_comparison.png" if int(idx) == 0 else "bonus_uci270_diagnostics.png"
        self._b_fig_url = _to_file_url(_RESULTS_DIR / "figures" / name)
        self.bonusChanged.emit()

    @Slot()
    def openResultsFolder(self) -> None:
        if os.name == "nt" and _RESULTS_DIR.exists():
            os.startfile(str(_RESULTS_DIR))

    @Slot()
    def runPytest(self) -> None:
        self._status_text = "Menjalankan verifikasi..."
        self._util_log = "Menjalankan pengujian..."
        self.metaChanged.emit()
        self.bonusChanged.emit()

        def _worker() -> None:
            if getattr(sys, "frozen", False):
                req = [
                    "part1_metrics.json",
                    "part2_metrics.json",
                    "part3_results.json",
                    "part4_results.json",
                    "bonus_metrics.json",
                ]
                lines = [f"[OK] {f} ({(_RESULTS_DIR / f).stat().st_size:,} B)" for f in req if (_RESULTS_DIR / f).exists()]
                msg = "Mode standalone .exe — pemeriksaan berkas hasil:\n" + "\n".join(lines)
                self._utilDone.emit(msg)
                return

            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-v"],
                cwd=str(_PROJECT_ROOT),
                capture_output=True,
                text=True,
            )
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            self._utilDone.emit(out.strip())

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(str)
    def _on_util_done(self, msg: str) -> None:
        self._util_log = msg
        self._status_text = "Verifikasi selesai."
        self.metaChanged.emit()
        self.bonusChanged.emit()


def main() -> int:
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--tab" and i + 1 < len(args):
            os.environ["EAS_TAB"] = args[i + 1]
            i += 2
        else:
            i += 1

    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Fusion")
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        os.environ.setdefault("QT_QUICK_BACKEND", "software")
        if "QT_QPA_FONTDIR" not in os.environ:
            mpl_fonts = Path(sys.prefix) / "Lib" / "site-packages" / "matplotlib" / "mpl-data" / "fonts" / "ttf"
            win_fonts = Path(r"C:\Windows\Fonts")
            try:
                can_win = win_fonts.exists() and any(win_fonts.iterdir())
            except OSError:
                can_win = False
            if can_win:
                os.environ["QT_QPA_FONTDIR"] = str(win_fonts)
            elif mpl_fonts.is_dir():
                os.environ["QT_QPA_FONTDIR"] = str(mpl_fonts)

    app = QGuiApplication(sys.argv)
    engine = QQmlApplicationEngine()
    qml_path = _QML_DIR / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_path)))
    if not engine.rootObjects():
        return 1

    root_win = engine.rootObjects()[0]
    shot_path = os.environ.get("EAS_SCREENSHOT", "")
    if shot_path:
        delay_ms = int(os.environ.get("EAS_SCREENSHOT_DELAY", "800"))

        def _capture_and_quit() -> None:
            if isinstance(root_win, QQuickWindow):
                img = root_win.grabWindow()
                Path(shot_path).parent.mkdir(parents=True, exist_ok=True)
                img.save(shot_path)
            app.quit()

        QTimer.singleShot(delay_ms, _capture_and_quit)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
