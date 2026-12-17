"""Pengujian unit backend GUI PySide6 tanpa memerlukan jendela aktif."""

from __future__ import annotations

from gui.app import PinnBackend


def test_gui_backend_all_tabs_populate() -> None:
    backend = PinnBackend()

    # Tab 0 (Part 1)
    assert len(backend.p1Xs) == 1500
    assert len(backend.p1Cond) == 1500
    assert len(backend.p1Sg) == 1500
    assert "part1_psd_100hz" in backend.p1FigUrl

    backend.updatePart1("methane", 3, 2000, 11)
    assert "methane" in backend.p1CondTitle
    assert "W=11" in backend.p1DerTitle

    # Tab 1 (Part 2)
    assert len(backend.p2Xs) == 1000
    assert len(backend.p2Sim) == 1000
    assert "R2_jendela=" in backend.p2Title
    backend.updatePart2(1, 26000, False, 0)
    assert "tanpa chamber" in backend.p2Title

    # Tab 2 (Part 3)
    assert len(backend.p3CoMultiYs) == 3
    assert len(backend.p3EthMultiYs) == 3
    backend.updatePart3("0.03", "0.001")
    assert "frac=0.03, lambda=0.001" in backend.p3Summary

    # Tab 3 (Part 4)
    assert len(backend.p4T) == 1500
    assert len(backend.p4MarkerTau) == 16
    backend.updatePart4("ace-1", 6)
    assert "ace-1" in backend.p4SensorTitle

    # Tab 4 (Bonus)
    assert len(backend.bBatches) >= 7
    backend.updateBonus("acetone")
    assert "acetone" in backend.bTitleTop
