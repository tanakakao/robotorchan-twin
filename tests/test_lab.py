import csv
import json
import os
import sys

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyvistaqt")
    from PySide6.QtWidgets import QApplication

    from robotorchan_twin.lab import VibrationLab

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = VibrationLab()
    window.show()
    app.processEvents()
    try:
        yield app, window
    finally:
        window.close()
        app.processEvents()


def test_desktop_fault_run_channel_and_save(lab, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QPushButton

    app, window = lab
    window.template.setCurrentText("Compact rotor")
    assert window.rotor.nodes_pos[-1] == pytest.approx(0.5)
    window.shaft_length.setValue(0.6)

    window.node.setCurrentIndex(window.node.findData(0))
    window.axes.setCurrentText("x / y / z")
    window.quantity.setCurrentText("velocity")
    window.sensor_rate.setValue(1000)
    window._add_sensor()
    window.node.setCurrentIndex(window.node.findData(4))
    window._add_sensor()
    window._remove_sensor()
    assert window.sensor_list.count() == 2

    window.duration.setValue(0.3)
    window.fault_type.setCurrentText("Support change")
    window.fault_start.setValue(0.1)
    window.fault_end.setValue(0.2)
    window.findChild(QPushButton, "run").click()
    app.processEvents()
    assert window.save_button.isEnabled(), window.status.text()
    assert window.rotor.nodes_pos[-1] == pytest.approx(0.6)
    assert window.channel.count() == 4
    window.channel.setCurrentIndex(1)
    assert window._waveform.lines[0].get_xdata().size == 300
    assert window._fft.lines[0].get_xdata()[-1] == pytest.approx(500)
    assert len(window._waveform.patches) == 1

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **__: ("saved-run", True))
    window.save_button.click()
    result = tmp_path / "saved-run"
    meta = json.loads((result / "metadata.json").read_text())
    assert meta["faults"][0]["type"] == "SupportChangeFault"
    assert meta["sensors"][1]["axes"] == ["x", "y", "z"]
    with (result / "labels.csv").open(newline="") as stream:
        assert {row["is_fault"] for row in csv.DictReader(stream)} == {"0", "1"}

    window.fault_end.setValue(0.05)
    window.findChild(QPushButton, "run").click()
    assert not window.save_button.isEnabled()
    assert "fault interval" in window.status.text()


def test_desktop_pick_selects_physical_node(lab):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    app, window = lab
    if app.platformName() == "offscreen":
        pytest.skip("Qt OpenGL picking requires a display")
    renderer = window.view.renderer
    position = window._markers.points[1]
    renderer.SetWorldPoint(*position, 1)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    ratio = window.view.devicePixelRatioF()
    QTest.mouseClick(
        window.view,
        Qt.MouseButton.RightButton,
        pos=QPoint(round(x / ratio), window.view.height() - 1 - round(y / ratio)),
    )
    app.processEvents()
    assert window.node.currentData() == 1


def test_fft_frequency_and_amplitude():
    pytest.importorskip("PySide6")
    pytest.importorskip("pyvistaqt")
    from robotorchan_twin.lab import _spectrum

    time_s = np.arange(1000) / 1000
    frequencies, amplitudes = _spectrum(4 + 2 * np.sin(2 * np.pi * 43 * time_s), 1000)
    peak = int(np.argmax(amplitudes))
    assert frequencies[peak] == pytest.approx(43)
    assert amplitudes[peak] == pytest.approx(2)
