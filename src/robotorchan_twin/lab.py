"""Optional desktop laboratory for virtual rotor vibration experiments."""

from pathlib import Path

import numpy as np
import ross
from PySide6 import QtCore, QtWidgets

# isort: split
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from pyvistaqt import QtInteractor
from scipy.signal import get_window

from .equipment import create_equipment
from .experiments import Experiment, OperatingCondition
from .faults import MisalignmentFault, SupportChangeFault, UnbalanceFault
from .sensors import Sensor
from .simulation import harmonic_force
from .viewer import _show_rotor

_ACCENT = "#146d77"


def _number(value, minimum, maximum, decimals=3, suffix=""):
    control = QtWidgets.QDoubleSpinBox()
    control.setDecimals(decimals)
    control.setRange(minimum, maximum)
    control.setValue(value)
    control.setSuffix(suffix)
    control.setKeyboardTracking(False)
    return control


def _choices(*options):
    control = QtWidgets.QComboBox()
    control.addItems(options)
    return control


def _group(parent, title):
    panel = QtWidgets.QGroupBox(title)
    parent.addWidget(panel)
    return QtWidgets.QFormLayout(panel)


def _spectrum(values: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    if len(values) < 2:
        return np.empty(0), np.empty(0)
    window = get_window("hann", len(values))
    frequency = np.fft.rfftfreq(len(values), 1 / rate)
    amplitude = 2 * np.abs(np.fft.rfft((values - values.mean()) * window)) / window.sum()
    amplitude[0] /= 2
    if len(values) % 2 == 0:
        amplitude[-1] /= 2
    return frequency, amplitude


class VibrationLab(QtWidgets.QMainWindow):
    """Configure, run and inspect an experiment in a Qt window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("robotorchan-twin | Virtual Vibration Lab")
        self.resize(1300, 900)
        self.setMinimumSize(950, 670)
        self._sensors = []
        self._next_sensor = 1
        self._equipment_options = None
        self._result = None

        splitter = QtWidgets.QSplitter()
        self.setCentralWidget(splitter)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(340)
        settings = QtWidgets.QWidget()
        settings_layout = QtWidgets.QVBoxLayout(settings)
        settings_layout.addWidget(scroll, 1)
        splitter.addWidget(settings)

        sidebar = QtWidgets.QWidget()
        scroll.setWidget(sidebar)
        forms = QtWidgets.QVBoxLayout(sidebar)
        forms.setContentsMargins(14, 12, 14, 12)
        self._equipment_fields(_group(forms, "Equipment"))
        self._sensor_fields(_group(forms, "Sensors"))
        self._operating_fields(_group(forms, "Operation"))
        self._fault_fields(_group(forms, "Fault"))
        run = QtWidgets.QPushButton("Run simulation")
        run.setObjectName("run")
        run.clicked.connect(self._run)
        settings_layout.addWidget(run)
        forms.addStretch()

        workspace = QtWidgets.QWidget()
        splitter.addWidget(workspace)
        splitter.setSizes([355, 945])
        splitter.setStretchFactor(1, 1)
        work = QtWidgets.QVBoxLayout(workspace)
        panes = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        work.addWidget(panes, 1)
        scene = QtWidgets.QWidget()
        scene_layout = QtWidgets.QVBoxLayout(scene)
        scene_layout.setContentsMargins(0, 0, 0, 0)
        scene_layout.addWidget(
            QtWidgets.QLabel("Right-click a shaft marker to select its node. Drag to rotate.")
        )
        self.view = QtInteractor(scene, auto_update=False, off_screen=False)
        scene_layout.addWidget(self.view)
        panes.addWidget(scene)

        results = QtWidgets.QWidget()
        chart_layout = QtWidgets.QVBoxLayout(results)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QtWidgets.QHBoxLayout()
        self.channel = _choices()
        self.channel.currentIndexChanged.connect(self._plot_channel)
        self.channel.setEnabled(False)
        self.save_button = QtWidgets.QPushButton("Save run")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save_run)
        channel_label = QtWidgets.QLabel("Channel")
        channel_label.setBuddy(self.channel)
        toolbar.addWidget(channel_label)
        toolbar.addWidget(self.channel, 1)
        toolbar.addWidget(self.save_button)
        chart_layout.addLayout(toolbar)
        self.canvas = FigureCanvasQTAgg(Figure(constrained_layout=True))
        chart_layout.addWidget(self.canvas, 1)
        self._waveform, self._fft = self.canvas.figure.subplots(1, 2)
        panes.addWidget(results)
        panes.setSizes([420, 315])

        self.status = QtWidgets.QLabel("Ready")
        self.status.setWordWrap(True)
        work.addWidget(self.status)
        self._update_equipment()
        self.node.setCurrentIndex(self.node.findData(2))
        self._add_sensor()
        self._plot_channel()

    def _equipment_fields(self, layout):
        self.template = _choices("Standard rotor", "Compact rotor")
        self.template.currentIndexChanged.connect(self._select_template)
        self.shaft_length = _number(0.8, 0.2, 3.0, suffix=" m")
        self.shaft_diameter = _number(45, 10, 150, 1, " mm")
        self.bearing_stiffness = _number(1.0, 0.05, 15, suffix=" MN/m")
        self.bearing_damping = _number(1200, 0, 10000, 0, " N·s/m")
        layout.addRow("Template", self.template)
        layout.addRow("Shaft length", self.shaft_length)
        layout.addRow("Shaft diameter", self.shaft_diameter)
        layout.addRow("Support stiffness", self.bearing_stiffness)
        layout.addRow("Support damping", self.bearing_damping)
        update = QtWidgets.QPushButton("Update equipment")
        update.clicked.connect(self._preview_equipment)
        layout.addRow(update)

    def _sensor_fields(self, layout):
        self.node = _choices()
        self.axes = _choices("x", "y", "z", "x / y / z")
        self.quantity = _choices("acceleration", "velocity", "displacement")
        self.sensor_rate = _number(0, 0, 20000, 1, " Hz")
        self.sensor_rate.setSpecialValueText("Solver rate")
        self.noise_std = _number(0, 0, 1000, 6)
        layout.addRow("Node", self.node)
        layout.addRow("Axes", self.axes)
        layout.addRow("Measurement", self.quantity)
        layout.addRow("Sampling rate", self.sensor_rate)
        layout.addRow("Noise σ (SI)", self.noise_std)
        self.sensor_list = QtWidgets.QListWidget()
        self.sensor_list.setMaximumHeight(95)
        self.sensor_list.currentRowChanged.connect(self._highlight_sensors)
        layout.addRow(self.sensor_list)
        actions = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add sensor")
        add.clicked.connect(self._add_sensor)
        remove = QtWidgets.QPushButton("Remove sensor")
        remove.clicked.connect(self._remove_sensor)
        actions.addWidget(add)
        actions.addWidget(remove)
        layout.addRow(actions)

    def _operating_fields(self, layout):
        self.rpm = _number(1800, -12000, 12000, 0, " rpm")
        self.duration = _number(1, 0.01, 10, 4, " s")
        self.solver_rate = _number(5000, 100, 20000, 0, " Hz")
        self.force_hz = _number(43, 0, 5000, 2, " Hz")
        self.force_n = _number(1, 0, 1000, suffix=" N")
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.seed.setValue(42)
        layout.addRow("Rotation speed", self.rpm)
        layout.addRow("Duration", self.duration)
        layout.addRow("Solver rate", self.solver_rate)
        layout.addRow("Excitation frequency", self.force_hz)
        layout.addRow("Excitation amplitude", self.force_n)
        layout.addRow("Noise seed", self.seed)

    def _fault_fields(self, layout):
        self.fault_type = _choices(
            "Healthy", "Unbalance", "Parallel misalignment", "Support change"
        )
        layout.addRow("Mode", self.fault_type)
        self.fault_start = _number(0.2, 0, 10, 4, " s")
        self.fault_end = _number(0.8, 0, 10, 4, " s")
        self.fault_end.setSpecialValueText("End of run")
        layout.addRow("Start", self.fault_start)
        layout.addRow("End", self.fault_end)
        self.fault_pages = QtWidgets.QStackedWidget()
        self.fault_pages.addWidget(QtWidgets.QWidget())
        layout.addRow(self.fault_pages)

        def page():
            widget = QtWidgets.QWidget()
            self.fault_pages.addWidget(widget)
            form = QtWidgets.QFormLayout(widget)
            form.setContentsMargins(0, 0, 0, 0)
            return form

        self.unbalance_node = _choices("0", "1", "2", "3", "4")
        self.unbalance_node.setCurrentText("2")
        self.unbalance_magnitude = _number(100, 0, 10000, 1, " g·mm")
        form = page()
        form.addRow("Shaft node", self.unbalance_node)
        form.addRow("Unbalance", self.unbalance_magnitude)

        self.coupling_element = _choices("0", "1", "2", "3")
        self.coupling_element.setCurrentText("1")
        self.offset = _number(0.2, 0, 5, suffix=" mm")
        self.coupling_stiffness = _number(40, 0, 1000, 1, " kN/m")
        form = page()
        form.addRow("Shaft element", self.coupling_element)
        form.addRow("Parallel offset", self.offset)
        form.addRow("Radial stiffness", self.coupling_stiffness)

        self.support_node = _choices("0", "4")
        self.stiffness_scale = _number(0.4, 0, 5)
        self.damping_scale = _number(0.7, 0, 5)
        form = page()
        form.addRow("Bearing node", self.support_node)
        form.addRow("Stiffness multiplier", self.stiffness_scale)
        form.addRow("Damping multiplier", self.damping_scale)
        self.fault_type.currentIndexChanged.connect(self._select_fault)
        self._select_fault(0)

    def _select_fault(self, mode):
        self.fault_pages.setCurrentIndex(mode)
        self.fault_start.setEnabled(mode != 0)
        self.fault_end.setEnabled(mode != 0)

    def _select_template(self, preset):
        length, diameter = [(0.8, 45), (0.5, 35)][preset]
        self.shaft_length.setValue(length)
        self.shaft_diameter.setValue(diameter)
        self._preview_equipment()

    def _preview_equipment(self):
        try:
            self._update_equipment()
        except (ValueError, np.linalg.LinAlgError) as error:
            self.status.setText(f"Equipment: {error}")

    def _update_equipment(self):
        options = (
            self.shaft_length.value(),
            self.shaft_diameter.value() / 1000,
            self.bearing_stiffness.value() * 1e6,
            self.bearing_damping.value(),
        )
        if options == self._equipment_options:
            return
        length, diameter, stiffness, damping = options
        bearings = [
            ross.BearingElement(
                node, kxx=stiffness, kyy=0.8 * stiffness, cxx=damping, cyy=0.75 * damping
            )
            for node in (0, 4)
        ]
        self.rotor = create_equipment(
            shaft_length_m=length, shaft_outer_diameter_m=diameter, bearings=bearings
        )
        current_node = self.node.currentData()
        self.node.clear()
        for node, position in zip(self.rotor.nodes, self.rotor.nodes_pos, strict=True):
            self.node.addItem(f"{node}  ·  z = {position:.3f} m", int(node))
        if current_node is not None:
            self._select_node(current_node)
        self.view.disable_picking()
        self.view.clear()
        self.view.set_background("#e8eef2", top="#fbfcfd")
        self._markers = _show_rotor(self.view, self.rotor, self._select_node)
        self._equipment_options = options
        self._highlight_sensors()
        self.status.setText("Equipment updated.")

    def _select_node(self, node):
        self.node.setCurrentIndex(self.node.findData(node))

    def _add_sensor(self):
        axes = self.axes.currentText()
        sensor = Sensor(
            f"S{self._next_sensor}",
            self.node.currentData(),
            ("x", "y", "z") if axes == "x / y / z" else axes,
            self.quantity.currentText(),
            self.sensor_rate.value() or None,
            self.noise_std.value(),
        )
        self._next_sensor += 1
        self._sensors.append(sensor)
        self.sensor_list.addItem(
            f"{sensor.sensor_id} · Node {sensor.node} · {sensor.quantity} · {'/'.join(sensor.axes)}"
        )
        self.sensor_list.setCurrentRow(self.sensor_list.count() - 1)
        self._highlight_sensors()

    def _remove_sensor(self):
        row = self.sensor_list.currentRow()
        if row >= 0:
            self._sensors.pop(row)
            self.sensor_list.takeItem(row)
            self._highlight_sensors()

    def _highlight_sensors(self):
        self.view.remove_actor("virtual-sensors", render=False)
        nodes = {sensor.node for sensor in self._sensors}
        placed = np.isin(self._markers["ross_node"], list(nodes))
        if placed.any():
            self.view.add_points(
                self._markers.points[placed],
                name="virtual-sensors",
                color=_ACCENT,
                point_size=22,
                pickable=False,
                reset_camera=False,
            )
        self.view.render()

    def _faults(self):
        mode = self.fault_type.currentIndex()
        start, end = self.fault_start.value(), self.fault_end.value() or None
        if mode == 1:
            return (
                UnbalanceFault(
                    int(self.unbalance_node.currentText()),
                    self.unbalance_magnitude.value() * 1e-6,
                    start,
                    end,
                ),
            )
        if mode == 2:
            return (
                MisalignmentFault(
                    int(self.coupling_element.currentText()),
                    self.offset.value() / 1000,
                    self.coupling_stiffness.value() * 1000,
                    start,
                    end,
                ),
            )
        if mode == 3:
            return (
                SupportChangeFault(
                    int(self.support_node.currentText()),
                    self.stiffness_scale.value(),
                    self.damping_scale.value(),
                    start,
                    end,
                ),
            )
        return ()

    def _run(self):
        self._result = None
        self.channel.clear()
        self.channel.setEnabled(False)
        self.save_button.setEnabled(False)
        self._plot_channel()
        try:
            self._update_equipment()
            condition = OperatingCondition(self.rpm.value(), self.solver_rate.value())
            duration = self.duration.value()
            if duration * condition.sampling_rate_hz > 100_000:
                raise ValueError("choose duration and solver rate giving at most 100,000 samples")
            time_s = condition.time_grid(duration)
            force = harmonic_force(
                self.rotor,
                time_s,
                node=1,
                direction="x",
                frequency_hz=self.force_hz.value(),
                amplitude_n=self.force_n.value(),
            )
            experiment = Experiment(self.rotor, tuple(self._sensors), condition, self._faults())
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                self._result = experiment.run(duration, force=force, seed=self.seed.value())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        except (ValueError, np.linalg.LinAlgError) as error:
            self.status.setText(f"Simulation: {error}")
            return

        for sensor_id, reading in self._result.measurements.items():
            for i, axis in enumerate(reading.sensor.axes):
                self.channel.addItem(
                    f"{sensor_id} · {reading.sensor.quantity} · {axis}", (sensor_id, i)
                )
        self.channel.setEnabled(True)
        self.save_button.setEnabled(True)
        self.status.setText(
            f"Run complete · {len(self._result.measurements)} sensors · {duration:g} s"
        )

    def _plot_channel(self):
        self._waveform.clear()
        self._fft.clear()
        self._waveform.set(title="Waveform", xlabel="Time (s)")
        self._fft.set(title="FFT", xlabel="Frequency (Hz)")
        selection = self.channel.currentData()
        if self._result is not None and selection is not None:
            sensor_id, index = selection
            reading = self._result.measurements[sensor_id]
            values = reading.values[:, index]
            freq, amplitude = _spectrum(values, reading.sampling_rate_hz)
            self._waveform.plot(reading.time_s, values, color=_ACCENT, linewidth=1)
            for fault in self._result.active_faults:
                stop = self._result.duration if fault.end_time is None else fault.end_time
                self._waveform.axvspan(fault.start_time, stop, color="#e29849", alpha=0.2)
            self._waveform.set_ylabel(reading.unit)
            self._fft.plot(freq, amplitude, color=_ACCENT, linewidth=1)
            self._fft.set_ylabel(f"Amplitude ({reading.unit})")
        for axes in (self._waveform, self._fft):
            axes.grid(alpha=0.2)
        self.canvas.draw_idle()

    def _save_run(self):
        if self._result is None:
            return
        parent = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a parent folder")
        if not parent:
            return
        name, accepted = QtWidgets.QInputDialog.getText(
            self, "Save run", "New folder name", text="vibration-run"
        )
        name = name.strip()
        if not accepted:
            return
        if not name or name in {".", ".."} or "/" in name or "\\" in name or ":" in name:
            self.status.setText("Save: enter one folder name.")
            return
        destination = Path(parent) / name
        try:
            self._result.save(destination)
        except (ValueError, OSError) as error:
            self.status.setText(f"Save: {error}")
            return
        self.status.setText(f"Saved run to {destination}")

    def closeEvent(self, event):
        self.view.close()
        super().closeEvent(event)


def main() -> int:
    app = QtWidgets.QApplication([])
    app.setApplicationName("Virtual Vibration Lab")
    window = VibrationLab()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
