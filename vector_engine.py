import sys
import math
import json
from pathlib import Path
import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

# Simulation core
class ParticleSystem:
    def __init__(self, n_particles=4000, world_radius=10.0, aspect=0.6):
        self.world_radius = world_radius
        self.aspect = aspect
        self.n_particles = n_particles
        self.t = 0.0
        self.seed = 0.0

        self.positions = None
        self.reset_particles()

        self.field_func = None

    def reset_particles(self):
        R = self.world_radius
        A = self.aspect
        self.positions = np.empty((self.n_particles, 2), dtype=np.float32)
        self.positions[:, 0] = np.random.uniform(-R, R, size=self.n_particles)
        self.positions[:, 1] = np.random.uniform(-R * A, R * A, size=self.n_particles)

    def set_n_particles(self, n):
        self.n_particles = int(n)
        self.reset_particles()

    def set_field_func(self, func):
        self.field_func = func

    def step(self, dt, speed_scale=1.0):
        if self.field_func is None:
            return

        self.t += dt
        self.seed += dt * 0.1

        x = self.positions[:, 0]
        y = self.positions[:, 1]

        vx, vy = self.field_func(x, y, self.t, self.seed)
        vx = np.asarray(vx, dtype=np.float32)
        vy = np.asarray(vy, dtype=np.float32)

        self.positions[:, 0] += vx * dt * speed_scale
        self.positions[:, 1] += vy * dt * speed_scale

        self.wrap()

    def wrap(self):
        R = self.world_radius
        A = self.aspect
        x = self.positions[:, 0]
        y = self.positions[:, 1]

        x[x < -R] += 2 * R
        x[x > R] -= 2 * R
        y[y < -R * A] += 2 * R * A
        y[y > R * A] -= 2 * R * A

        self.positions[:, 0] = x
        self.positions[:, 1] = y

# Field compiler

SAFE_GLOBALS = {
    "np": np,
    "math": math,
    # handy functions
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
}


def compile_field(code: str, log_callback=None):
    """
    Compile user code into a function (x, y, t, seed) -> (vx, vy).

    The code has access to:
    - x, y: numpy arrays of positions
    - t: scalar time
    - seed: scalar
    - np, math, sin, cos, sqrt, ...
    It must assign 'vx' and 'vy'.
    """

    # Must assign vx, vy
    if "vx" not in code or "vy" not in code:
        msg = "Code must assign variables 'vx' and 'vy'."
        if log_callback:
            log_callback(msg)
        raise ValueError(msg)

    fn_code = "def _field_fn(x, y, t, seed):\n"
    for line in code.splitlines():
        if line.strip() == "":
            fn_code += "    pass\n"
        else:
            fn_code += "    " + line + "\n"
    fn_code += "    return vx, vy\n"

    local_ns = {}
    try:
        exec(fn_code, SAFE_GLOBALS, local_ns)
    except Exception as e:
        msg = f"Error compiling field: {e}"
        if log_callback:
            log_callback(msg)
        raise ValueError(msg)

    field_fn = local_ns.get("_field_fn")
    if field_fn is None:
        msg = "Failed to define field function."
        if log_callback:
            log_callback(msg)
        raise ValueError(msg)

    def wrapped_field(x, y, t, seed):
        try:
            return field_fn(x, y, t, seed)
        except Exception as e:
            msg = f"Error evaluating field: {e}"
            if log_callback:
                log_callback(msg)
            else:
                print(msg)
            # fall back to zero field so sim keeps running
            return np.zeros_like(x), np.zeros_like(y)

    return wrapped_field

# Built-in presets
PRESETS = {
    "Vortex": """# swirling around origin
r2 = x**2 + y**2 + 0.5
vx = -y / np.sqrt(r2)
vy =  x / np.sqrt(r2)
""",
    "Double Vortex": """# two rotating centers
r1 = (x - 3.0)**2 + y**2 + 0.5
r2 = (x + 3.0)**2 + y**2 + 0.5
vx = -(y/np.sqrt(r1) + y/np.sqrt(r2))
vy =  ((x-3.0)/np.sqrt(r1) + (x+3.0)/np.sqrt(r2))
""",
    "Time Waves": """# time-dependent waving field
vx = np.sin(y*0.8 + t*1.3)
vy = np.cos(x*0.8 - t*0.9)
""",
    "Checker Flow": """# directional checkerboard
fx = (-2.0 * (np.floor(y) % 2.0) + 1.0)
fy = (-2.0 * (np.floor(x) % 2.0) + 1.0)
vx = fx
vy = fy
""",
    "Radial Sink": """# flow towards origin with swirl
r2 = x**2 + y**2 + 0.1
vx = -x/np.sqrt(r2) - 0.4*y
vy = -y/np.sqrt(r2) + 0.4*x
""",
}


# Main UI

class VectorEngineWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.base_title = "VectorEngine – Interactive Vector Field Engine"

        # Simulation
        self.system = ParticleSystem()

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(16)  # ~60 FPS

        # UI state
        self.is_paused = False
        self.speed_scale = 3.0
        self.dt = 0.02

        # Preset storage
        self.builtin_presets = PRESETS.copy()
        self.custom_presets = {}
        self.presets_path = Path(__file__).with_name("presets.json")
        self.load_presets_from_file()

        # File / editor state
        self.current_file_path = None
        self.is_dirty = False
        self._suppress_code_change = False

        # Menu references
        self.load_preset_menu = None
        self.pause_action = None

        self.init_ui()
        self.init_menubar()

        # Load and apply default preset
        self.apply_preset_code("Vortex")

        self.update_window_title()

    #  Presets I/O 

    def get_all_presets(self):
        presets = {}
        presets.update(self.builtin_presets)
        presets.update(self.custom_presets)
        return presets

    def load_presets_from_file(self):
        if not self.presets_path.exists():
            return
        try:
            with open(self.presets_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(k, str) and isinstance(v, str):
                        self.custom_presets[k] = v
        except Exception as e:
            print(f"Failed to load presets.json: {e}")

    def save_presets_to_file(self):
        try:
            with open(self.presets_path, "w", encoding="utf-8") as f:
                json.dump(self.custom_presets, f, indent=2)
        except Exception as e:
            self.log_to_console(f"Failed to save presets.json: {e}")

    def refresh_load_preset_menu(self):
        if self.load_preset_menu is None:
            return
        self.load_preset_menu.clear()
        all_presets = self.get_all_presets()
        for name in sorted(all_presets.keys()):
            act = QtWidgets.QAction(name, self)
            act.triggered.connect(lambda checked, n=name: self.apply_preset_code(n))
            self.load_preset_menu.addAction(act)

    #  Window title 

    def update_window_title(self):
        if self.current_file_path:
            name = Path(self.current_file_path).name
        else:
            name = "Untitled"
        star = " *" if self.is_dirty else ""
        self.setWindowTitle(f"{self.base_title} - {name}{star}")

    #  UI Setup 

    def init_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground((10, 10, 20))
        self.plot_widget.showGrid(x=False, y=False)
        self.plot_widget.setMenuEnabled(False)

        R = self.system.world_radius
        A = self.system.aspect
        self.plot_widget.setXRange(-R, R)
        self.plot_widget.setYRange(-R * A, R * A)
        self.plot_widget.setAspectLocked(True)

        self.scatter = pg.ScatterPlotItem(
            size=3,
            brush=pg.mkBrush(0, 255, 255, 180),
            pen=None,
        )
        self.plot_widget.addItem(self.scatter)

        self.toggle_button = QtWidgets.QToolButton()
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(True)
        self.toggle_button.setText("▶") 
        self.toggle_button.setToolTip("Hide/Show control panel")
        self.toggle_button.setFixedWidth(32)
        self.toggle_button.setStyleSheet(
            "QToolButton { "
            "background-color: #3c3f41; color: #ffffff; "
            "border: none; font-size: 18px; } "
            "QToolButton:hover { background-color: #4b4f52; }"
        )
        self.toggle_button.clicked.connect(self.on_toggle_panel)

        self.control_panel = self._create_controls()

        layout.addWidget(self.plot_widget, stretch=3)
        layout.addWidget(self.toggle_button, stretch=0)
        layout.addWidget(self.control_panel, stretch=1)

    def init_menubar(self):
        menubar = self.menuBar()

        #  File menu 
        file_menu = menubar.addMenu("&File")

        new_action = QtWidgets.QAction("New Field", self)
        new_action.triggered.connect(self.on_new_field)

        open_action = QtWidgets.QAction("Open Field...", self)
        open_action.triggered.connect(self.on_open_field)

        save_action = QtWidgets.QAction("Save Field", self)
        save_action.triggered.connect(self.on_save_field)

        save_as_action = QtWidgets.QAction("Save Field As...", self)
        save_as_action.triggered.connect(self.on_save_field_as)

        save_preset_action = QtWidgets.QAction("Save Preset...", self)
        save_preset_action.triggered.connect(self.on_save_preset)

        exit_action = QtWidgets.QAction("Exit", self)
        exit_action.triggered.connect(self.close)

        file_menu.addAction(new_action)
        file_menu.addAction(open_action)
        file_menu.addSeparator()
        file_menu.addAction(save_action)
        file_menu.addAction(save_as_action)
        file_menu.addSeparator()
        file_menu.addAction(save_preset_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        #  Presets menu 
        presets_menu = menubar.addMenu("&Presets")
        self.load_preset_menu = presets_menu.addMenu("Load Preset")
        self.refresh_load_preset_menu()

        #  Simulation menu 
        simulation_menu = menubar.addMenu("&Simulation")

        self.pause_action = QtWidgets.QAction("Pause", self)
        self.pause_action.triggered.connect(self.on_pause_action_triggered)

        sim_reset_action = QtWidgets.QAction("Reset Particles", self)
        sim_reset_action.triggered.connect(self.on_reset_particles)

        sim_center_action = QtWidgets.QAction("Center View", self)
        sim_center_action.triggered.connect(self.on_center_view)

        simulation_menu.addAction(self.pause_action)
        simulation_menu.addAction(sim_reset_action)
        simulation_menu.addAction(sim_center_action)

    def _create_controls(self):
        panel = QtWidgets.QFrame()
        panel.setFrameShape(QtWidgets.QFrame.StyledPanel)
        panel.setStyleSheet("QFrame { background-color: #3c3f41; }")
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        # Field editor label
        code_label = QtWidgets.QLabel("Field code (must set vx, vy):")
        self.code_edit = QtWidgets.QPlainTextEdit()
        self.code_edit.setMinimumHeight(200)
        self.code_edit.setStyleSheet(
            "background-color: #2b2b2b; color: #e5e7eb; "
            "font-family: Consolas, monospace; "
            "border: 1px solid #555555;"
        )
        self.code_edit.textChanged.connect(self.on_code_changed)
        v.addWidget(code_label)
        v.addWidget(self.code_edit, stretch=1)

        # Apply button
        apply_layout = QtWidgets.QHBoxLayout()
        self.apply_btn = QtWidgets.QPushButton("Apply Field")
        self.apply_btn.clicked.connect(self.on_apply_field)
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setStyleSheet("color: #c0c0c0; font-size: 11px;")
        apply_layout.addWidget(self.apply_btn)
        apply_layout.addWidget(self.status_label, stretch=1)
        v.addLayout(apply_layout)

        # Sliders
        self.particle_slider = self._slider_row(
            v,
            "Particles",
            1000, 20000, self.system.n_particles,
            self.on_particles_changed,
        )

        self.speed_slider = self._slider_row(
            v,
            "Speed",
            1, 100, int(self.speed_scale * 10),
            self.on_speed_changed,
            fmt=lambda val: f"{val/10.0:.1f}",
        )

        self.dt_slider = self._slider_row(
            v,
            "Time step",
            1, 50, int(self.dt * 100),
            self.on_dt_changed,
            fmt=lambda val: f"{val/100.0:.2f}",
        )

        # Buttons row
        btn_layout = QtWidgets.QHBoxLayout()
        self.reset_btn = QtWidgets.QPushButton("Reset Particles")
        self.reset_btn.clicked.connect(self.on_reset_particles)

        self.center_btn = QtWidgets.QPushButton("Center View")
        self.center_btn.clicked.connect(self.on_center_view)

        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.center_btn)
        v.addLayout(btn_layout)

        # Pause button
        self.pause_btn = QtWidgets.QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self.on_pause_toggled)
        v.addWidget(self.pause_btn)

        # Help text
        help_label = QtWidgets.QLabel(
            "Field code tips:\n"
            "• x, y are numpy arrays.\n"
            "• t is time, seed is a scalar.\n"
            "• Use np.sin, np.cos, etc.\n"
            "• Must assign: vx, vy."
        )
        help_label.setStyleSheet("color: #c0c0c0; font-size: 11px;")
        v.addWidget(help_label)

        # Console
        console_label = QtWidgets.QLabel("Console:")
        console_label.setStyleSheet("color: #c0c0c0; font-size: 11px;")
        self.console = QtWidgets.QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet(
            "background-color: #202020; color: #e5e7eb; "
            "font-family: Consolas, monospace; font-size: 11px; "
            "border: 1px solid #555555;"
        )
        v.addWidget(console_label)
        v.addWidget(self.console, stretch=1)

        self._apply_unity_style_to_children(panel)

        return panel

    def _apply_unity_style_to_children(self, panel):
        panel.setStyleSheet(
            "QFrame { background-color: #3c3f41; }"
            "QLabel { color: #f0f0f0; }"
            "QPushButton { "
            "  background-color: #4c4f51; color: #ffffff; "
            "  border: 1px solid #5a5d5f; padding: 4px 8px; "
            "}"
            "QPushButton:hover { background-color: #5b5f61; }"
            "QPushButton:pressed { background-color: #3c3f41; }"
            "QComboBox { "
            "  background-color: #2b2b2b; color: #ffffff; "
            "  border: 1px solid #555555; padding: 2px;"
            "}"
            "QSlider::groove:horizontal { "
            "  height: 4px; background: #2b2b2b; }"
            "QSlider::handle:horizontal { "
            "  width: 10px; background: #aaaaaa; margin: -4px 0; }"
        )

    def _slider_row(self, parent_layout, title, mn, mx, val, callback, fmt=str):
        label = QtWidgets.QLabel()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setMinimum(mn)
        slider.setMaximum(mx)
        slider.setValue(val)

        def on_change(v):
            label.setText(f"{title}: {fmt(v)}")
            callback(v)

        slider.valueChanged.connect(on_change)
        on_change(val)

        row = QtWidgets.QVBoxLayout()
        row.addWidget(label)
        row.addWidget(slider)
        parent_layout.addLayout(row)
        return slider

    def log_to_console(self, message: str):
        # Only log explicit things (apply + errors + actions we care about)
        if hasattr(self, "console") and self.console is not None:
            self.console.appendPlainText(str(message))
        else:
            print("[console]", message)

    #  Panel toggle

    def on_toggle_panel(self):
        if self.toggle_button.isChecked():
            # panel visible
            self.control_panel.show()
            self.toggle_button.setText("▶")  # OPEN → >
        else:
            # panel hidden, field goes wide
            self.control_panel.hide()
            self.toggle_button.setText("◀")  # CLOSED → <

    #  Dirty / code change 

    def on_code_changed(self):
        if self._suppress_code_change:
            return
        self.is_dirty = True
        self.update_window_title()

    #  Unsaved changes flow 

    def maybe_save_changes(self) -> bool:
        """Return True if it's okay to proceed (changes saved or discarded)."""
        if not self.is_dirty:
            return True

        mbox = QtWidgets.QMessageBox(self)
        mbox.setIcon(QtWidgets.QMessageBox.Question)
        mbox.setWindowTitle("Unsaved Changes")
        mbox.setText("You have unsaved changes to the current field.")
        mbox.setInformativeText("Do you want to save your changes?")
        mbox.setStandardButtons(
            QtWidgets.QMessageBox.Save |
            QtWidgets.QMessageBox.Discard |
            QtWidgets.QMessageBox.Cancel
        )
        mbox.setDefaultButton(QtWidgets.QMessageBox.Save)
        ret = mbox.exec_()

        if ret == QtWidgets.QMessageBox.Save:
            # If we already have a file, save directly to it
            return self.on_save_field()
        elif ret == QtWidgets.QMessageBox.Discard:
            return True
        else:
            return False  # Cancel

    def closeEvent(self, event):
        if self.maybe_save_changes():
            event.accept()
        else:
            event.ignore()

    #  File menu actions

    def on_new_field(self):
        if not self.maybe_save_changes():
            return
        self._suppress_code_change = True
        self.code_edit.clear()
        self._suppress_code_change = False
        self.current_file_path = None
        self.is_dirty = False
        self.update_window_title()
        self.status_label.setText("")
        self.log_to_console("New field created.")

    def on_open_field(self):
        if not self.maybe_save_changes():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Field",
            "",
            "Vector Engine Field (*.vefield)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                code = f.read()
            self._suppress_code_change = True
            self.code_edit.setPlainText(code)
            self._suppress_code_change = False
            self.current_file_path = path
            self.is_dirty = False
            self.update_window_title()
            self.status_label.setText("Loaded field.")
            self.log_to_console(f"Opened field: {path}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to open file:\n{e}")

    def save_current_file(self) -> bool:
        """Save to current_file_path directly."""
        if not self.current_file_path:
            return self.on_save_field_as()
        try:
            with open(self.current_file_path, "w", encoding="utf-8") as f:
                f.write(self.code_edit.toPlainText())
            self.is_dirty = False
            self.update_window_title()
            self.log_to_console(f"Saved field: {self.current_file_path}")
            return True
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to save file:\n{e}")
            return False

    def on_save_field(self) -> bool:
        """File → Save Field: overwrite if open, else Save As."""
        if self.current_file_path is not None:
            return self.save_current_file()
        else:
            return self.on_save_field_as()

    def on_save_field_as(self) -> bool:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Field As",
            "",
            "Vector Engine Field (*.vefield)"
        )
        if not path:
            return False
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.code_edit.toPlainText())
            self.current_file_path = path
            self.is_dirty = False
            self.update_window_title()
            self.log_to_console(f"Saved field: {path}")
            return True
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to save file:\n{e}")
            return False

    def on_save_preset(self):
        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Save Preset",
            "Preset name:"
        )
        if not ok:
            return
        name = name.strip()
        if not name:
            return

        all_presets = self.get_all_presets()
        if name in all_presets:
            QtWidgets.QMessageBox.warning(
                self,
                "Preset Exists",
                "A preset with that name already exists.\nPlease choose another name."
            )
            return

        self.custom_presets[name] = self.code_edit.toPlainText()
        self.save_presets_to_file()
        self.refresh_load_preset_menu()
        self.log_to_console(f"Preset '{name}' saved to presets.json.")

    #  Presets logic 

    def apply_preset_code(self, name: str):
        all_presets = self.get_all_presets()
        code = all_presets.get(name, "")
        self._suppress_code_change = True
        self.code_edit.setPlainText(code)
        self._suppress_code_change = False
        self.current_file_path = None
        self.is_dirty = False
        self.update_window_title()
        self.log_to_console(f"Preset '{name}' applied.")
        self.on_apply_field()

    #  Apply field 

    def on_apply_field(self):
        code = self.code_edit.toPlainText()
        self.status_label.setText("")
        self.log_to_console("Applying field...")
        try:
            func = compile_field(code, log_callback=self.log_to_console)
            self.system.set_field_func(func)
            self.status_label.setText("Field applied ✔")
            self.status_label.setStyleSheet("color: #22c55e; font-size: 11px;")
            self.log_to_console("Field compiled and applied successfully.")
        except Exception as e:
            self.status_label.setText(str(e))
            self.status_label.setStyleSheet("color: #ef4444; font-size: 11px;")
            self.log_to_console(f"Failed to apply field: {e}")

    #  Simulation menu

    def on_pause_action_triggered(self):
        # toggle via the button so UI stays in sync
        self.pause_btn.toggle()

    #  Slider and buttons

    def on_particles_changed(self, value):
        self.system.set_n_particles(value)

    def on_speed_changed(self, value):
        self.speed_scale = value / 10.0

    def on_dt_changed(self, value):
        self.dt = value / 100.0

    def on_reset_particles(self):
        self.system.reset_particles()
        self.log_to_console("Particles reset.")

    def on_center_view(self):
        R = self.system.world_radius
        A = self.system.aspect
        self.plot_widget.setXRange(-R, R, padding=0.02)
        self.plot_widget.setYRange(-R * A, R * A, padding=0.02)

    def on_pause_toggled(self, checked):
        self.is_paused = checked
        text = "Resume" if checked else "Pause"
        self.pause_btn.setText(text)
        if self.pause_action is not None:
            self.pause_action.setText(text)

    #  Timer

    def on_timer(self):
        if not self.is_paused:
            self.system.step(self.dt, self.speed_scale)

        pos = self.system.positions
        self.scatter.setData(pos[:, 0], pos[:, 1])

# Main

def main():
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)

    # Slight global Unity-ish background
    app.setStyleSheet("QMainWindow { background-color: #2b2b2b; }")

    win = VectorEngineWindow()
    # Start maximized for the “engine” feel
    win.showMaximized()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
