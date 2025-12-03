# VectorEngine – Interactive Vector Field Simulation Engine

![VectorEngine Screenshot](assets/screenshot.png)

VectorEngine is a standalone Python desktop application for exploring 2D vector fields through real-time particle simulation.  
Inspired by tools like *fieldplay*, this engine provides a full editor, live visualization, presets, and file I/O — all designed to make vector fields intuitive, visual, and interactive.

---

## ✨ Features

### 🎨 Real-time Particle Simulation
- Thousands of particles rendered at ~60 FPS.
- Adjustable particle count, speed, and time step.
- Center and reset view controls.

### 🧠 Built-in Field Editor
This is where you write and modify vector field definitions.  
The editor supports Python-like expressions that compute:

```python
vx = ...
vy = ...
```

With access to:
`x`, `y`, `t`, `np`, `math`, `sin`, `cos`, `tan` etc.

Changes can be applied instantly using **Apply Field**, allowing rapid experimentation.

### 📁 Field Workspace
VectorEngine includes a full editor-style file workflow:

- **New Field**
- **Open Field…**
- **Save Field**
- **Save Field As…**
- Save protection with **Save / Discard / Cancel** dialogs  

This makes the engine behave like a proper standalone application rather than a single script.

### 📚 Preset Management
- Several built-in presets (Vortex, Double Vortex, Time Waves, etc.).
- Save your own presets into `presets.json`.
- Load presets through **Presets → Load Preset**.

### 🧰 Simulation Menu
- Pause / Resume simulation  
- Reset particles  
- Center view  

### 🖥️ UI / UX
- Collapsible side panel for cleaner workspace  
- Integrated editor and simulation tools  
- Live console for compilation messages, warnings, and errors  

---

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/patel-uday/vector-engine.git
cd vector-engine
```

### 2. Install dependencies
```bash
pip install pyqt5 pyqtgraph numpy
```

---

## ▶️ Running the App
```bash
python vector_engine.py
```

---

## 📝 Field Code Basics

Each field must define two components:

```python
vx = ...
vy = ...
```

Available helpers include:
- `x`, `y` — particle positions  
- `t` — simulation time  
- `seed` — slowly changing scalar  
- `np`, `math`, trig functions, etc.

### Example:
```python
r2 = x**2 + y**2 + 0.1
vx = -y / np.sqrt(r2)
vy =  x / np.sqrt(r2)
```

---

## 🔖 Presets

### Loading
**Presets → Load Preset → (choose one)**  
Automatically loads the preset code into the editor and applies it.

### Saving
**File → Save Preset…**  
Saves the currently open code block into `presets.json` (auto-created if missing).

---

## 📂 The `.vefield` Format

VectorEngine uses a small, human-readable file type with the extension **`.vefield`**.

VectorEngine uses the `.vefield` extension for saving and loading field definitions.
These files contain only the vector-field code from the editor, making them easy to save, share, and reopen.
The format is custom to this application but is stored as plain text.


---
