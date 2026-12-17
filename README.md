# FalcoCV — Industrial Machine Vision for the Desktop

[![Release](https://img.shields.io/github/v/release/jaesc/falcocv?label=release)](https://github.com/jaesc/falcocv/releases/latest)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey)](#download-falcocv)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![CI](https://github.com/jaesc/falcocv/actions/workflows/ci.yml/badge.svg)](https://github.com/jaesc/falcocv/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/falcocv/ui/assets/logo_lockup_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="src/falcocv/ui/assets/logo_lockup_light.png">
  <img src="src/falcocv/ui/assets/logo_lockup_light.png" alt="FalcoCV" width="380">
</picture>

**Build industrial inspection pipelines on your desktop, from classic 2D vision
to depth/3D analysis and browser-based operator dashboards.**

FalcoCV is a workflow-driven machine vision environment: connect vision tools,
tune them on real images with live overlays, and deploy an HMI to a web
dashboard when the inspection is ready. The standalone app includes Python, Qt,
OpenCV, ONNX Runtime, the native kernel and the models — no Python installation
required.

> FalcoCV is actively developed: features and interfaces evolve, and you may
> occasionally run into rough edges. Bug reports and feature requests are welcome.

## Download FalcoCV

### [⬇ Download the latest release](https://github.com/jaesc/falcocv/releases/latest)

| Platform | Package |
|---|---|
| **Windows 10/11 x64** | `FalcoCV-<version>-windows-x64-setup.exe` (installer) or `FalcoCV-<version>-windows-x64.zip` (portable) |
| **Linux x86_64** | `FalcoCV-<version>-linux-x86_64.AppImage` or `FalcoCV-<version>-linux-x86_64.zip` |
| **Python integration** | `pip install falcocv` — see [Python package](#python-package-for-development--integration) |

The standalone bundle requires no Python installation. Linux builds target
glibc 2.34+ (Ubuntu 22.04+, Debian 12+, RHEL 9+). Every release includes
`SHA256SUMS.txt`; Linux assets and the checksum file are signed with the FalcoCV
GPG key. See [`docs/DOWNLOAD.md`](docs/DOWNLOAD.md) for file names, checksums and
verification commands.

**First run:** launch `FalcoCV`, open or build a job, and press **Run**. A
ready-made demonstration job lives in the repository at
[`examples/demo_inspection.cvj`](examples/demo_inspection.cvj).

![FalcoCV Vision Editor](docs/images/vision-editor.png)

*Vision Editor with the demo inspection job: ordered workflow, annotated
result and per-tool timing.*

## What You Can Do

- **Build inspection workflows without code** — drag tools into an ordered
  pipeline, connect typed image/plane/results ports and see overlays and
  per-tool timings immediately. Save jobs as portable `.cvj` files.
- **Inspect and measure parts** — filters, color range, edge detection, blob
  detection, template and edge-based shape matching, barcode/QR/DataMatrix/ArUco,
  OCR, caliper line/circle fitting and table-driven measurements.
- **Work in part coordinates** — fixture system, rotated and fixture-relative
  ROIs, vector overlays and persistent workspace layout.
- **Transform images** — rotate, scale, translate, affine and perspective
  warps using static or dynamic point pairs.
- **Analyze depth and 3D** — FCD v3 calibrated depth files, depth/range import,
  point-cloud generation and export, plane fitting, height-blob segmentation
  and an interactive 3D viewer.
- **Add machine learning** — ONNX classifier and unsupervised anomaly detection
  tools alongside the classic vision toolset.
- **Script and debug** — embedded Python Script tool with breakpoints, stepping
  and variable inspection, plus user package installation in the standalone app.
- **Deploy operator HMIs** — visual HMI Designer, web dashboard/server, job
  slots and a communications runtime with Omron, Beckhoff ADS, Siemens S7,
  ADLINK DASK, Modbus TCP and OPC UA drivers.

| Area | Included tools |
|---|---|
| **Acquisition** | Image Loader, Depth/Range Loader (FCD v3, TIFF, PNG, BMP, JPEG), GigE/USB3 Vision cameras via Harvesters |
| **Processing** | Filters, Image Calculator, Color Range, Image Transform, Histogram, Edge Detection, Fixture Overlay, Image File Writer |
| **Inspection** | Blob Detector, Template Match, Shape Match, Barcode Decoder, OCR, Measurement, Line Fit, Circle Fit |
| **3D** | Plane Fitter, Height Blobs 3D, 3D point-cloud viewer |
| **Machine Learning** | Classifier, Anomaly Detector (ONNX Runtime) |
| **Logic & HMI** | Python Script with debugger, Block, HMI Designer, FastAPI web dashboard, communications and Modbus/OPC UA servers |

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/images/vision-3d.png" alt="FalcoCV 3D point-cloud viewer"></td>
    <td width="50%"><img src="docs/images/hmi-designer.png" alt="FalcoCV HMI Designer"></td>
  </tr>
  <tr>
    <td><b>3D analysis</b><br>Interactive point-cloud viewer with a world-space
      ROI and world-coordinate navigation.</td>
    <td><b>HMI Designer</b><br>Job slots, dashboard widgets, live preview and
      deployment controls.</td>
  </tr>
  <tr>
    <td><img src="docs/images/hmi-dashboard.png" alt="FalcoCV HMI dashboard preview"></td>
    <td><img src="docs/images/hmi-servers.png" alt="FalcoCV Modbus and OPC UA server mappings"></td>
  </tr>
  <tr>
    <td><b>HMI dashboard</b><br>Operator view with verdict, measurement and
      runtime log (preview data).</td>
    <td><b>Communications servers</b><br>Explicit Modbus TCP and OPC UA mappings
      exposed from HMI communications tags.</td>
  </tr>
</table>

Screenshots are generated from the bundled demo project by
[`scripts/capture_readme_screenshots.py`](scripts/capture_readme_screenshots.py).
The 3D view uses a synthetic point cloud; the HMI dashboard image is the
Designer preview with representative runtime values.

## Demo

`examples/demo_inspection.cvj` locates a bracket with **Shape Match**, uses it as
a **fixture**, counts the two through-holes with **Blob Detector** and measures
their distance with **Measurement**:

![Demo result](examples/result_ok.jpg)

The demo dataset contains 14 synthetic images: 10 OK (including cosmetic
scratches and stains) and 4 NG (missing, blocked, extra or wrongly spaced
holes). It is fully reproducible — see [`examples/README.md`](examples/README.md).

Run the demo headlessly after cloning the repository:

```bash
git clone https://github.com/jaesc/falcocv.git
cd falcocv
falcocv run examples/demo_inspection.cvj --output results.json
# Standalone bundle console executable:
# FalcoCVCLI run examples/demo_inspection.cvj --output results.json
```

To inspect all 14 frames with overlays, open the job in the Vision Editor.

## Python Package (for Development & Integration)

The standalone release is the recommended way to use FalcoCV. The Python
package is intended for development, automation and embedding FalcoCV in Python
workflows.

[![PyPI](https://img.shields.io/pypi/v/falcocv)](https://pypi.org/project/falcocv/)
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://pypi.org/project/falcocv/)

```bash
python -m pip install falcocv
```

- Supported Python: **CPython 3.13.x**. Platforms: Windows x86_64 and Linux
  x86_64 (glibc 2.34+).
- The native kernel ships inside the wheel; no compiler is needed.
- On Windows, install the Microsoft Visual C++ 2015–2022 Redistributable (x64)
  for ONNX Runtime and the native kernel.
- ONNX models are not bundled in the wheel; they download on first use to
  `%APPDATA%/FalcoCV/models` (Windows) or `$XDG_DATA_HOME/FalcoCV/models`
  (Linux). Pre-download with `falcocv download-models`. Set
  `FALCOCV_MODELS_DIR` to use an offline folder, or `FALCOCV_MODELS_URL` to use
  a mirror.
- Without a prebuilt wheel, `pip` builds from the sdist and needs Python 3.13,
  CMake 3.20+ and a C++17 compiler.

### Optional Extras

```bash
pip install "falcocv[plc]"        # Omron (aphyt), Beckhoff ADS (pyads), Siemens S7 (python-snap7)
pip install "falcocv[protocols]"  # Modbus TCP and OPC UA clients/servers
```

The standalone bundle includes the communications drivers. Vendor libraries
such as ADLINK DASK or Beckhoff `TcAdsDll.dll` are resolved from the system,
`FALCOCV_NATIVE_DIR`, `%APPDATA%/FalcoCV/native/<driver>` or an explicit driver
path. Hardware setup, addressing and server security notes are documented in
[`docs/COMMS.md`](docs/COMMS.md).

### Python Commands

| Command | What runs |
|---|---|
| `falcocv` or `python -m falcocv` | Vision Editor (desktop) |
| `falcocv-server` | Web server / dashboard |
| `falcocv-hmi` | Standalone HMI Designer |
| `falcocv run job.cvj --output results.json` | Run a job headlessly |
| `falcocv download-models` | Download or repair ONNX models |
| `falcocv self-test` | Installation smoke test |

The web dashboard is served at `http://localhost:8000`; HMI pages are
available at `http://localhost:8000/?id=<project_id>`.

## Documentation

- [Download & verification](docs/DOWNLOAD.md)
- [Standalone bundle and installers](docs/STANDALONE.md)
- [Communications runtime and drivers](docs/COMMS.md)
- [Depth formats and FCD v3](docs/DEPTH_FORMATS.md)
- [3D conventions](docs/3D_CONVENTIONS.md)
- [HMI context](docs/HMI_CONTEXT.md)
- [Overlays and ownership](docs/OVERLAYS.md)
- [Architecture](ARCHITECTURE.md)
- [Demo dataset and pipeline](examples/README.md)

The in-app **Help** dialog documents every tool, parameter, result field and
application workflow.

## Development

```bash
git clone https://github.com/jaesc/falcocv.git
cd falcocv
python -m pip install -e ".[dev]"
pytest -q --ignore=tests/test_trainer_equivalence.py
```

An editable install builds the native kernel through `scikit-build-core`. To run
directly from the source tree, build the kernel once and point `PYTHONPATH` at
`src`:

```bash
build_kernel.bat          # Windows
./build_kernel.sh         # Linux/macOS

set PYTHONPATH=src        # Windows
export PYTHONPATH=src     # Linux/macOS
python -m falcocv
```

### Native Kernel

The native C++ kernel (`cpp/kernel/`) is intentionally small and has no OpenCV
dependency; it covers measured hot paths (point-cloud generation, plane fitting
and shape matching). The rest of the tools use OpenCV/NumPy.

```bat
build_kernel.bat            :: configure + build + deploy to cpp/bin
build_kernel.bat --rebuild  :: clean cache first
build_kernel.bat --clean    :: remove artifacts
```

```bash
./build_kernel.sh
```

Requirements: CMake 3.20+, a C++17 compiler, pybind11 and OpenMP. On Windows,
Visual Studio 2022 with the "Desktop development with C++" workload is enough.
No OpenCV build is required.

### Testing

```bash
pytest -q --ignore=tests/test_trainer_equivalence.py

pytest -q -m integration   # headless workflows, jobs, barcode, depth
pytest -q -m ui            # offscreen Qt config dialogs / main window
pytest -q -m web           # FastAPI / HMI endpoints
falcocv self-test          # installation smoke test (also works from a wheel)
```

The suite covers the workflow engine, vision tools, UI (offscreen Qt) and
web/HMI endpoints. The trainer-equivalence test needs the optional training
toolchain (torch/timm) and is excluded.

### Architecture

```text
src/falcocv/
├── core/        Workflow engine, VisionImage, overlays, ROI, model resolver
├── tools/       Vision tools
├── ui/          PyQt6 widgets, viewers, ROI editors, HMI designer
├── web/         FastAPI server, HMI workers, dashboard
├── comms/       devices, tags, PLC/protocol drivers, Modbus/OPC UA servers
├── main.py      Vision Editor
├── hmi_designer.py  standalone HMI Designer
├── cli.py       `falcocv` / `python -m falcocv`
└── version.py   single source of truth for the package version

cpp/kernel/      Native kernel (no OpenCV)
tests/           Pytest suite
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the module layout and
[`benchmarks/`](benchmarks/) for the performance harness.

## Code Signing Policy

Windows binaries are currently unsigned. The SignPath Foundation application
was declined until the project has broader adoption; FalcoCV plans to reapply
when eligible. Linux release assets and `SHA256SUMS.txt` are signed with the
FalcoCV release GPG key
([`docs/FALCOCV_GPG_KEY.asc`](docs/FALCOCV_GPG_KEY.asc), fingerprint
`3F5717C512E646A37E22D6B7B2BE6A6DB85C6837`). See
[`docs/DOWNLOAD.md`](docs/DOWNLOAD.md) for verification commands.

FalcoCV does not collect telemetry; it only connects to the devices and
endpoints configured by the user. See [`docs/PRIVACY.md`](docs/PRIVACY.md).

## License

FalcoCV is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

FalcoCV is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See [`LICENSE`](LICENSE) for the full text.
