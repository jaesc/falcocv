# FalcoCV — Context Summary

Industrial machine vision framework. Python + PyQt6 + OpenCV 5, with a small
native kernel for the two measured C++ hot paths.

## Architecture

```
src/falcocv/
  core/        → workflow engine, VisionImage, overlays, ROI, depth/3D helpers
  tools/       → vision tools: logic.py (processing) + config.py (PyQt6 widget)
  ui/          → PyQt6 widgets, viewers, ROI editors, HMI designer
  web/         → FastAPI + HMI worker subprocesses + dashboard
  main.py      → Vision Editor entry point
  cli.py       → `falcocv` / `python -m falcocv`
  version.py
cpp/kernel/    → _falco_kernel (pybind11, NO OpenCV):
                 · generate_pointcloud
                 · plane_fit (LSQ/RANSAC)
tests/         → pytest suite
cpp/bin/       → local kernel build output (gitignored)
```

### Rules
- **FalcoCV is the product.** All tool work, fixes, benchmarks and discussions
  are framed at the tool/framework level: general behavior, parameters and
  regressions. A job, dataset or image is only a way to reproduce a general
  behavior; never tune or design around a specific job unless the user
  explicitly asks for a job-specific change.
- Use **Python/OpenCV/NumPy** for tools unless a measured benchmark shows a
  meaningful (>1.5× end-to-end) win.
- C++ is reserved for **point-cloud generation**, **plane fitting** and
  measured shape-matching hot paths. Any new C++ hot path must ship with a
  benchmark and live in `cpp/kernel`, not in the old `_cv_core` architecture.
- The kernel exposes **dict→dict / ndarray functions**, never `BaseTool`,
  `VisionImage`, overlays or `data_changed` logic.
- `_falco_kernel` must not depend on OpenCV. OpenCV comes from
  `opencv-python` for Python code.
- Models are **not** in the wheel. `core/models.py` resolves/downloads them on
  first run (`%APPDATA%/FalcoCV/models`, `$XDG_DATA_HOME/FalcoCV/models`).

## Key pitfalls (do not repeat)

- **Point-cloud Z convention** → `z = depth * z_res + z_offset` (not minus).
  X is mirrored: `x = (img_width - 1 - col) * x_res` so image-left maps to
  world +X and the default isometric 3D camera looks natural.
- **Point-cloud stride** → `step = ceil(sqrt(total_pixels / target_points))`;
  a Python fallback lives in `core.pointcloud_utils.generate_pointcloud`.
- **PlaneFitter ROIs** → ROIs are stored in fixture coordinates and converted
  to absolute image coordinates before calling the kernel. The kernel converts
  image centers to world coordinates and negates the angle (Qt clockwise
  convention vs world axes).
- **Plane polygon Z range** → use the depth range of the **whole image**, not
  the ROI, so the overlay spans the image.
- **Overlay flow** → `inherit_overlays_from` copies layers (no shared lists).
  Correct flow: inherit → claim the layer with
  `get_overlay_layer("default", source_tool=self.name)` → clean elements whose
  `source_tool` is this tool → add new overlays → `_copy_overlays_to_input`.
  Never accumulate. Claiming is mandatory: `add_roi()/add_contour()/add_text()`
  copy `layer.source_tool` into each element, and `_copy_overlays_to_input`
  filters by `element.source_tool`, so an unclaimed inherited layer tags the
  new overlays with the upstream tool's name and they are silently dropped.
  `composite_roi_to_full(..., source_tool=...)` does the same for ROI borders.
  Full rules: `docs/OVERLAYS.md`.
- **Overlay rendering** → render only in visible viewers; never rasterize into
  the image buffer; keep overlays as mathematical primitives.
- **ROI helpers** accept 4- or 5-element ROIs (`[x,y,w,h]` or `[x,y,w,h,a]`).
- **Fixture flow** -> every tool that acts as a fixture (TemplateMatch,
  ShapeMatch, BarcodeDecoder, FixtureOverlay) must call
  `VisionImage.apply_fixture(..., use_x/use_y/use_angle)`: it replaces only the
  selected components and keeps the rest of the input fixture, and normalises
  the angle to [-180, 180]. Never assign `out.x/.y/.angle` by hand. FixtureOverlay
  exposes the same `fixture_use_*` params (no `act_as_fixture` toggle) and hides
  world-space overlays, which carry no image-plane pose. ROI-only crops start a
  new frame with an identity fixture by design.
- **ROI crops with rotated fixtures** → `get_roi_data()` and
  `composite_roi_to_full()` must resolve the ROI origin with
  `fixture_to_image()`. An upright ROI drawn on a rotated fixture is stored as
  `ra = -fixture.angle`, so `total_angle == 0` while the fixture still moves
  the ROI; `x + rx` is only valid when the fixture has no rotation. The
  axis-aligned path slices at `int(fixture_to_image(...)[0:2])` (no resampling)
  so crop and composite round-trip losslessly.
- **Filters on depth** → scrub NaNs, preserve float32 output; Canny/CLAHE/
  equalize normalize float32 to uint8 internally; invert float32 with
  `(max+min)-img`.
- **Filters empty chain** -> with no enabled filter (or no filters at all) and
  `Full Image` / `output_dtype="same"`, `FiltersTool` publishes the input
  `VisionImage` by reference: no pixel copy, no NaN scan and no cloud
  regeneration.  Do not reintroduce an unconditional `np.nan_to_num` or
  `propagate_3d(regenerate=True)`; both cost hundreds of ms on 80 MP frames.
  A partial ROI with `show_overlays` wraps the same buffer (no copy).
- **Filters output dtype** -> `output_dtype="same"` keeps float32 depth.  Set
  it to `uint8` for grayscale/threshold views of a range image; otherwise the
  chain casts 8-bit results back to float32.  `color_conversion` gray and
  `threshold` normalise float range images to 0..255 first.
- **Pixel Map filter** -> stores the final transfer curve, not edit history:
  `points` (duplicate x = vertical step) + `domain` + `preserve_invalid`.
  Integer images use a dtype-range LUT (`cv2.LUT`); float range images are
  evaluated per segment and keep values outside the domain unchanged.  The
  right-hand value wins at a shared boundary.  `preserve_invalid` keeps 0/NaN
  untouched on float inputs so the depth cloud stays clean.  The editor
  (`tools/filters/pixel_map_editor.py`) only mutates the curve; the runtime
  never depends on how it was built.
- **Color Range** -> `tools/color_range/` (`ColorRange`, prefix `[CRNG]`,
  Processing) segments 8-bit images in OpenCV HSV.  Grayscale is treated as
  neutral colour (`H=0, S=0, V=intensity`); non-uint8 inputs are rejected.
  `h_min > h_max` intentionally encodes hue wrap across 0/179 (reds), while
  inverted `s_min > s_max` or `v_min > v_max` selects nothing.  Order is
  optional Gaussian blur -> HSV `inRange` -> open -> close -> optional
  invert.  The binary mask is always full-size and composited with
  `core.roi_utils.composite_mask_to_full()`; ROI coordinates are
  fixture-relative, result centroid/bbox are image-space, and `coverage` is
  the matched fraction of the processed ROI (0..1).  Output pixels are
  unchanged, overlays follow the normal claim/clean/copy flow, 3D is
  propagated without regeneration, and the config color picker centers the
  range at hue ±10 and S/V ±60 around the sampled pixel.  The translucent
  mask overlay (`OverlayType.MASK`) stores a reference to the same mask buffer
  (full mask for Full Image, ROI mask for ROI Only) and is rendered only as
  an alpha-tinted viewer primitive; it is not a selectable ROI.  Keep the web
  encoder JSON-safe by sending the mask as a tinted PNG payload, and keep
  viewer pixmaps at display resolution.
- **Image Transform** -> `tools/image_transform/` (`ImageTransform`, prefix
  `[XFRM]`, Processing).  Public rotation angles follow the framework
  convention (positive = clockwise on screen).  Modes are Rotate, Scale,
  Translate, Affine (3 point pairs) and Perspective (4 point pairs); both
  sides of a pair accept symmetric Static or Dynamic references.  Static
  `Fixture` points are mapped once through the input fixture to image pixels;
  static `Image` points and Dynamic overlay points (POINT/AXES/CIRCLE/ROI/LINE
  centers) are already image-space and must never be fixture-corrected twice.
  Degenerate/collinear pairs and homographies crossing the image horizon must
  error explicitly.  Rotate/Scale Auto and Custom output recenter the
  transformed content; Translate/Affine/Perspective reject Auto output and
  use explicit pixel coordinates.  The input fixture pose and all 2D overlays
  are transformed with the same forward matrix (MASK is alpha-warped; ROI and
  CIRCLE become POLYGON under non-similarity transforms); transformed overlays
  are never copied back to the input.  Identity transforms publish the input
  by reference, and depth inputs regenerate their 3D cloud when present.
- **Image File Writer** -> `tools/image_file_writer/` (`ImageFileWriter`,
  prefix `[SAVE]`, Processing) is a passthrough image sink.  Standard formats
  (PNG/JPEG/BMP/TIFF) save 8-bit visuals; depth 2D inputs use FCD v3 or raw
  uint16 PNG/TIFF and reject JPEG/BMP.  FCD conversion rounds fractional
  counts, maps NaN/Inf/<=0 to invalid 0, rejects >65535, rebuilds a clean v3
  header from the current VisionImage calibration (never copies stale FCD
  shape/dtype/version fields), and is verified through `DepthRangeLoader`.
  `PLY` is a primary format (writes `<base>.ply` instead of an image; chain
  two writers for FCD + PLY) using existing `_3d_data` without mutating it or
  generating a local cloud from depth/calibration without attaching it.
  Companion results files share the resolved base name (`<base>.json/.csv`),
  succeed or fail atomically, and output image is always the input reference
  with overlays, calibration and 3D data untouched.  The config shows only
  applicable options: JPEG quality for JPEG, Save overlays for visual formats
  (hidden for FCD/raw depth), PLY options only for PLY (Max points hidden when
  `_3d_data` exists), and Results file format only while Save results is
  checked.  Filename templates support `{tool}`, `{name}`, `{counter}`,
  `{timestamp}`, `{date}`, `{time}`, `{width}`, `{height}` and reject path
  separators; `{timestamp}` is `YYYYMMDD_HHMMSS_ffffff` (microseconds) and the
  help page renders the token format table via the generic `tables` entry
  support.  Auto-increment checks all planned companion files before choosing
  a suffix.
- **Exact image math** -> ImageCalculator `add`/`subtract`/`abs_diff`/
  `add_constant` use OpenCV saturated ops (bit-exact).  `multiply` uses an
  exact `uint16` product and integer `// 255` (same truncation as the old
  float64 result; `multiply_constant` keeps its 256-entry LUT).  Do not
  replace them with `cv2.multiply(scale=...)` or `convertScaleAbs`, which
  round.  `divide` and `weighted_add` keep their `float64` arithmetic in
  place; do not switch them to `float32` or OpenCV `addWeighted` without
  exhaustive bit-exact tests.  Filters `color_conversion` uses
  `cv2.extractChannel` (same values as `cv2.split`) and Sobel magnitude must
  not apply `np.abs` (`cv2.magnitude` is already non-negative).
- **Point-cloud bbox** -> `ensure_pointcloud_data` asks the native kernel for
  `bbox_center`/`bbox_size` in the same OpenMP pass; it costs ~1 ms on 13 MP
  and prevents the viewer from scanning the whole cloud in Python.
- **Height Blobs 3D seed filter** -> keep a component by testing `seeds` inside
  its bounding box, never by indexing `keep_lut[labels]` over the whole crop
  (32 ms on 13 MP).  The height map is evaluated in place but must keep the
  original `(world_x*nx + world_y*ny) + z*nz - distance` float32 order for a
  bit-exact result.
- **Caliper scans** -> precompute the derivative-of-Gaussian kernel once and
  batch every station into a single `cv2.remap`.  Build the maps with the
  original `base + u*Q + v*S` order so the float32 pixels stay bit-exact.
- **RANSAC median** -> derive the median from the already sorted residuals;
  calling `np.median` again repeats a partition on every iteration.
- **Histogram stats** -> integer `Auto` histograms have one bin per value, so
  mean/std/min/max come from `hist` and match the image bit for bit.  Float
  range images keep the exact finite-array stats: a 256-bin histogram shifts
  the standard deviation by ~0.01 mm.
- **plane_fit rotated ROIs** -> `ROI3D` stores precomputed `ca`/`sa`;
  `point_in_roi_xy` runs once per cloud point and must never call
  `std::cos`/`std::sin` inside that loop.
- **Histogram on depth** → support float32/NaN with a finite min/max range;
  never call `np.iinfo` on a float dtype.
- **Barcode Auto** → try the fast 1D path first (downscaled pyzbar, then
  zxing), then QR/DataMatrix/ArUco only if needed. zxing MicroQR enum names
  differ between versions; look them up dynamically.
- **DataMatrix** → pylibdmtx uses a bottom-left origin; flip contour Y only.
- **3D ROIs** → stored in fixture coordinates; convert with
  `image_to_fixture()` before storing and `fixture_to_image()` before drawing.
- **3D ROI handles** → large, filled, drawn without depth test; add a center
  handle so they remain usable in dense clouds.
- **3D draw fallback** → if point-picking and plane back-projection both fail,
  show a tooltip and abort; never keep an old ROI silently.
- **`zero_as_invalid` default True** → depth `0` is invalid for point clouds;
  avoid phantom floor planes. Depth images displayed in 2D are normalized to
  0 after cloud generation.
- **3D camera** → default isometric camera `azimuth=45°, elevation=30°`.

- **ShapeMatch scope** -> edge/shape matching only.  Hybrid (NCC/ECC) was
  removed; grayscale matching belongs to TemplateMatch.  There is no mode
  switch, no grayscale fallback and no legacy model compatibility.
- **ShapeMatch solver** -> the native kernel is required; there is no Python
  coarse fallback.  The fused vote proposes poses; edge distance, gradient
  alignment and ICP refine them, including occluded parts.  Results carry
  `solver="geometry"`, `visible_fraction` and `warnings`; `ncc_score` and
  `ecc_cc` were removed.
- **ShapeMatch model v4** -> `model_b64` is v4 only; v3 and older are rejected
  and must be retrained.  It stores features, `edges`, manual flags, the mask,
  edge/filter parameters, training ROI/token and Canny metadata, but **not**
  `gray`/`color`.  Preview and the manual feature editor regenerate them from
  `train_image_b64` + `train_roi` via `_ensure_preview_templates()`; matching
  never needs grayscale.  Training ROI is fixture-relative and supports
  rotation.  Do not add TemplateMatch-only parameters (`angle_step`,
  `scale_step`, `use_pyramid`, ...).
- **ShapeMatch training model** -> changing any training parameter, ROI, mask or
  training image marks the model **STALE** and blocks matching until retrained.
  The Canny→top-10 % Sobel fallback is allowed but shown in the training status.
- **ShapeMatch feature coverage** -> automatic training seeds one feature per
  active 32 px cell, then fills the remaining `max_features` budget by gradient
  magnitude with an adaptive per-cell cap (`ceil(2 * budget / active_cells)`).
  The same selection is used for the 500-feature vote subset and for
  `reset_auto_selection`. It must not silently reduce the feature budget.
- **ShapeMatch manual feature editing** -> the editor works on the stored
  Canny/fallback candidates after mask and `min_gradient`. The fixed
  `max_features` budget is enforced; manual flags are stored in the model as
  provenance only. The final selected set is authoritative: manual features do
  not get global priority in the vote subset, and a manual feature in a covered
  cell competes by the same coverage/magnitude rule as an automatic one.
  Changing any training parameter, ROI, mask or training image invalidates the
  manual selection. The normal preview only shows the final selection.
- **ShapeMatch coarse voting** -> the vote factor depends on the template only
  (`min_template // 96`, capped at 4x), never on the ROI area.  Cap scene edges
  with a fixed **48-edge quota per 32 px cell**, independent of the cell count;
  a global target divided by cells starves the part as the ROI grows.  Keep 32
  peaks per hypothesis (up to 1024 candidates) and use up to 500 model
  features selected by the same spatial coverage + magnitude rule.  Full
  gradients, Canny and the distance map stay lazy.
- **ShapeMatch fused vote** -> `shape_match_vote_fused` is the only vote entry
  point.  It takes the int16 `cv2.spatialGradient` gx/gy and the Canny mask,
  computes magnitude/orientation, applies the 32 px / 48-edge cap and runs the
  vote in one native call.  The legacy `shape_match_vote` binding, the Python
  coarse vote, `_cap_scene_edges` and the
  `FALCOCV_SHAPE_MATCH_FUSED_VOTE` opt-out were removed.  Measured: 1 MP
  50.9 -> 35.2 ms, 2.7 MP 104.1 -> 59.8 ms.
- **ShapeMatch training noise filter** -> `edge_filter_mode` (`auto`/`manual`)
  and `edge_filter_min_area` discard small Canny components before feature
  selection.  Auto = `max(8, min(0.10 * largest_component,
  0.0002 * template_area))`; manual uses the explicit area, 0 disables it.
  The applied area and counts are stored in `model_b64`; changing the mode or
  area marks the model STALE until retrained.
- **ShapeMatch edge proposals** -> `edge_proposals` defaults to True: a reduced
  edge-map correlation proposes the top 5 NMS peaks before refinement.  The
  edge score is proposal-only, never the final confidence, and no grayscale is
  used.  The proposal view uses a factor derived from the template
  (`min_template // 32`, never finer than the search view, capped at 8x);
  `FALCOCV_SHAPE_MATCH_PROPOSAL_FACTOR=search` restores the old view for A/B.
  Edge proposals are an independent source and compete in the geometry
  pre-gate.  When the primary solve scores below 0.50, the strongest edge
  proposal is solved as one extra hypothesis and replaces it only if the final
  score improves by 0.05.
- **ShapeMatch search stage** -> gradient alignment ranks the proposals in the
  geometry pre-gate (native `shape_match_score`, one cached full-ROI gradient
  pair).  The pre-gate is capped at 20 proposals; the score-margin cutoff keeps
  close competitors and at least two candidates, then up to `_MAX_PRE_GATE_SCANS`
  (4) are shortlisted plus the top vote peaks as a safety net, capped by
  `_MAX_COARSE_CANDIDATES` (10).  For `max_matches > 1` the pre-gate also keeps
  the best candidate per spatially distinct region and the shortlist removes
  pre-refine duplicates; a bigger ROI or `max_matches` must never lose the
  overall best match.  The solver runs on `limit` (or `limit + 1` when the
  best pre-score is below 0.85) candidates, capped at `_MAX_SOLVE` (12), and
  the final results are ranked by the measured score.
- **ShapeMatch geometry refinement** -> refinement uses a local edge/distance
  window when it is much smaller than the ROI; the native kernel batches
  fixed-angle/scale translation scoring plus angle/scale axis scans.  Full
  geometry gradients use `cv2.spatialGradient` on `uint8` (exactly equivalent
  to two Sobel calls and faster).  The native ICP computes its distance-map
  derivatives internally (`shape_match_icp_from_dt`).  Do not reintroduce
  grayscale NCC/ECC matching here.
- **ShapeMatch precision** -> 1005 frames vs TemplateMatch: 0 lost / 0 extra,
  median 0.901 px, max 5.535 px / 1.162 deg / 2.065 % scale, 9/1005 strict
  failures (2 translation, 7 scale).  The 7 scale rows are dominated by the
  reference reporting exactly 1.0 while the edge-alignment score prefers
  ShapeMatch's 0.979-0.985.  The gate is
  `scripts/validate_shape_match_reference.py`, procedure in
  `docs/SHAPE_MATCH_VALIDATION.md`; do not widen the thresholds to make it pass.
- **ShapeMatch staged translation grid** -> the widest translation search runs a
  coarse grid and then a fine pass around its maximum.  The coarse step must be
  an integer multiple of the fine step, and the **coarse pass must return a grid
  point** (`subpixel=False`) so the fine grid stays on the original lattice; a
  coarse parabola moves the fine grid off-lattice and biases the pose by up to
  ~0.3 px.  The final `_dt_scan_xy` fits a per-axis parabola and a last 0.5 px
  translation scan runs after the occlusion/ICP pass.  On the synthetic
  subpixel matrix the std is 0.008 px / 0.021 deg / 0.0002 scale.
- **Kernel A/B measurement** -> rebuilding between measurements moved the
  baseline by 13 % on this machine.  Compare native changes inside one binary
  (extra flag or a second exported function), never across builds.
- **DepthRangeLoader TIFF path** -> prefer `imagecodecs.tiff_decode`, then
  `cv2.imread`, then `tifffile`.  On the large `20000x4096` LZW depth frames
  the imagecodecs path is faster than OpenCV (~375-410 ms vs ~420-480 ms in
  memory); do not add a frame cache for production runs.  Integer depth is
  converted with `cv2.addWeighted(..., dtype=CV_32F)`, which combines casting
  and scaling and is faster than `astype` + multiply; `float32` input keeps the
  existing no-copy path when `scale == 1.0`.
- **FCD v3 depth container** -> `.fcd` is a FalcoCV-specific **calibrated raw
  uint16** container, not TIFF.  The magic is `FCD3`; the JSON header stores
  shape, dtype, `value_type="raw_counts"`, unit, `x_res`/`y_res`/`z_scale`/
  `z_offset`, `invalid_value=0` and optional model/timestamp.  The LZ4 payload
  is the raw uint16 image.  `DepthRangeLoader` exposes float32 raw counts with
  `scale_z`/`offset_z`; TemplateMatch/ShapeMatch keep their raw-count ranges.
  There is no FCD v1/v2 compatibility.  Measured on a `20000x4096` frame:
  ~32.5 MB/file and ~90 ms decode.  TIFF/PNG inputs remain raw-count images
  using the loader parameters.  The TIFF path is kept for existing files.
  `scripts/convert_depth_to_fcd.py` copies the original uint16 TIFF values and
  stores `--x-res/--y-res/--z-res/--z-offset` in the FCD header.
- **Point-cloud colors are lazy** -> loaders keep `_3d_data["colors"] = None`;
  `ensure_pointcloud_colors(vimg)` generates them only when a 3D viewer uploads
  the cloud.  This avoids ~47 ms per frame in headless/production jobs.
- **Tool config record selectors** -> use `make_record_selector()` and
  `add_record_header(parent_layout, combo, extra_widgets, tool)` from
  `ui/tool_config_helpers.py` for the viewer's top row; never add the combo
  directly.  `add_record_header` creates the horizontal row and its trailing
  stretch, so every processing tool has Run/Auto at `x=8`, then the selector
  after them with an 8 px gap, at `y=0`, width `285`.  The Auto button widens
  only enough for its `AUTO ON` checked label.  `add_record_selector` is only for an existing
  `QHBoxLayout`; passing a `QVBoxLayout` turns the left/right spacers into
  vertical spacers and breaks the alignment.  ImageLoader, DepthRangeLoader,
  GigE, Python Script and Block intentionally have no record selector or run
  controls.
- **Tool config Run/Auto** -> `ToolRunControls` lives at the left of the
  selector row.  `Run` calls `tool.execute()`; `Auto` is opt-in and runs the
  same tool 250 ms after the last `parameter_changed` event.  It never reruns
  upstream or downstream tools.  `BaseTool.mark_dirty` emits
  `parameter_changed` separately from `data_changed`, avoiding refresh loops.
  Closing the config dialog stops the timer and disconnects the signal.
  `supports_manual_run = False` marks sources and special tools.
- **HMI runtime context** -> `HMIProject.context` is a runtime dict exposed as
  `context` in the HMI script and `proj.context`.  `run_slot` injects it into
  `workflow.engine_context`; `PythonScriptTool` passes it to
  `CustomTool.__init__(engine_context=...)`, recreating the instance when the
  context identity changes, and `Block` forwards it to nested workflows.  Use
  this for live objects such as an already-connected scanner controller or PLC,
  and for callbacks such as `context['log'] = log`; it is intentionally never
  serialized.  The defaults of both the HMI script and the Python Script
  template document the handoff with the generic `log` callback.
- **Communications runtime** -> `src/falcocv/comms/` owns generic devices, tags
  and quality, independent of Qt.  The optional `comms` section of `.hmi` is
  validated by `parse_comms_config`; `validate_comms_config` separates
  structural errors from incompleteness warnings, so the designer can save a
  draft with missing driver fields or empty tag addresses.  Incomplete drafts
  are marked in the Communications tab and produce Check warnings; Deploy,
  local Signal Monitor Connect and worker startup block until complete.
  Structural errors still block saving.
  `HMIProject.start_runtime()` creates the `CommsManager`, injects
  `context['comms']`, and `stop_runtime()` disconnects it.  The worker starts runtime before the HMI script and stops the script
  before the devices.  `dummy` is an internal test/legacy driver: it stays
  registered and accepted in `.hmi`, but `available_drivers()` hides it from
  the designer selector.  Tag definitions live in `.hmi` while runtime values
  and statuses stay runtime-only.  Future
  TCP/Modbus/PLC drivers implement `DeviceDriver` and register in
  `comms/drivers/__init__.py`; widgets must read `TagStore`, never a driver.
  `DeviceDriver.read_many` / `write_many` are optional batching hooks: the
  manager groups by device and the polling thread uses `read_many`, but protocol
  details such as Omron structs, ADS symbols or S7 addresses stay inside the
  corresponding driver.  Driver config fields are declared by
  `DriverSchema`/`ConfigField` in the driver module and rendered by the HMI
  Designer; unknown keys stay in the collapsed Advanced JSON editor.  The HMI
  Designer has a local **Signal Monitor** tab backed by `CommsMonitorSession`;
  it opens devices explicitly only while connected and is not a live view of a
  deployed worker.  The designer edits an isolated working copy and only Save
  writes the `.hmi`; Deploy with unsaved changes asks whether to save or deploy
  the in-memory copy.  The Signal Monitor has a **Live worker** mode that reads
  and writes the deployed worker's own `CommsManager` through
  `/api/hmi/comms/snapshot` and `/api/hmi/comms/write`; it must not be confused
  with the separate local test session.  Live errors use structured
  `JSONResponse` 4xx/5xx bodies; the monitor shows an explicit connection badge
  and only enables writes after a successful snapshot.  The monitor updates
  table rows in place and chains single-shot refreshes after completion; Live
  uses `/api/hmi/comms/values` after the initial snapshot, and Enter in the value
  field writes the selected tag.  Boolean tags use explicit Set True / Set False
  buttons; focusing the value textbox selects all and marks it dirty so refresh
  cannot prefix a stale value.  Enter is consumed by the monitor and the monitor
  and HMI Designer top buttons are not auto-default, so Enter cannot trigger
  Deploy/Stop.  Live defaults to `127.0.0.1`, not
  `localhost`; `localhost` can add ~2 s per connection on Windows.  Stale
  responses from a disconnected worker are ignored by connection token.
  HMI widgets support `source="tag"` with a namespaced tag id; the designer
  lists tags from `comms_config`, and `/api/hmi/comms/widget-values` returns
  evaluated value/quality/status.  This first phase is read-only.  The `omron`
  driver implements the `omron-fast` strategy: one read per struct, snapshot
  TTL, shadow writes and optional verification.  Its dictionary is session-only
  and never loaded from or written to a persistent file; `aphyt` is imported
  lazily when the driver starts.  The `beckhoff` driver uses symbolic names and
  one `read_list_by_name`/`write_list_by_name` batch; its optional IP is only for
  Linux/routed ADS routes.  The `siemens` driver uses standard absolute S7
  addresses and groups DB/area byte ranges.  The `adlink` driver uses the DASK
  DLL through `ctypes` on Windows x64: its model selector comes from a single
  registry of DASK card types, addresses are `DI0.3`, `DO0.3`, `AI0` and `AO0`,
  digital ports are batched, AI uses the device `ai_range`, and AO reads return
  the last value written by FalcoCV because DASK has no analog-output readback.
  `verify_writes` waits `verify_delay_ms` (default 20 ms) before readback
  because USB-7250 relays need settling time.  The verified USB-7250
  capability entry limits the model to port 0 with 8 DI and 8 DO; common DASK
  errors such as -302/-31/-32 are translated.  The optional `protocols` extra
  installs `pymodbus` and `asyncua`; `modbus_tcp` and `opcua` are client
  drivers, while `comms/servers/` owns `ServerManager`, Modbus TCP server and
  OPC UA server runtimes.  Server mappings are explicit; Modbus/OPC UA server
  writes go through `CommsManager`, and HMI `.hmi` serialization/deploy/worker
  payloads carry a top-level `servers` section.  The HMI Designer has a
  **Servers** tab.  Modbus has no auth; OPC UA server security is
  anonymous/no-security in this first release.  Changing a device driver offers
  Keep tags / Delete tags / Cancel; Keep preserves tag metadata and clears only
  the driver-specific addresses and configuration.  All PLC drivers default
  `verify_writes` to false.  Without verification they trust the library and
  never read back or retry.  With verification they read each written batch
  back; `write_retries` (default 0) controls extra write+verify attempts after
  a value mismatch only, not transport errors.  The optional `plc` extra
  installs `aphyt`, `pyads` and `python-snap7`.  Vendor native libraries are
  resolved by `core/native_deps.py`: explicit `dll_path`, `FALCOCV_NATIVE_DIR`,
  `%APPDATA%/FalcoCV/native/<driver>` and then the system search path.  ADLINK
  DASK DLLs go in `native/adlink`; Beckhoff `TcAdsDll.dll` can be in
  `native/beckhoff`; `python-snap7` 3.x is pure Python and needs no DLL.
  `falcocv native-deps` reports the resolved locations.  Driver classes expose
  `check_dependencies()` and optional `probe()`; the Communications tab shows
  a setup panel only for ADLINK/Beckhoff, hides the DLL path when the runtime
  is detected, offers Recheck/Help/Test connection, and reports missing
  dependencies to Check/Deploy.  Beckhoff always shows the ADS route as
  `PENDING` until `Test connection` succeeds.  Window geometry, dock state,
  splitter sizes and table column widths persist through
  `ConfigManager.data["views"]` using Qt geometry/state blobs; this includes
  both Servers splitters and the Servers mapping columns.  Main and HMI
  Designer `View > Reset all views` clear and reapply defaults.
- **PlaneFitter fixed-Z ROIs** -> when every ROI has a fixed Z range, the
  native plane fit skips the full 82 MP image-range scan; it samples the image
  every 32 pixels only for the cover polygon.  The plane and polygon remain
  identical on `depth.cvj`; the tool drops from ~440 ms to ~120 ms.  If a ROI
  uses the automatic `0..1` Z sentinel, the full scan is retained.
- **PlaneFitter auto-fit Z margin** -> `auto_z_margin` (default `3.0`, `0`
  disables) expands the exact depth range on both sides when Auto-fit Z runs
  or a new ROI is drawn.  It changes the selected Z band only, never the plane
  fit itself.  Existing saved ranges are not rewritten until Auto-fit Z is
  pressed again.  The shared 3D ROI editor reads the parameter from the tool;
  Height Blobs has no such parameter and keeps a zero margin.
- **ShapeMatch/TemplateMatch range input** -> 2D float range images are
  normalized through a grayscale view. `range_vmin`/`range_vmax` are computed
  automatically from all valid pixels of the full training image and persisted;
  inference uses those fixed values. For an axis-aligned ShapeMatch range ROI,
  use the already-normalized ROI directly: never call `cv2.normalize` on the
  complete frame, because that discards the training limits and costs ~120 ms.
  The fast ROI normalization uses `cv2.addWeighted` and an in-place clip; this
  is exact against the previous NumPy expression.
  The output keeps the original range data, calibration and `_3d_data` by
  reference, and sets the 2D fixture when `act_as_fixture` is enabled. No
  reference plane is required for this matching.
- **Help pages** -> `ui/tool_help.py` documents every user-facing tool
  parameter and the tool's registered category; internal state blobs
  (`*_b64`, `is_trained`, caches, auto-calibrated dicts) are allowlisted in
  `tests/test_app_help.py`, not documented as user parameters.  Use the generic
  `tables` entry support for token/format/mode references.  Help search indexes
  all entry values (params, ports, results, tables, notes).  Update the page
  when changing parameters or controls; `tests/test_app_help.py` and
  `tests/ui/test_help_dialog.py` guard coverage, stale parameter names, table
  rendering and search.
- **New tool checklist** -> `tests/integration/test_tool_contract.py` derives
  the registration sites from the registry and fails when a tool misses one:
  `@register_tool` (prefix, default name, group), the
  `falcocv/tools/__init__.py` import, `_TOOL_MODULE_MAP`, `TOOL_PREFIXES`, a
  `tools/<pkg>/config.py` widget returned by `get_config_widget()`, and a cold
  `.cvj` load without importing `falcocv.tools`.  `tests/test_port_types.py`
  additionally requires every tool's image/plane ports in
  `GOLDEN_IMAGE_PORTS`, or an entry in `DYNAMIC_PORT_TOOLS` with the reason.
- **Tool categories** -> toolbox/help groups describe the tool's role, never
  the data dimension: `Acquisition`, `Processing`, `Inspection`, `3D`,
  `Machine Learning`, `Logic` (plus data-only `HMI` in help).  Filters,
  Template/Shape Match and the fit tools accept 2D, depth and range images, so
  they are not "2D" tools; only point-cloud/plane tools belong in `3D`.
  `group=` in `@register_tool`, `GROUP_ORDER`/`TOOL_ORDER` and the help
  `category` must agree; `tests/ui/test_toolbox.py` guards the groups.
- **Workflow port types** -> every tool declares its image, plane and structured
  result ports as class attributes (`input_port_types` / `output_port_types`
  with `IMAGE` / `PLANE` / `RESULTS`); unlisted ports are `ANY`.  Never infer a
  kind from the port name.  The connection menu only offers earlier tools
  (workflow order, which also makes cycles impossible) and compatible kinds:
  an `ANY` output only feeds `ANY` inputs, so a typed input cannot be wired to
  an untyped output.  Blocks type their dynamic ports through `port_metadata`
  (`Image` / `Plane` / `Results` / `Any`) and answer `get_input_port_type` /
  `get_output_port_type` from it.  A new image port must be declared:
  `tests/test_port_types.py` fails otherwise.  Both use the shared
  `ui/widgets/port_table.py`, which edits the name and the kind; renaming
  follows `Workflow.rename_port` and removing drops
  `Workflow.remove_port_connections`, so the wiring is never left dangling.
  Every tool that publishes `results` must declare it as `RESULTS`; Block and
  Python Script expose the kind through the shared port table.  The viewer's
  record selector also uses the port kinds (plus a value check for untyped
  ports); it never inspects port names.
- **Height Blobs 3D** -> one feature per connected region above the reference
  plane.  Heights are computed per pixel from the depth grid (mirrored X,
  `z = depth*z_res + offset_z`), not from the strided cloud, so thin pins keep
  full resolution.  `plane_offset` shifts the plane along +normal (positive =
  up/+Z); a negative value is how features below the fitted surface are
  measured.  `centroid_mode="blob"` (default) reports the whole-region
  centroid `x/y/z` and `h = dir * height_max` (signed maximum).
  `centroid_mode="tip"` restores the tip-band centroid and mean/median height.
  Coordinates are `x/y/z` in calibrated world millimetres, with the image
  fixture applied to X/Y when present; `h` is the signed height above the
  plane.  ROIs only select the search region and never define coordinate
  origins.  Blob statistics run on each component's
  bounding box, never over the whole ROI crop: a 13 MP ROI went from 2.9 s to
  0.26 s with that change.  The public structured output is `results` typed
  `RESULTS`; `count` mirrors the result count.  There is no separate `features`
  output: a duplicate port confused the Results table and port menu.  Without
  a reference-plane connection, the tool uses a horizontal capture-zero plane
  at `z = offset_z` and emits a warning.  Tool prefix: `[3DBL]`.
  `grid` ordering estimates the row/column axis from nearest-neighbour vectors
  and groups rows from the largest projected gap; there is no `row_tolerance`
  parameter.  This keeps 3x2 and 4x4 matrices stable under slight rotations
  and noise.
- **PlaneFitter UI** -> Z min/max spin boxes use `setKeyboardTracking(False)`
  and are not rewritten while focused, so a `mark_dirty` refresh cannot
  interrupt editing.  The left panel has an Overlays group for `show_overlays`
  and `copy_overlays_to_input`, synchronized with the view-bar checkbox.
- **PlaneModel** -> `PlaneFitter` publishes `outputs["plane"]` as a
  `core.plane_fit.PlaneModel`.  The normal is unit length and points towards
  world +Z/up (`normal[2] >= 0`), so `plane.height(point) > 0` means the point
  is above the plane.  Consumers connect it to a `reference plane` input and
  must not flip the sign again.  `calib` is a guard: warn when it differs from
  the consumer image.  `edge_on` marks a plane seen edge-on, where heights are
  not meaningful.
- **3D ROI model** -> a 3D ROI is a rotated 2D rectangle plus a Z band, not a
  6-DoF box.  `roi_2d_to_3d` returns `(center, size, z_min, z_max, angle)` with
  the angle flipped to world degrees (`-image angle`), the same convention as
  `plane_fit`.  Point selection rotates into the ROI frame
  (`extract_points_in_rois`); never compare against an axis-aligned AABB, and
  keep the X mirroring (`flip_x`) consistent with the cloud.  The 3D viewer
  draws the rotated footprint: rotate in 2D, move/resize in 3D (centre handle
  moves in XY, Shift + centre moves the Z band, faces resize with the opposite
  face fixed).
- **Match tool defaults** -> `TemplateMatch` and `ShapeMatch` default to
  `angle_start=-3`, `angle_end=3`, `scale_start=1.0`, `scale_end=1.0`.
  Tests that exercise wider rotations/scales must set their own range.
- **ShapeMatch ROI monotonicity** -> a bigger search ROI must never lose a match
  found by a smaller one.  That is why the vote factor, the edge quota, the
  candidate floor and the dedupe distance cannot depend on the ROI extent.
  Coarse views are cropped from a pyramid anchored to the frame origin so the
  same scene region always uses the same pixels.  Pre-refine dedupe is
  pose-aware (position + angle + scale); merging by position alone can discard
  the correct scale before the solver sees it.  Never stop refining early on
  `max_matches`; rank the measured candidates by final score.  With
  `max_matches > 1` the pre-gate must keep spatially distinct candidates and
  still append the strongest vote peaks.
- **ShapeMatch ROI-bound preprocessing** -> for an axis-aligned `uint8` ROI,
  the search converts only a frame-aligned gray block covering the ROI plus a
  search halo.  The block origin must be a common multiple of the vote, search
  and proposal factors.  Rotated ROIs and non-`uint8` inputs keep the older
  full-frame fallback.
- **ShapeMatch gradients** -> `run()` does not build a full-ROI float32
  gradient pair.  `_gradient_block` computes `cv2.spatialGradient` on the
  candidate window plus a 1 px halo (exact integer Sobel on `uint8`; float
  Sobel rounds by row length, so float inputs crop the full pair).
  `_prefer_full_gradients` keeps the shared full-ROI pair when the per
  candidate windows add up to the ROI - the usual case for a template that
  fills its search area - so large-template jobs keep the historical path.
  The pre-gate scores every proposal in one native `shape_match_score` call.
- **ShapeMatch edge source** -> when training falls back to the top-10 %
  Sobel edges (`_model_canny_fallback`, Canny found fewer than 20 edges), the
  scene, local, vote and edge-proposal maps must use the same fallback.  A
  Canny-only scene map is empty on low-contrast range images (e.g. a depth
  part compressed to 0..112 with thresholds 50/150), so the distance term
  scores 0 at the correct pose and the solver abandons it.
- **ShapeMatch pre-gate coordinates** -> `_candidate_geometry_batch` scores
  candidates in the search-view frame: the centre is
  `candidate * search_scale + origin` and only the model is rescaled.
  Dividing the centre by the view factor evaluates the score at the wrong
  position and breaks templates whose search factor is greater than 1.
- **HMI script tracing** -> `HMIProject.run_slot` suspends `sys.settrace()`
  around `slot.run()` and restores it in `finally`; the script tracer must
  never follow the workflow tools.  `TraceDebugger` only counts frames it
  actually traces (returning None from a `call` event emits no `return`), so
  the depth cannot grow without bound, and it resolves breakpoints per file
  without building a set union on every line.
- **ONNX sessions** -> `core/onnx_session.py` caches one
  `InferenceSession` per model path.  The classifier preload, the classifier
  engine and the three anomaly backbones share it; `session.run()` is
  thread-safe, but session options must never be mutated after creation.
- **Workflow replacement and memory** -> never replace a workflow while an
  `ExecutionService` is busy.  `MainWindow` stops the loop, waits up to 30 s
  and aborts with a message; loading a new job over a running workflow used
  to orphan the service and retain the complete workflow (and every full
  resolution frame in its outputs).  On a shutdown timeout the service drops
  its `controller` before entering `_ORPHANED_SERVICES`; the worker releases
  the last reference when the run returns.  The list entry is removed on
  `thread.finished`, but the service moves to `_RETIRED_SERVICES` and its last
  reference is dropped on the next event-loop turn: never destroy a QThread
  from inside its own `finished` emission.  `WorkflowEditor.set_workflow`,
  `ToolConfigDialog.close`, `ImageViewer.clear` and `Viewer3D.clear` release
  the full-resolution frames/clouds.  Tests:
  `tests/ui/test_memory_lifecycle.py`; manual stress:
  `scripts/memory_stress.py`.
- **Tool config close and Qt destruction** -> close with `deleteLater()`,
  never `setParent(None)` or a dropped last reference.  The dialog owns a
  `QOpenGLWidget` and Wayland text-input surfaces; letting Python GC destroy
  it at an arbitrary event (for example while the operator moves a 3D camera)
  can free the widget while Qt still unwinds a close/focus/paint event.
  `closeEvent` clears the viewers and sets `tool._config_window = None`
  immediately, then schedules the widget tree for safe deletion.
  `WorkflowEditor._dispose_engine` clears `tool._execution_service` before it
  calls `deleteLater()` on the service, so a later configuration cannot bind
  a `ToolRunControls` to a deleted QObject.  pytest-qt teardown skips
  deferred-deleted widgets in `tests/ui/conftest.py`.
- **Viewer caches** -> `ImageViewer.set_image` reuses the `QPixmap` when the
  pixel buffer and the depth display options are unchanged (a new
  `VisionImage` wrapping the same array only updates overlays and the ROI).
  `Viewer3D.set_data` ignores identical `points`/`colors` objects, keeping
  the camera and the VBOs; HeightBlobs also preserves the camera for an
  unchanged cloud.
- **ShapeMatch compact settings panel** -> the left content minimum is ~228 px
  (was ~670).  The Search/Training tabs use two-column field grids; the preview
  is 180 px and the old saved splitter width is reset once through
  `ConfigManager.data["layout_revisions"]["shape_match_compact_panel"]`.  Keep
  labels short and put explanations in tooltips.
- **Tool config splitter widths** -> the left panel keeps its width when the
  window is resized (stretch factor 0), the right panel keeps a 200 px minimum
  and can be collapsed.  The same applies to `WorkflowEditor` for the main
  editor and Blocks (record selector minimum 360 px, viewer minimum 200 px).
  The 360 px selector is safe only because `viewer_container` has an explicit
  200 px minimum, which overrides the header's layout minimum for the splitter;
  do not remove that explicit minimum or the tree panel becomes limited again.
  Do not restore `setCollapsible(1, False)`.
- **LineFit/CircleFit sources** -> the only source is a **caliper array driven
  by the tool ROI**: line calipers are parallel, one point per station along
  the ROI's local U axis scanning across V; circle calipers are radial around
  the ROI centre, start at the caliper ring and scan inwards or outwards
  (`caliper_direction`) from it.  Caliper points are already inside the ROI.
  There is no overlay/points mode and no `input points` port.  Edges use the
  same subpixel math as Edge Detection (DoG profile + parabolic peak).
- **LineFit/CircleFit outlier rejection** -> RANSAC ranks candidate models by
  the **median** residual (least median of squares), the inlier cutoff comes
  from the residual MAD, and `max_outlier_percent` (default 20, 0 = no cap)
  caps how many points the fit may ignore.  More rejected points than that
  set `cap_exceeded`; the tool then reports an error instead of publishing a
  fit computed from points it was not allowed to discard.  Never derive the
  cutoff from the contaminated least-squares fit, and never force-trim a
  clean mask down to `n - allowed`: with 2 of 9 calipers on a second edge a
  2.5x-median cutoff kept all 9 points and the line drifted to -3.3 deg with
  RMS 10.3 px.  Rejected points must stay visible (Show Outliers).  The 200
  RANSAC samples are screened in batch with the same seeded `rng.choice`
  sequence; only the top candidates plus any within `_RANSAC_EXACT_MARGIN`
  are re-evaluated with the exact scalar model/residual functions, so the
  selected model stays identical to the historical loop.  Preserve the exact
  shortlist and deterministic seed when touching it.
- **CircleFit radius limits** -> `min_radius`/`max_radius` (px, `0` = off)
  reject a fit outside the expected range before publishing it.  A straight
  edge seen by the radial calipers fits a huge circle with a low RMS (radius
  ~6.6 kpx, RMS 0.04 px on the synthetic line), so set `max_radius` to catch
  it; the core keeps a hard `_MAX_RADIUS = 1e7` safety only.  A configured
  `min_radius > max_radius` is a configuration error.
- **Python Script debugger threading** -> `debugger_paused`/`debugger_resumed`
  are per-instance `ToolSignal`s so the dispatcher marshals them to the GUI
  thread; the config's `_qt_wait` only pumps events on the GUI thread and
  blocks otherwise.  Never call `QApplication.processEvents()` from a worker
  thread and never paint a widget from a debugger callback: with the background
  execution service a breakpoint pause happens on the workflow thread, and
  touching Qt there crashes inside `Qt6Gui.dll`.
- **Tool signals and threads** -> any signal connected to a widget must be a
  `ToolSignal` (dispatched) or a Qt `pyqtSignal`; never a plain `CallbackList`
  and never a class-level signal shared by every instance.  Tools emit
  `data_changed`, `connection_changed` and `debugger_paused` from the workflow
  thread, so the dispatcher is what keeps Qt on the GUI thread.
  `tests/test_tool_signals.py` guards the class-level case; `CallbackList.emit`
  warns once per signal (`RuntimeWarning`) when a GUI widget slot would run off
  the GUI thread, and `FALCOCV_STRICT_SIGNALS=1` turns that warning into an
  error for CI.
- **Global wheel guard** -> `ui/wheel_guard.py` is installed once from
  `apply_qt_theme`.  The wheel over `QAbstractSpinBox`/`QComboBox` never changes
  the value; it is forwarded to the nearest `QAbstractScrollArea` viewport.
- **ROI editor Qt 6.12 regression** -> `QDoubleSpinBox.ButtonSymbols.NoButtons`
  collapses the internal `QLineEdit` to 1 px with the app stylesheet.  Keep the
  default buttons and hide the arrows with QSS.  The 2D editor uses two columns
  and 80-110 px spins; disabled values use `TEXT_MUTED`.
- **Height Blobs overlay visibility** -> mirrors Blob Detector 2D:
  `show_overlays` (master), `show_search_roi`, `show_contours`,
  `show_centroids`, `show_labels`, `copy_overlays_to_input`.  Centroids draw a
  2D contour centroid plus the 3D tip world points; search ROI skips full-image
  ROIs.  Defaults are True.
- **Workflow order** -> the tool list is the execution contract:
  `Workflow.run()` walks it in order and connections only feed inputs.  There
  is no topological sort, no auto-order and no cycle validation.  Describe it
  as an ordered pipeline, never as a DAG or graph.
- **Workflow tree rebuilds** -> `WorkflowEditor` renders its workflow in
  `__init__` (the Block config reuses an existing workflow); `WorkflowTree.set_workflow`
  builds the items before clearing and keeps a render-error row; `on_reorder`
  never deletes tools missing from the view; and cross-tree drops accept
  `CopyAction` because the handler moves the tool itself (Qt would otherwise
  remove the source rows a second time).
- **Block dirty tracking** -> tools inside a Block use the nested
  `WorkflowEditor` controller, not the main one.  The nested editor must
  forward tool `data_changed`/`parameter_changed`/`structure_changed` and
  `tree.connection_changed` to `parent.mark_dirty()`;
  `BlockConfig.on_config_closed()` checks the nested controller as a fallback.
  Ignore execution emissions with the nested and parent `is_busy`/
  `is_finishing` flags.  `MainWindow._mark_modified_from_edit()` handles
  `parameter_changed` without the running guard so user edits during a run are
  not lost.

## Build

### Native kernel (only C++ build)
```bash
build_kernel.bat          # Windows: configure + build + deploy cpp/bin
build_kernel.bat --rebuild
./build_kernel.sh         # Linux/macOS
```
No OpenCV world build. Requirements: CMake 3.20+, C++17 compiler, pybind11,
OpenMP.

### Python package
```bash
pip install -e ".[dev]"   # builds the kernel via scikit-build-core
pytest -q --ignore=tests/test_trainer_equivalence.py
```

### Standalone bundle (PyInstaller onedir)
```bash
pip install -e ".[dev,plc,protocols,standalone]"
python scripts/build_standalone.py --zip --installer   # Windows
python scripts/build_standalone.py --zip --appimage    # Linux
python scripts/smoke_standalone.py         # CLI, kernel, models and server
```
See `docs/STANDALONE.md`.  Each platform builds on its own machine; there is
no cross-compilation.

## Key facts
- Python 3.13.x (only supported version), branch: `main` (release) / `dev`
  (active development).
- Package version: `src/falcocv/version.py` is the only place to bump it;
  `pyproject.toml` reads it through the `scikit_build_core.metadata.regex`
  provider (`dynamic = ["version"]`).
- Distribution: PyPI wheel/sdist **and** a standalone bundle.  The bundle is a
  PyInstaller onedir build (`packaging/falcocv.spec`,
  `scripts/build_standalone.py`) shipped with the four executables
  (`FalcoCV`, `FalcoCVServer`, `FalcoCVCLI`, `FalcoCVHMI`) and `models/` next
  to them.  `core/runtime.py` owns the layout helpers: never hardcode an
  `.exe` name, `sys._MEIPASS` or `sys.executable` paths in tool code; use
  `is_frozen()` / `app_dir()` / `bundle_dir()` / `server_executable()`.
  Verify with `scripts/smoke_standalone.py`.
- User libraries (standalone): `core/user_libs.py` **appends** the user
  directories to `sys.path` (`FALCOCV_USER_LIBS`, `<install>/site-packages`,
  `%APPDATA%/FalcoCV/user-packages`) and never prepends them, so bundled
  numpy/OpenCV/Qt always win.  `uv` installs binary wheels into the user
  directory (`falcocv packages install`); `falcocv python -c` is the
  diagnostic entry point.
- `config.json` lives in `%APPDATA%/FalcoCV/config.json` (or XDG config).
- Models live in the user data dir and are downloaded from GitHub Releases.
- `core/` has no PyQt6/UI imports at module level.
- License: **GNU GPL v3 or later** (see `LICENSE`).
- Branding: `src/falcocv/ui/assets/` (`icon.ico`, `icon_light.ico`, `logo.svg`,
  lockups). The splash uses `logo_lockup_dark.png`; the web dashboard serves
  `/hmi/logo_lockup_dark.png`.
- Do not make commits without explicit permission.
- Server: `falcocv-server` or `python -m falcocv.web`; dashboard:
  `http://localhost:8000`; HMI: `http://localhost:8000/?id=<project_id>`.
- Performance harness: `benchmarks/` (`python benchmarks/bench_tools.py`).
- Help: tool pages live in `ui/tool_help.py`, application guides (install, CLI,
  HMI, web, user libraries, 3D, troubleshooting) in `ui/app_help.py`, merged
  into `TOOL_HELP`.  `tests/test_app_help.py` fails when a registered tool has
  no page; the dialog has a search box and `page:<key>` internal links.
- ShapeMatch performance history: `docs/shape_match_perf_log.md`.

## Current handoff (2026-12-03)

- `1.3.4` is the current release (tag `v1.3.4`); `main` and `dev` continue
  from it.  `1.3.0` was published to PyPI but its Windows standalone bundle
  was missing the native kernel, so it was superseded.  `1.3.2` tracks edits
  made inside a Block as unsaved.  `1.3.3` adds the Fixture Overlay
  X/Y/Angle composition, the Pixel Map transfer-curve filter, Depth Range
  Loader dirty tracking and the 360 px record selector.  `1.3.4` fixes the
  workflow orphan memory leak (10 GB OOM), fixes the reproduced 3D viewer
  segfault (`ToolConfigDialog` freed during real drag handling), restores
  ShapeMatch on low-contrast range images and its pre-gate coordinates,
  defaults Height Blobs to the whole-blob centroid and maximum height, and
  includes the A-E performance batches.  `dev` continues as the active
  development branch.
- **Release automation** -> `.github/workflows/release.yml` runs on `v*` tags.
  It builds CPython 3.13 wheels, the sdist, the Windows standalone
  installer/ZIP and the Linux AppImage/ZIP, publishes to PyPI, writes
  `SHA256SUMS.txt`, signs the Linux assets with the FalcoCV GPG key when
  `GPG_PRIVATE_KEY`/`GPG_PASSPHRASE` secrets exist, and creates the GitHub
  release.  Windows Authenticode signing is currently unavailable: the
  SignPath Foundation application was declined until the project has broader
  adoption.  Windows binaries are unsigned and the release succeeds without
  them.  The public key is `docs/FALCOCV_GPG_KEY.asc`.
- **Async GUI execution** -> `WorkflowEditor` and `ToolRunControls` RUN/AUTO go
  through `ui/execution_service.py` (one QThread per editor); never call
  `controller.run()` from the GUI thread.  `ToolSignal` suspends
  `data_changed`/`structure_changed` during a run and coalesces one resume;
  `ui/tool_signal_dispatcher.py` marshals the remaining worker-thread
  emissions.  Structural edits are blocked while busy, parameter edits stay
  enabled.  Tests: `tests/ui/test_execution_service.py`,
  `tests/ui/test_tool_signal_dispatcher.py`,
  `tests/ui/test_workflow_editor_async.py`.
- First-run parity is **not** covered by the async service; it needs a
  per-tool warm-up pass (ONNX sessions, template caches, first decode).
- **ShapeMatch is geometry-only, model v4.**  Hybrid/NCC/ECC, `match_mode`,
  `pre_gate_scorer`, the Python coarse vote and the legacy `shape_match_vote`
  binding are gone; `shape_match_vote_fused` is the only vote path.  v2/v3
  models are rejected on purpose: retrain old jobs.  Validation jobs and the
  demo were retrained (`min_score` 0.6 -> 0.55 because the demo NG frame
  scores 0.569).  Manual features are provenance only; the selected set is
  authoritative.  Do not reintroduce orientation coverage without the
  benchmark gate.
- **Comms**: Omron and ADLINK USB-7250 are validated on real hardware.
  Beckhoff ADS and Siemens S7 are implemented but still tested against fake
  clients and need hardware validation.  Write verification is opt-in for all
  drivers; `write_retries` only applies after a verification mismatch.  The
  `plc` extra installs `aphyt`/`pyads`/`python-snap7`; the `protocols` extra
  installs `pymodbus`/`asyncua`.  Incomplete comms drafts can be saved;
  Deploy, Signal Monitor Connect and worker startup require a complete config.
- **Docs**: `docs/OVERLAYS.md` owns the overlay ownership/propagation rules;
  `ARCHITECTURE.md` is the reference for endpoints, formats and config keys.
  Workflow order is an ordered pipeline (see the pitfall above).
- **Performance audit 2026-11-24, batches A-E are implemented**: exact
  OpenCV paths and the point-cloud bbox (A); HeightBlobs, calipers, RANSAC
  and Histogram plus the plane ROI rotation cache (B); ShapeMatch local
  gradients and the batched pre-gate (C); HMI trace suspension and the ONNX
  session cache (D); viewer pixmap/VBO caches (E).
- **Post-audit fixes**: ShapeMatch uses the training edge fallback on the
  search scene and scores the pre-gate in view coordinates (the low-contrast
  range job recovered its training pose); Height Blobs defaults to the
  whole-blob centroid and maximum height; the GUI workflow replacement no
  longer orphans an `ExecutionService` with its full-resolution outputs.
  The 13-tool 82000x4096 stress run plateaus at ~1.0 GB (+2 MB after
  warm-up); `scripts/memory_stress.py` and
  `tests/ui/test_memory_lifecycle.py` cover it.
- **Post-memory-fix segfault (reproduced)**: tool configuration dialogs must
  close with `deleteLater()`, never `setParent(None)` or a dropped last
  reference.  The dialog owns a `QOpenGLWidget` and Wayland surfaces; after
  the memory fix dropped the last Python reference inside `closeEvent`, GC
  freed the dialog during real pointer/drag handling.  Reproduced 2026-12-03
  on `64228d3` with real Wayland input (Mutter RemoteDesktop + ScreenCast):
  `SIGSEGV` in `QWidget::mapToGlobal(QPointF const&)` at
  `libQt6Widgets` offset `0x1e2e79`, with the precursor warning
  `ToolConfigDialog(...): No drag target set.`  The dangling `QWidget` is the
  freed dialog.  A/B with the same 300 s harness: old code crashes at ~95 s;
  only `deleteLater()` survives 300 s / 48 runs / 174 real drags; `91f21e5`
  survives 300 s / 56 runs / 245 real drags.  Orphan services also retire one
  event-loop turn after `thread.finished`, replaced engines clear every
  `tool._execution_service`, and `Viewer3D` never calls GL without a valid
  context.  The original core was discarded by apport.  The crash was only
  reproduced with real compositor input (Mutter RemoteDesktop + ScreenCast);
  synthetic QMouseEvent injection never triggered it.  The temporary repro
  branch and its harness were removed after the root cause was isolated;
  `tests/ui/test_memory_lifecycle.py` guards the deferred dialog destruction
  and `scripts/memory_stress.py` covers the memory plateau.
- Latest verification: `1275 passed, 11 skipped, 3 xfailed`; the 16 failures
  are the environment's missing `zbar` library.  The 39-frame depth job finds
  39/39 true detections with no false positives.  The 1005-frame
  geometry-vs-TemplateMatch gate: 0 lost/extra, max 5.535 px / 1.162 deg /
  2.065 % scale; the strict 5 px / 2 deg / 1.5 % gate still fails on 2
  translation and 7 scale rows (both reference-limited).  Synthetic ShapeMatch
  matrix: 0.008 px / 0.021 deg / 0.0002 scale std.  Geometry 60.7 ms vs
  TemplateMatch 406.5 ms.
- Next work: review frames `0867` and `0957` (>5 px) and the TemplateMatch
  scale reference (always 1.0); validate Beckhoff ADS and Siemens S7 on real
  hardware; run `docs/SMOKE_TEST.md` on release hardware.  The local
  standalone bundle was rebuilt with the current fixes and passes
  `scripts/smoke_standalone.py`.
- Resume with `git pull origin dev`, `pip install -e ".[dev,plc,protocols]"`
  and `pytest -q --ignore=tests/test_trainer_equivalence.py`.
