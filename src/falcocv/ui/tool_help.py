"""
Tool documentation data for FalcoCV.

Each tool entry is a dict with keys:
  name, category, purpose,
  inputs, outputs, params, result (optional),
  notes (optional), see_also (optional)

Application guides (install, CLI, HMI, web, user libraries, ...) live in
``falcocv.ui.app_help`` and are merged into ``TOOL_HELP`` at the end of this
module, so the dialog and the tests use one lookup table.
"""

TOOL_HELP = {}

# ── Lookup helpers ────────────────────────────────────────────────────────

TYPE_TO_HELP_KEY = {
    "ImageLoader": "Image Loader",
    "GigeCameraLoader": "GigE Camera",
    "DepthRangeLoader": "Depth/Range Loader",
    "FixtureOverlay": "Fixture Overlay",
    "BlobDetector": "Blob Detector",
    "FiltersTool": "Filters",
    "HistogramTool": "Histogram",
    "Histogram": "Histogram",
    "ImageCalculatorTool": "Image Calculator",
    "ColorRange": "Color Range",
    "ImageTransform": "Image Transform",
    "ImageFileWriter": "Image File Writer",
    "TemplateMatch": "Template Match",
    "ShapeMatch": "Shape Match",
    "BarcodeDecoder": "Barcode Decoder",
    "MeasurementTool": "Measurement",
    "PythonScriptTool": "Python Script",
    "EdgeDetection": "Edge Detection",
    "LineFit": "Line Fit",
    "CircleFit": "Circle Fit",
    "Block": "Block",
    "Classifier": "Classifier",
    "AnomalyDetector": "Anomaly Detector",
    "OCR": "OCR",
    "PlaneFitter": "Plane Fitter",
    "HeightBlobs3D": "Height Blobs 3D",
}


def get_doc_for_tool(tool) -> dict:
    """Look up the documentation entry for a BaseTool instance."""
    cls_name = tool.__class__.__name__
    key = TYPE_TO_HELP_KEY.get(cls_name, tool.name)
    return TOOL_HELP.get(key, {})


# ── Acquisition ────────────────────────────────────────────────────────────

TOOL_HELP["Image Loader"] = {
    "name": "Image Loader",
    "category": "Acquisition",
    "purpose": (
        "Loads image files from disk. Supports single-file loading or sequential "
        "folder browsing (useful for inspecting datasets frame by frame). "
        "Handles BGRA-to-BGR conversion automatically."
    ),
    "inputs": [],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Loaded image with BGRA→BGR conversion applied if needed."},
    ],
    "params": [
        {"name": "mode", "default": '"File"',
         "description": "'File' loads a single image. 'Folder' enables sequential browsing."},
        {"name": "file_path", "default": '""',
         "description": "Path to an image file (used in File mode)."},
        {"name": "folder_path", "default": '""',
         "description": "Path to a folder (used in Folder mode)."},
        {"name": "sort_by", "default": '"Name"',
         "description": "Sort order when browsing a folder: 'Name' or 'Date'."},
        {"name": "current_index", "default": "0",
         "description": "Index in the sorted file list. The tool advances this automatically on each execution when advance=True."},
        {"name": "delay", "default": "0",
         "description": "Loop delay in milliseconds shown in Folder mode for UI playback; it is stored with the job."},
    ],
    "notes": (
        "Supports common formats: PNG, JPEG, BMP, TIFF. In Folder mode the tool increments "
        "current_index when advance=True, cycling back to the first image at the end, making it "
        "easy to step through a dataset by connecting a trigger or using the Step/Advance buttons. "
        "BGRA and grayscale-plus-alpha inputs are normalized to BGR or grayscale; other dtypes "
        "(for example 16-bit PNG) are kept as loaded. File mode does not use current_index."
    ),
    "see_also": ["GigE Camera"],
}

TOOL_HELP["Depth/Range Loader"] = {
    "name": "Depth/Range Loader",
    "category": "Acquisition",
    "purpose": (
        "Loads single-channel depth / range images (FCD v3, TIFF, PNG, BMP, JPEG) as float32 "
        "arrays. FCD v3 stores raw uint16 counts plus X/Y/Z calibration in its header; "
        "other formats use the scale and X/Y/Z calibration parameters. "
        "Can generate a 3D point cloud using simple metric resolution for interactive "
        "3D visualization in the built-in Viewer3D."
    ),
    "inputs": [],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Float32 single-channel depth map. Contains _3d_data (point cloud) if Generate 3D is enabled — toggle with 'Show 3D' checkbox in the viewer. Point-cloud colors are generated lazily when a 3D viewer opens."},
    ],
    "params": [
        {"name": "mode", "default": '"File"',
         "description": "'File' loads one depth file; 'Folder' browses a folder sequentially."},
        {"name": "file_path", "default": '""',
         "description": "Path to a depth/range image file on disk (File mode)."},
        {"name": "folder_path", "default": '""',
         "description": "Folder with depth/range files (Folder mode)."},
        {"name": "sort_by", "default": '"Name"',
         "description": "Folder sort order: 'Name' or 'Date'."},
        {"name": "current_index", "default": "0",
         "description": "Current index in the sorted folder list. Advances on advance=True; not serialized in jobs."},
        {"name": "delay", "default": "0",
         "description": "Loop delay in milliseconds shown in Folder mode for UI playback; it is stored with the job."},
        {"name": "scale", "default": "1.0",
         "description": "Multiplier applied to raw integer/float depths for non-FCD inputs. Ignored for calibrated FCD v3 images."},
        {"name": "zero_as_invalid", "default": "True",
         "description": "If True, pixels with value 0 are treated as invalid when generating the point cloud and range views."},
        {"name": "x_res", "default": "1.0",
         "description": "Physical resolution per column in X direction (e.g. mm/pixel)."},
        {"name": "y_res", "default": "1.0",
         "description": "Physical resolution per row in Y direction (e.g. mm/pixel)."},
        {"name": "z_res", "default": "1.0",
         "description": "Scale factor converting depth values to physical Z (e.g. mm/count)."},
        {"name": "z_offset", "default": "0.0",
         "description": "Added to Z after scaling to center the cloud (e.g. depth_range)."},
        {"name": "generate_3d", "default": "False",
         "description": "If True, converts the depth map to a 3D point cloud and attaches it as _3d_data on the VisionImage."},
        {"name": "target_points", "default": "1000000",
         "description": "Target point budget for the generated cloud when generate_3d is enabled."},
        {"name": "show_all_points", "default": "False",
         "description": "If True, keep every valid pixel when generating 3D (sets the effective target to 0)."},
    ],
    "notes": (
        "The depth map is always loaded as float32. For non-FCD inputs, the scale parameter "
        "converts raw values: result = raw * scale. "
        "FCD v3 is the native FalcoCV depth container: uint16 raw counts, LZ4 compression "
        "and X/Y/Z calibration in the header. FCD v3 calibration takes precedence over "
        "the manual X/Y/Z fields and the scale parameter is ignored. "
        "TIFF loading tries imagecodecs, then OpenCV, then tifffile. Use "
        "scripts/convert_depth_to_fcd.py to convert raw TIFF batches to FCD v3. "
        "The 3D point cloud generation uses x = (width - 1 - col) * x_res, "
        "y = row * y_res, z = depth * z_res + z_offset. "
        "Set generate_3d=True to visualize the depth data as a 3D point cloud."
    ),
    "see_also": ["Image Loader", "Blob Detector", "Filters"],
}

TOOL_HELP["GigE Camera"] = {
    "name": "GigE Camera",
    "category": "Acquisition",
    "purpose": (
        "Acquires frames from a GigE Vision or USB3 Vision camera using the Harvesters "
        "GenTL producer. Supports hardware triggering, exposure control, and simulation "
        "mode for development without a physical camera."
    ),
    "inputs": [],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Live camera frame in BGR or grayscale format."},
    ],
    "params": [
        {"name": "camera_type", "default": '"Hardware"',
         "description": "'Hardware' connects to a real camera. 'Simulation' uses a virtual camera for testing."},
        {"name": "cti_path", "default": '""',
         "description": "Path to the GenTL producer .cti file (provider-specific transport layer)."},
        {"name": "camera_serial", "default": '""',
         "description": "Serial number of the camera to connect. Leave empty to auto-select."},
        {"name": "trigger_mode", "default": '"SoftwareTrigger"',
         "description": "'FreeRun' streams continuously. 'SoftwareTrigger' waits for a software signal. 'HardwareTrigger' waits for an external hardware signal."},
        {"name": "exposure_us", "default": "20000.0",
         "description": "Exposure time in microseconds."},
        {"name": "output_format", "default": '"BGR"',
         "description": "Pixel format: 'BGR' for color, 'Gray' for monochrome."},
        {"name": "custom_features", "default": "{}",
         "description": "Optional GenICam feature overrides as a {FeatureName: ValueAsString} dictionary applied when connecting."},
    ],
    "notes": (
        "Thread-safe: camera acquisition runs in a separate thread to avoid blocking the UI. "
        "The tool uses a ring buffer of configurable size. In Simulation mode it generates "
        "test patterns so you can develop pipelines without a camera. "
        "Custom GenICam features can be set via the 'custom_features' dict in advanced use. "
        "If the camera cannot be opened or the requested format is unavailable, the tool reports "
        "an acquisition error instead of returning an empty frame."
    ),
    "see_also": ["Image Loader", "Depth/Range Loader"],
}

# ── Vision Tools ───────────────────────────────────────────────────────────

TOOL_HELP["Blob Detector"] = {
    "name": "Blob Detector",
    "category": "Inspection",
    "purpose": (
        "Detects and analyzes blobs (connected components) in an image using thresholding "
        "and contour analysis. Supports fixed and adaptive thresholding, area-based filtering, "
        "and configurable result sorting."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image for blob detection."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with contour, centroid, and label overlays."},
        {"name": "binary mask", "type": "VisionImage",
         "description": "Binary threshold mask used for contour detection. Same size as input."},
        {"name": "count", "type": "int",
         "description": "Number of blobs found after area filtering."},
        {"name": "results", "type": "ToolResults[BlobResult]",
         "description": "Collection of BlobResult items, one per detected blob."},
    ],
    "params": [
        {"name": "threshold_mode", "default": '"Fixed"',
         "description": "'Fixed' uses a global threshold value. 'Adaptive' uses local adaptive thresholding."},
        {"name": "threshold_value", "default": "128",
         "description": "Global threshold (0-255). Used only in Fixed mode."},
        {"name": "adaptive_block_size", "default": "11",
         "description": "Block size for adaptive thresholding (odd number, 3-99)."},
        {"name": "adaptive_const", "default": "2",
         "description": "Constant subtracted from the local mean in adaptive mode."},
        {"name": "polarity", "default": '"Bright Blobs"',
         "description": "'Bright Blobs' detects pixels above threshold. 'Dark Blobs' detects pixels below."},
        {"name": "blob_mode", "default": '"Outer"',
         "description": "'Outer' keeps only the outermost contours and matches the historical behaviour. "
                        "'Nested' also includes isolated regions inside holes, for example dark holes inside "
                        "a bright part surrounded by a dark background."},
        {"name": "area_min", "default": "100",
         "description": "Minimum blob area in pixels. Smaller blobs are discarded."},
        {"name": "area_max", "default": "1000000",
         "description": "Maximum blob area in pixels. Larger blobs are discarded."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of blobs required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "sort_mode", "default": '"Area Descending"',
         "description": "Sort order: None, Area Ascending, Area Descending, X Ascending, Y Ascending."},
        {"name": "output_mode", "default": '"Full Image"',
         "description": "'Full Image' outputs the original image with overlays. 'ROI Only' crops to the ROI."},
        {"name": "show_contours", "default": "True",
         "description": "Draw blob boundary contours on the output image."},
        {"name": "show_centroids", "default": "True",
         "description": "Mark the center point of each detected blob."},
        {"name": "show_labels", "default": "True",
         "description": "Show ID and area text next to each blob."},
        {"name": "show_search_roi", "default": "True",
         "description": "Show the search region overlay."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Search region [x, y, width, height, angle] in fixture coordinates. Zero width/height = full image."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays to the input image for downstream tools."},
    ],
    "result": {
        "class": "BlobResult",
        "fields": [
            {"name": "id", "type": "int", "description": "Zero-based index after sorting."},
            {"name": "x", "type": "float", "description": "Centroid X coordinate (image pixels)."},
            {"name": "y", "type": "float", "description": "Centroid Y coordinate (image pixels)."},
            {"name": "area", "type": "float", "description": "Blob area in square pixels."},
        ],
    },
    "notes": (
        "The binary mask output is a full-size image with the ROI area filled and the rest black — "
        "useful for feeding into downstream tools. Coordinates are in image-pixel space, not fixture-relative."
    ),
    "see_also": ["Filters", "Template Match"],
}

TOOL_HELP["Filters"] = {
    "name": "Filters",
    "category": "Processing",
    "purpose": (
        "Applies a sequential pipeline of preprocessing filters to the input image. "
        "Each filter operates on the result of the previous one, allowing complex "
        "processing chains like blur → threshold → morphology in a single tool. "
        "Supports Gaussian/Median/Bilateral blur, sharpen, Sobel, Canny, morphology, "
        "threshold, CLAHE, normalize, equalize, color conversion, invert, resize, "
        "rotate/flip and Pixel Map. All filters operate within a global ROI and the "
        "result can be output as the full image (with ROI warped back) or ROI-only."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image to process."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Filtered result with optional overlay showing the ROI region."},
    ],
    "params": [
        {"name": "filters", "default": "[]",
         "description": "Ordered list of filter dicts. Each has 'enabled', 'type', and type-specific params."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Global region of interest [x, y, width, height, angle]. Zero size = full image."},
        {"name": "output_mode", "default": '"Full Image"',
         "description": "'Full Image' maps the filtered ROI back onto the original. 'ROI Only' returns just the patch."},
        {"name": "output_dtype", "default": '"same"',
         "description": "'same' keeps the input dtype (float32 depth stays depth). 'uint8' publishes an 8-bit image, required for grayscale/threshold views of a range image."},
        {"name": "show_overlays", "default": "True",
         "description": "Show the ROI outline on the output image."},
    ],
    "result": None,
    "notes": (
        "Filters execute in order from top to bottom in the table. Unchecked filters are skipped. "
        "Each filter receives the output of the previous filter. The global ROI is applied once "
        "before the pipeline and the result is mapped back (if Full Image mode) or cropped (if ROI Only). "
        "An empty chain (or one with every filter disabled) publishes the input image by reference: "
        "no pixel copy, no NaN scan and no point-cloud regeneration. "
        "Filter types: Gaussian Blur, Median Blur, Bilateral Filter, Sharpen, Sobel (X/Y/Magnitude/Angle), "
        "Canny Edge, Morphology, Threshold, CLAHE, Normalize, Equalize Histogram, Color Conversion (Gray/R/G/B/H/S/V/Lightness), "
        "Invert, Resize (Factor/Width/Height/Longest Side), Rotate/Flip, Pixel Map."
    ),
    "see_also": ["Blob Detector", "Histogram"],
    "filters": {
        "gaussian_blur": {
            "name": "Gaussian Blur",
            "how_it_works": "Convolves the image with a 2D Gaussian kernel. The kernel is separable (applied in X then Y), making it fast even for large sizes.",
            "effect": "Removes Gaussian noise and fine detail. The result looks blurry or out of focus.",
            "params_detail": [
                {"name": "Kernel Size", "detail": "Neighbourhood size (odd). Larger = more blur. Range: ≥3."},
                {"name": "Sigma", "detail": "Standard deviation. Larger = more blur. Set to 0 for auto-sigma."},
            ],
            "when_to_use": "Noise reduction, removing texture before thresholding or edge detection, general smoothing.",
            "limitations": "Does not preserve edges — they blur uniformly. Use Bilateral or Median for edge preservation.",
        },
        "median_blur": {
            "name": "Median Blur",
            "how_it_works": "Replaces each pixel with the median value of its neighbours. A non-linear rank filter.",
            "effect": "Removes salt-and-pepper and impulse noise while preserving edges better than Gaussian blur.",
            "params_detail": [
                {"name": "Kernel Size", "detail": "Neighbourhood diameter (odd). Larger = more smoothing."},
            ],
            "when_to_use": "Removing dead pixels, dust spots, or any sparse impulse noise. Preprocessing before thresholding.",
            "limitations": "Slower than Gaussian for large kernels. Less effective on Gaussian noise.",
        },
        "bilateral": {
            "name": "Bilateral Filter",
            "how_it_works": "Each pixel is a weighted average of its neighbours. Weight = spatial Gaussian × range Gaussian (intensity difference). Pixels across strong edges get near-zero weight.",
            "effect": "Smooths uniform regions while preserving sharp edges. Produces a 'cartoon-like' result at high sigma_space and low sigma_color.",
            "params_detail": [
                {"name": "Diameter", "detail": "Kernel size. Larger = slower. ≤0 = auto. Typical: 5–9."},
                {"name": "Sigma Color", "detail": "Intensity deviation. High = more colours blend (less edge preservation). Typical: 10–100."},
                {"name": "Sigma Space", "detail": "Spatial deviation. High = blurrier. Typical: 10–100."},
            ],
            "when_to_use": "Noise reduction without losing edges, portrait retouching, preparing images for segmentation.",
            "limitations": "Computationally expensive for d > 9. Not real-time at high resolutions with large kernels.",
        },
        "sharpen": {
            "name": "Sharpen",
            "how_it_works": "Applies an unsharp-mask-style 3×3 kernel where the centre weight is boosted relative to its neighbours. Amount=0 gives identity (no change).",
            "effect": "Increases perceived sharpness by enhancing local contrast at edges.",
            "params_detail": [
                {"name": "Amount", "detail": "Sharpening strength. 0 = no change. Typical: 0.5–2.0. Higher values risk artifacts."},
            ],
            "when_to_use": "Compensating for lens softness, improving detail before inspection or pattern matching.",
            "limitations": "Amplifies noise. Can produce halos around strong edges at high Amount.",
        },
        "sobel": {
            "name": "Sobel",
            "how_it_works": "Computes the first spatial derivative using the Sobel operator. X mode convolves with [−1,0,+1], Y mode with its transpose. Magnitude = √(Gx²+Gy²). Angle = arctan2(Gy,Gx).",
            "effect": "Highlights edges: X shows vertical edges, Y shows horizontal edges, Magnitude shows edge strength regardless of direction, Angle shows direction encoded as intensity.",
            "params_detail": [
                {"name": "Mode", "detail": "X: vertical edges. Y: horizontal edges. Magnitude: edge strength. Angle: gradient direction (0–255 = −180°–+180°)."},
                {"name": "Kernel Size", "detail": "Derivative kernel (≥1, odd). 1 is ∂¹/∂x without smoothing. Larger values add Gaussian smoothing before differentiation."},
            ],
            "when_to_use": "Edge detection, texture analysis, feature extraction, gradient computation for further processing.",
            "limitations": "Sensitive to noise. Output is always uint8; true gradient magnitude is lost after normalisation.",
        },
        "canny": {
            "name": "Canny Edge",
            "how_it_works": "Multi-stage: Gaussian smoothing → Sobel gradient → non-maximum suppression (thins edges to 1 px) → double-threshold hysteresis. Weak edges connected to strong edges survive.",
            "effect": "Thin, binary edge map with good localisation. Only significant edges are kept.",
            "params_detail": [
                {"name": "Low Threshold", "detail": "Lower hysteresis bound. Edges below this are discarded. Typical: 20–80."},
                {"name": "High Threshold", "detail": "Upper hysteresis bound. Edges above this are kept as 'strong'. Typical: 60–240. Use ratio 1:2 or 1:3."},
                {"name": "Aperture", "detail": "Sobel kernel for gradient (3, 5, 7). Larger = more smoothing = fewer fine edges."},
            ],
            "when_to_use": "General edge detection for dimensional measurement, alignment, or input to further vision steps.",
            "limitations": "Parameter-dependent. Fixed thresholds fail under varying lighting. Aperture 7 loses fine detail.",
        },
        "morphology": {
            "name": "Morphology",
            "how_it_works": "Applies operations using a structuring element (kernel). Erode: min filter. Dilate: max filter. Open: erode→dilate. Close: dilate→erode. Gradient: dilate minus erode.",
            "effect": "Erode shrinks bright regions, Dilate grows them. Open removes small bright spots. Close fills small dark holes. Gradient extracts contours.",
            "params_detail": [
                {"name": "Operation", "detail": "Erode (shrink), Dilate (grow), Open (remove bright spots), Close (fill dark holes), Gradient (contours)."},
                {"name": "Kernel Shape", "detail": "Rectangle (sharp corners), Ellipse (smooth), Cross (diamond-like)."},
                {"name": "Kernel Size", "detail": "Structuring element size (≥3, odd). Larger = stronger effect."},
                {"name": "Iterations", "detail": "Number of times to apply (≥1). More iterations = stronger effect."},
            ],
            "when_to_use": "Cleaning binary masks, separating touching objects, extracting boundaries, removing noise after thresholding.",
            "limitations": "On grayscale images the effect is less predictable than on binary. Multiple iterations can be slow on large kernels.",
        },
        "threshold": {
            "name": "Threshold",
            "how_it_works": "Simple binarisation: pixel ≥ Value → 255, else → 0. Inverted reverses the logic.",
            "effect": "Produces a binary mask. Good vs bad regions separated by a single intensity cutoff.",
            "params_detail": [
                {"name": "Value", "detail": "Cutoff intensity (0–255). Adjust with slider."},
                {"name": "Inverted", "detail": "When checked, pixels ≥ value become 0 (black). Useful for dark-on-bright inspection."},
            ],
            "when_to_use": "Quick segmentation under controlled lighting, creating masks for blob detection, pass/fail area checks.",
            "limitations": "Requires uniform lighting and high contrast. Single threshold cannot separate more than two classes. Use CLAHE as preconditioner for uneven illumination.",
        },
        "clahe": {
            "name": "CLAHE",
            "how_it_works": "Divides the image into a grid, equalises each tile's histogram locally, clips bins above clip_limit and redistributes. Blends tile boundaries bilinearly.",
            "effect": "Enhances local contrast without over-amplifying noise. Reveals detail in both shadows and highlights.",
            "params_detail": [
                {"name": "Clip Limit", "detail": "Maximum histogram bin height. Higher = more contrast but also more noise. Typical: 1–4."},
                {"name": "Grid Size", "detail": "Number of tiles per dimension. Smaller = more local adaptation. Typical: 4–16."},
            ],
            "when_to_use": "Images with uneven lighting, low local contrast, microscope/X-ray, preprocessing before threshold or edge detection.",
            "limitations": "Single-channel only (converts to grayscale). May produce artefacts with very small grid sizes.",
        },
        "normalize": {
            "name": "Normalize",
            "how_it_works": "Linear stretch: I' = (I − I_min) × (Max − Min) / (I_max − I_min) + Min. Uses NORM_MINMAX scaling.",
            "effect": "Maps the current intensity range to an arbitrary target range. Can maximise or reduce contrast.",
            "params_detail": [
                {"name": "Min", "detail": "Target minimum intensity (0–255). Pixels at I_min become this value."},
                {"name": "Max", "detail": "Target maximum intensity (0–255). Pixels at I_max become this value."},
            ],
            "when_to_use": "Standardising contrast across multiple captures, preparing images for ML, visualisation.",
            "limitations": "Global only. A single outlier pixel can compress the rest of the range. No non-linear adjustment.",
        },
        "equalize": {
            "name": "Equalize Histogram",
            "how_it_works": "Computes the histogram, builds the cumulative distribution function (CDF), and remaps each pixel: new_value = CDF(old_value) × 255.",
            "effect": "Maximises global contrast automatically. The histogram becomes approximately flat. Dark images become brighter.",
            "params_detail": [],
            "when_to_use": "Low-contrast images, backlit scenes, automatic contrast improvement without tuning any parameters.",
            "limitations": "Global only — cannot handle uneven illumination. May amplify noise in flat regions. For non-uniform lighting use CLAHE.",
        },
        "color_conversion": {
            "name": "Color Conversion",
            "how_it_works": "Extracts a single channel from a colour image or converts to grayscale. RGB channels are split directly. HSV and HLS channels are computed via colour space conversion.",
            "effect": "Grayscale produces a standard monochrome image. R/G/B show the contribution of each sensor channel. H/S/V and Lightness reveal colour properties independent of brightness.",
            "params_detail": [
                {"name": "Mode", "detail": "Grayscale: standard BGR→Gray weights. Red/Green/Blue: single channel. Hue (HSV): colour type (0–179). Saturation (HSV): colour purity. Value (HSV): brightness. Lightness (HLS): perceived brightness."},
            ],
            "when_to_use": "Grayscale for all downstream processing that expects monochrome. Red/Green/Blue to isolate coloured features. Hue to segment by colour regardless of shading. Saturation to find vivid vs dull regions.",
            "limitations": "Hue values wrap (red appears at both 0 and 179). Saturation and Value are sensitive to lighting. Single-channel extraction discards information.",
        },
        "invert": {
            "name": "Invert",
            "how_it_works": "Applies a bitwise NOT: new_pixel = 255 − old_pixel (for uint8). Every channel is inverted independently.",
            "effect": "Creates a photographic negative. White becomes black, black becomes white.",
            "params_detail": [],
            "when_to_use": "Inverting binary masks, reversing polarity for display, preparing images for operations that expect dark-on-bright.",
            "limitations": "No parameters. Output data type matches input.",
        },
        "resize": {
            "name": "Resize",
            "how_it_works": "Scales the image using the selected interpolation method. Factor mode multiplies both dimensions. Width and Height modes preserve aspect ratio. Longest Side scales so the larger dimension equals the given value.",
            "effect": "Changes image resolution. Useful for speeding up downstream processing or matching sizes for image arithmetic.",
            "params_detail": [
                {"name": "Mode", "detail": "Factor: uniform scale (0.5 = half size). Width: set width, auto height. Height: set height, auto width. Longest Side: fit within a square limit."},
                {"name": "Value", "detail": "Scale factor (Factor mode) or target pixel count (Width/Height/Longest Side modes)."},
                {"name": "Interpolation", "detail": "Nearest (blocky, fast). Linear (smooth, good default). Cubic (sharper, slower). Lanczos (best quality, slowest)."},
            ],
            "when_to_use": "Downscaling for performance in high-speed inspection, upscaling for display, matching image sizes before arithmetic operations.",
            "limitations": "Upscaling cannot add real detail. Nearest interpolation creates jagged edges. Lanczos is computationally expensive.",
        },
        "rotate_flip": {
            "name": "Rotate / Flip",
            "how_it_works": "Applies lossless 90° increments via cv2.rotate or axis reflection via cv2.flip.",
            "effect": "Rotate 90° CW/CCW turns the image a quarter turn. 180° flips upside-down. Flip Horizontal mirrors left↔right. Flip Vertical mirrors top↔bottom. Flip Both does both simultaneously.",
            "params_detail": [
                {"name": "Mode", "detail": "90° CW (clockwise), 90° CCW (counter-clockwise), 180° (half-turn), Flip H (left-right mirror), Flip V (top-bottom mirror), Flip Both (180° mirror)."},
            ],
            "when_to_use": "Correcting camera orientation, augmenting training data, mirroring for UI display.",
            "limitations": "90° rotations change width and height. Flipping does not. Non-90° rotation requires the Resize filter with a custom warp.",
        },
        "pixel_map": {
            "name": "Pixel Map",
            "how_it_works": "Applies a piecewise-linear transfer curve from input values to output values. The editor stores the final curve as control points; two points with the same input form a vertical step. Values outside the input domain pass through unchanged. Integer images use a lookup table; float range images evaluate the curve directly.",
            "effect": "Flat ranges become constant levels, ranges with different outputs become ramps, and a step between them becomes a hard threshold. 'Invert' flips the range, 'Threshold' creates a binary step and 'Normalize' stretches the observed data to the output range.",
            "params_detail": [
                {"name": "points", "detail": "Control points [input, output] sorted by input. Duplicate inputs define a step; the right-hand value wins at the boundary."},
                {"name": "domain", "detail": "Input domain the curve is defined on: the full dtype range for integer images, the observed data range for float range images."},
                {"name": "preserve_invalid", "detail": "Float inputs only: 0 and NaN (invalid depth) are never remapped."},
            ],
            "when_to_use": "Remapping depth ranges before measurement, isolating a height band, inverting Z, converting a range image to a displayable grayscale, or applying arbitrary calibration curves.",
            "limitations": "Float range images evaluate the curve pixel by pixel; integer images are much faster (LUT). On a float depth image the filter keeps float32 unless the tool output type is set to 8-bit.",
        },
    },
}

TOOL_HELP["Histogram"] = {
    "name": "Histogram",
    "category": "Processing",
    "purpose": (
        "Computes the image histogram and statistical descriptors (mean, std dev, min, max, median). "
        "Auto-detects the bit depth (8/10/12/14/16-bit) and selects appropriate bin count."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image for histogram analysis."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Visual plot of the histogram as an image."},
        {"name": "results", "type": "ToolResults",
         "description": "Results containing mean, std_dev, min_val, max_val, median_val, bins."},
    ],
    "params": [
        {"name": "bin_mode", "default": '"Auto"',
         "description": "'Auto' selects bin count based on bit depth (256 for 8-bit, 4096 for 12-bit, etc.) and uses the finite min/max range for float range images."},
        {"name": "num_bins", "default": "256",
         "description": "Custom bin count when bin_mode is not Auto."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Region of interest [x, y, width, height, angle] in fixture coordinates. Zero = full image."},
        {"name": "output_width", "default": "800",
         "description": "Width of the rendered histogram plot image."},
        {"name": "output_height", "default": "600",
         "description": "Height of the rendered histogram plot image."},
        {"name": "enable_output_image", "default": "True",
         "description": "If False, only the statistics result is published and output image is None."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Copy this tool's overlays to the input image."},
    ],
    "notes": (
        "The histogram image output is a plot (not the raw data). Use the results "
        "output to access statistical values in downstream tools. For integer images "
        "with one bin per value, mean/std/min/max are computed from the histogram "
        "itself and match the image exactly; float range images keep their exact "
        "finite-array statistics even though the plot uses 256 bins. Results contain "
        "mean, std_dev, min_val, max_val, median_val and bins as a single "
        "HistogramResult. The ROI is applied before computing the histogram."
    ),
    "see_also": ["Filters", "Blob Detector", "Color Range"],
}

TOOL_HELP["Template Match"] = {
    "name": "Template Match",
    "category": "Inspection",
    "purpose": (
        "Industrial multi-scale template matching with rotation and scale invariance. "
        "Searches for a reference pattern (template) in the input image and returns matches "
        "with position, angle, scale, and score. Supports user-defined origin point for "
        "fixture calibration."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Search image. Must have been trained (template captured) before matching."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with match bounding boxes, origins, and labels."},
        {"name": "count", "type": "int",
         "description": "Number of matches found."},
        {"name": "trained", "type": "bool",
         "description": "True if a template has been trained."},
        {"name": "results", "type": "ToolResults[TemplateMatchResult]",
         "description": "Collection of match results."},
    ],
    "params": [
        {"name": "train_roi", "default": "[0, 0, 0, 0, 0]",
         "description": "ROI for capturing the reference template."},
        {"name": "search_roi", "default": "[0, 0, 0, 0, 0]",
         "description": "ROI for searching. Zero = full image."},
        {"name": "score_threshold", "default": "0.7",
         "description": "Minimum match score (0.0-1.0). Lower = more tolerant."},
        {"name": "angle_start", "default": "-3",
         "description": "Start of rotation search range (degrees)."},
        {"name": "angle_end", "default": "3",
         "description": "End of rotation search range (degrees)."},
        {"name": "angle_step", "default": "1",
         "description": "Rotation angle step (degrees). Smaller = more precise but slower."},
        {"name": "scale_start", "default": "1.0",
         "description": "Start of scale search range (fraction of template size)."},
        {"name": "scale_end", "default": "1.0",
         "description": "End of scale search range."},
        {"name": "scale_step", "default": "0.1",
         "description": "Scale step. Smaller = more precise but slower."},
        {"name": "pyramid_levels", "default": "3",
         "description": "Image pyramid depth for coarse-to-fine search."},
        {"name": "max_matches", "default": "1",
         "description": "Maximum number of matches to return."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of matches required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "origin_x", "default": "0.0",
         "description": "User-defined origin X offset from template center."},
        {"name": "origin_y", "default": "0.0",
         "description": "User-defined origin Y offset from template center."},
        {"name": "act_as_fixture", "default": "False",
         "description": "If True, the best match position/angle is applied as the output fixture."},
        {"name": "fixture_use_x", "default": "True",
         "description": "Copy the match X into the output fixture X."},
        {"name": "fixture_use_y", "default": "True",
         "description": "Copy the match Y into the output fixture Y."},
        {"name": "fixture_use_angle", "default": "True",
         "description": "Copy the match angle into the output fixture angle."},
        {"name": "show_labels", "default": "True",
         "description": "Draw match index and score labels."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI outline when it is smaller than the image."},
        {"name": "show_overlays", "default": "True",
         "description": "Master overlay visibility switch for the output image."},
        {"name": "show_found_region", "default": "True",
         "description": "Draw the matched template region rectangle."},
        {"name": "show_found_origin", "default": "True",
         "description": "Draw axes at the matched origin."},
        {"name": "range_vmin", "default": "None",
         "description": "Training range minimum for 2D float range inputs; computed automatically when training and persisted for inference."},
        {"name": "range_vmax", "default": "None",
         "description": "Training range maximum for 2D float range inputs; computed automatically when training and persisted for inference."},
        {"name": "range_zero_invalid", "default": "True",
         "description": "Treat zero-valued pixels as invalid when normalizing non-FCD 2D float range inputs."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays to the input image for downstream tools."},
    ],
    "result": {
        "class": "TemplateMatchResult",
        "fields": [
            {"name": "id", "type": "int", "description": "Match index."},
            {"name": "x", "type": "float", "description": "Match center X (image pixels)."},
            {"name": "y", "type": "float", "description": "Match center Y (image pixels)."},
            {"name": "angle", "type": "float", "description": "Rotation angle of the match (degrees)."},
            {"name": "scale", "type": "float", "description": "Scale of the match relative to the template."},
            {"name": "score", "type": "float", "description": "Match quality score (0.0-1.0)."},
        ],
    },
    "notes": (
        "Training captures the reference template; the template image and training state are stored "
        "inside the tool parameters so the job loads without external files. The search then finds "
        "instances of the template in the search ROI over the configured angle/scale/pyramid range. "
        "The origin point lets you define a specific reference location (for example a part corner) "
        "rather than the template center. For 2D float range inputs, range_vmin/range_vmax are "
        "computed from all valid training pixels (range_zero_invalid treats 0 as invalid) and "
        "persisted so inference uses the same grayscale normalization. When act_as_fixture is "
        "enabled, the output image fixture is composed from the best match using only the selected "
        "X/Y/Angle components; the angle is normalized to [-180, 180]. Use Shape Match when edges, "
        "not appearance, should drive the match."
    ),
    "see_also": ["Shape Match", "Blob Detector", "Filters"],
}

TOOL_HELP["Barcode Decoder"] = {
    "name": "Barcode Decoder",
    "category": "Inspection",
    "purpose": (
        "Detects and decodes QR codes, 1D barcodes (UPC, EAN, Code128, etc.), DataMatrix codes, "
        "and ArUco markers. Supports multiple code types simultaneously in Auto mode, with "
        "deduplication of overlapping detections."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image containing codes to decode."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with found-code overlays (bounding boxes, centers, labels)."},
        {"name": "count", "type": "int",
         "description": "Number of codes detected and decoded."},
        {"name": "results", "type": "ToolResults[CodeResult]",
         "description": "Collection of decoded code results."},
    ],
    "params": [
        {"name": "code_type", "default": '"Auto"',
         "description": "Detection mode: Auto, QR Code, Barcode 1D, DataMatrix, or ArUco."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Search region [x, y, width, height, angle] in fixture coordinates. Zero = full image."},
        {"name": "max_count", "default": "1",
         "description": "Maximum codes returned (0 = unlimited). Results are truncated to this count."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of codes required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "show_overlays", "default": "True",
         "description": "Master overlay visibility switch for the output image."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI when it is smaller than the image."},
        {"name": "show_found_region", "default": "True",
         "description": "Draw the detected code contour/bounding region."},
        {"name": "show_labels", "default": "True",
         "description": "Draw the code index, format and decoded text."},
        {"name": "show_found_origin", "default": "True",
         "description": "Draw the center point of each decoded code."},
        {"name": "act_as_fixture", "default": "False",
         "description": "Use the first decoded code's center and angle as the output fixture."},
        {"name": "fixture_use_x", "default": "True",
         "description": "Replace the output fixture X with the first code's X."},
        {"name": "fixture_use_y", "default": "True",
         "description": "Replace the output fixture Y with the first code's Y."},
        {"name": "fixture_use_angle", "default": "True",
         "description": "Replace the output fixture angle with the first code's angle."},
        {"name": "fixture_angle_offset", "default": "0.0",
         "description": "Angle correction added when acting as fixture (for example 90 for square 2D codes)."},
        {"name": "qr_params.eps_x", "default": "0.1",
         "description": "QR code X-axis position noise tolerance."},
        {"name": "qr_params.eps_y", "default": "0.1",
         "description": "QR code Y-axis position noise tolerance."},
        {"name": "barcode_params.downsampling_threshold", "default": "512",
         "description": "Downsample threshold used by the Auto/1D preprocessing path."},
        {"name": "barcode_params.gradient_threshold", "default": "64",
         "description": "Gradient threshold kept in the legacy 1D parameter dictionary."},
        {"name": "dmtx_params.shrink", "default": "2",
         "description": "Downsample factor for DataMatrix scanning. Higher = faster but may miss small codes."},
        {"name": "dmtx_params.timeout_ms", "default": "500",
         "description": "DataMatrix decode timeout in milliseconds."},
        {"name": "dmtx_params.enable_sharpening", "default": "True",
         "description": "Apply an unsharp mask before DataMatrix detection."},
        {"name": "aruco_params.dict_name", "default": '"DICT_6X6_250"',
         "description": "ArUco dictionary used for ArUco and Auto modes."},
        {"name": "aruco_params.cornerRefinementMethod", "default": "0",
         "description": "ArUco corner refinement: 0=NONE, 1=SUBPIX, 2=CONTOUR, 3=APRILTAG."},
        {"name": "aruco_params.detectInvertedMarker", "default": "False",
         "description": "Also detect ArUco markers with inverted black/white polarity."},
        {"name": "preprocessing.strategy", "default": '"no_clahe_then_fallback"',
         "description": "CLAHE strategy: no_clahe_then_fallback (try raw then CLAHE), always_clahe, or always_no_clahe."},
        {"name": "preprocessing.clahe_clip_limit", "default": "2.0",
         "description": "CLAHE clip limit used by the preprocessing fallback."},
        {"name": "preprocessing.clahe_tile_pct", "default": "2.0",
         "description": "CLAHE tile grid percentage used by the preprocessing fallback."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays to the input image for downstream tools."},
    ],
    "result": {
        "class": "CodeResult",
        "fields": [
            {"name": "id", "type": "int", "description": "Result index."},
            {"name": "x", "type": "float", "description": "Center X coordinate (image pixels)."},
            {"name": "y", "type": "float", "description": "Center Y coordinate (image pixels)."},
            {"name": "w, h", "type": "float", "description": "Detected code width and height in image pixels."},
            {"name": "angle", "type": "float", "description": "Rotation of the detected code (degrees, framework clockwise convention)."},
            {"name": "text", "type": "str", "description": "Decoded text/string content."},
            {"name": "format", "type": "str", "description": "Code format (QR, Barcode 1D, DataMatrix, ArUco:dict)."},
            {"name": "quality", "type": "float", "description": "Decode quality score."},
        ],
    },
    "notes": (
        "In Auto mode, backends are tried in order (fast 1D first, then QR with zxing fallback, "
        "DataMatrix and ArUco) on the original and CLAHE-preprocessed ROI; overlapping detections "
        "are deduplicated with IoU. Select a specific code type to avoid unnecessary work. "
        "DataMatrix can be slow on large full-resolution images: increase shrink or limit the ROI. "
        "Results are in image-pixel space; when act_as_fixture is enabled the first code sets the "
        "selected fixture components and the angle is normalized to [-180, 180]. Downstream ROIs "
        "use the resulting fixture coordinates."
    ),
    "see_also": ["OCR", "Template Match", "Image Transform"],
    "barcode_types": {
        "auto": {
            "name": "Auto",
            "how_it_works": "Runs all available detectors (QR, 1D, DataMatrix, ArUco) on the image and deduplicates overlapping detections using IoU.",
            "effect": "Finds any supported code type in a single pass.",
            "params_detail": [],
            "when_to_use": "When you don't know which code type to expect, or multiple types may appear.",
            "limitations": "Slower than selecting a specific type. May return false positives from overlapping detectors.",
        },
        "qr": {
            "name": "QR Code",
            "how_it_works": "Locates finder patterns (position detection patterns) and decodes the data module grid.",
            "effect": "Decodes QR codes with position, rotation, and content.",
            "params_detail": [
                {"name": "epsX/Y", "detail": "Noise tolerance. Higher values ignore more distortion. Typical: 0.05-0.5."},
            ],
            "when_to_use": "Tracking, product identification, URLs, serial numbers.",
            "limitations": "Requires good contrast and minimal perspective distortion. Large QR codes at distance may fail.",
        },
        "barcode_1d": {
            "name": "Barcode 1D",
            "how_it_works": "Decodes linear barcodes by detecting patterns of alternating bars and spaces. No user-configurable parameters.",
            "effect": "Decodes UPC, EAN, Code128, Code39, and other common 1D formats.",
            "params_detail": [],
            "when_to_use": "Retail products, logistics labels, industry-standard barcodes.",
            "limitations": "Performance depends on image resolution and contrast.",
        },
        "datamatrix": {
            "name": "DataMatrix",
            "how_it_works": "Locates and decodes DataMatrix codes using timing patterns and finder patterns. Supports square and rectangular variants.",
            "effect": "Decodes DataMatrix codes with position, rotation, and content.",
            "params_detail": [
                {"name": "Timeout", "detail": "Maximum decode time in ms. Increase for large images."},
                {"name": "Shrink", "detail": "Downsample factor. 1=full res, 2=half. Higher=faster but may miss small codes."},
                {"name": "Enable Sharpening", "detail": "Apply unsharp mask before detection. Helps with blurry codes."},
            ],
            "when_to_use": "Electronics manufacturing, medical devices, automotive DPM marks.",
            "limitations": "Large full-resolution scans can be slow. Use Shrink and Max Count for speed.",
        },
        "aruco": {
            "name": "ArUco",
            "how_it_works": "Detects binary square markers from a predefined dictionary. Each marker has a unique ID encoded in a grid pattern.",
            "effect": "Returns marker ID, corners, and pose information.",
            "params_detail": [
                {"name": "Dictionary", "detail": "Marker dictionary (DICT_4X4_50 to DICT_7X7_1000, plus AprilTag). Larger = more markers but harder to detect."},
                {"name": "Corner Refinement", "detail": "0=None, 1=Subpixel, 2=Contour, 3=AprilTag. Higher = smoother corners."},
            ],
            "when_to_use": "Camera calibration, augmented reality, robot guidance, multi-marker tracking.",
            "limitations": "Only works with ArUco markers (binary square pattern). Larger dictionaries are more prone to false positives at low resolution.",
        },
    },
}

TOOL_HELP["Measurement"] = {
    "name": "Measurement",
    "category": "Inspection",
    "purpose": (
        "Performs geometric measurements on overlay primitives (points, lines, contours, "
        "circles, ROIs) using a table-driven interface. Each row defines a measurement "
        "mode (distance, angle, area, perimeter, radius, diameter, width, or height) and "
        "selects the overlay elements to measure. Results can be converted from pixels "
        "to real-world units via the pixels-per-mm calibration."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image containing overlay primitives to measure."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with measurement overlays."},
        {"name": "count", "type": "int",
         "description": "Number of measurement results."},
        {"name": "results", "type": "ToolResults[MeasurementResult]",
         "description": "Collection of MeasurementResult items."},
    ],
    "params": [
        {"name": "overlay_measurements", "default": "[]",
         "description": "List of measurement rows. Each row has: enabled, mode, source1/2 (upstream tool), ref_id1/2, type1/2, strategy1/2, color and thickness."},
        {"name": "pixels_per_mm", "default": "1.0",
         "description": "Calibration factor used to convert pixel measurements: distances divide by it and areas by its square. 1.0 reports pixel-equivalent values while keeping the result unit label."},
        {"name": "show_measurement_lines", "default": "True",
         "description": "Draw the measurement line for distance rows and the highlighted line overlays for angle rows."},
        {"name": "show_labels", "default": "True",
         "description": "Show the measurement value label next to each measured feature."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's measurement overlays onto the input image."},
    ],
    "result": {
        "class": "MeasurementResult",
        "fields": [
            {"name": "id", "type": "int", "description": "Result index."},
            {"name": "type", "type": "str", "description": "Measurement type (distance, angle, area, perimeter, radius, diameter, width, height)."},
            {"name": "value", "type": "float", "description": "Measured value in calibrated units."},
            {"name": "unit", "type": "str", "description": "Unit (mm, mm², deg, or px)."},
            {"name": "x1, y1", "type": "float", "description": "First reference point in image pixels."},
            {"name": "x2, y2", "type": "float", "description": "Second reference point in image pixels."},
            {"name": "angle", "type": "float", "description": "Angle in degrees (0 = horizontal right)."},
            {"name": "label", "type": "str", "description": "Descriptive label."},
        ],
    },
    "notes": (
        "Measurements operate on overlay primitives generated by other tools (Edge Detection, "
        "Blob Detector, Template Match, Line Fit, Circle Fit, etc.). Each row selects its source "
        "tool, ref_id and element type; unresolved or incompatible rows are reported as errors. "
        "Distance works with point-like and closed primitives using center/closest/farthest/"
        "perimeter/centroid strategies; angle requires two lines; single-element modes (area, "
        "perimeter, radius, diameter, width, height) operate on one compatible primitive. "
        "Width and height are the ROI's width and height fields (not sorted by length). "
        "pixels_per_mm scales distance/perimeter values and squares the factor for areas; leave "
        "at 1.0 when working in pixels. Result coordinates and labels are in image-pixel space."
    ),
    "see_also": ["Blob Detector", "Edge Detection", "Line Fit", "Circle Fit", "Template Match"],
    "measurement_modes": {
        "distance": {
            "name": "Distance",
            "how_it_works": "Measures the Euclidean distance between two reference points selected from overlay primitives. Each side can use a different strategy to choose its reference point.",
            "effect": "Returns the distance between the two reference points, divided by pixels_per_mm.",
            "params_detail": [
                {"name": "Element 1/2", "detail": "Overlay primitive (point, axes, line, circle, ROI, contour, polygon)."},
                {"name": "Strategy", "detail": "Point selection: center for point/axes/circle/ROI; center, closest or farthest for lines; perimeter for ROI; centroid or closest for contour/polygon."},
            ],
            "when_to_use": "Measuring gap widths, part dimensions, feature spacing.",
            "limitations": "Accuracy depends on pixels_per_mm calibration. Requires two defined overlay primitives.",
        },
        "angle": {
            "name": "Angle",
            "how_it_works": "Computes the angle between two line primitives. Strategies determine which reference point on each line to use.",
            "effect": "Returns the angle in degrees between the two lines (0° = parallel, 90° = perpendicular).",
            "params_detail": [
                {"name": "Element 1/2", "detail": "Line overlay primitive only."},
                {"name": "Strategy", "detail": "Not used for the angle value; the acute angle between the line directions is returned."},
            ],
            "when_to_use": "Checking part alignment, perpendicularity, chamfer angles.",
            "limitations": "Both elements must be lines. Result is in degrees, not mm.",
        },
        "area": {
            "name": "Area",
            "how_it_works": "Computes the area enclosed by a contour, polygon, circle, or ROI using the shoelace formula or πr².",
            "effect": "Returns area in mm² (if calibrated) or px².",
            "params_detail": [
                {"name": "Element", "detail": "Single closed primitive (ROI, contour, polygon, circle)."},
            ],
            "when_to_use": "Measuring defect sizes, part surface area, hole areas.",
            "limitations": "Only works with closed primitives. Not for open contours.",
        },
        "perimeter": {
            "name": "Perimeter",
            "how_it_works": "Computes the total perimeter of a closed contour, polygon, or circle using arc length or 2πr.",
            "effect": "Returns the perimeter length in mm (if calibrated) or px.",
            "params_detail": [
                {"name": "Element", "detail": "Single closed primitive (contour, polygon, circle)."},
            ],
            "when_to_use": "Measuring part outlines, boundary lengths.",
            "limitations": "Only works with closed primitives.",
        },
        "radius": {
            "name": "Radius",
            "how_it_works": "Extracts the radius from a circle primitive.",
            "effect": "Returns the radius in mm (if calibrated) or px.",
            "params_detail": [
                {"name": "Element", "detail": "Circle primitive only."},
            ],
            "when_to_use": "Measuring hole radii, fillet sizes, circular features.",
            "limitations": "Only works with circle primitives.",
        },
        "diameter": {
            "name": "Diameter",
            "how_it_works": "Extracts the diameter (2 × radius) from a circle primitive.",
            "effect": "Returns the diameter in mm (if calibrated) or px.",
            "params_detail": [
                {"name": "Element", "detail": "Circle primitive only."},
            ],
            "when_to_use": "Measuring hole diameters, pin diameters, circular part dimensions.",
            "limitations": "Only works with circle primitives. Value = 2 × radius.",
        },
        "width": {
            "name": "Width",
            "how_it_works": "Reads the width field of a rectangular ROI primitive and divides it by pixels_per_mm.",
            "effect": "Returns the ROI width in the calibrated unit (mm label by default).",
            "params_detail": [
                {"name": "Element", "detail": "ROI primitive only."},
            ],
            "when_to_use": "Measuring rectangular part widths, gap widths in rectangular regions.",
            "limitations": "Only works with ROI primitives. Width is the ROI's width field, independent of rotation.",
        },
        "height": {
            "name": "Height",
            "how_it_works": "Reads the height field of a rectangular ROI primitive and divides it by pixels_per_mm.",
            "effect": "Returns the ROI height in the calibrated unit (mm label by default).",
            "params_detail": [
                {"name": "Element", "detail": "ROI primitive only."},
            ],
            "when_to_use": "Measuring rectangular part heights, strip lengths.",
            "limitations": "Only works with ROI primitives. Height is the ROI's height field, independent of rotation.",
        },
    },
}

TOOL_HELP["Color Range"] = {
    "name": "Color Range",
    "category": "Processing",
    "purpose": (
        "Segments an 8-bit image by an HSV color range and outputs a clean "
        "binary mask plus summary statistics. Supports hue wrap-around for "
        "reds, fixture-aware ROI processing, optional blur and morphology, "
        "mask inversion, and an interactive color picker in the configuration "
        "viewer."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "8-bit image to segment. Grayscale is treated as a neutral color (H=0, S=0, V=intensity)."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Original image (pixels unchanged) with an optional translucent mask overlay plus search ROI, bounding box, centroid and label overlays."},
        {"name": "binary mask", "type": "VisionImage",
         "description": "Full-size uint8 mask; 255 marks pixels matching the range inside the ROI, 0 elsewhere."},
        {"name": "results", "type": "ToolResults[ColorRangeResult]",
         "description": "One result with pixel count, coverage and the image-space bounding box and centroid of the mask."},
    ],
    "params": [
        {"name": "h_min / h_max", "default": "0 / 179",
         "description": "OpenCV hue bounds (0-179). When h_min > h_max, the range wraps across 0/179 (red)."},
        {"name": "s_min / s_max", "default": "0 / 255",
         "description": "Saturation bounds (0-255). An inverted range selects no pixels."},
        {"name": "v_min / v_max", "default": "0 / 255",
         "description": "Value bounds (0-255). An inverted range selects no pixels."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Search region [x, y, width, height, angle] in fixture coordinates. Zero size = full image."},
        {"name": "blur_kernel", "default": "0",
         "description": "Optional Gaussian blur kernel size before the HSV conversion (odd, 0 disables)."},
        {"name": "open_kernel", "default": "0",
         "description": "Optional morphological opening kernel applied to the mask (odd, 0 disables)."},
        {"name": "close_kernel", "default": "0",
         "description": "Optional morphological closing kernel applied after opening (odd, 0 disables)."},
        {"name": "morph_shape", "default": '"Ellipse"',
         "description": "Morphology kernel shape: 'Ellipse', 'Rectangle' or 'Cross'."},
        {"name": "invert", "default": "False",
         "description": "Invert the mask after morphology."},
        {"name": "output_mode", "default": '"Full Image"',
         "description": "'Full Image' outputs the annotated full image; 'ROI Only' outputs the annotated ROI crop."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI outline when it is smaller than the image."},
        {"name": "show_mask_overlay", "default": "True",
         "description": "Draw the matched mask as a translucent colored overlay on the output image (display-only; output pixels stay unchanged)."},
        {"name": "mask_overlay_alpha", "default": "0.35",
         "description": "Opacity of the mask overlay (0.0-1.0; the UI edits it as 0-100%)."},
        {"name": "mask_overlay_color", "default": "[255, 255, 0]",
         "description": "BGR tint color of the mask overlay (default cyan)."},
        {"name": "show_bbox", "default": "True",
         "description": "Draw the axis-aligned bounding box of matched pixels."},
        {"name": "show_centroid", "default": "True",
         "description": "Mark the centroid of matched pixels."},
        {"name": "show_labels", "default": "True",
         "description": "Show the pixel count and coverage label."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Copy this tool's overlays onto the input image for downstream tools."},
    ],
    "result": {
        "class": "ColorRangeResult",
        "fields": [
            {"name": "pixels", "type": "int", "description": "Number of matching pixels inside the processed ROI."},
            {"name": "coverage", "type": "float", "description": "Matched fraction of the processed ROI (0.0-1.0)."},
            {"name": "centroid_x, centroid_y", "type": "float", "description": "Mask centroid in image pixels."},
            {"name": "bbox_x, bbox_y", "type": "float", "description": "Top-left corner of the mask bounding box in image pixels."},
            {"name": "bbox_width, bbox_height", "type": "float", "description": "Size of the mask bounding box in image pixels."},
        ],
    },
    "tables": [
        {
            "title": "HSV Bounds",
            "headers": ["Parameter", "Range", "Behavior"],
            "code_columns": [0, 1],
            "rows": [
                [
                    "h_min / h_max",
                    "0-179",
                    "Normal interval when h_min <= h_max. When h_min > h_max the interval wraps across 0/179, selecting reds on both sides.",
                ],
                [
                    "s_min / s_max",
                    "0-255",
                    "Saturation interval. An inverted range (s_min > s_max) selects no pixels.",
                ],
                [
                    "v_min / v_max",
                    "0-255",
                    "Value/brightness interval. An inverted range (v_min > v_max) selects no pixels.",
                ],
            ],
        },
    ],
    "notes": (
        "Processing order: optional Gaussian blur -> BGR/gray to HSV -> HSV "
        "threshold -> morphological opening -> closing -> optional inversion. "
        "Hue is 0-179 in OpenCV units; setting H Min above H Max wraps across "
        "0/179 so reds on both sides are selected. The picker samples one "
        "pixel and centers the bounds at hue +/-10 and saturation/value +/-60. "
        "For grayscale inputs the neutral conversion yields H=0 and S=0 with "
        "V equal to the gray value. Non-uint8 images are rejected. ROI "
        "coordinates are fixture-relative; result coordinates and the binary "
        "mask are in full image-pixel space. Coverage is computed over the "
        "processed ROI, not the whole frame. The translucent mask overlay is a "
        "display primitive that shares the binary mask buffer; it never "
        "modifies or rasterizes into the output pixels. Mask overlay controls "
        "are available in the Mask Overlay section (show/hide, opacity and "
        "tint color)."
    ),
    "see_also": ["Blob Detector", "Filters", "Histogram", "Measurement"],
}

TOOL_HELP["Image Transform"] = {
    "name": "Image Transform",
    "category": "Processing",
    "purpose": (
        "Warps an image geometrically using rotation, scaling, translation "
        "or affine/perspective point correspondences. Supports color, "
        "grayscale, BGRA and depth/range images while transforming fixtures, "
        "2D overlays and optional 3D clouds with the same matrix."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Image to transform (8-bit color/grayscale or float32 depth/range)."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Transformed image with transformed fixture, overlays (including translucent MASK overlays) and regenerated 3D cloud when present."},
    ],
    "params": [
        {"name": "mode", "default": '"Rotate"',
         "description": "Transform mode: 'Rotate', 'Scale', 'Translate', 'Affine' or 'Perspective'."},
        {"name": "angle / center_mode / center_x / center_y", "default": "0.0 / Image Center / 0.0 / 0.0",
         "description": "Rotate: angle in degrees (positive clockwise on screen) and center in input image pixels."},
        {"name": "scale_x / scale_y / anchor_mode / anchor_x / anchor_y", "default": "1.0 / 1.0 / Image Center / 0.0 / 0.0",
         "description": "Scale: per-axis factors (negative mirrors) and anchor point; zero factors are rejected."},
        {"name": "dx / dy", "default": "0.0 / 0.0",
         "description": "Translate: offset in output pixels."},
        {"name": "affine_pairs / perspective_pairs", "default": "3 / 4 pairs",
         "description": "Source -> destination point pairs. Each point is Static (X/Y + Fixture or Image space) or Dynamic (reference to a point-like overlay in the input image)."},
        {"name": "output_size", "default": '"Same as Input"',
         "description": "'Same as Input', 'Auto Bounding Box' (Rotate/Scale) or 'Custom' width/height."},
        {"name": "output_width / output_height", "default": "640 / 480",
         "description": "Canvas size used when output_size is 'Custom'."},
        {"name": "interpolation", "default": '"Linear"',
         "description": "Resampling: 'Nearest', 'Linear', 'Cubic' or 'Lanczos'."},
        {"name": "border_mode / border_value", "default": '"Constant" / 0.0',
         "description": "Border handling: 'Constant' (with fill value), 'Replicate' or 'Reflect'."},
    ],
    "result": None,
    "tables": [
        {
            "title": "Transform Modes",
            "headers": ["Mode", "Inputs", "Output Size", "Behavior"],
            "code_columns": [0],
            "rows": [
                ["Rotate", "angle, center", "Same / Auto / Custom", "Positive angles rotate clockwise on screen. Auto/Custom recenter the transformed content."],
                ["Scale", "scale_x, scale_y, anchor", "Same / Auto / Custom", "Per-axis factors; negative values mirror. Zero factors are rejected. Auto/Custom recenter content."],
                ["Translate", "dx, dy", "Same / Custom", "Moves pixels by the offset; Auto is not available."],
                ["Affine", "3 point pairs", "Same / Custom", "6-DOF transform: rotation, scale, shear and translation; parallel lines stay parallel. Uses warpAffine."],
                ["Perspective", "4 point pairs", "Same / Custom", "8-DOF homography; can rectify keystone/foreshortening. Horizon-crossing mappings are rejected. Uses warpPerspective."],
            ],
        },
        {
            "title": "Point References",
            "headers": ["Mode", "Space", "Resolution"],
            "code_columns": [0, 1],
            "rows": [
                ["Static", "Fixture", "Converted once to input image pixels with the input fixture."],
                ["Static", "Image", "Used directly as input image pixels."],
                ["Dynamic", "Image", "Selected point-like overlay in the current input image (POINT/AXES/CIRCLE/ROI/LINE center); already image pixels and never fixture-corrected twice."],
            ],
        },
    ],
    "notes": (
        "Static points in 'Fixture' space are converted to input image pixels "
        "with the current input fixture; static 'Image' points and Dynamic "
        "overlay points are already image pixels and are never fixture-"
        "corrected twice. Dynamic sources support POINT, AXES, CIRCLE, ROI and "
        "LINE centers from input overlays and can be used on either side of a "
        "pair. Degenerate/collinear correspondences and invisible perspective "
        "horizons fail with an explicit error. Rotate and Scale with Auto or "
        "Custom output recenter the transformed content; Translate, Affine "
        "and Perspective use explicit output pixel coordinates. The input "
        "fixture pose and all 2D overlays are transformed with the same matrix "
        "(ROI/circle become polygons under non-similarity transforms), the "
        "output overlays are not copied back to the input, and an identity "
        "transform publishes the input image without copying pixels. For "
        "depth images the 3D cloud is regenerated when the input already had "
        "one."
    ),
    "see_also": ["Filters", "Color Range", "Fixture Overlay", "Plane Fitter"],
}

TOOL_HELP["Image File Writer"] = {
    "name": "Image File Writer",
    "category": "Processing",
    "purpose": (
        "Saves the current image to disk and passes it through unchanged. "
        "Supports standard image formats, calibrated FCD v3 depth files, "
        "PLY point-cloud output and optional JSON/CSV results files."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Image, depth/range map or annotated VisionImage to save."},
        {"name": "results", "type": "ToolResults (optional)",
         "description": "Optional upstream results to save as a companion JSON or CSV results file."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "The input image passed through by reference with overlays, calibration and 3D data intact."},
    ],
    "params": [
        {"name": "directory", "default": '""',
         "description": "Output folder. Environment variables and ~ are expanded."},
        {"name": "filename_template", "default": '"{tool}_{counter:06d}"',
         "description": "File name without extension. Tokens: {tool}, {name}, {counter}, {timestamp}, {date}, {time}, {width}, {height}; see Filename Tokens below."},
        {"name": "format", "default": '"PNG"',
         "description": "PNG, JPEG, BMP, TIFF, FCD or PLY. FCD is the calibrated raw-uint16 LZ4 depth container (v3); PLY writes an ASCII point cloud as the primary output."},
        {"name": "jpeg_quality", "default": "95",
         "description": "JPEG quality (1-100)."},
        {"name": "overwrite_mode", "default": '"Auto-increment"',
         "description": "'Auto-increment' appends _001, _002... when any target file exists; 'Overwrite' replaces the files."},
        {"name": "create_directories", "default": "True",
         "description": "Create the output folder when it does not exist."},
        {"name": "save_overlays", "default": "False",
         "description": "Render overlays onto a copy for visual image outputs. Ignored for FCD and raw depth."},
        {"name": "save_results", "default": "True",
         "description": "Write a companion results file (JSON/CSV) when the optional results input is connected."},
        {"name": "results_format", "default": '"JSON"',
         "description": "Results file format: 'JSON' or 'CSV'."},
        {"name": "ply_colors", "default": "True",
         "description": "PLY format only: include RGB colors (existing cloud colors or TURBO intensity colors)."},
        {"name": "ply_target_points", "default": "1000000",
         "description": "PLY format only: maximum point count when generating a cloud from depth; 0 exports every valid pixel."},
    ],
    "result": None,
    "tables": [
        {
            "title": "Filename Tokens",
            "headers": ["Token", "Format / Meaning", "Example"],
            "code_columns": [0, 2],
            "rows": [
                ["{tool}", "Sanitized tool name", "Image_File_Writer"],
                ["{name}", "Alias of {tool}", "Image_File_Writer"],
                ["{counter}", "Successful-save counter, starts at 1", "1"],
                ["{counter:06d}", "Counter with Python format spec", "000001"],
                ["{date}", "Local date YYYYMMDD", "20261217"],
                ["{time}", "Local time HHMMSS", "143508"],
                [
                    "{timestamp}",
                    "Local date and time with microseconds, "
                    "YYYYMMDD_HHMMSS_ffffff",
                    "20261217_143508_123456",
                ],
                ["{width}", "Input image width", "2448"],
                ["{height}", "Input image height", "2048"],
            ],
        },
        {
            "title": "Output Formats",
            "headers": ["Format", "Extension", "Primary Output", "Notes"],
            "code_columns": [0, 1],
            "rows": [
                ["PNG", ".png", "Image", "8-bit or 16-bit image. Save overlays applies to 8-bit visual images."],
                ["JPEG", ".jpg", "Image", "8-bit only; JPEG Quality applies. Depth and PLY inputs reject."],
                ["BMP", ".bmp", "Image", "8-bit image. Depth rejects."],
                ["TIFF", ".tiff", "Image", "8-bit image or raw uint16 depth (uncalibrated)."],
                ["FCD", ".fcd", "Depth image", "Calibrated raw uint16 depth with LZ4 payload and current image calibration."],
                ["PLY", ".ply", "Point cloud", "ASCII point cloud from existing _3d_data or generated from depth; PLY Options apply."],
            ],
        },
        {
            "title": "Template Examples",
            "headers": ["Template", "Example filename"],
            "code_columns": [0, 1],
            "rows": [
                [
                    "{tool}_{counter:06d}",
                    "Image_File_Writer_000001.png",
                ],
                ["pieza_{counter:06d}", "pieza_000001.png"],
                [
                    "{date}_{time}_{width}x{height}_{counter:04d}",
                    "20261217_143508_2448x2048_0001.png",
                ],
                [
                    "pieza_{timestamp}",
                    "pieza_20261217_143508_123456.fcd",
                ],
                [
                    "{tool}_{name}_{counter:06d}_{date}_{time}_"
                    "{timestamp}_{width}x{height}",
                    "Image_File_Writer_Image_File_Writer_000001_"
                    "20261217_143508_123456_2448x2048.png",
                ],
            ],
        },
    ],
    "notes": (
        "Standard image formats are saved atomically. For depth images, FCD "
        "converts the 2D float32 raw counts to uint16: fractions are rounded, "
        "NaN/Inf/<=0 become invalid 0, and values above 65535 fail with an "
        "error. The FCD header receives the current image calibration "
        "(scale_x/y -> x_res/y_res, scale_z -> z_scale, offset_z -> z_offset) "
        "and does not copy stale structural header fields from an input FCD. "
        "Raw depth PNG/TIFF outputs are uint16 without calibration; JPEG/BMP "
        "reject depth. PLY is a format: it writes <base>.ply instead of an "
        "image, uses existing _3d_data when present (without mutating it) or "
        "generates a local cloud from depth and calibration without attaching "
        "it to the input. To save FCD and PLY together, chain two Image File "
        "Writer tools. Results files share the resolved base name "
        "(<base>.fcd/.png/.jpg/.tiff/.ply + <base>.json/.csv). The tool is a "
        "passthrough: output image is the same input image/reference with "
        "overlays, calibration and 3D data intact. The filename template is "
        "a file name without extension; the selected format appends its "
        "extension automatically. {timestamp} uses six fractional-second "
        "digits (microseconds)."
    ),
    "see_also": ["Image Loader", "Depth/Range Loader", "Image Transform", "Filters"],
}

TOOL_HELP["Edge Detection"] = {
    "name": "Edge Detection",
    "category": "Processing",
    "purpose": (
        "1D caliper tool that detects edges along a scan line projected across a ROI. "
        "Supports single-edge detection (one transition) or edge-pair detection (width between "
        "two opposite-polarity transitions). Ideal for measuring features like silicone cords, "
        "gap widths, and any edge-to-edge distance. Configurable polarity, threshold, and sub-pixel "
        "interpolation for high-accuracy results."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Input image containing features to detect."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with edge overlays, direction arrow, and width line."},
        {"name": "count", "type": "int",
         "description": "Number of results (0 or 1)."},
        {"name": "results", "type": "ToolResults[EdgePairResult | SingleEdgeResult]",
         "description": "Collection of edge results. Single Edge mode: one SingleEdgeResult with "
                        "(x, y, score, polarity). Edge Pair mode: one EdgePairResult with "
                        "(x1, y1, x2, y2, width, score1, score2)."},
    ],
    "params": [
        {"name": "detect_mode", "default": '"Single Edge"',
         "description": "'Single Edge' finds one edge transition. 'Edge Pair' finds a pair of "
                        "edges and measures the width between them."},
        {"name": "edge_selector", "default": '"First"',
         "description": "Edge selection strategy for Single Edge mode: 'First', 'Last', or 'Strongest'."},
        {"name": "edge1_polarity", "default": '"Dark→Light"',
         "description": "Polarity of the first edge in Edge Pair mode: 'Dark→Light', "
                        "'Light→Dark', or 'Any'."},
        {"name": "edge2_polarity", "default": '"Light→Dark"',
         "description": "Polarity of the second edge in Edge Pair mode."},
        {"name": "single_polarity", "default": '"Any"',
         "description": "Polarity for Single Edge mode: 'Dark→Light', 'Light→Dark', or 'Any'."},
        {"name": "edge_threshold", "default": "5",
         "description": "Minimum gradient magnitude to consider as an edge (1-255)."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of edges required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "gaussian_sigma", "default": "1.0",
         "description": "Gaussian smoothing sigma applied to the 1D profile before the central-difference gradient. Values <= 0.1 skip smoothing."},
        {"name": "min_edge_width", "default": "3",
         "description": "Minimum distance in pixels between the two edges (Edge Pair mode)."},
        {"name": "max_edge_width", "default": "9999",
         "description": "Maximum distance in pixels between the two edges (Edge Pair mode)."},
        {"name": "subpixel", "default": "True",
         "description": "If True, edge positions are interpolated using parabolic peak fitting "
                        "for sub-pixel accuracy."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Region of interest [x, y, width, height, angle] in fixture coords."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the ROI outline on the output image."},
        {"name": "show_direction_arrow", "default": "True",
         "description": "Draw a directional arrow indicating scan direction along the ROI."},
        {"name": "show_edge_lines", "default": "True",
         "description": "Draw transverse lines at each detected edge."},
        {"name": "show_edge_points", "default": "True",
         "description": "Draw points at the center of each detected edge."},
        {"name": "show_labels", "default": "True",
         "description": "Show text labels with coordinates and polarity."},
        {"name": "show_width_line", "default": "True",
         "description": "Draw the width line connecting both edges with a label (Edge Pair mode)."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Copy this tool's overlays onto the input image for downstream tools."},
    ],
    "result": {
        "class": "EdgePairResult / SingleEdgeResult",
        "fields": [
            {"name": "id", "type": "int", "description": "Result index."},
            {"name": "x, y", "type": "float", "description": "Edge center coordinates (image pixels) — for SingleEdgeResult."},
            {"name": "x1, y1, x2, y2", "type": "float", "description": "Edge pair center coordinates — for EdgePairResult."},
            {"name": "width", "type": "float", "description": "Width in pixels between edge pair."},
            {"name": "score", "type": "float", "description": "Edge strength (gradient magnitude)."},
            {"name": "polarity", "type": "str", "description": "Edge polarity: 'Dark→Light', 'Light→Dark', or 'Any'."},
        ],
    },
    "notes": (
        "The ROI is sampled in its local frame: the ROI width is the U axis (averaged into the "
        "profile) and the ROI height is the V axis (the scan direction). The profile averages along "
        "U, smooths with gaussian_sigma, takes a central-difference gradient and finds peaks by "
        "polarity; Dark→Light means the signal brightens along the local +V scan direction. "
        "The direction arrow points along +V. This is much faster than running a full 2D edge "
        "detector over the ROI. Rotation is handled during ROI extraction, so the ROI angle is in "
        "fixture coordinates. Sub-pixel refinement uses parabolic fitting around the peak gradient "
        "sample; single-pixel modes return one edge, Edge Pair returns the first matching pair within "
        "min_edge_width..max_edge_width."
    ),
    "see_also": ["Blob Detector", "Measurement", "Template Match"],
}

# ── Logic / Custom ─────────────────────────────────────────────────────────

TOOL_HELP["Line Fit"] = {
    "name": "Line Fit",
    "category": "Inspection",
    "purpose": (
        "Finds a straight edge with a caliper array inside the search ROI: "
        "N parallel calipers measure subpixel edge positions across the ROI "
        "and a robust total-least-squares fit returns the line. The only "
        "point source is the caliper array; there is no overlay/contour-point "
        "input mode."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Image the calipers sample."},

    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Input image plus the fitted line, inliers and labels."},
        {"name": "count", "type": "int", "description": "1 when a line was fitted."},
        {"name": "results", "type": "ToolResults",
         "description": "x1/y1/x2/y2, angle (deg), length, rms, inliers, outliers, score, calipers, edge_points."},
    ],
    "params": [
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Caliper search region in fixture coordinates. The ROI width is the line/fit direction and the ROI height is the cross-scan direction. Required."},
        {"name": "caliper_count", "default": "9",
         "description": "Number of parallel calipers distributed along the ROI width."},
        {"name": "caliper_width", "default": "5.0",
         "description": "Pixels averaged along the ROI for each caliper profile."},
        {"name": "caliper_length", "default": "0.0",
         "description": "Scan length across the ROI height; 0 uses the full height."},
        {"name": "caliper_edge_polarity", "default": "Any",
         "description": "Any, Dark→Light or Light→Dark along the ROI's local V axis."},
        {"name": "caliper_selector", "default": "Best",
         "description": "Best (strongest peak), First or Last edge per caliper."},
        {"name": "caliper_threshold", "default": "5.0",
         "description": "Minimum 1D profile gradient for a caliper to report an edge."},
        {"name": "caliper_sigma", "default": "1.0",
         "description": "Gaussian smoothing of the caliper profile."},
        {"name": "caliper_subpixel", "default": "True",
         "description": "Parabolic subpixel refinement of the edge position."},
        {"name": "show_calipers", "default": "True",
         "description": "Draw the caliper scan segments."},
        {"name": "robust", "default": "True",
         "description": "Reject outliers (least-median RANSAC + capped trimming) before the least-squares fit."},
        {"name": "max_residual_px", "default": "0.0",
         "description": "Max residual in pixels; 0 derives a robust cutoff from the residual MAD."},
        {"name": "max_outlier_percent", "default": "20.0",
         "description": "Max percentage of points the fit may ignore; more outliers abort the fit (0 = no cap)."},
        {"name": "iterations", "default": "200",
         "description": "RANSAC iterations."},
        {"name": "min_points", "default": "2",
         "description": "Fail when fewer candidate points are available."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of line fits required (0 or 1); below the minimum the tool is marked as failed."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI outline on the output image."},
        {"name": "show_fit_line", "default": "True",
         "description": "Draw the fitted line and its center point."},
        {"name": "show_inliers", "default": "True",
         "description": "Draw the caliper edge points used by the final fit in green."},
        {"name": "show_outliers", "default": "False",
         "description": "Draw rejected caliper points in red."},
        {"name": "show_labels", "default": "True",
         "description": "Show angle and RMS label next to the fitted line."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays onto the input image for downstream tools."},
    ],
    "notes": (
        "The ROI is required: the width axis is the fit direction "
        "and the calipers scan across the short side.  The profile follows "
        "the ROI's local V axis, so Dark→Light means the edge brightens "
        "towards the ROI's local bottom.  The angle follows the measurement "
        "convention: atan2(-dy, dx) in image pixels, so a +1 image slope "
        "reports -45 degrees; without calibration the length stays in pixels.  "
        "Points beyond the robust cutoff are discarded, up to "
        "max_outlier_percent of the array, so one or two calipers on a wrong "
        "edge cannot pull the line.  If more than that are outside the cutoff "
        "the tool reports an error instead of publishing a biased fit; "
        "rejected points are drawn red with Show Outliers."
    ),
    "see_also": ["Circle Fit", "Measurement", "Edge Detection"],
}

TOOL_HELP["Circle Fit"] = {
    "name": "Circle Fit",
    "category": "Inspection",
    "purpose": (
        "Finds a circle edge with a radial caliper array inside the search "
        "ROI: N calipers scan inwards or outwards from the caliper ring and "
        "an algebraic least-squares fit returns the circle."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Image the radial calipers sample."},

    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Input image plus the fitted circle, center and labels."},
        {"name": "count", "type": "int", "description": "1 when a circle was fitted."},
        {"name": "results", "type": "ToolResults",
         "description": "cx/cy, radius, diameter, rms, inliers, outliers, score, calipers, edge_points."},
    ],
    "params": [
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Caliper search region in fixture coordinates, centred on the circle. Required."},
        {"name": "caliper_count", "default": "16",
         "description": "Number of radial calipers around the ROI centre."},
        {"name": "caliper_width", "default": "3.0",
         "description": "Pixels averaged along the tangent for each caliper profile."},
        {"name": "caliper_length", "default": "0.0",
         "description": "Radial band scanned from the ring in the selected direction; 0 uses 35% of the ROI short side."},
        {"name": "caliper_radius", "default": "0.0",
         "description": "Caliper ring radius; 0 uses the ROI's inscribed radius."},
        {"name": "caliper_direction", "default": "inward",
         "description": "Radial scan direction: inward (towards the ROI centre) or outward (away from it)."},
        {"name": "caliper_edge_polarity", "default": "Any",
         "description": "Any, Dark→Light or Light→Dark along the selected radial scan direction."},
        {"name": "caliper_selector", "default": "Best",
         "description": "Best (strongest peak), First or Last edge per caliper."},
        {"name": "caliper_threshold", "default": "5.0",
         "description": "Minimum 1D profile gradient for a caliper to report an edge."},
        {"name": "caliper_sigma", "default": "1.0",
         "description": "Gaussian smoothing of the caliper profile."},
        {"name": "caliper_subpixel", "default": "True",
         "description": "Parabolic subpixel refinement of the edge position."},
        {"name": "show_calipers", "default": "True",
         "description": "Draw the radial caliper scan segments."},
        {"name": "min_radius", "default": "0.0",
         "description": "Reject the fit when the radius is below this many pixels; 0 disables the limit."},
        {"name": "max_radius", "default": "0.0",
         "description": "Reject the fit when the radius is above this many pixels; 0 disables the limit."},
        {"name": "robust", "default": "True",
         "description": "Reject outliers (least-median RANSAC + capped trimming) before the least-squares fit."},
        {"name": "max_residual_px", "default": "0.0",
         "description": "Max residual in pixels; 0 derives a robust cutoff from the residual MAD."},
        {"name": "max_outlier_percent", "default": "20.0",
         "description": "Max percentage of points the fit may ignore; more outliers abort the fit (0 = no cap)."},
        {"name": "iterations", "default": "200",
         "description": "RANSAC iterations."},
        {"name": "min_points", "default": "3",
         "description": "Fail when fewer candidate points are available."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of circle fits required (0 or 1); below the minimum the tool is marked as failed."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI outline on the output image."},
        {"name": "show_fit_circle", "default": "True",
         "description": "Draw the fitted circle."},
        {"name": "show_center", "default": "True",
         "description": "Draw the fitted circle center point."},
        {"name": "show_inliers", "default": "True",
         "description": "Draw the caliper edge points used by the final fit in green."},
        {"name": "show_outliers", "default": "False",
         "description": "Draw rejected caliper points in red."},
        {"name": "show_labels", "default": "True",
         "description": "Show radius and RMS label next to the fitted circle."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays onto the input image for downstream tools."},
    ],
    "notes": (
        "The ROI is required: draw it around the circle and "
        "centred on it.  The ring starts at the caliper radius (auto = the "
        "ROI's inscribed radius); caliper_direction selects inwards (towards "
        "the centre) or outwards (away from it).  The profile follows that "
        "direction, so Dark→Light means the edge brightens towards the scan "
        "direction.  "
        "Collinear points make the fit degenerate and the tool reports an "
        "error instead of emitting a huge-radius circle.  Set Max radius to "
        "reject a straight edge, which otherwise fits a huge circle with a low "
        "RMS.  Radius and "
        "diameter stay in pixels until a calibration tool exists.  Points "
        "beyond the robust cutoff are discarded, up to max_outlier_percent of "
        "the array, so a couple of calipers on a wrong edge cannot pull the "
        "circle.  If more than that are outside the cutoff the tool reports "
        "an error instead of publishing a biased fit; rejected points are "
        "drawn red with Show Outliers."
    ),
    "see_also": ["Line Fit", "Measurement", "Blob Detector"],
}

TOOL_HELP["Python Script"] = {
    "name": "Python Script",
    "category": "Logic",
    "purpose": (
        "Runs user-defined Python code as part of the vision pipeline. Supports dynamic "
        "input/output ports, a built-in debugger (breakpoints, step-over, step-into, variable "
        "inspection), and access to the full VisionImage API including overlays and fixtures."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "script_code", "default": '""',
         "description": "Embedded Python code. The template shows the expected CustomTool class structure."},
        {"name": "script_path", "default": '""',
         "description": "Path to an external Python file (alternative to embedded code)."},
    ],
    "notes": (
        "The script must define a CustomTool subclass with __init__() and process(inputs) methods. "
        "Access inputs by name via the inputs dict. Set outputs with self.set_output(name, value). "
        "Ports are created and typed in the Terminals tab; each port has kind Image, Plane, Results or Any. "
        "Live objects and callbacks passed by the HMI are available as self.engine['name'] "
        "(for example self.engine['log'] for the HMI log callback or self.engine['plc']). "
        "Draw overlays with self.draw_*() methods. "
        "Port kinds filter the connection menu, exactly like a Block: an Image input only accepts "
        "Image outputs from earlier tools. "
        "The integrated debugger supports breakpoints (click line numbers), watch expressions, "
        "step-over (skip into function calls), step-into, and step-out. "
        "Breakpoints persist while the config window is open and are auto-cleaned when it closes."
    ),
    "see_also": ["Block"],
}

TOOL_HELP["Height Blobs 3D"] = {
    "name": "Height Blobs 3D",
    "category": "3D",
    "purpose": (
        "Segments the 3D ROI into regions that rise above a reference plane and "
        "measures each one. By default x/y are the centroid of the whole blob "
        "and h is the signed maximum height above the plane. The optional Tip "
        "band mode measures the centroid of the band just below the extreme "
        "point instead. ROIs only select the search region and never define "
        "coordinate origins."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage (depth)",
         "description": "Depth / range image."},
        {"name": "reference plane", "type": "PlaneModel",
         "description": "Plane published by Plane Fitter. Optional; without it, the horizontal capture-zero plane at Z=offset_z is used."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Input image with the blob contours and height labels."},
        {"name": "binary mask", "type": "VisionImage",
         "description": "Mask used for the segmentation, for tuning the thresholds."},
        {"name": "results", "type": "ToolResults[HeightBlobResult]",
         "description": "One entry per blob: x, y, z (world/fixture mm), h (signed plane height), area, volume and height stats."},
        {"name": "count", "type": "int",
         "description": "Number of measured height blobs."},
        {"name": "warnings", "type": "list[str]",
         "description": "Hints such as 'apply a negative plane_offset'."},
    ],
    "params": [
        {"name": "rois", "default": "[]",
         "description": "3D ROIs: rotated footprint plus a Z band. Only points inside are measured."},
        {"name": "plane_offset", "default": "0",
         "description": "Shifts the plane along its normal. Positive moves it up (+Z); "
                        "use a negative value when the part sits below the fitted surface."},
        {"name": "direction", "default": '"above"',
         "description": "above measures regions on the +Z/up side of the plane; below measures "
                        "regions on the other side. The extreme point is always the furthest "
                        "along the measurement direction; h is signed (negative for below)."},
        {"name": "centroid_mode", "default": '"blob"',
         "description": "blob reports the centroid of the whole region and h = maximum height; "
                        "tip reports the centroid and mean/median height of the tip band."},
        {"name": "min_height", "default": "0.2",
         "description": "Minimum height above the plane for a pixel to belong to a blob."},
        {"name": "seed_height", "default": "0.5",
         "description": "Hysteresis seed: a blob must reach this height somewhere to be kept."},
        {"name": "median_px", "default": "0",
         "description": "Median filter on the height map (0, 3, 5). Can erase very thin pins."},
        {"name": "close_px", "default": "1",
         "description": "Binary closing radius; merges 1-2 px gaps between pixels of the same part."},
        {"name": "open_px", "default": "1",
         "description": "Binary opening radius; removes isolated pixels."},
        {"name": "connectivity", "default": "8",
         "description": "4 or 8 neighbours for connected components."},
        {"name": "min_points", "default": "3",
         "description": "Minimum pixels per blob."},
        {"name": "max_blobs", "default": "100",
         "description": "Maximum number of height blobs returned; the largest/strongest are kept."},
        {"name": "watershed", "default": "False",
         "description": "Split touching blobs using a distance-transform watershed."},
        {"name": "watershed_erode_px", "default": "2",
         "description": "Erosion used to find one seed per blob before the watershed."},
        {"name": "tip_band", "default": "0.05",
         "description": "Tip mode only: band under the extreme point used to compute the tip position."},
        {"name": "tip_stat", "default": '"mean"',
         "description": "Tip mode only: mean or median of the tip band."},
        {"name": "sort_mode", "default": '"x"',
         "description": "none, x, y, h, area or grid. grid automatically detects the row/column orientation, then orders rows and columns."},
        {"name": "sort_descending", "default": "False",
         "description": "Reverse the order."},
        {"name": "show_overlays", "default": "True",
         "description": "Master overlay switch for the output image."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROIs when they are smaller than the image."},
        {"name": "show_contours", "default": "True",
         "description": "Draw the contour of each detected height blob."},
        {"name": "show_centroids", "default": "True",
         "description": "Draw the 2D contour centroid and 3D tip/centroid marker for each blob."},
        {"name": "show_labels", "default": "True",
         "description": "Draw blob index, height and area labels."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish this tool's overlays onto the input image for downstream tools."},
    ],
    "notes": (
        "Connect Plane Fitter to 'reference plane' or leave it unconnected to use "
        "the capture-zero plane at z=offset_z. Heights are measured along the "
        "plane normal, so a tilted part does not bias them. 'direction' selects the "
        "side of the plane that is measured: use 'below' when the features sit "
        "behind the fitted surface (for example pins recessed under the connector "
        "top). With 'centroid_mode' set to 'blob' (default), x/y are the centroid "
        "of the whole region and h is the maximum signed height; with 'tip', x/y/z/h "
        "come from the tip band. The 'binary mask' output is the fastest way to tune "
        "the thresholds, and the 3D view shows each measured point."
    ),
    "see_also": ["Plane Fitter", "Shape Match", "Blob Detector"],
}

TOOL_HELP["Block"] = {
    "name": "Block",
    "category": "Logic",
    "purpose": (
        "Groups a sub-workflow of tools into a single reusable block. Allows creating "
        "encapsulated processing pipelines with defined inputs and outputs, enabling "
        "modular design and reuse of common vision routines."
    ),
    "inputs": [],
    "outputs": [],
    "params": [],
    "notes": (
        "Double-click a Block to edit its internal workflow. A Block has no fixed parameters: "
        "its inputs and outputs are dynamic ports configured with the shared port table. Each "
        "port has kind Image, Plane, Results or Any. The block's inputs and outputs map to the "
        "external ports shown in the workflow tree. Blocks can be nested (a block inside another "
        "block) for hierarchical pipeline organization. Port kinds filter the connection menu: "
        "an Image input only accepts Image outputs from earlier tools."
    ),
    "see_also": ["Python Script"],
}

TOOL_HELP["Image Calculator"] = {
    "name": "Image Calculator",
    "category": "Processing",
    "purpose": (
        "Performs arithmetic, bitwise, and blending operations between two images or between "
        "an image and a constant. Operations execute sequentially in a pipeline, each receiving "
        "the result of the previous operation. The tool has two input ports (image_A and image_B) — operations "
        "that need only one image use Image A. When sizes differ between A and B, Image B is "
        "automatically resized to match A."
    ),
    "inputs": [
        {"name": "image_A", "type": "VisionImage / ndarray",
         "description": "Primary input image. Used for all operations."},
        {"name": "image_B", "type": "VisionImage / ndarray",
         "description": "Secondary input image (optional). Used by binary operations."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Result of the sequential operation pipeline."},
    ],
    "params": [
        {"name": "ops", "default": "[]",
         "description": "Ordered list of operation dicts. Each has 'enabled', 'type', and type-specific params; see Operations below."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Global region of interest [x, y, width, height, angle] in fixture coordinates. Zero = full image."},
        {"name": "output_mode", "default": '"Full Image"',
         "description": "'Full Image' composites the edited ROI back onto the input; 'ROI Only' outputs the cropped patch."},
        {"name": "show_overlays", "default": "True",
         "description": "Draw the ROI outline on the output image when the ROI is not the whole image."},
    ],
    "result": None,
    "notes": (
        "Operations execute from top to bottom. Unchecked steps are skipped. "
        "Image B is reused as supplied in every step — it is not overwritten by intermediate results. "
        "For single-image operations (Bitwise NOT, Add/Multiply Constant), only Image A is used. "
        "When image A and B differ in size, B is resized to A; a 4-channel input is handled as BGR "
        "or grayscale as needed. `add`, `subtract` and `abs_diff` use OpenCV saturated arithmetic; "
        "`multiply` is the exact truncating uint16 product // 255; `divide` and `weighted_add` use "
        "float64 arithmetic and the same clipping/truncation as the historical implementation. "
        "Division adds an epsilon of 1e-6 to the denominator; pixel values are clipped to [0, 255]."
    ),
    "see_also": ["Filters", "Python Script"],
    "calc_ops": {
        "add": {
            "name": "Add (A + B)",
            "how_it_works": "Element-wise addition of A and B. Result = clamp(A + B, 0, 255).",
            "effect": "Brighter image. Combining two exposures or adding a pattern to an image.",
            "params_detail": [],
            "when_to_use": "Blending exposures, adding a calibration pattern, creating composite images.",
            "limitations": "Clipping at 255 loses information in bright regions. Consider Weighted Add for controlled blending.",
        },
        "subtract": {
            "name": "Subtract",
            "how_it_works": "Element-wise subtraction. Normal: A − B. Reverse: B − A. Clamped to [0, 255].",
            "effect": "Darker image. Highlights differences between two images (background subtraction).",
            "params_detail": [
                {"name": "Reverse (B − A)", "detail": "Swap the operands. Useful when B contains brighter features of interest."},
            ],
            "when_to_use": "Background subtraction, defect detection (difference from reference), motion detection.",
            "limitations": "Lossy for signed differences (only positive values survive). Use Abs Difference to preserve magnitude regardless of polarity.",
        },
        "abs_diff": {
            "name": "Abs Difference",
            "how_it_works": "Element-wise |A − B| using cv2.absdiff. Always positive.",
            "effect": "Highlights any difference between two images regardless of direction.",
            "params_detail": [],
            "when_to_use": "Change detection, alignment verification, comparing a part to its reference.",
            "limitations": "Not suitable when the sign of the difference matters (e.g. under vs over exposure).",
        },
        "multiply": {
            "name": "Multiply (A * B)",
            "how_it_works": "Element-wise multiply: Result = (A × B) / 255. Clamped to [0, 255].",
            "effect": "Darker image. Can be used as a mask: white region of B passes A, black region blocks A.",
            "params_detail": [],
            "when_to_use": "Applying a mask, vignette correction, modulating one image by another.",
            "limitations": "Values are always scaled down. For brighter results use Add with a constant offset.",
        },
        "divide": {
            "name": "Divide",
            "how_it_works": "Element-wise division: A / B or B / A, multiplied by a scale factor. A small epsilon prevents division by zero.",
            "effect": "Ratio image. Useful for flat-field correction or normalising by a reference.",
            "params_detail": [
                {"name": "Reverse (B / A)", "detail": "Swap numerator and denominator."},
                {"name": "Scale", "detail": "Multiplier applied to the quotient. Typical: 1.0."},
            ],
            "when_to_use": "Flat-field correction, shading compensation, colour ratio analysis.",
            "limitations": "Very sensitive to noise in dark (near-zero) regions. Set Scale to keep values in [0, 255] range.",
        },
        "max": {
            "name": "Max (A, B)",
            "how_it_works": "Element-wise maximum per pixel and channel.",
            "effect": "Brightest regions from both images are preserved.",
            "params_detail": [],
            "when_to_use": "Combining focus stacks, keeping the best-lit regions from multiple captures.",
            "limitations": "No blending — the transition between images is abrupt at pixel boundaries.",
        },
        "min": {
            "name": "Min (A, B)",
            "how_it_works": "Element-wise minimum per pixel and channel.",
            "effect": "Darkest regions from both images are preserved.",
            "params_detail": [],
            "when_to_use": "Removing hot pixels, combining dark frames, keeping shadow detail.",
            "limitations": "No blending — hard transitions at pixel boundaries.",
        },
        "weighted_add": {
            "name": "Weighted Add",
            "how_it_works": "Result = α × A + β × B + γ. Uses cv2.addWeighted.",
            "effect": "Alpha-blended composite where α controls the visibility of A and β controls B. Gamma is a global brightness offset.",
            "params_detail": [
                {"name": "Alpha (A weight)", "detail": "Contribution of Image A. 0 = invisible, 1 = full. Typical: 0.5."},
                {"name": "Beta (B weight)", "detail": "Contribution of Image B. 0 = invisible, 1 = full. Typical: 0.5."},
                {"name": "Gamma (offset)", "detail": "Constant added to every pixel after mix. Typical: 0."},
            ],
            "when_to_use": "Transparent overlays (α + β = 1), fading between exposures, HIS display, adding annotations with adjustable opacity.",
            "limitations": "Values outside [0, 255] clip. Use small α+β to keep the result in range.",
        },
        "bitwise_and": {
            "name": "Bitwise AND",
            "how_it_works": "Pixel-wise binary AND of A and B. For uint8: operation is per-channel.",
            "effect": "Keeps only the features present in both images. Darkens the result.",
            "params_detail": [],
            "when_to_use": "Masking: B is a binary mask and A is the image. Only pixels white in both survive.",
            "limitations": "Grayscale input is treated as a single-channel bitmask. For soft masking use Multiply.",
        },
        "bitwise_or": {
            "name": "Bitwise OR",
            "how_it_works": "Pixel-wise binary OR of A and B.",
            "effect": "Combines bright features from both images. Result is as bright or brighter than either input.",
            "params_detail": [],
            "when_to_use": "Union of two masks, combining segmentation results, superimposing binary regions.",
            "limitations": "Not suitable for blending photographic content — use Add or Weighted Add instead.",
        },
        "bitwise_xor": {
            "name": "Bitwise XOR",
            "how_it_works": "Pixel-wise binary exclusive-OR of A and B.",
            "effect": "Highlights exactly where A and B differ. Good for change detection.",
            "params_detail": [],
            "when_to_use": "Comparing two binary masks, detecting edges of differences, toggle display.",
            "limitations": "Photographic content yields unintelligible results. Best on binary images.",
        },
        "bitwise_not": {
            "name": "Bitwise NOT",
            "how_it_works": "Inverts every bit: result = 255 − pixel (for uint8). Single-image operation (uses A only).",
            "effect": "Photographic negative. White ↔ black.",
            "params_detail": [],
            "when_to_use": "Inverting masks, reversing polarity before binary morphology, preparing inputs for downstream tools that expect a given polarity.",
            "limitations": "Single-image only. Image B is ignored.",
        },
        "add_constant": {
            "name": "Add Constant",
            "how_it_works": "Adds a fixed integer value to every pixel. Single-image operation (uses A only).",
            "effect": "Uniformly brightens or darkens the image depending on sign of Value.",
            "params_detail": [
                {"name": "Value", "detail": "Integer to add (0–255). 0 = no change."},
            ],
            "when_to_use": "Brightness adjustment, shifting image range before thresholding, adding a uniform bias.",
            "limitations": "Clipped at [0, 255]. Negative values are not supported directly (use Subtract with a constant image).",
        },
        "multiply_constant": {
            "name": "Multiply Constant",
            "how_it_works": "Multiplies every pixel by a fixed float value. Single-image operation (uses A only).",
            "effect": "Scales brightness and contrast. Values < 1 darken, values > 1 brighten.",
            "params_detail": [
                {"name": "Value", "detail": "Multiplier. 0.5 = half brightness, 2.0 = double. Clamped to [0, 255]."},
            ],
            "when_to_use": "Contrast adjustment, exposure simulation, gain correction.",
            "limitations": "Clipped at [0, 255]. Very large multipliers produce saturated (white) images.",
        },
    },
}

# ── Classification ─────────────────────────────────────────────────────────

TOOL_HELP["Classifier"] = {
    "name": "Classifier",
    "category": "Machine Learning",
    "purpose": (
        "Multi-class classifier using deep embedding similarity. "
        "Trains a projection head with triplet loss on frozen EfficientNet-B0 features, "
        "then classifies via k-NN (k=3) cosine similarity on a memory bank of all training "
        "embeddings. Supports rejection of unknown samples via per-class percentile thresholds."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage",
         "description": "Image to classify. ROI is used if configured."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Input with classification overlay (PASS/FAIL + score)."},
        {"name": "class_label", "type": "str",
         "description": "Human-readable class label of the predicted class."},
        {"name": "score", "type": "float",
         "description": "Cosine similarity to the class centroid (0–1)."},
        {"name": "pass", "type": "bool",
         "description": "True if winner matches expected class and score >= threshold."},
    ],
    "params": [
        {"name": "threshold", "default": 0.65, "description": "Minimum score for PASS."},
        {"name": "expected_class", "default": "", "description": "Expected class label. Empty = any class accepted."},
        {"name": "k_nn", "default": 3, "description": "Number of nearest neighbors for majority vote."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]", "description": "Region of interest [x, y, w, h, angle] in fixture coordinates."},
        {"name": "output_mode", "default": 'Full Image', "description": "'Full Image' preserves the frame; 'ROI Only' publishes the cropped ROI."},
        {"name": "show_labels", "default": True, "description": "Draw the predicted class and score label on the output image."},
        {"name": "show_roi_overlay", "default": True, "description": "Draw the ROI outline on the output image."},
        {"name": "copy_overlays_to_input", "default": True, "description": "Publish this tool's overlays to the input image."},
        {"name": "max_samples_per_class", "default": 50, "description": "Maximum captured training images stored per class."},
        {"name": "save_train_images", "default": True, "description": "Store captured training images in the serialized job (off = keep only the trained model)."},
    ],
    "notes": (
        "Recording mode captures ROI images assigned to the currently selected class tab. "
        "Each class needs at least 5 images. Train requires at least 2 classes. "
        "The EfficientNet-B0 backbone is frozen; only the 128D projection head is trained "
        "via triplet loss with hard mining. Inference runs at ~10ms per image on CPU. "
        "Per-class rejection thresholds are calibrated during training and stored in the "
        "trained model state; threshold is the global minimum score for PASS and expected_class "
        "empty accepts any predicted class. Training data/model blobs are persisted inside the "
        "tool parameters so the job reloads without external files."
    ),
    "see_also": ["Anomaly Detector", "OCR", "Template Match"],
}

TOOL_HELP["Anomaly Detector"] = {
    "name": "Anomaly Detector",
    "category": "Machine Learning",
    "purpose": (
        "Unsupervised defect detection using PatchCore. Given a set of good (nominal) "
        "images, it builds a memory bank of patch-level features from an ONNX backbone "
        "(ResNet18-Layer3). At inference, per-patch distances to the nearest neighbor "
        "in the memory bank produce an anomaly score and a pixel-level heatmap. "
        "Template-matching alignment compensates for ±20px fixture drift."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage",
         "description": "Pipeline input image with optional fixture transform."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Output with anomaly overlays (PASS/FAIL, score). "
                        "When Show Heatmap is on, the per-patch anomaly heatmap "
                        "(JET colormap) is blended into the ROI region."},
        {"name": "score", "type": "float",
         "description": "Anomaly score — maximum per-patch distance to the "
                        "nearest neighbor in the coreset memory bank. "
                        "Higher = more anomalous."},
        {"name": "pass", "type": "bool",
         "description": "True when score < threshold (good part). "
                        "False when score >= threshold (anomaly detected)."},
    ],
    "params": [
        {"name": "threshold", "default": 1.0, "description": "Multiplier applied to the calibrated threshold (percentile 99 of training scores). 1.0 = calibrated default."},
        {"name": "max_train_samples", "default": 20, "description": "Maximum images to capture during recording (auto-stop)."},
        {"name": "show_labels", "default": True, "description": "Show PASS/FAIL and score overlay."},
        {"name": "show_heatmap", "default": True, "description": "Blend the anomaly heatmap into the output image."},
        {"name": "alignment_enabled", "default": True, "description": "Enable template-matching alignment (compensates ±20px fixture drift)."},
        {"name": "backbone_type", "default": 'balanced', "description": "PatchCore feature backbone: 'fast', 'balanced' or 'quality' (see Backbone Types below)."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]", "description": "Region of interest [x, y, w, h, angle] in fixture coordinates."},
        {"name": "output_mode", "default": 'Full Image', "description": "'Full Image' preserves the frame; 'ROI Only' publishes the cropped ROI."},
        {"name": "show_roi_overlay", "default": True, "description": "Draw the ROI outline on the output image."},
        {"name": "save_train_images", "default": True, "description": "Keep captured training images in the job state (off = only trained detector state is kept)."},
        {"name": "copy_overlays_to_input", "default": True, "description": "Publish this tool's overlays to the input image."},
    ],
    "backbone_types": {
        "fast": {
            "name": "fast",
            "how_it_works": "ResNet18-Layer2 at 224\u00d7224px, stride 8, 128 channels, 28\u00d728 grid (784 patches).",
            "effect": "Fastest option (~0.5\u00d7 speed vs balanced). 784 patches cover 8\u00d78 px each. Good for high-speed inspection with basic defect detection.",
            "when_to_use": "When throughput is critical and defects are large enough (>= 16\u00d716 px).",
            "limitations": "Fewer channels (128) reduce discriminative power vs 256-channel backbones."
        },
        "balanced": {
            "name": "balanced",
            "how_it_works": "EfficientNet-B0 multi-layer at 224\u00d7224px, 256 channels, 28\u00d728 grid (784 patches).",
            "effect": "Best speed/quality trade-off (1\u00d7 baseline). 256-channel multi-scale features from EfficientNet-B0 block3 (stride 8) + block4 (stride 16).",
            "when_to_use": "Default for most use cases. Good general-purpose anomaly detection.",
            "limitations": "28\u00d728 grid limits localization precision for very small defects."
        },
        "quality": {
            "name": "quality",
            "how_it_works": "ResNet18-Layer3 at 448\u00d7448px, stride 16, 256 channels, 28\u00d728 grid (784 patches).",
            "effect": "Deeper semantic features from Layer3 (~3\u00d7 speed). 448px input gives the backbone more context per patch.",
            "when_to_use": "When defect discrimination is more important than speed. Good for subtle appearance defects.",
            "limitations": "3\u00d7 slower than balanced. Same 28\u00d728 grid as balanced, so no improvement in localization precision."
        },
        "detail": {
            "name": "detail",
            "how_it_works": "ResNet18-Layer2 at 448\u00d7448px, stride 8, 128 channels, 56\u00d756 grid (3136 patches).",
            "effect": "4\u00d7 more patches than balanced (~4\u00d7 speed). Each patch covers only 8\u00d78 px of the original image, enabling detection of very small defects. Early-layer features (textural).",
            "when_to_use": "For finding small defects (8\u201316 px) where localization precision matters.",
            "limitations": "128 channels (vs 256) means less descriptive power per patch. Layer2 features are more textural, may produce more false positives on textured surfaces."
        },
        "hd": {
            "name": "hd",
            "how_it_works": "ResNet18-Layer3 at 896\u00d7896px, stride 16, 256 channels, 56\u00d756 grid (3136 patches).",
            "effect": "Maximum detail: 4\u00d7 more patches than balanced AND 256 channels per patch (~12\u00d7 speed). Combines fine spatial granularity with deep semantic features.",
            "when_to_use": "When detection quality is the top priority and speed is not a concern.",
            "limitations": "12\u00d7 slower than balanced. Requires significant RAM (~2 GB per inference)."
        }
    },
    "notes": (
        "Algorithm: PatchCore with selectable ONNX backbone. "
        "Training is fully unsupervised \u2014 only good parts needed. "
        "Memory bank uses greedy farthest-point coreset (~200 patches). "
        "Threshold auto-calibrated at percentile 99 of training scores. "
        "The anomaly heatmap is built by interpolating the patch-score "
        "grid to the original image size, applying Gaussian blur (kernel 21), "
        "and blending with a JET colormap (max alpha 0.7). "
        "Alignment uses normalized cross-correlation on the central 50% patch "
        "with a maximum shift of plus-minus 30px. "
        "Training runs in a background thread (QThread) to keep the UI responsive. "
        "Typical fit time: ~4s for 20 images on Core i5 with balanced backbone."
    ),
    "see_also": ["Classifier", "Template Match", "Image Transform"],
}



TOOL_HELP["OCR"] = {
    "name": "OCR",
    "category": "Inspection",
    "purpose": "Recognizes text in a cropped ROI using PP-OCRv5 (ONNX Runtime). Pure recognition — no text detection. The user must define a Search ROI around the text region.",
    "inputs": [{"name": "input image", "type": "VisionImage / ndarray", "description": "Input image containing the text region."}],
    "outputs": [
        {"name": "output image", "type": "VisionImage", "description": "Input with detection overlays."},
        {"name": "text", "type": "str", "description": "Recognized text (Read/Locate) or found text (Verify)."},
        {"name": "confidence", "type": "float", "description": "Global confidence [0, 1]."},
        {"name": "count", "type": "int", "description": "Number of text regions (always 1 in pure recognition mode)."},
    ],
    "params": [
        {"name": "mode", "default": "Read", "description": "Read: free text. Verify: compare against expected text. Locate: per-character bounding boxes."},
        {"name": "model_type", "default": "Server", "description": "Server: higher accuracy. Mobile: faster."},
        {"name": "expected_text", "default": "", "description": "Expected text for Verify mode."},
        {"name": "min_region_confidence", "default": 0.5, "description": "Minimum recognition confidence to accept the text."},
        {"name": "min_results", "default": "1", "description": "Minimum number of text regions required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "verify_trim", "default": "True", "description": "Trim leading/trailing whitespace before comparing in Verify mode."},
        {"name": "verify_ignore_case", "default": "False", "description": "Compare case-insensitively in Verify mode."},
        {"name": "verify_ignore_whitespace", "default": "False", "description": "Ignore all whitespace when comparing in Verify mode."},
        {"name": "verify_ignore_accents", "default": "False", "description": "Ignore Unicode accents when comparing in Verify mode."},
        {"name": "roi", "default": "[0, 0, 0, 0, 0]", "description": "Search region [x, y, w, h, angle] in fixture coordinates."},
        {"name": "split_lines", "default": "False", "description": "Split the ROI into text lines before recognition."},
        {"name": "show_overlays", "default": "True", "description": "Master overlay visibility switch for the output image."},
        {"name": "show_search_roi", "default": "True", "description": "Draw the search ROI outline when it is smaller than the image."},
        {"name": "show_regions", "default": "True", "description": "Draw recognized text region/character boxes."},
        {"name": "show_labels", "default": "True", "description": "Draw recognized text labels and confidence."},
        {"name": "show_found_origin", "default": "True", "description": "Draw the text region origin/reference point."},
        {"name": "copy_overlays_to_input", "default": "True", "description": "Publish this tool's overlays to the input image for downstream tools."},
    ],
    "ocr_modes": {
        "read": {"name": "Read", "how_it_works": "Runs the ROI through PP-OCRv5 SVTR recognition. Returns recognized text.",
                 "params_detail": []},
        "verify": {"name": "Verify", "how_it_works": "Reads text, applies the verify normalization options and checks exact equality against the expected text.",
                   "params_detail": [{"name": "Expected Text", "detail": "Text expected in the ROI."}]},
        "locate": {"name": "Locate", "how_it_works": "Same as Read with per-character bounding box estimation.",
                   "params_detail": []},
    },
    "notes": (
        "Pure recognition engine (no detection). The ROI must be tightly cropped around the text. "
        "Uses PP-OCRv5 SVTR model via ONNX Runtime. The Chinese mixed model supports "
        "simplified Chinese, traditional Chinese, English, and Japanese. "
        "model_type 'Server' (stored as 'server') is more accurate and slower; 'Mobile' "
        "(stored as 'mobile') is faster. The model is loaded once at startup via preload_engine() — "
        "no runtime disk I/O — and cached ONNX sessions are shared by the OCR/classifier/anomaly "
        "backends. No internet is required after initial model download. In Verify mode the "
        "expected and recognized text are normalized with verify_* options before exact comparison; "
        "an empty expected_text is reported as an error."
    ),
    "see_also": ["Classifier", "Template Match", "Image Transform"],
}


# ── HMI Project ─────────────────────────────────────────────────────────────

TOOL_HELP["HMI Project"] = {
    "name": "HMI Project",
    "category": "HMI",
    "purpose": (
        "The HMI (Human Machine Interface) system runs a Python script in a "
        "background thread that controls job execution and updates widget properties "
        "in real time. The <code>proj</code> object gives you full access to the project, "
        "its slots, and all widgets."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "run_slot(name)", "default": "—", "description": "Execute a job slot by name. Calls <code>slot.run(advance=True)</code>. Returns immediately if <code>_stop</code> is set."},
        {"name": "log(msg, level='info')", "default": "—", "description": "Append a timestamped message to the log panel. Level is typically <code>'info'</code> or <code>'error'</code>."},
        {"name": "set_slot_status(name, status)", "default": "—", "description": "Set a slot's status text. Use <code>'pass'</code>, <code>'fail'</code>, or <code>'idle'</code>."},
        {"name": "sleep(seconds)", "default": "—", "description": "Interruptible sleep — checks <code>_stop</code> every 0.1 s and returns early if stop is requested."},
        {"name": "help()", "default": "—", "description": "Print this API reference to the log panel."},
        {"name": "proj", "default": "—", "description": "The <code>HMIProject</code> instance. Access slots, layout, and all widget properties."},
        {"name": "context", "default": "—", "description": "Runtime dict shared with job Python Script tools through <code>engine_context</code>. Example: <code>context['log'] = log</code> to expose the HMI log callback."},
        {"name": "comms", "default": "—", "description": "The communications manager when the project has devices. Read/write tags: <code>comms.read('plc.tag')</code>, <code>comms.write('plc.tag', value)</code>, <code>comms.read_many([...])</code>, <code>comms.wait_for(...)</code>."},
        {"name": "proj.widgets[name]", "default": "—", "description": "Dict-like access to any widget by its unique name. Returns the widget dict. Mutate properties directly: <code>proj.widgets['My counter']['min'] = 0</code>."},
        {"name": "proj.slots", "default": "—", "description": "List of all configured job slots. Each slot has <code>.name</code>, <code>.job_path</code>, <code>.controller</code>, <code>.run()</code>."},
        {"name": "proj.layout", "default": "—", "description": "Raw layout dict with keys <code>rows</code>, <code>cols</code>, <code>widgets</code>."},
        {"name": "proj.project_id", "default": "—", "description": "Project identifier string (read/write via <code>set_project_id()</code>)."},
        {"name": "_stop", "default": "—", "description": "A <code>threading.Event</code>. When set by the Stop button, loops should check <code>if _stop.is_set(): break</code>."},
        {"name": "proj.input(msg)", "default": "—", "description": "Prompt operator for text input. Shows modal on all connected frontends. Blocks script until response or timeout. Returns entered string or <code>None</code>."},
        {"name": "proj.confirm(msg, options=None)", "default": "—", "description": "Prompt operator with buttons. Default options <code>['Yes','No','Cancel']</code> returns <code>True</code>/<code>False</code>/<code>None</code>. Custom options returns selected string."},
    ],
    "notes": (
        "The script runs in a separate thread within the HMI worker process. "
        "You have full access to Python standard library modules.<br><br>"
        "<b>Typical loop:</b><br><br>"
        "<code>while True:</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;if _stop.is_set(): break</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;run_slot('Slot1')</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;sleep(1)</code><br><br>"
        "<b>Widget example:</b><br><br>"
        "<code>w = proj.widgets['My counter']</code><br>"
        "<code>w['min'] = 0; w['max'] = 50</code><br>"
        "<code>proj.widgets['Title']['label'] = 'Hello'</code><br>"
        "<code>proj.widgets['Title']['bg_color'] = [0, 100, 200]</code><br>"
        "<code>proj.widgets['Title']['font_size'] = 24</code><br><br>"
        "<b>Interactive prompts (blocking):</b><br><br>"
        "<code>val = proj.input('Enter batch size:')</code><br>"
        "<code>if val is not None:</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;log(f'Batch: {val}')</code><br><br>"
        "<code>ok = proj.confirm('Continue?')</code><br>"
        "<code>if ok:</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;run_slot('Slot1')</code><br>"
        "<code>elif ok is False:</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;log('Skipped', level='warning')</code><br>"
        "<code>else:</code><br>"
        "<code>&nbsp;&nbsp;&nbsp;&nbsp;log('Cancelled')</code><br><br>"
        "<b>Workspace layout:</b> window geometry, panel splitters, dock "
        "placement and table column widths are restored between runs. "
        "<b>View &gt; Reset all views</b> returns the current workspace to "
        "its defaults."
    ),
    "see_also": ["ImageViewer", "MeasureLabel", "StatusIndicator", "TextLabel", "LogPanel"],
}

# ── HMI Communications ─────────────────────────────────────────────────────

TOOL_HELP["HMI Communications"] = {
    "name": "HMI Communications",
    "category": "HMI",
    "purpose": (
        "The Communications tab configures devices and tags in the .hmi project "
        "and exposes them to the HMI script and job Python Script tools through "
        "the <code>comms</code> runtime object. The Signal Monitor tests the "
        "configuration locally or inspects a deployed worker."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "Device ID", "default": "—", "description": "Unique device identifier. It prefixes every tag id: <code>device.tag</code>. Changing it migrates tag-bound widget references and warns about HMI script references."},
        {"name": "Driver", "default": "dummy", "description": "Available drivers: <code>dummy</code> (simulation), <code>omron</code> (NJ/NX), <code>beckhoff</code> (TwinCAT ADS), <code>siemens</code> (S7), <code>adlink</code> (DASK I/O), <code>modbus_tcp</code> (Modbus TCP client) and <code>opcua</code> (OPC UA client)."},
        {"name": "Address", "default": "—", "description": "Driver-specific: <code>Struct.Member</code> for Omron, a symbolic name such as <code>MAIN.bTrigger</code> for Beckhoff, standard S7 addresses such as <code>DB1.DBW2</code>, <code>M0.0</code>, <code>I0.0</code> and <code>Q0.0</code>, ADLINK <code>DI0.3</code>, <code>DO0.3</code>, <code>AI0</code> and <code>AO0</code>, Modbus <code>coil:0</code>/<code>holding:100</code>, or an OPC UA NodeId."},
        {"name": "Type", "default": "bool", "description": "Tag data type: <code>bool</code>, <code>int</code>, <code>float</code> or <code>str</code>. New tags receive a type-appropriate default: false, 0, 0.0 or empty."},
        {"name": "Access", "default": "rw", "description": "<code>r</code> is read-only; <code>rw</code> allows reads and writes. Write-only tags are not supported."},
        {"name": "Poll ms", "default": "0", "description": "0 reads on demand; N &gt; 0 polls the tag in the background every N ms and updates the tag store and on_change callbacks. It does not change the dashboard refresh rate."},
        {"name": "Length", "default": "—", "description": "Maximum string length. Required for Siemens S7 <code>STRING[n]</code> tags using a <code>DB1.DBB...</code> address."},
        {"name": "Verify writes", "default": "false", "description": "When enabled, each written batch is read back once and compared. Without it the driver trusts the library response and never reads back or retries."},
        {"name": "Write retries", "default": "0", "description": "Visible only when Verify writes is enabled. Extra write + verify attempts after a verification mismatch: 0 means one attempt, 1 means up to two attempts, and so on. Write/read transport errors are not retried. Disable verification for command bits that the PLC resets immediately."},
        {"name": "comms.read(tag_id)", "default": "—", "description": "Read one tag immediately and return its value."},
        {"name": "comms.write(tag_id, value)", "default": "—", "description": "Write one tag. The manager checks access and value type."},
        {"name": "comms.read_many(tag_ids)", "default": "—", "description": "Read several tags; drivers batch the device I/O where possible."},
        {"name": "comms.write_many(values)", "default": "—", "description": "Write several tags in one manager call; drivers batch when possible."},
        {"name": "comms.wait_for(tag_id, value_or_predicate, timeout=...)", "default": "—", "description": "Poll until the tag matches, returning a TagValue. Raises TimeoutError or CommsError."},
        {"name": "comms.tag(tag_id)", "default": "—", "description": "Return the cached TagValue, or None. Use <code>comms.read()</code> when a fresh value is required."},
        {"name": "comms.snapshot()", "default": "—", "description": "Return all cached tag values."},
        {"name": "comms.on_change(tag_id, callback)", "default": "—", "description": "Subscribe to tag-store changes. A background poll is required for changes that happen without reads/writes."},
    ],
    "notes": (
        "<h3>Drivers</h3>"
        "<p><b>dummy</b> keeps values in memory and can simulate counters, toggles "
        "and sine waves. <b>omron</b> uses NJ/NX struct snapshots and the session-only "
        "aphyt dictionary. <b>beckhoff</b> uses symbolic ADS names and a single "
        "read_list_by_name/write_list_by_name batch; its optional IP is only needed "
        "for Linux or routed/NAT ADS routes. <b>siemens</b> uses standard absolute "
        "S7 addresses, groups DB/area byte ranges, and supports S7 STRING[n] tags "
        "with the Length field. <b>adlink</b> uses ADLINK DASK digital and "
        "analog I/O cards; select the card model and use <code>DI0.3</code>, "
        "<code>DO0.3</code>, <code>AI0</code> or <code>AO0</code>. Changing the "
        "driver offers <b>Keep tags</b>, <b>Delete tags</b> or <b>Cancel</b>; "
        "Keep preserves tag metadata and clears only the driver-specific "
        "addresses and configuration.</p>"
        "<h3>Native libraries</h3>"
        "<p>ADLINK DASK DLLs and Beckhoff <code>TcAdsDll.dll</code> can be "
        "placed in <code>%APPDATA%/FalcoCV/native/&lt;driver&gt;</code>. The "
        "ADLINK driver also accepts an explicit <code>dll_path</code>. "
        "<b>Driver setup</b> detects the runtime and only shows install/path "
        "actions when something is missing; use <b>Test card</b> or "
        "<b>Test connection</b> to verify the hardware. For Beckhoff the ADS "
        "route always needs to be configured in TwinCAT even when the DLL is "
        "found. <code>falcocv native-deps</code> reports what was found. "
        "Siemens uses the pure-Python <code>python-snap7</code> package and "
        "needs no DLL. ADLINK is Windows x64 only; <code>AO</code> reads return "
        "the last value written by FalcoCV because DASK has no analog-output "
        "readback.</p>"
        "<h3>Incomplete configurations</h3>"
        "<p>A draft may omit required driver fields (for example a Siemens "
        "<code>host</code>) or leave tag addresses empty. Save accepts it and "
        "the Communications tab shows a warning. Check reports the missing "
        "fields; Deploy, local Signal Monitor Connect and worker startup block "
        "until the configuration is complete. Structural errors such as a "
        "duplicate device or an invalid tag default still block saving.</p>"
        "<h3>Dependencies</h3>"
        "<p>Install all PLC libraries with <code>pip install \"falcocv[plc]\"</code> "
        "(or <code>pip install -e \".[plc]\"</code> from source). This installs "
        "<code>aphyt</code>, <code>pyads</code> and <code>python-snap7</code>. "
        "Imports are lazy, so the project can be edited without them.</p>"
        "<h3>Servers</h3>"
        "<p>The <b>Servers</b> tab exposes existing tags through Modbus TCP "
        "or OPC UA. Mappings are explicit and read-only by default; rw "
        "mappings require a rw source tag. Servers start in the worker after "
        "the Communications devices and stop before them. Modbus has no "
        "authentication; keep it on a trusted network. OPC UA server security "
        "is anonymous/no-security in this release.</p>"
        "<h3>Signal Monitor</h3>"
        "<p><b>Local test</b> uses the current Communications working copy, so "
        "saving is not required before Connect, but the configuration must be "
        "complete. It reports an error when no device is connected or when every "
        "tag read fails. <b>Live worker</b> reads and "
        "writes the deployed worker through HTTP and never opens a second PLC "
        "connection.</p>"
        "<h3>Dashboard</h3>"
        "<p><b>Settings &gt; Dashboard tag refresh</b> controls tag-bound widget "
        "refreshes: 250 ms, 500 ms (default), 1 s or 2 s. It does not limit HMI "
        "scripts or the Signal Monitor. The dashboard keeps one request in flight, "
        "pauses while the browser tab is hidden, and makes no tag requests when "
        "there are no tag widgets.</p>"
        "<h3>HMI script example</h3>"
        "<pre>"
        "value = comms.read('plc.count')\n"
        "comms.write('plc.count', value + 1)\n"
        "comms.wait_for('plc.ready', True, timeout=10)\n"
        "</pre>"
    ),
    "see_also": [
        "HMI Project",
        "HMI Scripting",
        "MeasureLabel",
        "StatusIndicator",
        "LedIndicator",
    ],
}

TOOL_HELP["Modbus TCP"] = {
    "name": "Modbus TCP",
    "category": "HMI",
    "purpose": (
        "The <code>modbus_tcp</code> driver connects FalcoCV to a Modbus TCP "
        "server. Modbus TCP servers can also be configured in the Servers tab."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "Host / port", "default": "502", "description": "Modbus TCP server address."},
        {"name": "Unit ID", "default": "1", "description": "Modbus device id."},
        {"name": "Word order", "default": "big", "description": "Word order for int32/uint32/float32 values spanning two registers."},
        {"name": "Address", "default": "—", "description": "<code>coil:N</code>, <code>discrete:N</code>, <code>holding:N</code> or <code>input:N</code>; optional <code>.bit</code> and <code>:int32</code>/<code>:uint32</code>/<code>:float32</code>."},
    ],
    "notes": (
        "<h3>Address examples</h3>"
        "<pre>coil:0\nholding:100\nholding:100:int32\n"
        "holding:100:float32\ninput:5</pre>"
        "<h3>Servers tab</h3>"
        "<p>Mapping entries expose existing tags to external clients. "
        "Coils and holding registers can be rw; discrete inputs and input "
        "registers are read-only. Modbus has no authentication: bind the "
        "server only to trusted networks.</p>"
    ),
    "see_also": ["HMI Communications", "OPC UA"],
}

TOOL_HELP["OPC UA"] = {
    "name": "OPC UA",
    "category": "HMI",
    "purpose": (
        "The <code>opcua</code> driver connects to an OPC UA server using "
        "NodeId addresses. An OPC UA server can also expose FalcoCV tags from "
        "the Servers tab."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "Endpoint", "default": "opc.tcp://...", "description": "OPC UA endpoint URL."},
        {"name": "Username / password", "default": "—", "description": "Optional credentials; anonymous is used by default."},
        {"name": "Address", "default": "—", "description": "OPC UA NodeId, for example <code>ns=2;s=Count</code>."},
    ],
    "notes": (
        "<h3>First release</h3>"
        "<p>Client and server support anonymous/no-security connections for "
        "commissioning and trusted networks. Keep the endpoint protected at "
        "the network level. Username/password and certificate policies are "
        "the next hardening step.</p>"
        "<h3>Servers tab</h3>"
        "<p>OPC UA server mappings use a NodeId and an existing tag id. "
        "Read/write mappings require a rw tag.</p>"
    ),
    "see_also": ["HMI Communications", "Modbus TCP"],
}

TOOL_HELP["ADLINK driver"] = {
    "name": "ADLINK DASK driver",
    "category": "HMI",
    "purpose": (
        "The <code>adlink</code> driver reads and writes ADLINK DASK digital "
        "and analog I/O cards from the Communications tab. The vendor DASK "
        "runtime is installed separately from FalcoCV."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "Card type", "default": "USB-7250", "description": "ADLINK DASK model. The list includes the PCI, PCIe and USB card types known by the driver."},
        {"name": "Card number", "default": "0", "description": "Zero-based index when more than one card is installed."},
        {"name": "DASK DLL / folder", "default": "automatic", "description": "Advanced fallback. Leave empty to use the native folder or the system path."},
        {"name": "Analog input range", "default": "10 V", "description": "DASK AD_B_* range used by AI tags."},
        {"name": "Verify delay (ms)", "default": "20", "description": "Wait after a digital output write before reading it back. Relay outputs need a short settling time."},
    ],
    "notes": (
        "<h3>Install on a new machine</h3>"
        "<p>Install the official ADLINK DASK SDK/driver for the card model on "
        "Windows x64. This installs the kernel driver and the DASK DLLs; "
        "FalcoCV does not redistribute the vendor runtime. The USB-7250 needs "
        "the USB-DASK component.</p>"
        "<p>If the DLLs are not on the system path, use the suggested native "
        "folder or select the SDK folder from <b>Driver setup</b>. The expected "
        "native folder is <code>%APPDATA%/FalcoCV/native/adlink</code>. The "
        "diagnostic command is <code>falcocv native-deps</code>.</p>"
        "<h3>Tags</h3>"
        "<p><code>DI0.3</code> and <code>DO0.3</code> are digital lines; "
        "<code>AI0</code> and <code>AO0</code> are analog channels. "
        "The verified USB-7250 has only port 0 with 8 inputs and 8 outputs: "
        "<code>DI0.0..7</code> and <code>DO0.0..7</code>. "
        "<code>AO</code> reads the last value written by FalcoCV because DASK "
        "has no analog-output readback.</p>"
        "<h3>Errors</h3>"
        "<p>ADLINK error codes are translated into actionable messages. "
        "Code -302 means the USB-DASK Windows driver/module was not found; "
        "-31 and -32 mean an invalid digital port or line for the selected "
        "model.</p>"
        "<h3>Vendor support</h3>"
        "<p>Search ADLINK support for <b>USB-DASK SDK</b> or <b>PCI-DASK "
        "SDK</b>. <a href=\"https://www.adlinktech.com/en/Support\">Open "
        "ADLINK support</a>.</p>"
    ),
    "see_also": ["HMI Communications", "Beckhoff driver"],
}

TOOL_HELP["Beckhoff driver"] = {
    "name": "Beckhoff ADS driver",
    "category": "HMI",
    "purpose": (
        "The <code>beckhoff</code> driver uses the TwinCAT ADS runtime and a "
        "configured ADS route to read and write symbolic PLC variables."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "AMS Net ID", "default": "—", "description": "AMS Net ID of the TwinCAT target, for example <code>192.168.1.10.1.1</code>."},
        {"name": "AMS port", "default": "851", "description": "ADS port. 851 is the TwinCAT 3 PLC runtime."},
        {"name": "IP address", "default": "—", "description": "Optional; used only for Linux or routed/NAT networks."},
    ],
    "notes": (
        "<h3>Install on a new machine</h3>"
        "<p>Install TwinCAT 3 x64 (XAE or the ADS runtime) so that "
        "<code>TcAdsDll.dll</code> and the ADS router are available. Configure "
        "an ADS route from this PC to the target AMS Net ID and make sure the "
        "PLC has the return route. If TwinCAT is already installed, FalcoCV "
        "detects it automatically.</p>"
        "<p>The native fallback folder is "
        "<code>%APPDATA%/FalcoCV/native/beckhoff</code>. The diagnostic command "
        "is <code>falcocv native-deps</code>. Finding the DLL alone does not "
        "validate the route; use <b>Test connection</b> in Driver setup.</p>"
        "<h3>Beckhoff support</h3>"
        "<p>Search Beckhoff InfoSys for <b>TwinCAT ADS route</b> and "
        "<b>TcAdsDll</b>. <a href=\"https://infosys.beckhoff.com/\">Open "
        "Beckhoff InfoSys</a>.</p>"
    ),
    "see_also": ["HMI Communications", "ADLINK driver"],
}

# ── HMI Scripting ──────────────────────────────────────────────────────────

TOOL_HELP["HMI Scripting"] = {
    "name": "HMI Scripting",
    "category": "HMI",
    "purpose": (
        "The HMI Script runs in a background thread within the worker process. "
        "It has a dedicated namespace with functions to control job execution, "
        "update widget properties, prompt the operator, and interact with "
        "job tools directly — setting inputs before <code>run_slot()</code> "
        "and reading outputs after execution."
    ),
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "run_slot(name)", "default": "—", "description": "Execute a job slot by name. Calls <code>slot.run(advance=True)</code>. Returns immediately if <code>_stop</code> is set."},
        {"name": "log(msg, level='info')", "default": "—", "description": "Append a timestamped message to the log panel. Levels: <code>info</code>, <code>error</code>, <code>warning</code>, <code>debug</code>."},
        {"name": "set_slot_status(name, status)", "default": "—", "description": "Set a slot's status text. Use <code>'pass'</code>, <code>'fail'</code>, <code>'pending'</code> or <code>'idle'</code>."},
        {"name": "sleep(seconds)", "default": "—", "description": "Interruptible sleep — checks <code>_stop</code> every 0.1 s and returns early if stop is requested."},
        {"name": "help()", "default": "—", "description": "Print this API reference to the log panel."},
        {"name": "proj", "default": "—", "description": "The <code>HMIProject</code> instance. Access slots, layout, and all widget properties. Read/write widget configs: <code>proj.widgets['name']['min'] = 0</code>."},
        {"name": "context", "default": "—", "description": "Runtime dict shared with job Python Script tools through <code>engine_context</code>. Example: <code>context['log'] = log</code> to expose the HMI log callback."},
        {"name": "comms", "default": "—", "description": "The communications manager when the project has devices. Use <code>comms.read()</code>, <code>comms.write()</code>, <code>comms.read_many()</code>, <code>comms.write_many()</code>, <code>comms.wait_for()</code>, <code>comms.tag()</code>, <code>comms.snapshot()</code> and <code>comms.on_change()</code>."},
        {"name": "proj.widgets[name]", "default": "—", "description": "Dict-like access to any widget by its unique name. Returns the widget dict. Mutate properties directly."},
        {"name": "proj.get_widget_value(name)", "default": "—", "description": "Evaluate a widget's field + condition. Returns <code>{'value': ..., 'status': 'pass'|'fail'|'error'}</code>."},
        {"name": "proj.slots", "default": "—", "description": "List of <code>HMISlot</code>. Each slot has <code>.name</code>, <code>.job_path</code>, <code>.controller</code> (the <code>WorkflowController</code>), and <code>.run()</code>."},
        {"name": "proj.input(msg, ...)", "default": "—", "description": "Prompt operator for text input (blocking). Optional: <code>width</code>, <code>height</code>, <code>font_size</code> in px."},
        {"name": "proj.confirm(msg, options=None)", "default": "—", "description": "Prompt operator with buttons. Default <code>['Yes','No','Cancel']</code> returns <code>True</code>/<code>False</code>/<code>None</code>. Custom options returns selected string."},
        {"name": "_stop", "default": "—", "description": "A <code>threading.Event</code>. Set when Stop is pressed. Long-running loops must check <code>if _stop.is_set(): break</code>."},
    ],
    "notes": (
        "<h3>Script Environment</h3>"
        "<p>The script executes in a dedicated thread within the HMI worker process. "
        "The namespace includes all functions listed above plus the <code>proj</code> object. "
        "Standard Python modules are available. The <code>_stop</code> event is set when "
        "the user presses Stop — long-running loops must check it.</p>"
        "<h3>Passing Runtime Objects to Job Scripts</h3>"
        "<p>The <code>context</code> dict is runtime-only and is injected into every "
        "job Python Script tool as <code>engine_context</code>:</p>"
        "<pre>"
        "context['log'] = log\n"
        "context['plc'] = plc\n\n"
        "# Inside a job Python Script:\n"
        "log = self.engine.get('log')\n"
        "plc = self.engine.get('plc')\n"
        "if callable(log):\n"
        "    log('message', 'info')\n"
        "</pre>"
        "<h3>Interacting with Job Tools</h3>"
        "<p>Each slot has a <code>WorkflowController</code> that holds the loaded job. "
        "You can set tool inputs <b>before</b> calling <code>run_slot()</code> and read "
        "tool outputs <b>after</b> execution:</p>"
        "<pre>"
        "# Get a slot's controller\n"
        "ctrl = proj.slots[0].controller\n"
        "if ctrl is None:\n"
        "    log('Slot not loaded', level='error')\n"
        "    return\n\n"
        "# Set a tool's input before running\n"
        "tool = ctrl.workflow.get_tool('Camera')\n"
        "tool.set_input('image', snapshot)\n\n"
        "# Run the job (connections between tools are respected)\n"
        "run_slot('Slot1')\n\n"
        "# Read a tool's output after execution\n"
        "tool = ctrl.workflow.get_tool('Measurement')\n"
        "value = tool.get_output('value')\n"
        "log(f'Measured: {value}')\n\n"
        "# Check if the job had errors\n"
        "if ctrl.last_error:\n"
        "    log(f'Job error: {ctrl.last_error}', level='error')"
        "</pre>"
        "<h3>Reading Widget Values</h3>"
        "<p>If a MeasureLabel widget is bound to a slot/output, you can evaluate "
        "it (including its condition) with a single call:</p>"
        "<pre>"
        "result = proj.get_widget_value('My widget')\n"
        "if result['status'] == 'pass':\n"
        "    log(f'Value {result[\"value\"]} OK')\n"
        "else:\n"
        "    log(f'Value {result[\"value\"]} FAIL', level='error')"
        "</pre>"
        "<h3>Typical Loop</h3>"
        "<pre>"
        "while True:\n"
        "    if _stop.is_set():\n"
        "        break\n\n"
        "    # Inject external data into a tool\n"
        "    ctrl = proj.slots[0].controller\n"
        "    src = ctrl.workflow.get_tool('Source')\n"
        "    src.set_input('image', acquire_frame())\n\n"
        "    run_slot('Slot1')\n\n"
        "    # Read pass/fail from the last tool\n"
        "    ctrl = proj.slots[0].controller\n"
        "    result = ctrl.workflow.get_tool('Classifier').get_output('result')\n"
        "    status = 'pass' if result > 0.5 else 'fail'\n"
        "    set_slot_status('Slot1', status)\n\n"
        "    sleep(1)"
        "</pre>"
        "<h3>Interactive Prompts</h3>"
        "<pre>"
        "# Text input\n"
        "batch = proj.input('Enter batch ID:')\n"
        "if batch is not None:\n"
        "    log(f'Batch: {batch}')\n"
        "    run_slot('Slot1')\n\n"
        "# Confirmation\n"
        "ok = proj.confirm('Continue?')\n"
        "if ok:\n"
        "    log('Proceeding')\n"
        "elif ok is False:\n"
        "    log('Skipped', level='warning')\n"
        "else:\n"
        "    log('Cancelled')\n\n"
        "# Custom options\n"
        "mode = proj.confirm('Select mode:', ['Auto', 'Manual'])\n"
        "if mode == 'Auto':\n"
        "    run_slot('Slot1')"
        "</pre>"
        "<h3>Widget Properties</h3>"
        "<p>Read/write any widget property directly. Common writable properties:</p>"
        "<pre>"
        "w = proj.widgets['Title']\n"
        "w['label'] = 'New Title'\n"
        "w['bg_color'] = [0, 100, 200]\n"
        "w['font_size'] = 24\n"
        "w['halign'] = 'center'\n\n"
        "# Numeric conditions\n"
        "w = proj.widgets['Counter']\n"
        "w['min'] = 0\n"
        "w['max'] = 100\n"
        "w['condition'] = 'between'\n\n"
        "# Text conditions\n"
        "w['value_type'] = 'text'\n"
        "w['condition'] = 'contains'\n"
        "w['compare_value'] = 'OK'"
        "</pre>"
    ),
    "see_also": ["HMI Project", "ImageViewer", "MeasureLabel", "StatusIndicator", "LogPanel"],
}

TOOL_HELP["ImageViewer"] = {
    "name": "ImageViewer",
    "category": "HMI",
    "purpose": "Displays an image output from a job slot. Shows the tool's output image with overlays.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "slot", "default": "—", "description": "Name of the job slot whose output to display."},
        {"name": "output", "default": "—", "description": "Output port name (e.g. <code>'ToolName > output image'</code>)."},
        {"name": "label", "default": "—", "description": "Optional display label shown on the viewer."},
    ],
}

TOOL_HELP["MeasureLabel"] = {
    "name": "MeasureLabel",
    "category": "HMI",
    "purpose": "Displays a numeric value extracted from a tool output, with optional range coloring.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "slot", "default": "—", "description": "Name of the job slot."},
        {"name": "output", "default": "—", "description": "Output port name (e.g. <code>'ToolName > results'</code>)."},
        {"name": "field", "default": "[0].value", "description": "Field expression to extract a scalar. Use <code>[N]</code> for index, <code>.name</code> for attribute. Example: <code>[0].area</code>, <code>Count</code>."},
        {"name": "label", "default": "—", "description": "Optional display label above the value."},
        {"name": "min", "default": "0", "description": "Lower bound for 'between' condition."},
        {"name": "max", "default": "100", "description": "Upper bound for 'between' condition."},
        {"name": "value_type", "default": "numeric", "description": "One of <code>'numeric'</code> or <code>'text'</code>."},
        {"name": "condition", "default": "between", "description": "Numeric: <code>between</code>, <code>></code>, <code>>=</code>, <code><</code>, <code><=</code>, <code>=</code>, <code>!=</code>. Text: <code>equals</code>, <code>!equals</code>, <code>contains</code>, <code>!contains</code>, <code>regex</code>."},
        {"name": "compare_value", "default": "—", "description": "Value to compare against for non-between conditions (numeric and text)."},
        {"name": "regex", "default": "—", "description": "Regex pattern for <code>condition='regex'</code>."},
        {"name": "font_size", "default": "14", "description": "Font size in pixels for the value display."},
        {"name": "halign", "default": "center", "description": "Horizontal alignment: <code>'left'</code>, <code>'center'</code>, <code>'right'</code>."},
        {"name": "label_layout", "default": "stacked", "description": "Label position: <code>'stacked'</code> (above value) or <code>'inline'</code> (same line as value)."},
    ],
    "notes": (
        "The <code>field</code> expression supports:<br>"
        "<code>[0]</code> — index into a list<br>"
        "<code>.area</code> — attribute access<br>"
        '<code>["area"]</code> — dict key access<br><br>'
        "<b>Examples:</b><br>"
        "<code>[0].area</code> — first blob's area<br>"
        "<code>Count</code> — ToolResults.Count property<br>"
        "<code>[0].x</code> — first blob's X coordinate<br><br>"
        "<b>Condition examples:</b><br>"
        "<code>w['value_type']='numeric'; w['condition']='between'; w['min']=0; w['max']=50</code><br>"
        "<code>w['condition']='>'; w['compare_value']='10'</code><br>"
        "<code>w['value_type']='text'; w['condition']='contains'; w['compare_value']='OK'</code><br>"
        "<code>w['condition']='regex'; w['regex']='^OK.*'</code>"
    ),
    "see_also": ["HMI Project", "StatusIndicator", "TextLabel"],
}

TOOL_HELP["LedIndicator"] = {
    "name": "LedIndicator",
    "category": "HMI",
    "purpose": "Displays a colored circle that reflects a slot's status set via <code>set_slot_status()</code>. Supports pass (green), fail (red), pending (yellow), and idle (gray) states with configurable colors.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "slot", "default": "—", "description": "Name of the job slot whose status to reflect."},
        {"name": "label", "default": "—", "description": "Optional display label below the LED."},
        {"name": "color_pass", "default": "#4ec9b0", "description": "Hex color for <code>'pass'</code> state."},
        {"name": "color_fail", "default": "#c62828", "description": "Hex color for <code>'fail'</code> state."},
        {"name": "color_pending", "default": "#ffa726", "description": "Hex color for <code>'pending'</code> state."},
        {"name": "color_idle", "default": "#888888", "description": "Hex color for <code>'idle'</code> state."},
    ],
    "notes": (
        "Status is set from the HMI script:<br><br>"
        "<code>set_slot_status('Slot1', 'pass')</code><br>"
        "<code>set_slot_status('Slot1', 'fail')</code><br>"
        "<code>set_slot_status('Slot1', 'pending')</code>"
    ),
    "see_also": ["HMI Project", "StatusIndicator", "TextLabel"],
}

TOOL_HELP["StatusIndicator"] = {
    "name": "StatusIndicator",
    "category": "HMI",
    "purpose": "Shows a PASS / FAIL indicator based on a slot's status, set via <code>set_slot_status()</code>.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "slot", "default": "—", "description": "Name of the job slot whose status to reflect."},
        {"name": "label", "default": "—", "description": "Optional display label."},
        {"name": "color_pass", "default": "#2e7d32", "description": "Hex color for <code>'pass'</code> state."},
        {"name": "color_fail", "default": "#c62828", "description": "Hex color for <code>'fail'</code> state."},
        {"name": "color_pending", "default": "#c1c100", "description": "Hex color for <code>'pending'</code> state."},
        {"name": "color_idle", "default": "#888888", "description": "Hex color for <code>'idle'</code> state."},
    ],
    "notes": (
        "Status is set from the HMI script:<br><br>"
        "<code>set_slot_status('Slot1', 'pass')</code><br>"
        "<code>set_slot_status('Slot1', 'fail')</code><br>"
        "<code>set_slot_status('Slot1', 'pending')</code>"
    ),
    "see_also": ["HMI Project", "LedIndicator", "MeasureLabel"],
}

TOOL_HELP["TextLabel"] = {
    "name": "TextLabel",
    "category": "HMI",
    "purpose": "Displays static or script-updated text with full styling control.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "label", "default": "Label", "description": "The text content to display."},
        {"name": "bg_color", "default": "[45, 45, 45]", "description": "Background color as <code>[R, G, B]</code> (0–255 each)."},
        {"name": "text_color", "default": "[204, 204, 204]", "description": "Text color as <code>[R, G, B]</code>."},
        {"name": "font_size", "default": "14", "description": "Font size in pixels."},
        {"name": "halign", "default": "center", "description": "Horizontal alignment: <code>'left'</code>, <code>'center'</code>, <code>'right'</code>."},
        {"name": "valign", "default": "center", "description": "Vertical alignment: <code>'top'</code>, <code>'center'</code>, <code>'bottom'</code>."},
    ],
    "see_also": ["HMI Project", "MeasureLabel", "LogPanel"],
}

TOOL_HELP["LogPanel"] = {
    "name": "LogPanel",
    "category": "HMI",
    "purpose": "Displays log messages from the HMI script in a scrollable panel.",
    "inputs": [],
    "outputs": [],
    "params": [
        {"name": "font_size", "default": "14", "description": "Font size in pixels for log entries."},
    ],
    "notes": (
        "Log messages are added from the HMI script:<br><br>"
        "<code>log('Job started')</code><br>"
        "<code>log('Error: measurement failed', level='error')</code>"
    ),
    "see_also": ["HMI Project", "TextLabel"],
}

TOOL_HELP["Shape Match"] = {
    "name": "Shape Match",
    "category": "Inspection",
    "purpose": (
        "Edge/shape matching for rotation, scale and translation. The native "
        "kernel proposes hypotheses from scene edges, then edge distance, "
        "gradient alignment and ICP refine the pose. The score is the fraction "
        "of template gradient mass matched by the image. Use Template Match "
        "when grayscale appearance is the discriminator."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage / ndarray",
         "description": "Search image. Train a template before running."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Annotated image with found region and origin."},
        {"name": "count", "type": "int",
         "description": "Number of matches found."},
        {"name": "trained", "type": "bool",
         "description": "True if a shape model is loaded."},
        {"name": "warnings", "type": "list",
         "description": "Candidate rejection and solver warnings."},
        {"name": "results", "type": "ToolResults[ShapeMatchResult]",
         "description": "Matches with x, y, angle, scale, score, solver, "
                        "visible_fraction and warnings."},
    ],
    "params": [
        {"name": "train_roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Training ROI in fixture coordinates. Supports angle. "
                        "Zero width/height = whole captured image."},
        {"name": "search_roi", "default": "[0, 0, 0, 0, 0]",
         "description": "Search ROI in fixture coordinates. Zero = whole image."},
        {"name": "angle_start", "default": "-3",
         "description": "Start of rotation search (degrees)."},
        {"name": "angle_end", "default": "3",
         "description": "End of rotation search (degrees)."},
        {"name": "scale_start", "default": "1.0",
         "description": "Start of scale search (fraction of template size)."},
        {"name": "scale_end", "default": "1.0",
         "description": "End of scale search."},
        {"name": "min_score", "default": "0.45",
         "description": "Minimum gradient alignment score (0-1). Lower = more "
                        "tolerant to occlusion."},
        {"name": "max_matches", "default": "1",
         "description": "Maximum number of instances to return. 0 = All (capped at 100)."},
        {"name": "min_results", "default": "1",
         "description": "Minimum number of matches required. 0 disables the check; below the minimum the tool is marked as failed."},
        {"name": "max_features", "default": "800",
         "description": "Maximum number of selected template edge features (20-5000)."},
        {"name": "edge_proposals", "default": "True",
         "description": "Add reduced edge-map correlation proposals before refinement. Proposal-only; final score remains geometric. Disable to use only the fused vote."},
        {"name": "edge_low", "default": "50",
         "description": "Canny low hysteresis threshold used when training and matching."},
        {"name": "edge_high", "default": "150",
         "description": "Canny high hysteresis threshold used when training and matching."},
        {"name": "min_gradient", "default": "0",
         "description": "Minimum Sobel gradient magnitude for a selected feature. 0 keeps every Canny edge."},
        {"name": "edge_filter_mode", "default": '"auto"',
         "description": "Training noise filter: 'auto' derives a minimum component area from the largest component/template area; 'manual' uses edge_filter_min_area."},
        {"name": "edge_filter_min_area", "default": "0",
         "description": "Manual minimum Canny component area in pixels for edge_filter_mode='manual'; 0 disables the filter."},
        {"name": "range_vmin", "default": "None",
         "description": "Training range minimum for 2D float range inputs; computed automatically when training and persisted for inference."},
        {"name": "range_vmax", "default": "None",
         "description": "Training range maximum for 2D float range inputs; computed automatically when training and persisted for inference."},
        {"name": "range_zero_invalid", "default": "True",
         "description": "Treat zero-valued pixels as invalid when normalizing non-FCD 2D float range inputs."},
        {"name": "origin_x", "default": "0",
         "description": "Reported origin X relative to the template center. "
                        "0 = template center."},
        {"name": "origin_y", "default": "0",
         "description": "Reported origin Y relative to the template center. "
                        "0 = template center."},
        {"name": "act_as_fixture", "default": "False",
         "description": "Use the best match origin as the output fixture."},
        {"name": "fixture_use_x", "default": "True",
         "description": "Copy the match X into the output fixture X."},
        {"name": "fixture_use_y", "default": "True",
         "description": "Copy the match Y into the output fixture Y."},
        {"name": "fixture_use_angle", "default": "True",
         "description": "Copy the match angle into the output fixture angle."},
        {"name": "show_search_roi", "default": "True",
         "description": "Draw the search ROI in the output image."},
        {"name": "show_found_region", "default": "True",
         "description": "Draw the found template region."},
        {"name": "show_found_origin", "default": "True",
         "description": "Draw axes at the reported origin."},
        {"name": "show_labels", "default": "True",
         "description": "Draw match labels."},
        {"name": "show_overlays", "default": "True",
         "description": "Render overlays in the viewer."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Copy generated overlays to the input image."},
    ],
    "notes": (
        "Capture a train image, draw the Training ROI (rotation supported), and "
        "press Train ShapeMatch. The Shape Preview shows the template edges, "
        "selected feature points and their gradient orientation. Changing a "
        "training parameter, ROI, mask or training image marks the model STALE "
        "and blocks matching until retrained. The model is geometry-only (model "
        "v4) and the native <code>_falco_kernel</code> extension is required; "
        "hybrid/NCC/ECC scoring and legacy models are not supported. The fused "
        "vote proposes poses, edge proposals compete as an independent source, "
        "and edge distance, gradient alignment and ICP refine them including "
        "occluded parts. Use edge_filter_mode='auto' (or a manual area) to "
        "discard small Canny noise components before feature selection. For 2D "
        "float range inputs, range_vmin/range_vmax are computed from all valid "
        "training pixels (range_zero_invalid treats 0 as invalid) and persisted "
        "for inference. When act_as_fixture is enabled, the output fixture is "
        "composed from the best match using only the selected X/Y/Angle "
        "components and normalized to [-180, 180]. Use Template Match when "
        "grayscale appearance is the discriminator."
    ),
    "see_also": ["Template Match", "Measurement", "Filters"],
}

TOOL_HELP["Plane Fitter"] = {
    "name": "Plane Fitter",
    "category": "3D",
    "purpose": (
        "Fits a plane to the depth data inside one or more 3D ROIs and publishes a "
        "reference plane for the other 3D tools. Use it to measure heights relative "
        "to a surface even when the part or the camera is tilted."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage (depth)",
         "description": "Depth image with calibration data so pixels map to world millimetres."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Input image plus the fitted plane and ROI overlays."},
        {"name": "results", "type": "ToolResults[PlaneFitResult]",
         "description": "normal, center, distance, inliers, RMS error and point counts."},
        {"name": "plane", "type": "PlaneModel",
         "description": "Reference plane consumed by Height Blobs 3D through its reference plane port."},
    ],
    "params": [
        {"name": "rois", "default": "[]",
         "description": "3D ROIs [x, y, w, h, angle, z_min, z_max] in fixture coordinates. "
                        "A z range of 0..1 means automatic."},
        {"name": "method", "default": '"ransac"',
         "description": "ransac rejects outliers (default); lsq is a plain least-squares fit."},
        {"name": "distance_threshold", "default": "1.0",
         "description": "RANSAC inlier distance in world units."},
        {"name": "max_iterations", "default": "100", "description": "RANSAC iterations."},
        {"name": "min_points", "default": "10",
         "description": "Minimum valid points required to publish a plane."},
        {"name": "max_fit_points", "default": "50000",
         "description": "Cap on the points sampled for the fit."},
        {"name": "auto_z_margin", "default": "3.0",
         "description": "Expands the automatic Z band on both sides when Auto-fit Z runs. "
                        "0 disables the margin."},
        {"name": "show_overlays", "default": "True", "description": "Master overlay switch."},
        {"name": "show_plane", "default": "True", "description": "Draw the fitted plane polygon."},
        {"name": "show_search_roi", "default": "True", "description": "Draw the search ROIs."},
        {"name": "copy_overlays_to_input", "default": "True",
         "description": "Publish the overlays to the input image for downstream tools."},
    ],
    "result": {
        "class": "PlaneFitResult",
        "fields": [
            {"name": "normal", "type": "list[float]", "description": "Unit normal pointing to +Z/up."},
            {"name": "center", "type": "list[float]", "description": "A point on the plane."},
            {"name": "distance", "type": "float", "description": "Plane offset along the normal."},
            {"name": "inlier_count", "type": "int", "description": "Points inside the RANSAC threshold."},
            {"name": "inlier_ratio", "type": "float", "description": "Inliers divided by sampled points."},
            {"name": "rms_error", "type": "float", "description": "Residual RMS of the inliers."},
            {"name": "total_points", "type": "int", "description": "Valid points considered."},
        ],
    },
    "notes": (
        "The normal always points to +Z/up, so "
        "<code>plane.height(point) &gt; 0</code> means the point is above the plane; "
        "consumers must not flip the sign again. When every ROI has a fixed Z range the "
        "native fit skips the full-image depth scan, which is much faster on large frames. "
        "Calibration is a guard: a consumer with a different calibration gets a warning."
    ),
    "see_also": ["Height Blobs 3D", "3D & Depth", "Depth/Range Loader", "Image File Writer"],
}

TOOL_HELP["Fixture Overlay"] = {
    "name": "Fixture Overlay",
    "category": "Processing",
    "purpose": (
        "Creates a fixture from an overlay element produced by an earlier tool (an edge "
        "point, a fitted line or circle, a blob centroid, a matcher pose...). Downstream "
        "ROIs and measurements are then expressed relative to that part feature instead of "
        "the image origin."
    ),
    "inputs": [
        {"name": "input image", "type": "VisionImage",
         "description": "Image with the overlays published by the upstream tool."},
    ],
    "outputs": [
        {"name": "output image", "type": "VisionImage",
         "description": "Same pixels with x/y/angle set to the selected fixture."},
    ],
    "params": [
        {"name": "selected_source_tool", "default": "None",
         "description": "Tool that produced the element (source_tool of the overlay)."},
        {"name": "selected_ref_id", "default": "None",
         "description": "Reference id of the element inside that tool (for example 'edge1')."},
        {"name": "selected_type", "default": "None",
         "description": "Overlay type: POINT, LINE, CIRCLE, ROI, CONTOUR, POLYGON, AXES or TEXT."},
        {"name": "fixture_use_x", "default": "True",
         "description": "Replace the input fixture X with the element centre X."},
        {"name": "fixture_use_y", "default": "True",
         "description": "Replace the input fixture Y with the element centre Y."},
        {"name": "fixture_use_angle", "default": "True",
         "description": "Replace the input fixture angle with the element angle."},
    ],
    "notes": (
        "Choose the element in the configuration dropdown; the tool copies the input image "
        "and sets its fixture from the element's centre and angle. 'Use: X / Y / Angle' "
        "selects which components are replaced: the unselected ones are inherited from the "
        "input image, so chained fixture tools compose instead of resetting the pose. The "
        "angle is normalised to [-180, 180], like the match tools. World-space (3D) overlays "
        "are not listed because they carry no image-plane pose. If the element is missing "
        "the tool reports an error instead of keeping a stale fixture. ROIs are stored in "
        "fixture coordinates, so a rotated fixture keeps its ROIs upright."
    ),
    "see_also": ["Vision Editor", "Edge Detection", "Line Fit", "Shape Match"],
}

# Application guides live in their own module; merge them so the help dialog
# and every lookup see a single mapping.
from falcocv.ui.app_help import APP_HELP  # noqa: E402

TOOL_HELP.update(APP_HELP)
