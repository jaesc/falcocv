from falcocv.core.tool_registry import TOOL_PREFIXES

_TOOL_MODULE_MAP: dict[str, str] = {
    "ImageLoader": "falcocv.tools.image_loader",
    "FiltersTool": "falcocv.tools.filters",
    "Block": "falcocv.tools.block",
    "ToolBlock": "falcocv.tools.block",
    "GigeCameraLoader": "falcocv.tools.gige_camera",
    "PythonScriptTool": "falcocv.tools.python_script",
    "BlobDetector": "falcocv.tools.blob_detector",
    "HistogramTool": "falcocv.tools.histogram",
    "TemplateMatch": "falcocv.tools.template_match",
    "ShapeMatch": "falcocv.tools.shape_match",
    "DepthRangeLoader": "falcocv.tools.depth_range_loader",
    "BarcodeDecoder": "falcocv.tools.barcode_decoder",
    "MeasurementTool": "falcocv.tools.measurement",
    "EdgeDetection": "falcocv.tools.edge_detection",
    "AnomalyDetector": "falcocv.tools.anomaly_detector",
    "Classifier": "falcocv.tools.classifier",
    "ImageCalculatorTool": "falcocv.tools.image_calculator",
    "ColorRange": "falcocv.tools.color_range",
    "ImageTransform": "falcocv.tools.image_transform",
    "ImageFileWriter": "falcocv.tools.image_file_writer",
    "OCR": "falcocv.tools.ocr",
    "FixtureOverlay": "falcocv.tools.fixture_overlay",
    "PlaneFitter": "falcocv.tools.plane_fitter",
    "HeightBlobs3D": "falcocv.tools.height_blobs",
    "LineFit": "falcocv.tools.line_fit",
    "CircleFit": "falcocv.tools.circle_fit",
}


class Workflow:
    def __init__(self, parent_tool=None):
        self.parent_tool = parent_tool
        self.tools = []
        self.connections = [] # List of (source_tool, output_name, target_tool, input_name)
        self.last_execution_time_ms = 0.0
        self.stop_on_error: bool = False
        self.last_error: str | None = None
        self.engine_context = None
        self.hmi_layout: dict = {}

    def add_tool(self, tool):
        self.tools.append(tool)

    def get_tool(self, tool_name):
        return next((t for t in self.tools if t.name == tool_name), None)

    def get_output(self, tool_name, output_name):
        tool = self.get_tool(tool_name)
        return tool.get_output(output_name) if tool else None

    def iter_tools_recursive(self):
        """Yield this workflow's tools and the tools inside every Block."""
        for tool in self.tools:
            yield tool
            child = getattr(tool, "workflow", None)
            if child is not None:
                yield from child.iter_tools_recursive()

    def remove_tool(self, tool):
        if tool in self.tools:
            self.tools.remove(tool)
            # Remove associated connections
            self.connections = [c for c in self.connections if c[0] != tool and c[2] != tool]

    def connect(self, src_tool, out_name, dst_tool, in_name):
        # Remove existing connection to this input if any
        self.remove_connection(dst_tool, in_name)
        self.connections.append((src_tool, out_name, dst_tool, in_name))

    def remove_connection(self, dst_tool, in_name):
        self.connections = [c for c in self.connections if not (c[2] == dst_tool and c[3] == in_name)]

    def rename_port(self, tool, direction, old, new):
        """Follow a port rename in the connection list.

        ``direction`` is ``"inputs"`` or ``"outputs"``.  Renaming a port keeps
        the wiring instead of silently breaking it.
        """
        if old == new:
            return
        updated = []
        for src, out_name, dst, in_name in self.connections:
            if direction == "outputs" and src is tool and out_name == old:
                out_name = new
            elif direction == "inputs" and dst is tool and in_name == old:
                in_name = new
            updated.append((src, out_name, dst, in_name))
        self.connections = updated

    def remove_port_connections(self, tool, direction, name):
        """Drop every connection that uses a port about to be removed."""
        if direction == "outputs":
            self.connections = [
                connection for connection in self.connections
                if not (connection[0] is tool and connection[1] == name)
            ]
        else:
            self.connections = [
                connection for connection in self.connections
                if not (connection[2] is tool and connection[3] == name)
            ]

    def reset_execution_status(self):
        """Clear the previous run's timing and error state for every tool."""
        self.last_error = None
        for tool in self.tools:
            tool.last_execution_time_ms = 0.0
            tool.last_error = None
            child = getattr(tool, "workflow", None)
            if child is not None:
                child.reset_execution_status()

    def clear_run_data(self):
        """Drop inputs and outputs carried over from the previous run.

        Only references are dropped (``None`` assignments); image buffers are
        never copied, zeroed or scanned.  The cost is O(number of tool ports),
        independent of image size.
        """
        for tool in self.tools:
            for name in tool.inputs:
                tool.inputs[name] = None
            for name in tool.outputs:
                tool.outputs[name] = None
            child = getattr(tool, "workflow", None)
            if child is not None:
                child.clear_run_data()

    @staticmethod
    def _notify(observer, event, tool):
        """Send a progress event without letting a UI error break the run."""
        if observer is None:
            return
        try:
            observer(event, tool)
        except Exception:
            import traceback
            traceback.print_exc()

    def run(self, advance=False, observer=None):
        import time
        start_ns = time.perf_counter_ns()
        self.reset_execution_status()
        self.clear_run_data()
        
        # Optimize: Group connections by destination tool
        conns_by_dst = {}
        for src, out_name, dst, in_name in self.connections:
            if dst not in conns_by_dst: conns_by_dst[dst] = []
            conns_by_dst[dst].append((src, out_name, in_name))

        for tool in self.tools:
            # 1. Update inputs from pre-grouped connections
            if tool in conns_by_dst:
                for src, out_name, in_name in conns_by_dst[tool]:
                    if self.parent_tool and src == self.parent_tool:
                        tool.set_input(in_name, self.parent_tool.inputs.get(out_name))
                    elif src is not None:
                        tool.set_input(in_name, src.get_output(out_name))
            
            # 2. Inject context
            if self.engine_context:
                tool.engine_context = self.engine_context

            # 3. Execute if enabled
            if getattr(tool, 'enabled', True):
                self._notify(observer, "tool_started", tool)
                # Block.run forwards this observer to its nested workflow.
                tool._run_observer = observer
                try:
                    tool.execute(advance=advance)
                except Exception as e:
                    import traceback
                    err_msg = f"{type(e).__name__}: {e}"
                    tool.last_error = err_msg
                    if self.last_error is None:
                        self.last_error = f"{tool.name}: {err_msg}"
                    print(f"Workflow error in {tool.name}:\n{traceback.format_exc()}")
                    if self.stop_on_error:
                        break
                    continue
                finally:
                    tool._run_observer = None
                    self._notify(observer, "tool_finished", tool)
            else:
                # Disabled tools do not execute and should not provide stale outputs
                for output_name in list(tool.outputs.keys()):
                    tool.outputs[output_name] = None
                tool.last_error = None
                tool.last_execution_time_ms = 0.0

            if tool.last_error:
                if self.last_error is None:
                    self.last_error = f"{tool.name}: {tool.last_error}"
                if self.stop_on_error:
                    break
        
        # 4. Push results to parent if this is a sub-workflow
        if self.parent_tool:
            if self.parent_tool in conns_by_dst:
                for src, out_name, in_name in conns_by_dst[self.parent_tool]:
                    self.parent_tool.outputs[in_name] = src.get_output(out_name)
                    
        end_ns = time.perf_counter_ns()
        self.last_execution_time_ms = (end_ns - start_ns) / 1e6

    def serialize(self, job_manager=None) -> dict:
        tools_data = [t.serialize(job_manager) for t in self.tools]
        conns_data = []
        for src, out_name, dst, in_name in self.connections:
            src_id = "PARENT" if src == self.parent_tool else src.uuid
            dst_id = "PARENT" if dst == self.parent_tool else dst.uuid
            conns_data.append({
                "src": src_id,
                "out_name": out_name,
                "dst": dst_id,
                "in_name": in_name
            })
        return {
            "tools": tools_data,
            "connections": conns_data,
            "stop_on_error": self.stop_on_error,
            "hmi_layout": self.hmi_layout,
        }

    def create_tool_from_data(self, data: dict, job_manager=None):
        """Factory method to create a tool instance from serialized data."""
        from falcocv.core.tool_registry import get_registration, TOOL_PREFIXES

        t_type = data.get("type")
        if not t_type:
            return None

        if t_type == "ToolBlock":
            t_type = "Block"

        reg = get_registration(t_type)
        if reg is None:
            module_path = _TOOL_MODULE_MAP.get(t_type)
            if module_path:
                import importlib
                importlib.import_module(module_path)
                reg = get_registration(t_type)
        if reg is None:
            return None

        tool = reg.cls()
        tool.deserialize(data, job_manager)
        if not tool.prefix:
            tool.prefix = TOOL_PREFIXES.get(t_type, "")
        return tool

    def deserialize(self, data: dict, job_manager=None):
        self.tools.clear()
        self.connections.clear()
        self.stop_on_error = data.get("stop_on_error", False)
        self.hmi_layout = data.get("hmi_layout", {})
        
        tool_map = {}
        for t_data in data.get("tools", []):
            tool = self.create_tool_from_data(t_data, job_manager)
            if tool:
                self.add_tool(tool)
                tool_map[tool.uuid] = tool
        
        for c_data in data.get("connections", []):
            src_id = c_data["src"]
            dst_id = c_data["dst"]
            
            src_tool = self.parent_tool if src_id == "PARENT" else tool_map.get(src_id)
            dst_tool = self.parent_tool if dst_id == "PARENT" else tool_map.get(dst_id)
            
            if src_tool and dst_tool:
                self.connect(src_tool, c_data["out_name"], dst_tool, c_data["in_name"])
