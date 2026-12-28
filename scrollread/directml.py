"""Optional Windows inference through ONNX Runtime DirectML.

Only the two published checkpoints are supported. The graph is built from the
verified weights in memory. Sampling, grey scaling and stitching stay on CPU.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from . import nets
from .get import NETWORKS

PROVIDER = "DmlExecutionProvider"


def checked_weights(path):
    """Check both the name and bytes before loading a local checkpoint."""
    path = Path(path)
    if path.stem not in NETWORKS or path.suffix != ".pth":
        raise ValueError("DirectML expects argus-v3.pth or rectina-m6.pth from scrollread get")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != NETWORKS[path.stem][1]:
        raise ValueError(f"Unexpected checkpoint digest for {path.name}")
    return path


class Scored(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.network = nets.Reader(path)

    def forward(self, planes):
        return torch.sigmoid(self.network(planes))


def export(path):
    """Return a standard, self-contained, fixed-shape FP32 ONNX graph."""
    import onnx

    model = Scored(checked_weights(path)).eval()
    shape = (1, nets.PLANES, nets.SIDE, nets.SIDE)
    example = torch.randn(shape, generator=torch.Generator().manual_seed(401))
    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            model, (example,), buffer, input_names=["planes"], output_names=["ink"],
            opset_version=17, dynamo=False, do_constant_folding=True, external_data=False,
        )
    data = buffer.getvalue()
    onnx.checker.check_model(data)
    graph = onnx.load_model_from_string(data)
    if graph.functions or any(t.external_data for t in graph.graph.initializer):
        raise ValueError("Expected self-contained weights")
    if any(node.domain not in ("", "ai.onnx") for node in graph.graph.node):
        raise ValueError("Unexpected ONNX operator domain")
    return data


def create(path, adapter=0):
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("Install the directml extra in a clean Windows environment") from error
    if not isinstance(adapter, int) or adapter < 0:
        raise ValueError("Use a nonnegative DirectML adapter index")
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError("Missing DirectML provider. Check the installed ONNX Runtime distribution.")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        export(path), sess_options=options, providers=[(PROVIDER, {"device_id": str(adapter)})]
    )
    session.disable_fallback()
    # ORT may still register CPU for host and shape operations.
    if session.get_providers()[:1] != [PROVIDER]:
        raise RuntimeError(f"Expected DirectML first, found {session.get_providers()}")
    return session


def orient(x, index, back=False):
    """Apply one of the eight square symmetries or undo it, leaving depth alone."""
    if index not in range(8):
        raise ValueError("Invalid symmetry index")
    if back:
        x = np.rot90(x, -(index % 4), axes=(-2, -1))
    if index >= 4:
        x = np.flip(x, axis=-1)
    return x if back else np.rot90(x, index % 4, axes=(-2, -1))


def predict(session, planes, views=1):
    """Run a single, scaled, square window. Average probabilities in the input frame."""
    if views not in (1, 8):
        raise ValueError("Use one or eight views")
    shape = (1, nets.PLANES, nets.SIDE, nets.SIDE)
    if planes.shape != shape or planes.dtype != np.float32 or not np.isfinite(planes).all():
        raise ValueError(f"Expected finite FP32 planes with shape {shape}")
    result = np.zeros((1, nets.SIDE, nets.SIDE), dtype=np.float32)
    for i in range(views):
        x = np.ascontiguousarray(orient(planes, i))
        (y,) = session.run(["ink"], {"planes": x})
        if y.shape != result.shape or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise ValueError("Invalid DirectML output")
        result += orient(y, i, back=True)
    return result / views


class Reader:
    """Drop-in callable for ScrollRead's CPU window loop, one session per network."""

    def __init__(self, path, views=1, adapter=0):
        if views not in (1, 8):
            raise ValueError("Use one or eight views")
        self.views = views
        self.session = create(path, adapter)

    def __call__(self, planes, table):
        if planes.device.type != "cpu" or planes.dtype != torch.uint8 or table.device.type != "cpu":
            raise ValueError("Supply byte planes and a grey table on the CPU")
        if tuple(table.shape) != (1, 256) or table.dtype != torch.float32:
            raise ValueError("Supply one 256-level FP32 grey table")
        scaled = table.numpy()[0][planes.numpy()]
        return torch.from_numpy(predict(self.session, scaled, self.views))
