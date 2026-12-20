"""TensorRT-accelerated teacher model for pseudo-label generation.

Uses TensorRT for 800+ FPS inference, enabling fast pseudo-label
generation for knowledge distillation training.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.constants import Plan
from openpilot.tools.dgx.model_runner import make_metadata_dict
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

# Type hints for optional imports
try:
  import tensorrt as trt  # type: ignore[import-not-found]

  TRT_AVAILABLE = True
except ImportError:
  TRT_AVAILABLE = False
  trt = None


class TensorRTEngine:
  """TensorRT engine wrapper for fast inference."""

  def __init__(self, onnx_path: str, fp16: bool = True, verbose: bool = False):
    if not TRT_AVAILABLE:
      raise RuntimeError("TensorRT not installed. Run: pip install tensorrt")

    self.onnx_path = onnx_path
    self.fp16 = fp16
    self.verbose = verbose

    # Build or load engine
    self.engine = self._build_engine()
    self.context = self.engine.create_execution_context()

    # Setup I/O buffers
    self._setup_buffers()

  def _build_engine(self):
    """Build TensorRT engine from ONNX model."""
    logger = trt.Logger(trt.Logger.WARNING if self.verbose else trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    # Parse ONNX
    with open(self.onnx_path, "rb") as f:
      if not parser.parse(f.read()):
        errors = [parser.get_error(i) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse ONNX: {errors}")

    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2GB
    if self.fp16:
      config.set_flag(trt.BuilderFlag.FP16)

    # Build engine
    serialized = builder.build_serialized_network(network, config)
    runtime = trt.Runtime(logger)
    return runtime.deserialize_cuda_engine(serialized)

  def _setup_buffers(self):
    """Setup input/output buffers."""
    self.inputs = {}
    self.outputs = {}
    self.input_shapes = {}
    self.output_shapes = {}

    for i in range(self.engine.num_io_tensors):
      name = self.engine.get_tensor_name(i)
      shape = tuple(self.engine.get_tensor_shape(name))
      dtype = trt.nptype(self.engine.get_tensor_dtype(name))

      if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        self.input_shapes[name] = shape
        self.inputs[name] = np.zeros(shape, dtype=dtype)
      else:
        self.output_shapes[name] = shape
        self.outputs[name] = np.zeros(shape, dtype=dtype)

  def __call__(self, **inputs) -> dict[str, np.ndarray]:
    """Run inference.

    Args:
      **inputs: Input tensors as keyword arguments

    Returns:
      Dictionary of output tensors
    """
    # Copy inputs
    for name, data in inputs.items():
      if name in self.inputs:
        np.copyto(self.inputs[name], data)
        self.context.set_tensor_address(name, self.inputs[name].ctypes.data)

    # Set output addresses
    for name, buf in self.outputs.items():
      self.context.set_tensor_address(name, buf.ctypes.data)

    # Execute
    self.context.execute_async_v3(0)

    # Return copies of outputs
    return {name: buf.copy() for name, buf in self.outputs.items()}


def parse_supercombo_outputs(raw_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
  """Decompose and parse the flat supercombo output vector.

  Mirrors modeld's slice_outputs + Parser().parse_outputs flow
  (openpilot/selfdrive/modeld/modeld.py), batched.

  Args:
    raw_outputs: (batch, N) flat combined model output
    output_slices: name -> slice mapping from the ONNX-embedded metadata

  Returns:
    Parsed outputs keyed by name (plan, plan_stds, lane_lines, road_edges,
    lead, meta, desire_state, hidden_state, ...). Values keep the batch dim.
  """
  # Parser mutates in place (softmax/exp on views), so slice copies
  sliced = {k: raw_outputs[:, v].copy() for k, v in output_slices.items()}
  return Parser().parse_outputs(sliced)


STATE_OUTPUT_PREFIX = "next_"
FRAME_CHANNELS = 6  # one packed YUV420 frame at model resolution


def state_pairs(input_shapes: dict[str, tuple[int, ...]], output_shapes: dict[str, tuple[int, ...]]) -> dict[str, str]:
  """Map each recurrent input to the output that carries its next value (as modeld does)."""
  return {name: STATE_OUTPUT_PREFIX + name for name in input_shapes if STATE_OUTPUT_PREFIX + name in output_shapes}


def zero_state(input_shapes: dict[str, tuple[int, ...]], pairs: dict[str, str]) -> dict[str, np.ndarray]:
  """Cold-start recurrent state. Image queues are uint8, everything else float32."""
  return {name: np.zeros(input_shapes[name], dtype=np.uint8 if "img" in name else np.float32) for name in pairs}


def split_frame_pair(stacked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Split (12, H, W) two stacked frames into (older, newer), each (6, H, W)."""
  if stacked.shape[0] != 2 * FRAME_CHANNELS:
    raise ValueError(f"expected {2 * FRAME_CHANNELS} channels (two stacked frames), got {stacked.shape[0]}")
  return stacked[:FRAME_CHANNELS], stacked[FRAME_CHANNELS:]


def run_frame_pair(
  model: Callable[..., dict[str, np.ndarray]],
  input_shapes: dict[str, tuple[int, ...]],
  output_shapes: dict[str, tuple[int, ...]],
  img: np.ndarray,
  big_img: np.ndarray,
  desire: np.ndarray,
  traffic_convention: np.ndarray,
  action_t: np.ndarray | None = None,
) -> np.ndarray:
  """Run the stateful supercombo on one sample of two consecutive frames.

  Since openpilot 1.0 the driving model takes a single new frame per camera
  (`new_img`, road then wide) and carries its frame, desire and feature
  history in `state_*` inputs that it returns as `next_state_*` outputs.
  From a cold (zero) state this feeds the older frame first, threads the
  returned state back in, then feeds the newer frame with the desire pulse,
  exactly the loop modeld runs. Returns the flat `outputs` of the second step.
  """
  pairs = state_pairs(input_shapes, output_shapes)
  state = zero_state(input_shapes, pairs)
  if action_t is None:
    action_t = np.zeros(input_shapes["action_t"], dtype=np.float32)
  no_desire = np.zeros(input_shapes["desire"], dtype=np.float32)

  out: dict[str, np.ndarray] = {}
  steps = list(zip(split_frame_pair(img), split_frame_pair(big_img), (no_desire, desire), strict=True))
  for road, wide, step_desire in steps:
    out = model(
      new_img=np.stack([road, wide]).astype(np.uint8, copy=False).reshape(input_shapes["new_img"]),
      desire=np.asarray(step_desire, dtype=np.float32).reshape(input_shapes["desire"]),
      traffic_convention=np.asarray(traffic_convention, dtype=np.float32).reshape(input_shapes["traffic_convention"]),
      action_t=np.asarray(action_t, dtype=np.float32).reshape(input_shapes["action_t"]),
      **state,
    )
    state = {name: out[next_name] for name, next_name in pairs.items()}
  return out["outputs"].reshape(-1)


class TeacherModel:
  """Combined supercombo teacher for pseudo-label generation.

  Runs the single driving_supercombo.onnx (merged vision+policy graph);
  input/output specs come from the metadata embedded in the ONNX.
  """

  def __init__(
    self,
    models_dir: str = "openpilot/selfdrive/modeld/models",
    model_name: str = "driving_supercombo.onnx",
    fp16: bool = True,
    verbose: bool = False,
  ):
    self.models_dir = Path(models_dir)
    self.fp16 = fp16
    self.verbose = verbose

    model_path = self.models_dir / model_name
    if not model_path.exists():
      raise FileNotFoundError(f"Model not found: {model_path}")

    self.metadata = make_metadata_dict(model_path)
    self.input_shapes: dict[str, tuple[int, ...]] = self.metadata["input_shapes"]
    self.output_slices: dict[str, slice] = self.metadata["output_slices"]
    self.output_shapes: dict[str, tuple[int, ...]] = self.metadata["output_shapes"]

    print(f"Loading teacher model with TensorRT...\n  Building {model_name}...")
    self.model = TensorRTEngine(str(model_path), fp16=self.fp16, verbose=self.verbose)
    print("Teacher model loaded!")

  def generate_labels(
    self,
    img: np.ndarray,
    big_img: np.ndarray,
    desire: np.ndarray,
    traffic_convention: np.ndarray,
    action_t: np.ndarray | None = None,
  ) -> dict[str, np.ndarray]:
    """Generate pseudo-labels for a batch of frame pairs.

    The 1.0 model has no batch dimension and is stateful, so each sample is
    run on its own from a cold state: the older frame warms the model's frame
    and feature queues, the newer frame produces the labels (see
    run_frame_pair). That is two engine calls per sample. Sequential streams
    would get better labels from a longer warm-up than two frames.

    Args:
      img: (batch, 12, 128, 256) uint8 camera frames (2 stacked YUV frames, older first)
      big_img: (batch, 12, 128, 256) uint8 wide camera frames
      desire: (batch, 8) desire vector, applied as a pulse on the newer frame
      traffic_convention: (batch, 2) traffic convention
      action_t: (batch, 2) previous action, zeros if None

    Returns:
      Dictionary with:
        - features: (batch, 512) hidden_state features
        - raw_outputs: (batch, N) flat model output
        - path_mean: (batch, 1, 33, 3) plan position mean (single hypothesis)
        - path_std: (batch, 1, 33, 3) plan position std
        - path_prob: (batch, 1) hypothesis probability (always 1)
        - all parsed outputs (plan, plan_stds, lane_lines, road_edges, lead, ...)
    """
    batch_size = img.shape[0]
    raw = [
      run_frame_pair(
        self.model, self.input_shapes, self.output_shapes,
        img[i], big_img[i], desire[i], traffic_convention[i],
        None if action_t is None else action_t[i],
      ).reshape(1, -1)
      for i in range(batch_size)
    ]

    raw_outputs = np.concatenate(raw, axis=0).astype(np.float32)
    parsed = parse_supercombo_outputs(raw_outputs, self.output_slices)

    plan = parsed["plan"]  # (batch, 33, 15)
    plan_stds = parsed["plan_stds"]
    return {
      **parsed,
      "features": raw_outputs[:, self.output_slices["hidden_state"]],
      "raw_outputs": raw_outputs,
      "path_mean": plan[:, np.newaxis, :, Plan.POSITION],
      "path_std": plan_stds[:, np.newaxis, :, Plan.POSITION],
      "path_prob": np.ones((batch_size, 1), dtype=np.float32),
    }


def create_teacher(
  models_dir: str = "openpilot/selfdrive/modeld/models",
  fp16: bool = True,
) -> TeacherModel:
  """Factory function to create teacher model."""
  return TeacherModel(models_dir=models_dir, fp16=fp16)
