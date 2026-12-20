"""Integration tests for NVIDIA GPU model inference.

These tests verify that openpilot models can be loaded and run
on NVIDIA GPUs (including DGX Spark). Tests are skipped if:
- No NVIDIA GPU is available
- Required dependencies (tinygrad, tensorrt) are not installed

Run with pytest:
  pytest openpilot/tools/dgx/tests/test_model_inference.py -v

For DGX hardware validation, also see:
  openpilot/tools/dgx/HARDWARE_TEST_CHECKLIST.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openpilot.tools.dgx.training.teacher import FRAME_CHANNELS, run_frame_pair, state_pairs


# Skip entire module if no NVIDIA GPU
def pytest_configure(config):
  """Configure pytest with custom markers."""
  config.addinivalue_line("markers", "requires_gpu: mark test as requiring NVIDIA GPU")


def has_nvidia_gpu() -> bool:
  """Check if NVIDIA GPU is available."""
  try:
    from openpilot.common.hardware.nvidia.gpu import is_nvidia_available

    return is_nvidia_available()
  except ImportError:
    return False


# Skip decorator for GPU-required tests
requires_gpu = pytest.mark.skipif(not has_nvidia_gpu(), reason="No NVIDIA GPU available")


class TestGPUDetection:
  """Tests for GPU detection and capabilities."""

  @requires_gpu
  def test_nvidia_available(self):
    """Test NVIDIA GPU is detected."""
    from openpilot.common.hardware.nvidia.gpu import is_nvidia_available

    assert is_nvidia_available()

  @requires_gpu
  def test_gpu_info(self):
    """Test GPU info retrieval."""
    from openpilot.common.hardware.nvidia.gpu import get_nvidia_gpus

    gpus = get_nvidia_gpus()
    assert len(gpus) > 0

    gpu = gpus[0]
    assert gpu.name is not None
    assert gpu.compute_capability[0] >= 7  # At least Volta

  @requires_gpu
  def test_precision_detection(self):
    """Test precision capability detection."""
    from openpilot.common.hardware.nvidia.gpu import get_best_gpu

    gpu = get_best_gpu()
    assert gpu is not None

    # All modern GPUs should support FP16
    assert gpu.supports_fp16()

  @requires_gpu
  def test_best_gpu_selection(self):
    """Test best GPU selection."""
    from openpilot.common.hardware.nvidia.gpu import get_best_gpu

    gpu = get_best_gpu()
    assert gpu is not None
    assert gpu.device_id >= 0


class TestModelRunner:
  """Tests for model runner with different backends."""

  @requires_gpu
  def test_runner_initialization(self):
    """Test model runner can be initialized."""
    from openpilot.tools.dgx.model_runner import Backend, ModelRunner, Precision

    runner = ModelRunner(
      model_path="openpilot/selfdrive/modeld/models/driving_supercombo.onnx",
      backend=Backend.CPU,  # Use CPU for init test
      precision=Precision.FP32,
    )
    assert runner.backend == Backend.CPU
    assert runner.precision == Precision.FP32

  def test_precision_to_dtype(self):
    """Test precision to numpy dtype conversion."""
    from openpilot.tools.dgx.model_runner import Precision

    assert Precision.FP32.to_numpy_dtype() == np.float32
    assert Precision.FP16.to_numpy_dtype() == np.float16

  def test_backend_recommendation(self):
    """Test backend recommendation logic."""
    from openpilot.tools.dgx.model_runner import get_recommended_backend

    backend = get_recommended_backend()
    # Should return a valid backend
    assert backend is not None

  @requires_gpu
  def test_precision_recommendation(self):
    """Test precision recommendation based on GPU."""
    from openpilot.tools.dgx.model_runner import Backend, get_recommended_precision

    precision = get_recommended_precision(Backend.TINYGRAD_CUDA)
    # Should recommend at least FP16 for CUDA
    assert precision is not None


class TestTinygradCUDA:
  """Tests for tinygrad CUDA backend."""

  @requires_gpu
  def test_tinygrad_cuda_available(self):
    """Test tinygrad CUDA backend is available."""
    import os

    os.environ["CUDA"] = "1"

    from tinygrad import Device

    # CUDA should be available
    assert "CUDA" in Device._devices or Device.DEFAULT == "CUDA"

  @requires_gpu
  def test_tinygrad_tensor_creation(self):
    """Test creating tensors on CUDA."""
    import os

    os.environ["CUDA"] = "1"

    from tinygrad import Device, Tensor

    Device.DEFAULT = "CUDA"

    # Create tensor
    x = Tensor([1.0, 2.0, 3.0])
    result = x.numpy()

    assert result.shape == (3,)
    np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])

  @requires_gpu
  def test_tinygrad_basic_ops(self):
    """Test basic operations on CUDA."""
    import os

    os.environ["CUDA"] = "1"

    from tinygrad import Device, Tensor

    Device.DEFAULT = "CUDA"

    a = Tensor([1.0, 2.0, 3.0])
    b = Tensor([4.0, 5.0, 6.0])
    c = (a + b).numpy()

    np.testing.assert_array_almost_equal(c, [5.0, 7.0, 9.0])


class TestModelLoading:
  """Tests for loading openpilot models."""

  @pytest.fixture
  def model_dir(self) -> Path:
    """Get model directory."""
    return Path("openpilot/selfdrive/modeld/models")

  def test_model_files_exist(self, model_dir: Path):
    """Test that model files exist."""
    # Check for ONNX files or PKL files
    onnx_files = list(model_dir.glob("*.onnx"))
    pkl_files = list(model_dir.glob("*_tinygrad.pkl"))

    assert len(onnx_files) > 0 or len(pkl_files) > 0, f"No model files found in {model_dir}"

def _pb_field(field_id: int, payload: bytes | int) -> bytes:
  """Encode one protobuf field (varint or length-delimited); values here all fit in one varint byte."""
  if isinstance(payload, int):
    return bytes([field_id << 3, payload])
  return bytes([(field_id << 3) | 2, len(payload)]) + payload


def _pb_value_info(name: str, shape: tuple[int, ...]) -> bytes:
  dims = b"".join(_pb_field(1, _pb_field(1, d)) for d in shape)       # TensorShapeProto.dim[].dim_value
  tensor_type = _pb_field(1, 1) + _pb_field(2, dims)                  # elem_type=FLOAT, shape
  return _pb_field(1, name.encode()) + _pb_field(2, _pb_field(1, tensor_type))


class TestMakeMetadataDict:
  """make_metadata_dict against a hand-encoded ONNX header, so it runs without the LFS models."""

  def _write_model(self, tmp_path: Path, props: dict[str, str]) -> Path:
    graph = _pb_field(11, _pb_value_info("img", (1, 12, 4))) + _pb_field(12, _pb_value_info("outputs", (1, 9)))
    model = _pb_field(7, graph) + b"".join(_pb_field(14, _pb_field(1, k.encode()) + _pb_field(2, v.encode())) for k, v in props.items())
    path = tmp_path / "model.onnx"
    path.write_bytes(model)
    return path

  def test_reads_shapes_and_slices(self, tmp_path: Path):
    import codecs
    import pickle
    from openpilot.tools.dgx.model_runner import make_metadata_dict

    slices = {"plan": slice(0, 4), "pose": slice(4, 9)}
    encoded = codecs.encode(pickle.dumps(slices), "base64").decode().replace("\n", "")
    assert len(encoded) < 128  # keep the fixture inside _pb_field's single-byte lengths
    path = self._write_model(tmp_path, {"output_slices": encoded, "model_checkpoint": "abc"})

    metadata = make_metadata_dict(path)

    assert metadata["input_shapes"] == {"img": (1, 12, 4)}
    assert metadata["output_shapes"] == {"outputs": (1, 9)}
    assert metadata["output_slices"] == slices
    assert metadata["model_checkpoint"] == "abc"

  def test_missing_output_slices_raises(self, tmp_path: Path):
    from openpilot.tools.dgx.model_runner import make_metadata_dict

    with pytest.raises(AssertionError, match="output_slices"):
      make_metadata_dict(self._write_model(tmp_path, {"model_checkpoint": "abc"}))


class TestSupercomboContract:
  """Contract tests against the combined driving_supercombo.onnx.

  The driving model's metadata (input_shapes, output_slices, ...) is embedded
  in the ONNX metadata_props — there is no sidecar *_metadata.pkl anymore.
  These run on CPU: metadata extraction only parses the protobuf header, and
  the parse tests use random vectors, never the model itself.
  """

  MODEL_PATH = Path("openpilot/selfdrive/modeld/models/driving_supercombo.onnx")

  # openpilot 1.0: one new frame per camera plus recurrent state queues the model hands back
  EXPECTED_INPUTS = {"new_img", "desire", "traffic_convention", "action_t", "state_img_q", "state_desire_q", "state_feat_q"}
  EXPECTED_STATE = {"state_img_q", "state_desire_q", "state_feat_q"}
  EXPECTED_SLICES = {
    "plan", "lane_lines", "lane_lines_prob", "road_edges", "lead", "lead_prob",
    "meta", "desire_state", "desire_pred", "pose", "wide_from_device_euler",
    "road_transform", "hidden_state",
  }

  @pytest.fixture
  def metadata(self) -> dict:
    if not self.MODEL_PATH.exists():
      pytest.skip(f"{self.MODEL_PATH} not found")
    from openpilot.tools.dgx.model_runner import make_metadata_dict

    try:
      return make_metadata_dict(self.MODEL_PATH)
    except Exception as e:
      pytest.skip(f"could not parse embedded metadata (git-lfs pointer not pulled?): {e}")

  @pytest.fixture
  def output_len(self, metadata: dict) -> int:
    return metadata["output_shapes"]["outputs"][-1]

  def test_embedded_metadata_inputs(self, metadata: dict):
    from openpilot.selfdrive.modeld.constants import ModelConstants

    input_shapes = metadata["input_shapes"]
    assert set(input_shapes) == self.EXPECTED_INPUTS
    # two cameras (road, wide), one packed YUV frame each, no batch dimension
    assert input_shapes["new_img"] == (2, FRAME_CHANNELS, 128, 256)
    assert input_shapes["state_img_q"][0] == 2 and input_shapes["state_img_q"][2:] == input_shapes["new_img"][1:]
    assert input_shapes["desire"] == (ModelConstants.DESIRE_LEN,)
    assert input_shapes["state_desire_q"][-1] == ModelConstants.DESIRE_LEN
    assert input_shapes["traffic_convention"] == (1, 2)  # modeld.warmup feeds 2; upstream dropped the constant

  def test_recurrent_state_round_trips(self, metadata: dict):
    """Every state input has a next_* output of the same shape, and nothing else is recurrent."""
    input_shapes, output_shapes = metadata["input_shapes"], metadata["output_shapes"]
    pairs = state_pairs(input_shapes, output_shapes)
    assert set(pairs) == self.EXPECTED_STATE
    for name, next_name in pairs.items():
      assert output_shapes[next_name] == input_shapes[name]
    assert set(output_shapes) == {"outputs", *pairs.values()}
    # the feature queue holds hidden_state vectors
    hidden = metadata["output_slices"]["hidden_state"]
    assert input_shapes["state_feat_q"][-1] == hidden.stop - hidden.start

  def test_output_slices_cover_output(self, metadata: dict, output_len: int):
    slices = metadata["output_slices"]
    assert self.EXPECTED_SLICES <= set(slices)
    for name, sl in slices.items():
      lo, hi, _ = sl.indices(output_len)
      assert 0 <= lo <= hi <= output_len, f"slice {name}={sl} outside output of len {output_len}"

  def test_parse_supercombo_outputs(self, metadata: dict, output_len: int):
    from openpilot.selfdrive.modeld.constants import ModelConstants
    from openpilot.tools.dgx.training.teacher import parse_supercombo_outputs

    rng = np.random.default_rng(0)
    raw = rng.standard_normal((2, output_len), dtype=np.float32)
    parsed = parse_supercombo_outputs(raw, metadata["output_slices"])

    assert parsed["plan"].shape == (2, ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH)
    assert parsed["plan_stds"].shape == parsed["plan"].shape
    assert np.all(parsed["plan_stds"] > 0)
    assert parsed["lane_lines"].shape == (2, ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH)
    assert parsed["road_edges"].shape == (2, ModelConstants.NUM_ROAD_EDGES, ModelConstants.IDX_N, ModelConstants.ROAD_EDGES_WIDTH)
    assert parsed["desire_state"].shape == (2, ModelConstants.DESIRE_PRED_WIDTH)
    np.testing.assert_allclose(parsed["desire_state"].sum(axis=-1), 1.0, atol=1e-5)  # softmaxed
    # hidden_state passes through unparsed, and parsing must not mutate raw
    np.testing.assert_array_equal(parsed["hidden_state"], raw[:, metadata["output_slices"]["hidden_state"]])

  def test_extract_path_distribution_matches_parser(self, metadata: dict, output_len: int):
    """Torch (student) path extraction agrees with the numpy (teacher) parser."""
    torch = pytest.importorskip("torch")
    from openpilot.selfdrive.modeld.constants import Plan
    from openpilot.tools.dgx.training.teacher import parse_supercombo_outputs
    from openpilot.tools.dgx.training.train import extract_path_distribution

    rng = np.random.default_rng(1)
    raw = rng.standard_normal((2, output_len), dtype=np.float32)

    mean, std = extract_path_distribution(torch.from_numpy(raw.copy()), metadata["output_slices"])
    parsed = parse_supercombo_outputs(raw, metadata["output_slices"])

    assert mean.shape == (2, 1, 33, 3) and std.shape == (2, 1, 33, 3)
    assert bool((std > 0).all())
    np.testing.assert_allclose(mean.numpy()[:, 0], parsed["plan"][:, :, Plan.POSITION], rtol=1e-5)
    np.testing.assert_allclose(std.numpy()[:, 0], parsed["plan_stds"][:, :, Plan.POSITION], rtol=1e-5)


class TestMemoryUtils:
  """Tests for memory utilities."""

  def test_unified_memory_manager_init(self):
    """Test UnifiedMemoryManager initialization."""
    from openpilot.tools.dgx.memory_utils import UnifiedMemoryManager

    manager = UnifiedMemoryManager()
    assert manager is not None

  def test_buffer_allocation(self):
    """Test buffer allocation."""
    from openpilot.tools.dgx.memory_utils import UnifiedMemoryManager

    manager = UnifiedMemoryManager()
    buf = manager.allocate("test", (4, 3, 224, 224), np.float32)

    assert buf.shape == (4, 3, 224, 224)
    assert buf.dtype == np.float32

    manager.release("test")

  def test_memory_scope(self):
    """Test memory scope context manager."""
    from openpilot.tools.dgx.memory_utils import memory_scope

    with memory_scope("test") as mem:
      buf1 = mem.allocate("input", (1, 256))
      buf2 = mem.allocate("output", (1, 128))

      assert buf1 is not None
      assert buf2 is not None

    # Buffers should be freed after context

  def test_optimal_batch_size(self):
    """Test optimal batch size calculation."""
    from openpilot.tools.dgx.memory_utils import get_optimal_batch_size

    batch_size = get_optimal_batch_size(
      model_memory_mb=500,
      input_size_mb=10,
      available_memory_mb=8192,
    )

    assert batch_size > 0
    assert batch_size < 1000  # Reasonable upper bound


class TestGPUMonitor:
  """Tests for GPU monitoring utilities."""

  @requires_gpu
  def test_gpu_status(self):
    """Test getting GPU status."""
    from openpilot.tools.dgx.gpu_monitor import get_gpu_status

    status = get_gpu_status()
    assert status is not None
    assert status.name is not None
    assert status.memory is not None

  @requires_gpu
  def test_gpu_memory(self):
    """Test getting GPU memory info."""
    from openpilot.tools.dgx.gpu_monitor import get_gpu_memory

    memory = get_gpu_memory()
    assert memory is not None
    # Memory values should be non-negative
    assert memory.total_mb >= 0
    assert memory.used_mb >= 0

  @requires_gpu
  def test_memory_tracker(self):
    """Test memory tracker context manager."""
    from openpilot.tools.dgx.gpu_monitor import MemoryTracker

    with MemoryTracker("test"):
      # Just verify it doesn't crash
      pass


class TestAlgorithmHarnessGPU:
  """Tests for GPU-accelerated algorithm harness."""

  def test_gpu_scenario_runner_init(self):
    """Test GPUScenarioRunner initialization."""
    from openpilot.tools.dgx.algorithm_harness_gpu import GPUScenarioRunner

    runner = GPUScenarioRunner(max_workers=4)
    assert runner.max_workers == 4

  def test_gpu_metrics_accelerator(self):
    """Test GPUMetricsAccelerator."""
    from openpilot.tools.dgx.algorithm_harness_gpu import GPUMetricsAccelerator

    accelerator = GPUMetricsAccelerator()

    # Test percentile computation
    data = np.random.randn(1000)
    p50, p95, p99 = accelerator.percentiles(data, [50, 95, 99])

    assert p50 < p95 < p99  # Percentiles should be ordered

  def test_batch_result_dataclass(self):
    """Test BatchResult dataclass."""
    from openpilot.tools.dgx.algorithm_harness_gpu import BatchResult

    result = BatchResult(
      results=[],
      total_time_s=1.0,
      scenarios_per_second=100.0,
      num_scenarios=100,
      num_workers=4,
    )

    assert result.total_time_s == 1.0
    assert result.num_workers == 4


# Shapes of the openpilot 1.0 driving_supercombo.onnx (asserted against the real
# model by TestSupercomboContract when LFS files are present).
V1_INPUT_SHAPES = {
  "new_img": (2, 6, 128, 256),
  "desire": (8,),
  "traffic_convention": (1, 2),
  "action_t": (1, 2),
  "state_img_q": (2, 5, 6, 128, 256),
  "state_desire_q": (132, 1, 8),
  "state_feat_q": (128, 1, 512),
}
V1_OUTPUT_SHAPES = {
  "outputs": (1, 2580),
  "next_state_img_q": (2, 5, 6, 128, 256),
  "next_state_desire_q": (132, 1, 8),
  "next_state_feat_q": (128, 1, 512),
}


class RecordingModel:
  """Stands in for the TensorRT engine: records calls and returns marked state."""

  def __init__(self):
    self.calls: list[dict[str, np.ndarray]] = []

  def __call__(self, **inputs: np.ndarray) -> dict[str, np.ndarray]:
    self.calls.append({k: np.array(v) for k, v in inputs.items()})
    step = len(self.calls)
    out = {"outputs": np.full(V1_OUTPUT_SHAPES["outputs"], step, dtype=np.float32)}
    for name in ("state_img_q", "state_desire_q", "state_feat_q"):
      dtype = np.uint8 if "img" in name else np.float32
      out["next_" + name] = np.full(V1_INPUT_SHAPES[name], step, dtype=dtype)
    return out


class TestRunFramePair:
  """The teacher's two-step run of the stateful model, without a GPU."""

  def run(self, **kwargs):
    rng = np.random.default_rng(0)
    self.img = rng.integers(0, 255, (12, 128, 256), dtype=np.uint8)
    self.big_img = rng.integers(0, 255, (12, 128, 256), dtype=np.uint8)
    self.desire = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    self.traffic = np.array([1, 0], dtype=np.float32)
    model = RecordingModel()
    out = run_frame_pair(model, V1_INPUT_SHAPES, V1_OUTPUT_SHAPES, self.img, self.big_img, self.desire, self.traffic, **kwargs)
    return model, out

  def test_feeds_every_graph_input_with_its_shape(self):
    model, _ = self.run()
    assert len(model.calls) == 2
    for call in model.calls:
      assert set(call) == set(V1_INPUT_SHAPES)
      for name, shape in V1_INPUT_SHAPES.items():
        assert call[name].shape == shape, name
      assert call["new_img"].dtype == np.uint8 and call["state_img_q"].dtype == np.uint8

  def test_older_frame_first_road_then_wide(self):
    model, _ = self.run()
    first, second = model.calls
    np.testing.assert_array_equal(first["new_img"][0], self.img[:6])
    np.testing.assert_array_equal(first["new_img"][1], self.big_img[:6])
    np.testing.assert_array_equal(second["new_img"][0], self.img[6:])
    np.testing.assert_array_equal(second["new_img"][1], self.big_img[6:])

  def test_cold_start_then_state_fed_back(self):
    model, _ = self.run()
    first, second = model.calls
    for name in ("state_img_q", "state_desire_q", "state_feat_q"):
      assert not first[name].any(), name
      assert (second[name] == 1).all(), name  # what step 1 returned as next_<name>

  def test_desire_pulse_only_on_label_step(self):
    model, _ = self.run()
    first, second = model.calls
    assert not first["desire"].any()
    np.testing.assert_array_equal(second["desire"], self.desire)
    for call in model.calls:
      np.testing.assert_array_equal(call["traffic_convention"], self.traffic.reshape(1, 2))
      assert not call["action_t"].any()

  def test_returns_second_step_outputs_flat(self):
    _, out = self.run()
    assert out.shape == (2580,) and (out == 2).all()

  def test_action_passed_through(self):
    action = np.array([0.5, -0.25], dtype=np.float32)
    model, _ = self.run(action_t=action)
    for call in model.calls:
      np.testing.assert_array_equal(call["action_t"], action.reshape(1, 2))

  def test_rejects_single_frame(self):
    with pytest.raises(ValueError, match="two stacked frames"):
      run_frame_pair(RecordingModel(), V1_INPUT_SHAPES, V1_OUTPUT_SHAPES,
                     np.zeros((6, 128, 256), np.uint8), np.zeros((6, 128, 256), np.uint8),
                     np.zeros(8, np.float32), np.zeros(2, np.float32))
