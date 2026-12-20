"""Tests for openpilot/tools/lib/log_time_series.py - log message time series utilities."""

import numpy as np

from openpilot.cereal import messaging
from openpilot.tools.lib.log_time_series import msgs_to_time_series, potentially_ragged_array


def make_msg(service, mono_time, **fields):
  msg = messaging.new_message(service)
  msg.logMonoTime = mono_time
  msg.valid = True
  for name, value in fields.items():
    setattr(getattr(msg, service), name, value)
  return msg.as_reader()


class TestMsgsToTimeSeries:
  """Test msgs_to_time_series function."""

  def test_columns_sorted_by_time(self):
    """Test each service gets time-sorted columns for its fields."""
    msgs = [make_msg('carState', int(2e9), vEgo=20.0), make_msg('carState', int(1e9), vEgo=10.0)]

    result = msgs_to_time_series(msgs)

    np.testing.assert_allclose(result['carState']['t'], [1.0, 2.0])
    np.testing.assert_allclose(result['carState']['vEgo'], [10.0, 20.0])
    np.testing.assert_array_equal(result['carState']['_valid'], [True, True])

  def test_nested_struct_and_enum(self):
    """Test nested structs flatten to slash-separated keys, enums become strings."""
    msg = messaging.new_message('carState')
    msg.logMonoTime = int(1e9)
    msg.carState.cruiseState.speed = 30.0
    msg.carState.gearShifter = 'drive'

    result = msgs_to_time_series([msg.as_reader()])

    np.testing.assert_allclose(result['carState']['cruiseState/speed'], [30.0])
    assert result['carState']['gearShifter'][0] == 'drive'

  def test_list_fields_kept_as_rows(self):
    """Test list fields become one row per message."""
    msgs = [make_msg('deviceState', int(1e9), cpuTempC=[40.0, 41.0]), make_msg('deviceState', int(2e9), cpuTempC=[42.0, 43.0])]

    result = msgs_to_time_series(msgs)

    np.testing.assert_allclose(result['deviceState']['cpuTempC'], [[40.0, 41.0], [42.0, 43.0]])

  def test_services_grouped_separately(self):
    """Test messages are grouped by service."""
    msgs = [make_msg('carState', int(1e9), vEgo=1.0), make_msg('deviceState', int(2e9))]

    result = msgs_to_time_series(msgs)

    assert set(result) == {'carState', 'deviceState'}
    np.testing.assert_allclose(result['deviceState']['t'], [2.0])

  def test_gnss_skipped(self):
    """Test raw GNSS services are skipped."""
    msgs = [make_msg('ubloxGnss', int(1e9)), make_msg('qcomGnss', int(1e9)), make_msg('carState', int(1e9))]

    result = msgs_to_time_series(msgs)

    assert set(result) == {'carState'}

  def test_empty_input(self):
    """Test no messages produces no series."""
    assert msgs_to_time_series([]) == {}


class TestPotentiallyRaggedArray:
  """Test potentially_ragged_array function."""

  def test_homogeneous_array(self):
    """Test with homogeneous array."""
    arr = [[1, 2], [3, 4], [5, 6]]
    result = potentially_ragged_array(arr)

    np.testing.assert_array_equal(result, np.array([[1, 2], [3, 4], [5, 6]]))
    assert result.dtype != object

  def test_ragged_array_different_lengths(self):
    """Test with ragged array (different lengths)."""
    arr = [[1, 2], [3, 4, 5], [6]]
    result = potentially_ragged_array(arr)

    # Should fall back to object dtype
    assert result.dtype == object
    assert len(result) == 3

  def test_ragged_array_mixed_types(self):
    """Test with inhomogeneous shapes."""
    arr = [np.array([1, 2]), np.array([3, 4, 5])]
    result = potentially_ragged_array(arr)

    assert result.dtype == object

  def test_simple_1d_array(self):
    """Test with simple 1D array."""
    arr = [1, 2, 3, 4]
    result = potentially_ragged_array(arr)

    np.testing.assert_array_equal(result, np.array([1, 2, 3, 4]))

  def test_with_dtype_argument(self):
    """Test dtype argument is passed through."""
    arr = [1.5, 2.5, 3.5]
    result = potentially_ragged_array(arr, dtype=np.float32)

    assert result.dtype == np.float32
