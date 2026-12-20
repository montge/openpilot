from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from opendbc.car.lateral import ISO_LATERAL_ACCEL
from openpilot.selfdrive.selfdrived.helpers import (
  ExcessiveActuationCheck,
  ExcessiveActuationType,
  MIN_EXCESSIVE_ACTUATION_COUNT,
  MIN_ENGAGE_BUFFER,
)


class TestExcessiveActuationCheck:
  """Tests for the ExcessiveActuationCheck safety class."""

  def _create_mocks(
    self, mocker, long_active=True, lat_active=True, steering_pressed=False, v_ego=10.0, a_ego=0.0, accel_calibrated=0.0, yaw_rate=0.0, roll=0.0,
    curvature=None, params_valid=True,
  ):
    """Create mock objects for testing.

    curvature defaults to the one that matches yaw_rate, i.e. the steering angle agrees with the device.
    """
    if curvature is None:
      curvature = yaw_rate / v_ego
    messages = {
      'carControl': mocker.MagicMock(longActive=long_active, latActive=lat_active),
      'vehicleParameters': mocker.MagicMock(roll=roll, valid=params_valid),
      'controlsState': mocker.MagicMock(curvature=curvature),
    }
    sm = mocker.MagicMock()
    sm.__getitem__ = mocker.MagicMock(side_effect=lambda key: messages[key])

    CS = mocker.MagicMock()
    CS.vEgo = v_ego
    CS.aEgo = a_ego
    CS.steeringPressed = steering_pressed

    pose = mocker.MagicMock()
    pose.acceleration.x = accel_calibrated
    pose.angular_velocity.yaw = yaw_rate

    return sm, CS, pose

  def test_initialization(self):
    """Check should start with counters at zero."""
    check = ExcessiveActuationCheck()
    assert check._excessive_counter == 0
    assert check._long_engaged_counter == 0
    assert check._lat_engaged_counter == 0

  def test_normal_operation_no_excessive(self, mocker):
    """Normal driving should not trigger excessive actuation."""
    check = ExcessiveActuationCheck()
    sm, CS, pose = self._create_mocks(
      mocker,
      accel_calibrated=1.0,  # Within ACCEL_MAX * 2
      a_ego=1.0,
      yaw_rate=0.1,
    )

    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT + 10):
      result = check.update(sm, CS, pose)
      assert result is None

  def test_excessive_longitudinal_accel_positive(self, mocker):
    """Excessive positive acceleration should trigger longitudinal type."""
    check = ExcessiveActuationCheck()
    excessive_accel = ACCEL_MAX * 2 + 1.0  # Above threshold
    sm, CS, pose = self._create_mocks(
      mocker,
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel,  # Match for livepose_valid
    )

    # Not flagged until engaged for MIN_ENGAGE_BUFFER frames and excessive for MIN_EXCESSIVE_ACTUATION_COUNT frames
    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT):
      assert check.update(sm, CS, pose) is None

    assert check.update(sm, CS, pose) == ExcessiveActuationType.LONGITUDINAL

  def test_excessive_longitudinal_accel_negative(self, mocker):
    """Excessive negative acceleration (braking) should trigger longitudinal type."""
    check = ExcessiveActuationCheck()
    excessive_accel = ACCEL_MIN * 2 - 1.0  # Below threshold (more negative)
    sm, CS, pose = self._create_mocks(
      mocker,
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel,
    )

    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT):
      assert check.update(sm, CS, pose) is None

    assert check.update(sm, CS, pose) == ExcessiveActuationType.LONGITUDINAL

  def test_long_inactive_resets_engaged_counter(self, mocker):
    """Longitudinal control going inactive should reset the longitudinal engage buffer."""
    check = ExcessiveActuationCheck()
    sm, CS, pose = self._create_mocks(mocker)

    for _ in range(MIN_ENGAGE_BUFFER + 5):
      check.update(sm, CS, pose)
    assert check._long_engaged_counter > MIN_ENGAGE_BUFFER

    sm_inactive, CS_inactive, pose_inactive = self._create_mocks(mocker, long_active=False)
    check.update(sm_inactive, CS_inactive, pose_inactive)

    assert check._long_engaged_counter == 0

  def test_no_excessive_when_long_inactive(self, mocker):
    """Should not detect excessive longitudinal when long control is inactive."""
    check = ExcessiveActuationCheck()
    excessive_accel = ACCEL_MAX * 3
    sm, CS, pose = self._create_mocks(
      mocker,
      long_active=False,  # Longitudinal control inactive
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel,
    )

    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT + 10):
      result = check.update(sm, CS, pose)
      assert result is None

  def test_excessive_lateral_requires_engaged_buffer(self, mocker):
    """Lateral excessive check requires MIN_ENGAGE_BUFFER frames engaged."""
    check = ExcessiveActuationCheck()
    # Create conditions for excessive lateral
    v_ego = 20.0
    # Lateral accel = v_ego * yaw_rate - sin(roll) * g
    # To exceed ISO_LATERAL_ACCEL * 2, we need a high yaw rate
    excessive_yaw = (ISO_LATERAL_ACCEL * 2 + 1.0) / v_ego

    sm, CS, pose = self._create_mocks(
      mocker,
      v_ego=v_ego,
      yaw_rate=excessive_yaw,
      a_ego=0.0,
      accel_calibrated=0.0,
      roll=0.0,
    )

    # First few frames should not trigger (building engage buffer)
    for _ in range(MIN_ENGAGE_BUFFER):
      result = check.update(sm, CS, pose)
      assert result is None

    # After engage buffer, need excessive counter to build
    for _ in range(MIN_EXCESSIVE_ACTUATION_COUNT + 1):
      result = check.update(sm, CS, pose)

    assert result == ExcessiveActuationType.LATERAL

  def _excessive_lateral_result(self, mocker, **kwargs):
    """Run long enough for an excessive lateral condition to be flagged, return the last result."""
    check = ExcessiveActuationCheck()
    v_ego = 20.0
    excessive_yaw = (ISO_LATERAL_ACCEL * 2 + 1.0) / v_ego
    sm, CS, pose = self._create_mocks(mocker, v_ego=v_ego, yaw_rate=excessive_yaw, **kwargs)

    result = None
    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT + 10):
      result = check.update(sm, CS, pose)
    return result

  def test_excessive_lateral_flagged_when_steering_agrees(self, mocker):
    """Baseline for the tests below: device yaw rate and steering curvature agree."""
    assert self._excessive_lateral_result(mocker) == ExcessiveActuationType.LATERAL

  def test_excessive_lateral_requires_steering_agreement(self, mocker):
    """1.0: a yaw rate the steering angle does not back up (loose mount) is not flagged."""
    # steering straight
    assert self._excessive_lateral_result(mocker, curvature=0.0) is None
    # steering the other way
    assert self._excessive_lateral_result(mocker, curvature=-(ISO_LATERAL_ACCEL * 2 + 1.0) / 20.0 ** 2) is None
    # steering the same way, but for less than ISO_LATERAL_ACCEL
    assert self._excessive_lateral_result(mocker, curvature=(ISO_LATERAL_ACCEL - 0.5) / 20.0 ** 2) is None
    # steering the same way for just over ISO_LATERAL_ACCEL is enough to agree
    assert self._excessive_lateral_result(mocker, curvature=(ISO_LATERAL_ACCEL + 0.5) / 20.0 ** 2) == ExcessiveActuationType.LATERAL

  def test_excessive_lateral_requires_valid_vehicle_parameters(self, mocker):
    """1.0: the lateral check only runs while paramsd's roll and angle offset are valid."""
    assert self._excessive_lateral_result(mocker, params_valid=False) is None

  def test_steering_pressed_resets_engaged_counter(self, mocker):
    """Steering press should reset the engaged counter."""
    check = ExcessiveActuationCheck()
    sm, CS, pose = self._create_mocks(mocker)

    # Build up engaged counter
    for _ in range(MIN_ENGAGE_BUFFER + 5):
      check.update(sm, CS, pose)

    assert check._lat_engaged_counter > MIN_ENGAGE_BUFFER

    # Now press steering
    sm_pressed, CS_pressed, pose_pressed = self._create_mocks(mocker, steering_pressed=True)
    check.update(sm_pressed, CS_pressed, pose_pressed)

    assert check._lat_engaged_counter == 0

  def test_lat_inactive_resets_engaged_counter(self, mocker):
    """Lateral control going inactive should reset engaged counter."""
    check = ExcessiveActuationCheck()
    sm, CS, pose = self._create_mocks(mocker)

    # Build up engaged counter
    for _ in range(MIN_ENGAGE_BUFFER + 5):
      check.update(sm, CS, pose)

    # Now deactivate lateral
    sm_inactive, CS_inactive, pose_inactive = self._create_mocks(mocker, lat_active=False)
    check.update(sm_inactive, CS_inactive, pose_inactive)

    assert check._lat_engaged_counter == 0

  def test_livepose_invalid_resets_excessive_counter(self, mocker):
    """Large difference between aEgo and calibrated accel should reset counter."""
    check = ExcessiveActuationCheck()
    excessive_accel = ACCEL_MAX * 3
    sm, CS, pose = self._create_mocks(
      mocker,
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel,  # Valid initially
    )

    # Build up excessive counter (starts counting once past the engage buffer)
    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT - 1):
      check.update(sm, CS, pose)
    assert check._excessive_counter > 0

    # Now make livepose invalid (aEgo differs from calibrated by more than 2)
    sm_invalid, CS_invalid, pose_invalid = self._create_mocks(
      mocker,
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel - 3.0,  # Differs by 3, making livepose invalid
    )
    check.update(sm_invalid, CS_invalid, pose_invalid)

    assert check._excessive_counter == 0

  def test_counter_resets_on_normal_driving(self, mocker):
    """Excessive counter should reset when conditions normalize."""
    check = ExcessiveActuationCheck()
    excessive_accel = ACCEL_MAX * 3
    sm_excessive, CS_excessive, pose_excessive = self._create_mocks(
      mocker,
      accel_calibrated=excessive_accel,
      a_ego=excessive_accel,
    )

    # Build up some counter (starts counting once past the engage buffer)
    for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT - 5):
      check.update(sm_excessive, CS_excessive, pose_excessive)
    assert check._excessive_counter > 0

    # Now return to normal
    sm_normal, CS_normal, pose_normal = self._create_mocks(
      mocker,
      accel_calibrated=1.0,
      a_ego=1.0,
    )
    check.update(sm_normal, CS_normal, pose_normal)

    assert check._excessive_counter == 0

  def test_roll_compensation_in_lateral_check(self, mocker):
    """Roll compensation should be included in lateral acceleration calculation."""
    v_ego = 20.0
    # roll_compensated = v_ego * yaw_rate - sin(roll) * g
    # a yaw rate just over the threshold on a flat road...
    over_threshold_yaw = (ISO_LATERAL_ACCEL * 2 + 0.5) / v_ego

    def run(roll):
      check = ExcessiveActuationCheck()
      sm, CS, pose = self._create_mocks(mocker, v_ego=v_ego, yaw_rate=over_threshold_yaw, roll=roll)
      result = None
      for _ in range(MIN_ENGAGE_BUFFER + MIN_EXCESSIVE_ACTUATION_COUNT + 10):
        result = check.update(sm, CS, pose)
      return result

    assert run(roll=0.0) == ExcessiveActuationType.LATERAL
    # ...is explained by the bank (sin(0.1) * g is about 1 m/s^2) on a banked road
    assert run(roll=0.1) is None


class TestExcessiveActuationTypeEnum:
  """Tests for the ExcessiveActuationType enum."""

  def test_enum_values(self):
    """Verify enum has expected values."""
    assert ExcessiveActuationType.LONGITUDINAL == "longitudinal"
    assert ExcessiveActuationType.LATERAL == "lateral"

  def test_enum_is_string(self):
    """Enum values should be strings (StrEnum)."""
    assert isinstance(ExcessiveActuationType.LONGITUDINAL, str)
    assert isinstance(ExcessiveActuationType.LATERAL, str)
