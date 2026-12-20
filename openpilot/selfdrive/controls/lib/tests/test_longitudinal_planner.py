"""Tests for selfdrive/controls/lib/longitudinal_planner.py - longitudinal MPC planner."""

import numpy as np
import pytest

from opendbc.car.interfaces import ACCEL_MAX
from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed, MAX_OFFSET_JERK
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_planner import (
  LongitudinalPlanner,
  get_cruise_accel,
  A_CRUISE_MIN,
  A_FORCE_DECEL_MIN,
  J_CRUISE_BP,
  J_CRUISE_VALS,
)
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET


def create_mock_cp(mocker, steer_ratio=15.0, wheelbase=2.7, openpilot_long=True, actuator_delay=0.2):
  """Create a mock CarParams for testing."""
  CP = mocker.MagicMock()
  CP.steerRatio = steer_ratio
  CP.wheelbase = wheelbase
  CP.openpilotLongitudinalControl = openpilot_long
  CP.longitudinalActuatorDelay = actuator_delay
  return CP


def create_mock_model_msg(mocker, valid=True, desired_accel=0.0, should_stop=False, yaw_rate=0.0):
  """Create a mock modelV2 message."""
  model = mocker.MagicMock()

  if valid:
    # Create valid position/velocity/acceleration arrays
    model.position.x = list(np.linspace(0, 100, ModelConstants.IDX_N))
    model.velocity.x = list(np.linspace(10, 15, ModelConstants.IDX_N))
    model.acceleration.x = list(np.zeros(ModelConstants.IDX_N))
    model.position.t = list(ModelConstants.T_IDXS)
    model.orientationRate.z = [yaw_rate] * ModelConstants.IDX_N
  else:
    model.position.x = []
    model.velocity.x = []
    model.acceleration.x = []
    model.position.t = []
    model.orientationRate.z = []

  # Set scalar values explicitly (not MagicMock) to avoid array comparison issues
  model.action = mocker.MagicMock()
  model.action.desiredAcceleration = float(desired_accel)
  model.action.shouldStop = bool(should_stop)

  return model


def create_mock_sm(
  mocker,
  v_ego=15.0,
  v_cruise=100.0,
  long_control_off=False,
  enabled=True,
  force_decel=False,
  standstill=False,
  a_ego=0.0,
  roll=0.0,
  model_msg=None,
):
  """Create a mock SubMaster for testing."""
  from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState

  # Create individual message mocks
  car_state = mocker.MagicMock()
  car_state.vEgo = v_ego
  car_state.vCruise = v_cruise
  car_state.aEgo = a_ego
  car_state.standstill = standstill

  selfdrive_state = mocker.MagicMock()
  selfdrive_state.enabled = enabled
  selfdrive_state.personality = log.LongitudinalPersonality.standard

  controls_state = mocker.MagicMock()
  controls_state.longControlState = LongCtrlState.off if long_control_off else LongCtrlState.pid
  controls_state.forceDecel = force_decel

  vehicle_params = mocker.MagicMock()
  vehicle_params.roll = roll

  if model_msg is None:
    model_msg = create_mock_model_msg(mocker)

  radar_state = mocker.MagicMock()
  radar_state.leadOne.present = False
  radar_state.leadTwo.present = False

  # Create sm mock with proper __getitem__ behavior
  messages = {
    'carState': car_state,
    'selfdriveState': selfdrive_state,
    'controlsState': controls_state,
    'vehicleParameters': vehicle_params,
    'modelV2': model_msg,
    'radarState': radar_state,
  }

  sm = mocker.MagicMock()
  sm.__getitem__ = lambda self, key: messages[key]
  sm.logMonoTime = {'modelV2': 1000000}
  sm.all_checks = mocker.MagicMock(return_value=True)

  return sm


class TestGetCruiseAccel:
  """Test get_cruise_accel.

  fork: openpilot 1.0 removed get_max_accel, get_coast_accel, the allow-throttle gate and the
  lateral-accel budget from the cruise path. Curves are handled by CurveSpeed on the model's
  accel instead. get_cruise_accel is now a proportional speed error clipped to
  [a_min, ACCEL_MAX] and jerk limited around the previous targets.
  """

  def test_speed_error_is_the_target(self):
    """Test a small speed error inside every limit passes straight through."""
    assert get_cruise_accel(20.2, 20.0, 0.2, 0.2, 1.0) == pytest.approx(0.2)

  def test_capped_at_accel_max(self):
    """Test a large positive speed error is capped at ACCEL_MAX."""
    assert get_cruise_accel(40.0, 10.0, ACCEL_MAX, ACCEL_MAX, 1.0) == pytest.approx(ACCEL_MAX)

  def test_floored_at_a_cruise_min(self):
    """Test a deceleration request is floored at A_CRUISE_MIN."""
    assert get_cruise_accel(0.0, 30.0, A_CRUISE_MIN, A_CRUISE_MIN, 1.0) == pytest.approx(A_CRUISE_MIN)

  def test_a_min_override(self):
    """Test the floor follows an explicit a_min."""
    assert get_cruise_accel(0.0, 30.0, A_FORCE_DECEL_MIN, A_FORCE_DECEL_MIN, 1.0, a_min=A_FORCE_DECEL_MIN) == pytest.approx(A_FORCE_DECEL_MIN)

  def test_jerk_clamp_limits_increase(self):
    """Test the accel step up is bounded by the jerk table around a_cruise_prev."""
    dt = 0.01
    j = float(np.interp(20.0, J_CRUISE_BP, J_CRUISE_VALS))
    assert get_cruise_accel(25.0, 20.0, 0.0, 0.0, dt) == pytest.approx(j * dt)

  def test_jerk_clamp_ignores_a_target_prev_on_increase(self):
    """Test the upper jerk bound is anchored on a_cruise_prev alone."""
    dt = 0.01
    j = float(np.interp(20.0, J_CRUISE_BP, J_CRUISE_VALS))
    assert get_cruise_accel(25.0, 20.0, 0.0, 1.0, dt) == pytest.approx(j * dt)

  def test_jerk_clamp_decrease_uses_lowest_previous_target(self):
    """Test the lower jerk bound starts from min(a_cruise_prev, a_target_prev)."""
    dt = 0.01
    j = float(np.interp(20.0, J_CRUISE_BP, J_CRUISE_VALS))
    assert get_cruise_accel(0.0, 20.0, 0.0, 0.0, dt) == pytest.approx(-j * dt)
    assert get_cruise_accel(0.0, 20.0, 0.0, -0.4, dt) == pytest.approx(-0.4 - j * dt)


class TestLongitudinalPlannerInit:
  """Test LongitudinalPlanner initialization."""

  def test_init_default(self, mocker):
    """Test default initialization."""
    mock_mpc = mocker.MagicMock()
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    CP = create_mock_cp(mocker)

    planner = LongitudinalPlanner(CP)

    assert planner.CP == CP
    assert planner.fcw is False
    assert isinstance(planner.accel_boost, AccelBoost)
    assert isinstance(planner.curve_speed, CurveSpeed)
    assert planner.a_cruise == 0.0
    assert planner.output_a_target == 0.0
    assert planner.output_should_stop is False

  def test_init_with_initial_values(self, mocker):
    """Test initialization with initial v and a."""
    mock_mpc = mocker.MagicMock()
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    CP = create_mock_cp(mocker)

    planner = LongitudinalPlanner(CP, init_v=10.0, init_a=1.0)

    assert planner.a_cruise == 1.0
    assert planner.v_desired_filter.x == 10.0

  def test_init_trajectories_shape(self, mocker):
    """Test trajectory arrays have correct shape."""
    mock_mpc = mocker.MagicMock()
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    CP = create_mock_cp(mocker)

    planner = LongitudinalPlanner(CP)

    assert len(planner.v_desired_trajectory) == CONTROL_N
    assert len(planner.a_desired_trajectory) == CONTROL_N
    assert len(planner.j_desired_trajectory) == CONTROL_N


def create_mock_mpc(mocker, crash_cnt=0, a_solution=0.0):
  """Patch LongitudinalMpc with a mock that returns flat solutions."""
  mock_mpc = mocker.MagicMock()
  mock_mpc.v_solution = np.zeros(13)  # T_IDXS_MPC has 13 elements
  mock_mpc.a_solution = np.ones(13) * a_solution
  mock_mpc.j_solution = np.zeros(12)  # One less than v/a solutions
  mock_mpc.crash_cnt = crash_cnt
  mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
  return mock_mpc


class TestLongitudinalPlannerUpdate:
  """Test LongitudinalPlanner.update method."""

  def test_update_resets_when_off(self, mocker):
    """Test state resets to the measured accel when longitudinal control is off."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    planner.a_cruise = 2.0  # Set non-zero
    planner.curve_speed.accel_offset = -0.3

    sm = create_mock_sm(mocker, v_ego=10.0, a_ego=0.5, long_control_off=True)
    planner.update(sm)

    # a_cruise restarts from aEgo and can move at most one jerk step from there
    assert abs(planner.a_cruise - 0.5) <= max(J_CRUISE_VALS) * DT_MDL + 1e-6
    # the curve offset restarts from zero and can only move one jerk step
    assert abs(planner.curve_speed.accel_offset) <= MAX_OFFSET_JERK * DT_MDL + 1e-6

  def test_update_cruise_not_initialized(self, mocker):
    """Test reset when cruise not initialized."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    sm = create_mock_sm(mocker, v_cruise=V_CRUISE_UNSET)
    planner.update(sm)

    # Should have reset state
    assert planner.v_desired_filter.x == pytest.approx(sm['carState'].vEgo, abs=0.1)

  def test_update_fcw_triggered(self, mocker):
    """Test FCW is triggered on crash prediction."""
    create_mock_mpc(mocker, crash_cnt=5)  # Above threshold
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    sm = create_mock_sm(mocker, standstill=False)
    planner.update(sm)

    assert planner.fcw is True

  def test_update_no_fcw_at_standstill(self, mocker):
    """Test FCW not triggered at standstill."""
    create_mock_mpc(mocker, crash_cnt=5)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    sm = create_mock_sm(mocker, standstill=True)
    planner.update(sm)

    assert planner.fcw is False

  def test_update_no_fcw_low_crash_count(self, mocker):
    """Test FCW needs more than two consecutive crash predictions."""
    create_mock_mpc(mocker, crash_cnt=2)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    planner.update(create_mock_sm(mocker, standstill=False))

    assert planner.fcw is False

  def test_update_e2e_always_a_candidate(self, mocker):
    """Test the model's accel is always considered (1.0: no Experimental mode toggle)."""
    mock_mpc = create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    model = create_mock_model_msg(mocker, desired_accel=-2.0)
    planner.update(create_mock_sm(mocker, v_ego=15.0, model_msg=model))

    # the model asks for the most braking, so it wins over the MPC (0) and cruise (> 0)
    assert planner.output_a_target == pytest.approx(-2.0)
    assert mock_mpc.source == LongitudinalPlanSource.e2e

  def test_update_cruise_limits_e2e(self, mocker):
    """Test the set speed still caps the model: cruise wins when it asks for less accel."""
    mock_mpc = create_mock_mpc(mocker)  # flat plan: the MPC asks for 0
    planner = LongitudinalPlanner(create_mock_cp(mocker), init_v=15.0)
    model = create_mock_model_msg(mocker, desired_accel=1.5)
    # set speed (36 km/h = 10 m/s) well below the current speed
    planner.update(create_mock_sm(mocker, v_ego=15.0, v_cruise=36.0, model_msg=model))

    assert planner.output_a_target < 0.0
    assert planner.output_a_target == pytest.approx(planner.a_cruise)
    assert mock_mpc.source == LongitudinalPlanSource.cruise

  def test_update_e2e_should_stop_propagates(self, mocker):
    """Test the model's shouldStop sets the planner's should-stop output."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    model = create_mock_model_msg(mocker, should_stop=True)
    planner.update(create_mock_sm(mocker, v_ego=15.0, model_msg=model))

    assert planner.output_should_stop is True

  def test_update_output_clipped_to_accel_limits(self, mocker):
    """Test the output never asks for more braking than the actuation limit."""
    from opendbc.car.interfaces import ACCEL_MIN

    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    model = create_mock_model_msg(mocker, desired_accel=-50.0)
    planner.update(create_mock_sm(mocker, v_ego=15.0, model_msg=model))

    assert planner.output_a_target == pytest.approx(ACCEL_MIN)

  def test_update_force_decel(self, mocker):
    """Test force decel targets zero speed with the stronger force-decel floor."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker), init_v=15.0)
    sm = create_mock_sm(mocker, force_decel=True, v_ego=15.0)
    for _ in range(200):
      planner.update(sm)
      assert planner.a_cruise >= A_FORCE_DECEL_MIN - 1e-6

    assert planner.a_cruise == pytest.approx(A_FORCE_DECEL_MIN)

  def test_update_cruise_decel_floor_without_force_decel(self, mocker):
    """Test an ordinary set-speed reduction never brakes harder than A_CRUISE_MIN."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker), init_v=15.0)
    sm = create_mock_sm(mocker, v_cruise=0.0, v_ego=15.0)
    for _ in range(200):
      planner.update(sm)
      assert planner.a_cruise >= A_CRUISE_MIN - 1e-6

    assert planner.a_cruise == pytest.approx(A_CRUISE_MIN)

  def test_update_slows_for_curve(self, mocker):
    """Test a predicted high lateral accel lowers the model's accel, one jerk step at a time."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    # 10-15 m/s * 0.3 rad/s = 3-4.5 m/s^2 lateral, above CurveSpeed's limit
    model = create_mock_model_msg(mocker, desired_accel=-1.0, yaw_rate=0.3)
    planner.update(create_mock_sm(mocker, v_ego=15.0, model_msg=model))

    assert planner.curve_speed.accel_offset == pytest.approx(-MAX_OFFSET_JERK * DT_MDL)
    assert planner.output_a_target == pytest.approx(-1.0 - MAX_OFFSET_JERK * DT_MDL)

  def test_update_no_curve_offset_when_straight(self, mocker):
    """Test no curve offset is applied on a straight road."""
    create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker))
    model = create_mock_model_msg(mocker, desired_accel=-1.0)
    planner.update(create_mock_sm(mocker, v_ego=15.0, model_msg=model))

    assert planner.curve_speed.accel_offset == 0.0
    assert planner.output_a_target == pytest.approx(-1.0)

  def test_update_stock_longitudinal_ignores_model_leads(self, mocker):
    """Test without openpilot longitudinal the MPC runs from the measured state and radar only."""
    mock_mpc = create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker, openpilot_long=False))
    sm = create_mock_sm(mocker, v_ego=12.0, a_ego=0.3)
    planner.update(sm)

    mock_mpc.set_cur_state.assert_called_once_with(12.0, 0.3)
    assert mock_mpc.update.call_args.args[0] is None
    assert mock_mpc.update.call_args.args[1] is sm['radarState']

  def test_update_openpilot_longitudinal_passes_model_to_mpc(self, mocker):
    """Test with openpilot longitudinal the MPC gets the model message for its leads."""
    mock_mpc = create_mock_mpc(mocker)
    planner = LongitudinalPlanner(create_mock_cp(mocker, openpilot_long=True))
    sm = create_mock_sm(mocker)
    planner.update(sm)

    assert mock_mpc.update.call_args.args[0] is sm['modelV2']


class TestLongitudinalPlannerPublish:
  """Test LongitudinalPlanner.publish method."""

  def test_publish_creates_message(self, mocker):
    """Test publish creates longitudinalPlan message."""
    mock_mpc = mocker.MagicMock()
    mock_mpc.solve_time = 0.01
    mock_mpc.source = 'cruise'
    mock_mpc.crash_cnt = 0
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    mock_messaging = mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.messaging')
    CP = create_mock_cp(mocker)

    planner = LongitudinalPlanner(CP)
    planner.output_a_target = 0.5
    planner.output_should_stop = False
    planner.fcw = False
    planner.v_desired_trajectory = np.ones(CONTROL_N) * 10.0
    planner.a_desired_trajectory = np.ones(CONTROL_N) * 0.5
    planner.j_desired_trajectory = np.zeros(CONTROL_N)

    mock_plan = mocker.MagicMock()
    mock_plan.logMonoTime = 1000001
    mock_messaging.new_message.return_value = mock_plan

    sm = create_mock_sm(mocker)
    pm = mocker.MagicMock()

    planner.publish(sm, pm)

    mock_messaging.new_message.assert_called_once_with('longitudinalPlan')
    pm.send.assert_called_once_with('longitudinalPlan', mock_plan)

  def test_publish_sets_values(self, mocker):
    """Test publish sets correct values in message."""
    mock_mpc = mocker.MagicMock()
    mock_mpc.solve_time = 0.015
    mock_mpc.source = 'lead0'
    mock_mpc.crash_cnt = 0
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    mock_messaging = mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.messaging')
    CP = create_mock_cp(mocker)

    planner = LongitudinalPlanner(CP)
    planner.output_a_target = -1.5
    planner.output_should_stop = True
    planner.fcw = True
    planner.v_desired_trajectory = np.linspace(10, 0, CONTROL_N)
    planner.a_desired_trajectory = np.ones(CONTROL_N) * -1.5
    planner.j_desired_trajectory = np.zeros(CONTROL_N)

    mock_plan = mocker.MagicMock()
    mock_plan.logMonoTime = 1000001
    mock_plan.longitudinalPlan = mocker.MagicMock()
    mock_messaging.new_message.return_value = mock_plan

    sm = create_mock_sm(mocker)
    sm['radarState'].leadOne.present = True
    pm = mocker.MagicMock()

    planner.publish(sm, pm)

    lp = mock_plan.longitudinalPlan
    assert lp.aTarget == -1.5
    assert lp.shouldStop is True
    assert lp.allowBrake is True
    assert lp.fcw is True
    assert lp.hasLead is True
    assert lp.longitudinalPlanSource == 'lead0'

  def test_publish_has_lead_from_second_lead(self, mocker):
    """Test hasLead is set when only the second lead is present."""
    mock_mpc = mocker.MagicMock()
    mock_mpc.solve_time = 0.01
    mock_mpc.source = 'lead1'
    mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.LongitudinalMpc', return_value=mock_mpc)
    mock_messaging = mocker.patch('openpilot.selfdrive.controls.lib.longitudinal_planner.messaging')

    planner = LongitudinalPlanner(create_mock_cp(mocker))
    mock_plan = mocker.MagicMock()
    mock_plan.logMonoTime = 1000001
    mock_messaging.new_message.return_value = mock_plan

    sm = create_mock_sm(mocker)
    sm['radarState'].leadTwo.present = True
    planner.publish(sm, mocker.MagicMock())

    assert mock_plan.longitudinalPlan.hasLead is True


class TestConstants:
  """Test module constants."""

  def test_j_cruise_vals_decreasing(self):
    """Test J_CRUISE_VALS decreases with speed."""
    for i in range(len(J_CRUISE_VALS) - 1):
      assert J_CRUISE_VALS[i] >= J_CRUISE_VALS[i + 1]

  def test_j_cruise_bp_increasing(self):
    """Test J_CRUISE_BP is increasing."""
    assert len(J_CRUISE_BP) == len(J_CRUISE_VALS)
    for i in range(len(J_CRUISE_BP) - 1):
      assert J_CRUISE_BP[i] < J_CRUISE_BP[i + 1]

  def test_decel_floors_ordered(self):
    """Test force decel brakes harder than ordinary cruise, and both are decelerations."""
    assert A_FORCE_DECEL_MIN < A_CRUISE_MIN < 0
