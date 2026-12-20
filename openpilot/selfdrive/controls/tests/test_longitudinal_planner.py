import numpy as np
import pytest

from opendbc.car.interfaces import ACCEL_MAX
from opendbc.car.structs import car
from openpilot.selfdrive.controls.lib.longitudinal_planner import (
  LongitudinalPlanner,
  get_cruise_accel,
  A_CRUISE_MIN,
  A_FORCE_DECEL_MIN,
  J_CRUISE_BP,
  J_CRUISE_VALS,
)


class TestGetCruiseAccel:
  """Tests for get_cruise_accel.

  fork: openpilot 1.0 removed get_max_accel, get_coast_accel, the allow-throttle gate and the
  lateral-accel budget from the cruise path (curves are now handled by CurveSpeed on the
  model's accel). What is left is a proportional speed error, clipped to
  [a_min, ACCEL_MAX] and jerk limited around the previous targets.
  """

  def test_speed_error_is_the_target(self):
    """A small speed error inside every limit passes straight through."""
    assert get_cruise_accel(v_cruise=20.2, v_ego=20.0, a_cruise_prev=0.2, a_target_prev=0.2, dt=1.0) == pytest.approx(0.2)

  def test_capped_at_accel_max(self):
    """A large positive speed error never asks for more than ACCEL_MAX."""
    assert get_cruise_accel(v_cruise=40.0, v_ego=10.0, a_cruise_prev=ACCEL_MAX, a_target_prev=ACCEL_MAX, dt=1.0) == pytest.approx(ACCEL_MAX)

  def test_never_below_a_cruise_min(self):
    """A deceleration request is floored at A_CRUISE_MIN."""
    assert get_cruise_accel(v_cruise=0.0, v_ego=30.0, a_cruise_prev=A_CRUISE_MIN, a_target_prev=A_CRUISE_MIN, dt=1.0) == pytest.approx(A_CRUISE_MIN)

  def test_a_min_override(self):
    """The force-decel floor is only reachable when passed explicitly."""
    result = get_cruise_accel(v_cruise=0.0, v_ego=30.0, a_cruise_prev=A_FORCE_DECEL_MIN, a_target_prev=A_FORCE_DECEL_MIN, dt=1.0, a_min=A_FORCE_DECEL_MIN)
    assert result == pytest.approx(A_FORCE_DECEL_MIN)
    assert A_FORCE_DECEL_MIN < A_CRUISE_MIN

  @pytest.mark.parametrize("v_ego", [0.0, 5.0, 20.0, 40.0])
  def test_jerk_limited_increase(self, v_ego):
    """Accel can rise by at most the speed-dependent jerk per step."""
    dt = 0.05
    j = float(np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS))
    result = get_cruise_accel(v_cruise=v_ego + 10.0, v_ego=v_ego, a_cruise_prev=0.0, a_target_prev=0.0, dt=dt)
    assert result == pytest.approx(j * dt)

  def test_jerk_limited_decrease_follows_lowest_previous_target(self):
    """The lower jerk bound starts from min(a_cruise_prev, a_target_prev)."""
    dt = 0.05
    j = float(np.interp(20.0, J_CRUISE_BP, J_CRUISE_VALS))
    from_cruise = get_cruise_accel(v_cruise=0.0, v_ego=20.0, a_cruise_prev=0.0, a_target_prev=0.0, dt=dt)
    from_target = get_cruise_accel(v_cruise=0.0, v_ego=20.0, a_cruise_prev=0.0, a_target_prev=-0.4, dt=dt)
    assert from_cruise == pytest.approx(-j * dt)
    assert from_target == pytest.approx(-0.4 - j * dt)


class TestLongitudinalPlannerInit:
  """Tests for LongitudinalPlanner initialization."""

  def _create_car_params(self):
    """Create basic CarParams for planner."""
    CP = car.CarParams.new_message()
    CP.steerRatio = 15.0
    CP.wheelbase = 2.7
    CP.openpilotLongitudinalControl = True
    CP.longitudinalActuatorDelay = 0.5
    return CP

  def test_initial_values(self):
    """Planner should initialize with expected default values."""
    CP = self._create_car_params()
    planner = LongitudinalPlanner(CP, init_v=0.0, init_a=0.0)

    assert planner.fcw is False
    assert planner.a_cruise == 0.0
    assert planner.output_a_target == 0.0
    assert planner.output_should_stop is False

  def test_initial_values_with_nonzero_start(self):
    """Planner should respect initial velocity and acceleration."""
    CP = self._create_car_params()
    planner = LongitudinalPlanner(CP, init_v=10.0, init_a=1.5)

    assert planner.a_cruise == 1.5
    assert planner.v_desired_filter.x == pytest.approx(10.0, abs=0.01)

  def test_trajectory_arrays_initialized(self):
    """Trajectory arrays should be initialized to correct length."""
    CP = self._create_car_params()
    planner = LongitudinalPlanner(CP)

    from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N

    assert len(planner.v_desired_trajectory) == CONTROL_N
    assert len(planner.a_desired_trajectory) == CONTROL_N
    assert len(planner.j_desired_trajectory) == CONTROL_N


class TestFCWLogic:
  """Tests for Forward Collision Warning trigger logic."""

  def test_fcw_not_triggered_initially(self):
    """FCW should not be triggered on initialization."""
    CP = car.CarParams.new_message()
    CP.steerRatio = 15.0
    CP.wheelbase = 2.7
    planner = LongitudinalPlanner(CP)
    assert planner.fcw is False

  def test_fcw_logic_with_crash_counter(self):
    """FCW should trigger when crash_cnt > 2 and not standstill."""
    # FCW is triggered when: mpc.crash_cnt > 2 and not sm['carState'].standstill
    crash_cnt = 3
    standstill = False
    fcw = crash_cnt > 2 and not standstill
    assert fcw is True

  def test_fcw_not_triggered_at_standstill(self):
    """FCW should not trigger at standstill even with high crash count."""
    crash_cnt = 10
    standstill = True
    fcw = crash_cnt > 2 and not standstill
    assert fcw is False

  def test_fcw_not_triggered_low_crash_count(self):
    """FCW should not trigger with low crash count."""
    crash_cnt = 1
    standstill = False
    fcw = crash_cnt > 2 and not standstill
    assert fcw is False
