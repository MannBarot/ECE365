"""Minimal integration shape. Replace the three placeholder functions."""

from method_c_interface import MethodCInterface


def get_rectified_rgb_and_telemetry():
    """Return (rgb, telemetry). Implement this in the hardware/camera adapter."""
    raise NotImplementedError


def consume_semantic_action(output):
    """Map output.action to the hardware group's absolute stick/failsafe logic."""
    print(output.as_dict())
    # Do not repeatedly send the existing Arduino incremental j/i/l commands
    # here: at 10 Hz they accumulate PWM offset. The hardware adapter must own
    # absolute setpoints, centering, command expiry, and emergency behavior.


def main():
    controller = MethodCInterface()
    # Run before arming. This loads Depth Anything and avoids first-call delay.
    controller.warmup()
    controller.reset()

    while True:  # The hardware scheduler should call this at 10 Hz.
        rgb, t = get_rectified_rgb_and_telemetry()
        output = controller.step_rgb(
            rgb,
            goal_distance_m=t["goal_distance_m"],
            goal_bearing_rad=t["goal_bearing_rad"],
            body_velocity_mps=t["body_velocity_mps"],
            heading_rad=t["heading_rad"],
            altitude_agl_m=t["altitude_agl_m"],
        )
        consume_semantic_action(output)


if __name__ == "__main__":
    main()

