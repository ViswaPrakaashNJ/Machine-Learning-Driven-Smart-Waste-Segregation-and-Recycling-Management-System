"""Servo actuator driver and simulator with guaranteed homing on startup, error, and shutdown."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class SorterActuatorInterface(ABC):
    """Controls chute positioning and drop gate servos."""

    @abstractmethod
    def home(self) -> None:
        """Close the gate and return the chute to the home position."""

    @abstractmethod
    def sort_to_bin(self, bin_name: str) -> None:
        """Move chute to the requested bin, open/close drop gate, and return home."""

    def close(self) -> None:
        """Safely home servos and release actuator resources."""
        try:
            self.home()
        except Exception:
            logger.exception("Failed to home actuator during close")


class GPIOServoActuator(SorterActuatorInterface):
    """Raspberry Pi servo actuator using gpiozero AngularServo.

    SAFETY: Power both servos from a separate 5 V supply with a common ground
    connected to the Raspberry Pi GND.
    """

    def __init__(self, servo_cfg: dict[str, Any]) -> None:
        try:
            from gpiozero import AngularServo
        except ImportError as exc:
            raise RuntimeError("gpiozero is required for GPIOServoActuator on Raspberry Pi.") from exc

        min_pw = float(servo_cfg["min_pulse_width_s"])
        max_pw = float(servo_cfg["max_pulse_width_s"])

        self._chute = AngularServo(
            pin=int(servo_cfg["chute_pin"]),
            min_angle=0,
            max_angle=180,
            min_pulse_width=min_pw,
            max_pulse_width=max_pw,
        )
        self._gate = AngularServo(
            pin=int(servo_cfg["gate_pin"]),
            min_angle=0,
            max_angle=180,
            min_pulse_width=min_pw,
            max_pulse_width=max_pw,
        )
        self._home_angle = float(servo_cfg["home_angle"])
        self._gate_closed = float(servo_cfg["gate_closed_angle"])
        self._gate_open = float(servo_cfg["gate_open_angle"])
        self._move_delay = float(servo_cfg["move_delay_seconds"])
        self._drop_delay = float(servo_cfg["drop_delay_seconds"])
        self._bin_angles: dict[str, float] = {
            k: float(v) for k, v in servo_cfg["bin_angles"].items()
        }

        logger.info(
            "Initialized GPIOServoActuator (chute=BCM %d, gate=BCM %d); homing servos",
            int(servo_cfg["chute_pin"]),
            int(servo_cfg["gate_pin"]),
        )
        self.home()

    def home(self) -> None:
        self._gate.angle = self._gate_closed
        time.sleep(self._move_delay)
        self._chute.angle = self._home_angle
        time.sleep(self._move_delay)
        logger.debug("Servos homed (chute=%.1f, gate=%.1f)", self._home_angle, self._gate_closed)

    def sort_to_bin(self, bin_name: str) -> None:
        if bin_name not in self._bin_angles:
            raise ValueError(f"No servo angle configured for bin '{bin_name}'.")
        angle = self._bin_angles[bin_name]
        try:
            logger.info("Moving chute to bin '%s' (angle=%.1f)", bin_name, angle)
            self._chute.angle = angle
            time.sleep(self._move_delay)

            self._gate.angle = self._gate_open
            time.sleep(self._drop_delay)
        finally:
            self.home()

    def close(self) -> None:
        super().close()
        self._gate.close()
        self._chute.close()


class SimulatedActuator(SorterActuatorInterface):
    """Records servo movements in memory so tests run without hardware."""

    def __init__(self, bin_angles: dict[str, float], home_angle: float) -> None:
        self._bin_angles = dict(bin_angles)
        self._home_angle = home_angle
        self.current_angle: float = home_angle
        self.history: list[str] = []
        self.home_count: int = 0
        self.home()

    def home(self) -> None:
        self.current_angle = self._home_angle
        self.home_count += 1
        self.history.append("home")
        logger.debug("[SIM] Servos homed (angle=%.1f)", self._home_angle)

    def sort_to_bin(self, bin_name: str) -> None:
        if bin_name not in self._bin_angles:
            raise ValueError(f"No servo angle configured for bin '{bin_name}'.")
        self.current_angle = self._bin_angles[bin_name]
        self.history.append(f"sort:{bin_name}")
        logger.info("[SIM] Sorted item into bin '%s' (angle=%.1f)", bin_name, self.current_angle)
        self.home()


def build_actuator(hw_cfg: dict[str, Any], simulate: bool) -> SorterActuatorInterface:
    """Create the servo actuator or its simulated counterpart."""
    servo_cfg = hw_cfg["servos"]
    if simulate:
        return SimulatedActuator(
            bin_angles=servo_cfg["bin_angles"],
            home_angle=float(servo_cfg["home_angle"]),
        )
    return GPIOServoActuator(servo_cfg=servo_cfg)
