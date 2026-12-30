"""Hardware and simulated sensors (presence detection and HC-SR04 bin fill level)."""

from __future__ import annotations

import logging
import statistics
import time
from abc import ABC, abstractmethod
from typing import Any

from edge.decision import compute_fill_level

logger = logging.getLogger(__name__)


class PresenceSensorInterface(ABC):
    """Detects when a single waste item is placed in the imaging zone."""

    @abstractmethod
    def item_present(self) -> bool:
        """Return True when an item is ready to be captured."""

    def close(self) -> None:
        """Release sensor resources."""


class UltrasonicSensorInterface(ABC):
    """Measures distance from the bin lid sensor to the waste surface."""

    @abstractmethod
    def read_distance_cm(self) -> float:
        """Return measured distance in centimeters."""

    def close(self) -> None:
        """Release sensor resources."""


class GPIOPresenceSensor(PresenceSensorInterface):
    """Raspberry Pi GPIO digital IR presence sensor using gpiozero."""

    def __init__(self, pin: int, active_high: bool) -> None:
        try:
            from gpiozero import DigitalInputDevice
        except ImportError as exc:
            raise RuntimeError("gpiozero is required for GPIOPresenceSensor on Raspberry Pi.") from exc

        self._device = DigitalInputDevice(pin=pin, pull_up=not active_high)
        self._active_high = active_high
        logger.info("Initialized GPIOPresenceSensor on BCM %d (active_high=%s)", pin, active_high)

    def item_present(self) -> bool:
        value = bool(self._device.value)
        return value if self._active_high else not value

    def close(self) -> None:
        self._device.close()


class GPIOUltrasonicSensor(UltrasonicSensorInterface):
    """Raspberry Pi HC-SR04 ultrasonic sensor using gpiozero.

    SAFETY: Always route the HC-SR04 5 V ECHO pin through a voltage divider
    (e.g., 1 kOhm + 2 kOhm) before connecting to the Pi 3.3 V GPIO pin.
    """

    def __init__(
        self,
        bin_name: str,
        trigger_pin: int,
        echo_pin: int,
        max_distance_m: float,
        samples: int = 3,
    ) -> None:
        try:
            from gpiozero import DistanceSensor
        except ImportError as exc:
            raise RuntimeError("gpiozero is required for GPIOUltrasonicSensor on Raspberry Pi.") from exc

        self._bin_name = bin_name
        self._samples = max(1, samples)
        self._sensor = DistanceSensor(
            echo=echo_pin,
            trigger=trigger_pin,
            max_distance=max_distance_m,
        )
        logger.info(
            "Initialized HC-SR04 for bin '%s' (TRIG=BCM %d, ECHO=BCM %d via voltage divider)",
            bin_name,
            trigger_pin,
            echo_pin,
        )

    def read_distance_cm(self) -> float:
        readings: list[float] = []
        for _ in range(self._samples):
            readings.append(float(self._sensor.distance) * 100.0)
            time.sleep(0.03)
        return round(statistics.median(readings), 2)

    def close(self) -> None:
        self._sensor.close()


class SimulatedPresenceSensor(PresenceSensorInterface):
    """Simulated presence sensor that reports an item on every poll."""

    def __init__(self, always_present: bool = True) -> None:
        self._always_present = always_present

    def item_present(self) -> bool:
        return self._always_present


class SimulatedUltrasonicSensor(UltrasonicSensorInterface):
    """Simulated HC-SR04 sensor that gradually fills up as items are dropped."""

    def __init__(
        self,
        bin_height_cm: float,
        sensor_offset_cm: float,
        initial_distance_cm: float | None = None,
        step_cm: float = 1.5,
    ) -> None:
        self._bin_height_cm = bin_height_cm
        self._sensor_offset_cm = sensor_offset_cm
        self._min_distance_cm = sensor_offset_cm
        self._distance_cm = (
            initial_distance_cm
            if initial_distance_cm is not None
            else (bin_height_cm + sensor_offset_cm) * 0.85
        )
        self._step_cm = step_cm

    def register_drop(self) -> None:
        """Simulate the waste surface rising slightly after an item lands."""
        self._distance_cm = max(self._min_distance_cm, self._distance_cm - self._step_cm)

    def read_distance_cm(self) -> float:
        return round(self._distance_cm, 2)


def measure_bin_fill(
    sensor: UltrasonicSensorInterface,
    bin_height_cm: float,
    sensor_offset_cm: float,
) -> tuple[float, float]:
    """Read distance from an ultrasonic sensor and return `(distance_cm, fill_level_pct)`."""
    distance_cm = sensor.read_distance_cm()
    fill_pct = compute_fill_level(
        distance_cm=distance_cm,
        bin_height_cm=bin_height_cm,
        sensor_offset_cm=sensor_offset_cm,
    )
    return distance_cm, fill_pct


def build_presence_sensor(hw_cfg: dict[str, Any], simulate: bool) -> PresenceSensorInterface:
    """Instantiate presence sensor for Pi or simulation mode."""
    if simulate:
        return SimulatedPresenceSensor(always_present=True)
    ps_cfg = hw_cfg["presence_sensor"]
    return GPIOPresenceSensor(pin=int(ps_cfg["pin"]), active_high=bool(ps_cfg["active_high"]))


def build_ultrasonic_sensors(
    hw_cfg: dict[str, Any],
    simulate: bool,
) -> dict[str, UltrasonicSensorInterface]:
    """Instantiate one ultrasonic sensor per configured bin."""
    bins_cfg: dict[str, dict[str, Any]] = hw_cfg["ultrasonic_bins"]
    samples = int(hw_cfg.get("ultrasonic_samples", 3))
    sensors: dict[str, UltrasonicSensorInterface] = {}

    for bin_name, cfg in bins_cfg.items():
        bin_height = float(cfg["bin_height_cm"])
        offset = float(cfg["sensor_offset_cm"])
        if simulate:
            sensors[bin_name] = SimulatedUltrasonicSensor(
                bin_height_cm=bin_height,
                sensor_offset_cm=offset,
            )
        else:
            max_dist_m = max(1.0, (bin_height + offset + 20.0) / 100.0)
            sensors[bin_name] = GPIOUltrasonicSensor(
                bin_name=bin_name,
                trigger_pin=int(cfg["trigger_pin"]),
                echo_pin=int(cfg["echo_pin"]),
                max_distance_m=max_dist_m,
                samples=samples,
            )
    return sensors
