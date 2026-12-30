"""Main edge sorting loop for Raspberry Pi hardware or `--simulate` laptop mode."""

from __future__ import annotations

import argparse
import logging
import signal
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edge.actuators import SorterActuatorInterface, build_actuator
from edge.camera import CameraInterface, build_camera
from edge.classifier import ClassifierInterface, build_classifier
from edge.config import DEFAULT_CONFIG_PATH, load_settings
from edge.decision import DecisionResult, average_probabilities, decide_bin
from edge.sensors import (
    PresenceSensorInterface,
    SimulatedUltrasonicSensor,
    UltrasonicSensorInterface,
    build_presence_sensor,
    build_ultrasonic_sensors,
    measure_bin_fill,
)
from edge.uploader import OfflineUploader

logger = logging.getLogger(__name__)


def process_one_item(
    config: dict[str, Any],
    camera: CameraInterface,
    classifier: ClassifierInterface,
    actuator: SorterActuatorInterface,
    ultrasonic_sensors: dict[str, UltrasonicSensorInterface],
    uploader: OfflineUploader | None,
    simulate: bool,
) -> DecisionResult:
    """Capture N frames, average probabilities, decide bin, actuate, measure, and queue telemetry."""
    decision_cfg = config["decision"]
    frames_per_item = int(decision_cfg["frames_per_item"])
    frame_interval = float(config["camera"]["frame_interval_seconds"])
    classes = list(config["classes"])

    frame_probs: list[dict[str, float]] = []
    for idx in range(frames_per_item):
        frame = camera.capture_frame()
        probs = classifier.predict(frame)
        frame_probs.append(probs)
        if idx < frames_per_item - 1 and frame_interval > 0:
            time.sleep(frame_interval)

    averaged = average_probabilities(frame_probs, classes=classes)
    decision = decide_bin(
        probabilities=averaged,
        class_to_bin=config["class_to_bin"],
        threshold=float(decision_cfg["confidence_threshold"]),
        reject_bin=str(decision_cfg["reject_bin"]),
        frames_averaged=frames_per_item,
    )

    logger.info(
        "Decision: class=%s conf=%.3f -> bin=%s (rejected=%s, reason=%s, frames=%d)",
        decision.predicted_class,
        decision.confidence,
        decision.assigned_bin,
        decision.rejected,
        decision.reason,
        decision.frames_averaged,
    )

    actuator.sort_to_bin(decision.assigned_bin)

    # Update simulated fill level after dropping an item so dashboard trends move naturally.
    sensor = ultrasonic_sensors.get(decision.assigned_bin)
    if isinstance(sensor, SimulatedUltrasonicSensor):
        sensor.register_drop()

    timestamp = datetime.now(UTC).isoformat()
    if uploader is not None:
        event_payload = {
            "timestamp": timestamp,
            "predicted_class": decision.predicted_class,
            "confidence": round(decision.confidence, 4),
            "assigned_bin": decision.assigned_bin,
            "threshold_used": float(decision_cfg["confidence_threshold"]),
            "frames_averaged": decision.frames_averaged,
            "model_version": str(config["ml"]["model_version"]),
            "device_id": str(config["project"]["device_id"]),
            "is_simulated": simulate,
        }
        uploader.enqueue_event(event_payload)

        bin_cfg = config["hardware"]["ultrasonic_bins"].get(decision.assigned_bin)
        if sensor is not None and bin_cfg is not None:
            try:
                distance_cm, fill_pct = measure_bin_fill(
                    sensor=sensor,
                    bin_height_cm=float(bin_cfg["bin_height_cm"]),
                    sensor_offset_cm=float(bin_cfg["sensor_offset_cm"]),
                )
                uploader.enqueue_bin_level(
                    decision.assigned_bin,
                    {
                        "distance_cm": distance_cm,
                        "fill_level_pct": fill_pct,
                    },
                )
            except Exception:
                logger.exception(
                    "Failed to read ultrasonic sensor for bin '%s'",
                    decision.assigned_bin,
                )

        uploader.flush()

    return decision


def run_loop(
    config: dict[str, Any],
    simulate: bool = False,
    max_items: int | None = None,
    api_url: str | None = None,
    enable_upload: bool = True,
) -> int:
    """Run the continuous sorting loop with guaranteed servo homing and resource cleanup."""
    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Received signal %d; finishing current cycle and shutting down", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    hw_cfg = config["hardware"]
    camera = build_camera(
        config["camera"],
        simulate=simulate,
        frames_per_item=int(config["decision"]["frames_per_item"]),
    )
    classifier = build_classifier(config, simulate=simulate)
    presence_sensor: PresenceSensorInterface = build_presence_sensor(hw_cfg, simulate=simulate)
    ultrasonic_sensors = build_ultrasonic_sensors(hw_cfg, simulate=simulate)
    actuator = build_actuator(hw_cfg, simulate=simulate)

    uploader: OfflineUploader | None = None
    if enable_upload:
        target_url = api_url or str(config["api"]["base_url"])
        uploader = OfflineUploader(
            queue_db_path=Path(config["paths"]["offline_queue_db"]),
            api_base_url=target_url,
            timeout_seconds=float(config["api"]["timeout_seconds"]),
            max_retries_per_flush=int(config["api"]["max_retries_per_flush"]),
        )

    poll_interval = float(hw_cfg["presence_sensor"]["poll_interval_seconds"])
    settle_seconds = float(hw_cfg["presence_sensor"]["settle_seconds"])
    cooldown_seconds = float(config["edge"]["cooldown_seconds"])
    sim_delay = float(config["edge"]["sim_loop_delay_seconds"])
    flush_interval = float(config["edge"]["flush_interval_seconds"])
    last_flush_ts = time.monotonic()

    processed = 0
    logger.info(
        "Starting edge sorting loop (simulate=%s, max_items=%s, upload=%s)",
        simulate,
        max_items,
        enable_upload,
    )

    try:
        actuator.home()
        while not stop_requested:
            if max_items is not None and processed >= max_items:
                break

            if presence_sensor.item_present():
                if not simulate and settle_seconds > 0:
                    time.sleep(settle_seconds)
                try:
                    process_one_item(
                        config=config,
                        camera=camera,
                        classifier=classifier,
                        actuator=actuator,
                        ultrasonic_sensors=ultrasonic_sensors,
                        uploader=uploader,
                        simulate=simulate,
                    )
                    processed += 1
                except Exception:
                    logger.exception("Error while sorting item; homing servos and continuing")
                    actuator.home()
                time.sleep(sim_delay if simulate else cooldown_seconds)
            else:
                if uploader is not None and (time.monotonic() - last_flush_ts) >= flush_interval:
                    if uploader.pending_count() > 0:
                        uploader.flush()
                    last_flush_ts = time.monotonic()
                time.sleep(poll_interval)
    finally:
        logger.info("Shutting down edge controller; homing servos and releasing devices")
        actuator.close()
        presence_sensor.close()
        for sensor in ultrasonic_sensors.values():
            sensor.close()
        camera.close()

    logger.info("Edge sorting loop exited cleanly after processing %d item(s)", processed)
    return processed


def main() -> None:
    """CLI entry point for the edge sorting controller."""
    parser = argparse.ArgumentParser(description="Smart Waste Segregation edge sorting controller.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--simulate", action="store_true", help="Run without Raspberry Pi hardware.")
    parser.add_argument("--max-items", type=int, default=None, help="Stop after N sorted items.")
    parser.add_argument("--api-url", type=str, default=None, help="Override API base URL.")
    parser.add_argument("--no-upload", action="store_true", help="Skip queuing/uploading events.")
    args = parser.parse_args()

    config = load_settings(args.config)
    logging.basicConfig(
        level=config.get("logging", {}).get("level", "INFO"),
        format=config.get("logging", {}).get("format", "%(levelname)s | %(message)s"),
    )
    run_loop(
        config=config,
        simulate=args.simulate,
        max_items=args.max_items,
        api_url=args.api_url,
        enable_upload=not args.no_upload,
    )


if __name__ == "__main__":
    main()
