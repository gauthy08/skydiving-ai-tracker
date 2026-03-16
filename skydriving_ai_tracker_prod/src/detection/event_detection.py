"""
event_detection.py
==================

Central module for event detection in skydiving videos.

Defines the logic for:
- Track-based stability checking
- Exit event (first stable Skydiver track)
- Canopy event (first stable Canopy track)

Used by:
- run_tracking_validation_v2.py (validation)
- run_inference.py (production)
- generate_cvat_predictions.py (optional, for clean pre-annotations)
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import IntEnum
import numpy as np

from src.common.constants import DetectionClass, DETECTION_CLASS_NAMES


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TrackInfo:
    """Information about a single tracked object.

    Attributes:
        track_id: Unique identifier assigned by the tracker.
        class_id: Detection class ID of the tracked object.
        first_seen_frame: Index of the frame in which the track first appeared.
        last_seen_frame: Index of the most recent frame the track was observed.
        detection_count: Total number of detections accumulated for this track.
        confidence_sum: Cumulative sum of per-frame confidence scores.
    """

    track_id: int
    class_id: int
    first_seen_frame: int
    last_seen_frame: int
    detection_count: int = 1
    confidence_sum: float = 0.0

    @property
    def age(self) -> int:
        """Age of the track in frames since first observation.

        Returns:
            Difference between the last and first seen frame indices.
        """
        return self.last_seen_frame - self.first_seen_frame

    @property
    def avg_confidence(self) -> float:
        """Mean confidence score across all detections for this track.

        Returns:
            Average confidence, or 0.0 if no detections have been recorded.
        """
        return self.confidence_sum / self.detection_count if self.detection_count > 0 else 0.0

    def update(self, frame_id: int, confidence: float) -> None:
        """Update the track with a new detection from the given frame.

        Args:
            frame_id: Index of the current frame.
            confidence: Detection confidence score for this frame.
        """
        self.last_seen_frame = frame_id
        self.detection_count += 1
        self.confidence_sum += confidence


@dataclass
class DetectedEvent:
    """A confirmed detection event (exit or canopy).

    Attributes:
        event_type: Either ``'exit'`` or ``'canopy'``.
        frame: Frame index at which the event was first observed.
        confirmed_frame: Frame index at which the event was confirmed
            (after the track exceeded ``min_track_age``).
        track_id: Tracker ID of the responsible object track.
        confidence: Confidence score at first detection.
        avg_confidence: Mean confidence over the lifetime of the track.
    """

    event_type: str
    frame: int
    confirmed_frame: int
    track_id: int
    confidence: float
    avg_confidence: float

    def to_dict(self) -> dict:
        """Serialise the event to a plain dictionary.

        Returns:
            Dictionary with all event fields as key-value pairs.
        """
        return {
            "event_type": self.event_type,
            "frame": self.frame,
            "confirmed_frame": self.confirmed_frame,
            "track_id": self.track_id,
            "confidence": self.confidence,
            "avg_confidence": self.avg_confidence,
        }


@dataclass
class FrameDetections:
    """Container for all detections in a single video frame.

    Attributes:
        frame_id: Index of the frame these detections belong to.
        boxes: Bounding boxes in xyxy format, shape ``(N, 4)``.
        track_ids: Tracker-assigned IDs, shape ``(N,)``.
        confidences: Detection confidence scores, shape ``(N,)``.
        class_ids: Detection class IDs, shape ``(N,)``.
    """

    frame_id: int
    boxes: np.ndarray
    track_ids: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray

    @classmethod
    def from_yolo_results(cls, frame_id: int, results) -> Optional["FrameDetections"]:
        """Create a ``FrameDetections`` instance from a YOLO results object.

        Args:
            frame_id: Index of the current frame.
            results: YOLO results object returned by ``model.track()``
                (pass ``results[0]`` when the model returns a list).

        Returns:
            A populated ``FrameDetections`` instance, or ``None`` if the
            results contain no tracked boxes.
        """
        if results.boxes is None or results.boxes.id is None:
            return None

        return cls(
            frame_id=frame_id,
            boxes=results.boxes.xyxy.cpu().numpy(),
            track_ids=results.boxes.id.cpu().numpy().astype(int),
            confidences=results.boxes.conf.cpu().numpy(),
            class_ids=results.boxes.cls.cpu().numpy().astype(int),
        )

    def __len__(self) -> int:
        return len(self.track_ids)

    def __iter__(self):
        """Iterate over detections as ``(box, track_id, confidence, class_id)`` tuples."""
        for i in range(len(self)):
            yield self.boxes[i], self.track_ids[i], self.confidences[i], self.class_ids[i]


# =============================================================================
# EVENT DETECTOR
# =============================================================================

class EventDetector:
    """Track-based event detector for skydiving videos.

    Detects exit and canopy events by monitoring track stability.  A track is
    considered stable once it has been observed for at least ``min_track_age``
    frames.  The first stable Skydiver track triggers the exit event and the
    first stable Canopy track triggers the canopy event.

    Example:
        detector = EventDetector(min_track_age=3)

        for frame_id, frame in enumerate(video):
            results = model.track(frame, ...)
            detections = FrameDetections.from_yolo_results(frame_id, results[0])

            if detections:
                events = detector.process_frame(detections)
                # events contains newly confirmed events for this frame

        exit_event = detector.get_exit_event()
        canopy_event = detector.get_canopy_event()
    """

    def __init__(
        self,
        min_track_age: int = 3,
        exit_class_id: int = DetectionClass.SKYDIVER,
        canopy_class_id: int = DetectionClass.CANOPY,
    ) -> None:
        """Initialise the detector.

        Args:
            min_track_age: Minimum number of frames a track must span before
                the corresponding event is considered confirmed.
            exit_class_id: Class ID used to detect the exit event.
                Defaults to ``DetectionClass.SKYDIVER``.
            canopy_class_id: Class ID used to detect the canopy event.
                Defaults to ``DetectionClass.CANOPY``.
        """
        self.min_track_age = min_track_age
        self.exit_class_id = exit_class_id
        self.canopy_class_id = canopy_class_id

        self._track_history: dict[int, TrackInfo] = {}
        self._exit_event: Optional[DetectedEvent] = None
        self._canopy_event: Optional[DetectedEvent] = None

        self._first_exit_detection_frame: Optional[int] = None
        self._first_canopy_detection_frame: Optional[int] = None

    def reset(self) -> None:
        """Reset the detector state for processing a new video."""
        self._track_history.clear()
        self._exit_event = None
        self._canopy_event = None
        self._first_exit_detection_frame = None
        self._first_canopy_detection_frame = None

    def process_frame(self, detections: FrameDetections) -> list[DetectedEvent]:
        """Process all detections from a single frame.

        Updates the internal track history and, if any track crosses the
        stability threshold for the first time, appends the corresponding
        event to the returned list.

        Args:
            detections: Detections observed in the current frame.

        Returns:
            A (possibly empty) list of events newly confirmed in this frame.
        """
        new_events: list[DetectedEvent] = []
        frame_id = detections.frame_id

        for box, track_id, conf, class_id in detections:
            if track_id not in self._track_history:
                self._track_history[track_id] = TrackInfo(
                    track_id=track_id,
                    class_id=class_id,
                    first_seen_frame=frame_id,
                    last_seen_frame=frame_id,
                    confidence_sum=conf,
                )
            else:
                self._track_history[track_id].update(frame_id, conf)

            track_info = self._track_history[track_id]

            # Exit event check
            if class_id == self.exit_class_id:
                if self._first_exit_detection_frame is None:
                    self._first_exit_detection_frame = frame_id

                if self._exit_event is None and track_info.age >= self.min_track_age:
                    self._exit_event = DetectedEvent(
                        event_type="exit",
                        frame=track_info.first_seen_frame,
                        confirmed_frame=frame_id,
                        track_id=track_id,
                        confidence=conf,
                        avg_confidence=track_info.avg_confidence,
                    )
                    new_events.append(self._exit_event)

            # Canopy event check
            if class_id == self.canopy_class_id:
                if self._first_canopy_detection_frame is None:
                    self._first_canopy_detection_frame = frame_id

                if self._canopy_event is None and track_info.age >= self.min_track_age:
                    self._canopy_event = DetectedEvent(
                        event_type="canopy",
                        frame=track_info.first_seen_frame,
                        confirmed_frame=frame_id,
                        track_id=track_id,
                        confidence=conf,
                        avg_confidence=track_info.avg_confidence,
                    )
                    new_events.append(self._canopy_event)

        return new_events

    def get_exit_event(self) -> Optional[DetectedEvent]:
        """Return the confirmed exit event, or ``None`` if not yet detected."""
        return self._exit_event

    def get_canopy_event(self) -> Optional[DetectedEvent]:
        """Return the confirmed canopy event, or ``None`` if not yet detected."""
        return self._canopy_event

    def get_all_events(self) -> dict[str, Optional[DetectedEvent]]:
        """Return all events keyed by event type.

        Returns:
            Dictionary with keys ``'exit'`` and ``'canopy'``, each mapping to
            the corresponding ``DetectedEvent`` or ``None``.
        """
        return {
            "exit": self._exit_event,
            "canopy": self._canopy_event,
        }

    def get_track_history(self) -> dict[int, TrackInfo]:
        """Return a copy of the complete track history.

        Returns:
            Shallow copy of the internal track-history dictionary, keyed by
            track ID.
        """
        return self._track_history.copy()

    def get_diagnostics(self) -> dict:
        """Return diagnostic information about the current detector state.

        Useful for understanding why an event was or was not detected, and for
        measuring the delay between first observation and confirmation.

        Returns:
            Dictionary containing detector configuration, total track count,
            per-event status information, and a per-class track breakdown.
        """
        return {
            "min_track_age": self.min_track_age,
            "total_tracks": len(self._track_history),
            "exit": {
                "detected": self._exit_event is not None,
                "first_detection_frame": self._first_exit_detection_frame,
                "confirmed_frame": self._exit_event.confirmed_frame if self._exit_event else None,
                "event_frame": self._exit_event.frame if self._exit_event else None,
                "delay_frames": (
                    self._exit_event.confirmed_frame - self._exit_event.frame
                    if self._exit_event else None
                ),
            },
            "canopy": {
                "detected": self._canopy_event is not None,
                "first_detection_frame": self._first_canopy_detection_frame,
                "confirmed_frame": self._canopy_event.confirmed_frame if self._canopy_event else None,
                "event_frame": self._canopy_event.frame if self._canopy_event else None,
                "delay_frames": (
                    self._canopy_event.confirmed_frame - self._canopy_event.frame
                    if self._canopy_event else None
                ),
            },
            "tracks_by_class": self._count_tracks_by_class(),
        }

    def _count_tracks_by_class(self) -> dict[str, int]:
        """Count the number of distinct tracks observed per detection class.

        Returns:
            Dictionary mapping class name strings to track counts.
        """
        counts: dict[str, int] = {}
        for track_info in self._track_history.values():
            class_name = DETECTION_CLASS_NAMES.get(
                track_info.class_id, f"class_{track_info.class_id}"
            )
            counts[class_name] = counts.get(class_name, 0) + 1
        return counts


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_default_detector() -> EventDetector:
    """Create an ``EventDetector`` with default settings.

    Returns:
        An ``EventDetector`` configured with ``min_track_age=3`` and the
        standard ``DetectionClass`` identifiers for exit and canopy events.
    """
    return EventDetector(min_track_age=3)


def process_video_detections(
    all_detections: list[FrameDetections],
    min_track_age: int = 3,
) -> tuple[Optional[DetectedEvent], Optional[DetectedEvent], dict]:
    """Process all frame detections for a complete video in one call.

    Convenience wrapper around ``EventDetector`` for batch processing.

    Args:
        all_detections: Ordered list of ``FrameDetections`` objects, one per
            frame.  Entries may be ``None`` for frames with no tracked boxes.
        min_track_age: Minimum track age (in frames) required to confirm an
            event.

    Returns:
        A three-tuple of ``(exit_event, canopy_event, diagnostics)`` where
        each event is a ``DetectedEvent`` or ``None``, and ``diagnostics`` is
        the dictionary returned by ``EventDetector.get_diagnostics()``.
    """
    detector = EventDetector(min_track_age=min_track_age)

    for detections in all_detections:
        if detections is not None:
            detector.process_frame(detections)

    return (
        detector.get_exit_event(),
        detector.get_canopy_event(),
        detector.get_diagnostics(),
    )
