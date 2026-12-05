"""Motion and recording helpers shared by the workcell scenarios.

This module defines no scenarios. Its imports stay inside the functions because scenario
discovery imports every file under sim/ on machines without the simulator.
"""


def min_jerk(t: float) -> float:
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends; clamps t to [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    return t**3 * (10 - 15 * t + 6 * t**2)


def dls(jacobian, error, damping: float):
    """Damped-least-squares joint step that reduces ``error`` through ``jacobian``."""
    import numpy as np

    rows = jacobian.shape[0]
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(rows), error)


def quat_to_matrix(wxyz):
    """Rotation matrix of a unit quaternion in (w, x, y, z) order, as Isaac Sim returns poses."""
    import numpy as np

    w, x, y, z = (float(v) for v in wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_error(target, current):
    """Rotation vector (unit axis times angle, radians) that turns ``current`` into ``target``.

    Both are 3x3 world-frame rotation matrices, and so is the result's axis, which makes it the
    angular error to pair with the angular rows of a world-frame Jacobian.
    """
    import math

    import numpy as np

    r = target @ current.T
    angle = math.acos(min(max((float(np.trace(r)) - 1) / 2, -1.0), 1.0))
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])  # 2 sin(angle) axis
    if math.pi - angle < 1e-3:
        # Near a half turn the skew part vanishes. The symmetric part minus cos(angle) I is
        # (1 - cos(angle)) a a^T at any angle, so its largest column gives the axis exactly.
        sym = (r + r.T) / 2 - math.cos(angle) * np.eye(3)
        axis = sym[:, int(np.argmax(np.linalg.norm(sym, axis=0)))]
        axis = axis / np.linalg.norm(axis)
        return angle * (axis if axis @ skew >= 0 else -axis)
    if angle < 1e-6:
        return 0.5 * skew
    return angle / (2 * math.sin(angle)) * skew


def fit_frame(rgb, width: int, height: int):
    """Scale an RGB frame to fit ``width`` x ``height``, keeping its aspect ratio, centred on black."""
    import numpy as np

    h, w = rgb.shape[:2]
    if (w, h) == (width, height):
        return rgb
    scale = min(width / w, height / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    rows = np.minimum(((np.arange(new_h) + 0.5) * h / new_h).astype(int), h - 1)
    cols = np.minimum(((np.arange(new_w) + 0.5) * w / new_w).astype(int), w - 1)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = rgb[rows][:, cols]
    return canvas


class WebmVideo:
    """Encode RGB frames to VP8 WebM as they arrive.

    The pinned SDK (0.5.748) has no run.record_video and the engine image has no ffmpeg binary;
    OpenCV's bundled encoder writes VP8, which browsers and VS Code play.

    Someone watching the run's live stream resizes the viewport to their browser window, and
    OpenCV's writer silently drops every frame whose size differs from the first one. Frames
    are therefore fitted to the first frame's size; ``refitted`` counts how many needed it.
    """

    def __init__(self, path, fps: int) -> None:
        self.path, self.fps, self.writer, self.size = path, fps, None, None
        self.frames = self.refitted = 0

    def add(self, rgb) -> None:
        import cv2

        if self.writer is None:
            height, width = rgb.shape[:2]
            self.size = (width, height)
            fourcc = cv2.VideoWriter_fourcc(*"VP80")
            self.writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, self.size)
            if not self.writer.isOpened():
                raise RuntimeError("OpenCV could not open a VP8 WebM writer")
        elif rgb.shape[1::-1] != self.size:
            rgb = fit_frame(rgb, *self.size)
            self.refitted += 1
        self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self) -> int:
        """Finish the file and return how many frames decode back from it."""
        import cv2

        if self.writer is None:
            return 0
        self.writer.release()
        capture, decoded = cv2.VideoCapture(str(self.path)), 0
        while capture.read()[0]:
            decoded += 1
        capture.release()
        return decoded


class Telemetry:
    """Log a run's camera frames and measured signals to its Rerun telemetry (the run's .rrd).

    The run's recording is Rerun's default stream. On the pinned runtime (0.5.748) logged data
    carries only wall-clock ``log_time``, which plays a rendered run in slow motion, so callers
    put each step on a ``sim_time`` timeline with :meth:`at`. Frames go in as JPEGs, scaled to
    ``frame_width``: Rerun cannot play the VP8 WebM the recorder writes.
    """

    def __init__(self, joint_names, frame_width: int = 640, jpeg_quality: int = 85) -> None:
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr, self.frame_width, self.jpeg_quality, self.frames = rr, frame_width, jpeg_quality, 0
        rr.log("joints", rr.SeriesLines(names=list(joint_names)), static=True)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="/camera", name="Viewport"),
                    rrb.Vertical(
                        rrb.TimeSeriesView(origin="/joints", name="Joint angles (rad)"),
                        rrb.TimeSeriesView(origin="/tracking", name="Tracking"),
                        rrb.TextLogView(origin="/phase", name="Phase"),
                        row_shares=[2, 2, 1],
                    ),
                    column_shares=[3, 2],
                )
            )
        )

    def at(self, sim_seconds: float) -> None:
        """Stamp what is logged next with this simulated time."""
        self.rr.set_time("sim_time", duration=float(sim_seconds))

    def phase(self, name: str) -> None:
        self.rr.log("phase", self.rr.TextLog(name))

    def joints(self, values) -> None:
        self.rr.log("joints", self.rr.Scalars([float(v) for v in values]))

    def signal(self, name: str, value: float) -> None:
        self.rr.log(f"tracking/{name}", self.rr.Scalars([float(value)]))

    def frame(self, rgb) -> None:
        import cv2

        height, width = rgb.shape[:2]
        if width > self.frame_width:
            size = (self.frame_width, round(height * self.frame_width / width))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if ok:
            self.rr.log("camera", self.rr.EncodedImage(contents=jpeg.tobytes(), media_type="image/jpeg"))
            self.frames += 1


def rgb_frame(frame):
    """Viewport capture as contiguous uint8 RGB, or None when nothing was rendered."""
    import numpy as np

    if frame is None or np.asarray(frame).ndim != 3:
        return None
    rgb = np.ascontiguousarray(np.asarray(frame)[..., :3], dtype=np.uint8)
    return rgb if rgb.size and rgb.std() > 5 else None
