"""Derive rectangular region entry, exit and dwell events from original-frame boxes."""


def validate_region(payload, metadata):
    info = metadata.get("video_info", {})
    width, height = info.get("width"), info.get("height")
    if not width or not height:
        raise ValueError("Original video dimensions are unavailable.")
    if not isinstance(payload, dict):
        raise ValueError("Expected a rectangle with left, top, right and bottom edges.")
    if payload.get("width", width) != width or payload.get("height", height) != height:
        raise ValueError("Saved region dimensions differ from the current video.")

    edges = ("left", "top", "right", "bottom")
    if not any(edge in payload for edge in edges) and "radius" in payload:
        # Restore a previous circle as its bounding rectangle, clipped to the frame.
        x, y, radius = (payload.get(key) for key in ("x", "y", "radius"))
        if any(type(value) not in (int, float) for value in (x, y, radius)) or not (
            0 <= x < width and 0 <= y < height and 1 <= radius <= (width**2 + height**2)**0.5
        ):
            raise ValueError("Invalid saved circle.")
        left, top = max(0, x - radius), max(0, y - radius)
        right, bottom = min(width, x + radius), min(height, y + radius)
    else:
        left, top, right, bottom = (payload.get(edge) for edge in edges)
    if any(type(value) not in (int, float) for value in (left, top, right, bottom)) or not (
        0 <= left <= right - 1 and right <= width and 0 <= top <= bottom - 1 and bottom <= height
    ):
        raise ValueError("Draw a rectangle at least one pixel wide and high within the video.")
    return dict(left=left, top=top, right=right, bottom=bottom, width=width, height=height)


def analyze_region(metadata, region, fps):
    """Return event records with half-open dwell ranges and per-target coverage."""
    tracks = {target: [] for target in metadata.get("object_frame_counts", {})}
    last_frame = metadata["video_info"].get("total_frames", 0) - 1
    for frame_key, boxes in metadata["frame_bboxes"].items():
        frame = int(frame_key)
        last_frame = max(last_frame, frame)
        for target, (left, _, right, bottom) in boxes.items():
            inside = (region["left"] <= (left + right) / 2 <= region["right"]
                      and region["top"] <= bottom <= region["bottom"])
            tracks.setdefault(target, []).append((frame, inside))

    events = []
    summaries = {}
    for target, track in tracks.items():
        counts = {"enter_count": 0, "exit_count": 0, "frame_count": 0,
                  "observed_frames": len(track), "unknown_frames": last_frame + 1 - len(track)}
        summaries[target] = counts

        def add_event(tag, start, end, **details):
            events.append(dict(object_id=int(target), tag=tag, source="region", region_id="rectangle",
                               start_frame=start, end_frame=end, start_sec=start / fps,
                               end_sec=end / fps, frame_count=end - start, sources=[], **details))

        previous_frame = None
        previous_inside = False
        start = None
        for frame, inside in sorted(track):
            adjacent = previous_frame is not None and frame == previous_frame + 1
            if start is not None and (not adjacent or not inside):
                end = previous_frame + 1
                add_event("dwell", start, end, start_reason=start_reason,
                          end_reason="exit" if adjacent else "tracking_gap")
                counts["frame_count"] += end - start
                start = None
            if adjacent and previous_inside != inside:
                tag = "enter" if inside else "exit"
                add_event(tag, frame, frame)
                counts[tag + "_count"] += 1
            if inside and start is None:
                start = frame
                if adjacent:
                    start_reason = "enter"
                else:
                    start_reason = "observation_start" if previous_frame is None else "tracking_resumed"
            previous_frame, previous_inside = frame, inside
        if start is not None:
            end = previous_frame + 1
            add_event("dwell", start, end, start_reason=start_reason,
                      end_reason="observation_end" if previous_frame == last_frame else "tracking_gap")
            counts["frame_count"] += end - start

    return events, summaries
