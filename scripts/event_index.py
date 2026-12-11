"""Build and query an event index for one Stage 3 crop run."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .region_analysis import analyze_region, validate_region
else:
    from region_analysis import analyze_region, validate_region


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_target(directory, object_id, frame_boxes, fps, crop_fps):
    frames = sorted({
        int(path.stem)
        for path in directory.iterdir()
        if path.suffix.lower() in {".jpg", ".png"} and path.stem.isdecimal()
    })
    if not frames:
        raise ValueError("No numbered crop frames found.")
    timeline = read_json(directory / "analysis.json")["timeline"]
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("The timeline is empty or malformed.")

    indexed_frames = defaultdict(dict)
    behavior_segments = []
    unknown_frames = set()
    known_frames = set()
    previous_end = 0
    duration = len(frames) / crop_fps
    for position, segment in enumerate(timeline):
        start, end = segment["start"], segment["end"]
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in (start, end)):
            raise ValueError(f"Segment {position + 1} must use finite timestamps.")
        if not 0 <= start < end <= duration + 1 / crop_fps or start < previous_end:
            raise ValueError(f"Segment {position + 1} overlaps another segment or falls outside the clip.")
        previous_end = end
        tags = segment.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError(f"Segment {position + 1} has invalid tags.")
        tags = {tag.strip() for tag in tags if tag.strip()}
        source = dict(segment_index=position, start=start, end=end,
                      activity=segment.get("activity", ""))
        current_segment = None
        status = "unknown" if "unknown" in tags or not (tags or source["activity"]) else "matched"
        # Frame timestamps use the crop encoder's integer frame rate.
        for index in range(math.ceil(start * crop_fps - 1e-9),
                           min(len(frames), math.ceil(end * crop_fps - 1e-9))):
            frame = frames[index]
            if object_id not in frame_boxes.get(str(frame), {}):
                continue
            if current_segment is None or current_segment["end_frame"] != frame:
                current_segment = dict(source, tags=sorted(tags), status=status, start_frame=frame)
                behavior_segments.append(current_segment)
            current_segment["end_frame"] = frame + 1
            if "unknown" in tags or not tags:
                unknown_frames.add(frame)
                continue
            known_frames.add(frame)
            for tag in tags:
                indexed_frames[tag][frame] = source

    events = []
    for tag, sources in sorted(indexed_frames.items()):
        event = None
        for frame, source in sorted(sources.items()):
            if event is None or frame != event["end_frame"]:
                event = {"object_id": int(object_id), "tag": tag, "start_frame": frame,
                         "start_sec": frame / fps, "sources": []}
                events.append(event)
            event["end_frame"] = frame + 1
            event["end_sec"] = (frame + 1) / fps
            event["frame_count"] = frame + 1 - event["start_frame"]
            if not event["sources"] or event["sources"][-1] != source:
                event["sources"].append(source)
    coverage = {
        "status": "partial" if len(known_frames) < len(frames) else "analyzed",
        "crop_frames": len(frames), "known_frames": len(known_frames),
        "unknown_frames": len(unknown_frames),
        "unmapped_frames": len(frames) - len(known_frames) - len(unknown_frames),
        "tracking_gap_frames": frames[-1] - frames[0] + 1 - len(frames),
    }

    return events, coverage, behavior_segments


def build_index(run_dir, metadata=None, fps=None):
    run_dir = Path(run_dir).resolve()
    if metadata is None:
        metadata = read_json(run_dir / "metadata.json")
    if fps is None:
        fps = metadata["video_info"]["fps"]
    crop_fps = int(fps)
    if crop_fps < 1:
        raise ValueError("Invalid video frame rate.")
    frame_boxes = metadata["frame_bboxes"]
    targets = {}
    behavior_segments = {}
    events = []
    for object_id in sorted(metadata["object_frame_counts"], key=int):
        directory = run_dir / object_id
        if not (directory / "analysis.json").is_file():
            targets[object_id] = {"status": "missing", "reason": "Missing analysis.json"}
            continue
        try:
            target_events, targets[object_id], behavior_segments[object_id] = index_target(
                directory, object_id, frame_boxes, fps, crop_fps
            )
        except (ValueError, OSError, KeyError, TypeError) as error:
            targets[object_id] = {"status": "invalid", "reason": str(error)}
            continue
        for event in target_events:
            event.update(run_id=run_dir.name, source="behavior")
        events.extend(target_events)
    events.sort(key=lambda event: (event["start_frame"], event["object_id"], event["tag"]))
    config_path = index_path(run_dir.name).with_name("event_config.json")
    config = read_json(config_path) if config_path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError("event_config.json must contain a JSON object.")
    configured_tags = config.get("tags", [])
    if not isinstance(configured_tags, list) or any(
        not isinstance(tag, str) or not tag or tag != tag.strip() or tag == "unknown"
        for tag in configured_tags
    ):
        raise ValueError("The tags field in event_config.json must be an array of event tags.")
    discovered_tags = sorted({event["tag"] for event in events})
    event_tags = list(dict.fromkeys(configured_tags + discovered_tags))
    presets = config.get("presets", [])
    if not isinstance(presets, list) or any(
        not isinstance(preset, dict)
        or not isinstance(preset.get("tag"), str)
        or preset["tag"] not in event_tags
        or preset.get("mode") not in ("moments", "duration")
        or not isinstance(preset.get("label"), str)
        or not preset["label"].strip()
        for preset in presets
    ):
        raise ValueError("Presets in event_config.json must specify a known tag, query mode, and display label.")

    existing_queries = {(preset["tag"], preset["mode"]) for preset in presets}
    presets = presets + [
        {"tag": tag, "mode": "moments", "label": f"Show {tag} events"}
        for tag in discovered_tags
        if (tag, "moments") not in existing_queries
    ]

    index = {
        "run_id": run_dir.name, "fps": fps, "targets": targets, "events": events,
        "tags": event_tags, "presets": presets, "behavior_segments": behavior_segments,
    }

    path = region_path(run_dir.name)
    try:
        region = validate_region(read_json(path), metadata)
    except FileNotFoundError:
        return index
    except (OSError, ValueError) as error:
        return dict(index, region_error=str(error))
    return with_region(index, metadata, region)


def region_behavior(index, event):
    """Partition the region event's observed frames by original timeline segment."""
    target = str(event["object_id"])
    segments = index.get("behavior_segments", {}).get(target, [])
    coverage = index["targets"].get(target, {}).get("status", "missing")
    gap_status = coverage if coverage in {"missing", "invalid"} else "uncovered"
    start = event["start_frame"]
    # A crossing is a point event. Look up the behavior on that one frame.
    end = max(start + 1, event["end_frame"])
    fps = index["fps"]

    def span(first, stop, fields):
        return dict(fields, start_frame=first, end_frame=stop, start_sec=first / fps,
                    end_sec=stop / fps, frame_count=stop - first, duration_sec=(stop - first) / fps)

    position = bisect_right(segments, start, key=lambda segment: segment["end_frame"])
    cursor = start
    while position < len(segments) and cursor < end:
        segment = segments[position]
        if segment["start_frame"] >= end:
            break
        if cursor < segment["start_frame"]:
            yield span(cursor, segment["start_frame"], {"status": gap_status})
        stop = min(end, segment["end_frame"])
        yield span(max(cursor, segment["start_frame"]), stop, segment)
        cursor = stop
        position += 1
    if cursor < end:
        yield span(cursor, end, {"status": gap_status})


def with_region(index, metadata, region):
    events = [event for event in index["events"] if event.get("source") != "region"]
    result = dict(index, events=events)
    result.pop("region_error", None)
    if region is None:
        result.pop("region", None)
        result.pop("region_targets", None)
        return result

    region_events, summaries = analyze_region(metadata, region, index["fps"])
    for event in region_events:
        event["run_id"] = index["run_id"]
        behavior = list(region_behavior(index, event))
        if event["tag"] == "dwell":
            event["behavior_segments"] = behavior
        else:
            event["behavior"] = behavior[0]
    events.extend(region_events)
    events.sort(key=lambda event: (event["start_frame"], event["object_id"],
                                  event["source"], event["tag"]))
    result.update(region=region, region_targets=summaries)
    return result


def write_index(index, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(index, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def query_events(index, tag, object_id=None, mode="moments", source="behavior"):
    tags = {"enter", "exit"} if source == "region" and tag == "crossings" else {tag}
    events = [event for event in index["events"]
              if event.get("source", "behavior") == source and event["tag"] in tags
              and (object_id is None or event["object_id"] == object_id)]
    if mode == "moments":
        return events

    by_target = defaultdict(list)
    for event in events:
        by_target[event["object_id"]].append(event)
    if mode == "count":
        rows = []
        for target, coverage in index["targets"].items():
            target_id = int(target)
            if coverage.get("known_frames", 0) > 0 and (object_id is None or target_id == object_id):
                target_events = by_target.get(target_id, [])
                rows.append({"object_id": target_id, "event_count": len(target_events),
                             "events": target_events})
        metric = "event_count"
    else:
        rows = []
        for target, target_events in by_target.items():
            frame_count = sum(event["frame_count"] for event in target_events)
            rows.append({"object_id": target, "frame_count": frame_count,
                         "duration_sec": frame_count / index["fps"], "events": target_events})
        metric = "frame_count"
    rows.sort(key=lambda row: (-row[metric], row["object_id"]))
    previous_count = None
    for position, row in enumerate(rows, 1):
        if row[metric] != previous_count:
            rank = position
        row["rank"] = rank
        previous_count = row[metric]
    return rows


def index_path(run_id):
    return Path(__file__).resolve().parents[1] / "output" / "4_events" / run_id / "events.json"


def region_path(run_id):
    return index_path(run_id).with_name("region.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    index = build_index(args.run_dir)
    path = index_path(index["run_id"])
    write_index(index, path)
    print(path)


if __name__ == "__main__":
    main()
