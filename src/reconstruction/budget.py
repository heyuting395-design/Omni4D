"""Monitor complete world deliveries and stop the agent at the declared limit.

Executed inside the reconstruction environment. Polling is an operational budget
for cooperative agents, not a security boundary against adversarial programs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def video_info(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate",
                             "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    if result.returncode:
        return None
    try:
        stream = json.loads(result.stdout)["streams"][0]
        from fractions import Fraction
        return (int(stream["width"]), int(stream["height"]), int(stream["nb_read_frames"]),
                Fraction(stream["avg_frame_rate"]))
    except (KeyError, ValueError, IndexError, ZeroDivisionError):
        return None


def generation(world):
    try:
        if not (world / "render.mp4").is_file():
            return None
        return tuple((str(p.relative_to(world)), p.stat().st_ino, p.stat().st_size,
                      p.stat().st_mtime_ns) for p in sorted(world.rglob("*")) if p.is_file())
    except OSError:
        return None


def emit(path, event, **values):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "timestamp": time.time(), **values}) + "\n")


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def validate_delivery(world, expected):
    from checker.check import check_world
    from checker.solution import check_links, check_solution

    solution = world.parent / "solution"
    errors = check_links(world) + check_links(solution) + check_solution(solution)
    if errors:
        return errors
    if video_info(world / "render.mp4") != expected:
        return ["Rendered dimensions, frame count or frame rate differ from the reference"]
    return check_world(world)


def monitor(command, world, reference, report, limit, timeout):

    expected = video_info(reference)
    if expected is None:
        raise ValueError("Cannot probe the reference video")
    report.parent.mkdir(parents=True, exist_ok=True)
    emit(report, "started", limit=limit)
    started = time.monotonic()
    child = subprocess.Popen(command, start_new_session=True)
    last_state, checked, last_video = None, None, None
    stable_at, completed = started, 0
    try:
        while True:
            ended = child.poll() is not None
            now = time.monotonic()
            state = generation(world)
            if state != last_state:
                last_state, stable_at = state, now
            if state and state != checked and (ended or now - stable_at >= 0.5):
                video = next(item for item in state if item[0] == "render.mp4")
                if video != last_video:
                    paused = False
                    try:
                        if not ended:
                            os.killpg(child.pid, signal.SIGSTOP)
                            paused = True
                        good = not validate_delivery(world, expected)
                        if good and state == generation(world):
                            last_video = video
                            completed += 1
                            emit(report, "completed", completed=completed)
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        pass
                    finally:
                        if paused:
                            try:
                                os.killpg(child.pid, signal.SIGCONT)
                            except ProcessLookupError:
                                pass
                checked = state
            if completed >= limit:
                stop(child)
                emit(report, "finished", reason="completion_limit", completed=completed)
                return 0
            if ended:
                if child.returncode == 0:
                    errors = validate_delivery(world, expected)
                    if errors:
                        emit(report, "finished", reason="invalid_delivery", errors=errors,
                             completed=completed)
                        return 1
                emit(report, "finished", reason="agent_exit", completed=completed,
                     returncode=child.returncode)
                return child.returncode
            if now - started >= timeout:
                stop(child)
                emit(report, "finished", reason="timeout", completed=completed)
                return 124
            time.sleep(0.2)
    finally:
        # Agent children must not outlive the candidate, including on Ctrl-C.
        stop(child)


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.limit < 1 or args.timeout < 1 or not command:
        parser.error("Positive limits and a command are required")
    return monitor(command, args.world, args.reference, args.report, args.limit, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
