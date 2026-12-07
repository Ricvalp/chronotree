#!/usr/bin/env python3
"""Read a completed parallel evaluation to profile packet routing and replay shorter command caps."""

import argparse
from collections import Counter
import json
from pathlib import Path


TIMERS = ("utility_index_seconds", "utility_proposal_seconds", "utility_scoring_seconds",
          "utility_total_selection_seconds")


def inspect(directory, caps, wall_minutes):
    index = json.loads((directory / "episode_index.json").read_text())
    counts = Counter()
    # Keep one episode in memory. Report paired timers on the same decisions.
    groups = {name: Counter() for name in ("all", "<4k", "4k–<16k", "16k+")}
    outcomes = []
    durations = []
    for row in index["episodes"]:
        episode = json.loads((directory / row["path"]).read_text())
        status = episode["status"]
        counts[status] += 1
        if status == "timeout":
            if episode.get("error") == "Episode exceeded declared wall-clock timeout":
                counts["watchdog"] += 1
            elif episode.get("terminal_status") == "timeout":
                counts["sim_truncated"] += 1
        if status in ("success", "fail", "timeout"):
            outcomes.append((status, episode["primitive_commands"]))
            if episode.get("runtime_seconds") is not None:
                durations.append((status, episode["runtime_seconds"]))
        for decision in episode.get("decisions", []):
            counts["replans"] += 1
            if not all(key in decision for key in TIMERS):
                continue
            leaves = decision["archive_fine_leaves"]
            bucket = "<4k" if leaves < 4000 else "4k–<16k" if leaves < 16000 else "16k+"
            for group in (groups["all"], groups[bucket]):
                group["n"] += 1
                for key in TIMERS:
                    group[key] += decision[key]
    print(f"\n{directory}")
    print(f"Episodes {len(index['episodes'])}/{len(index['planned'])}, successes {counts['success']}, "
          f"timeouts {counts['timeout']} (wall watchdog {counts['watchdog']}, "
          f"simulator truncations {counts['sim_truncated']}, "
          f"other {counts['timeout'] - counts['watchdog'] - counts['sim_truncated']})")
    print(f"Matched selection timers on {groups['all']['n']}/{counts['replans']} replans, mean ms/replan")
    print(f"{'History leaves':15} {'Replans':>8} {'Index':>9} {'Proposals':>10} {'Scoring':>9} {'Total':>9}")
    for name, group in groups.items():
        if group["n"]:
            means = [1000 * group[key] / group["n"] for key in TIMERS]
            print(f"{name:15} {group['n']:8d} {means[0]:9.1f} {means[1]:10.1f} {means[2]:9.1f} {means[3]:9.1f}")
    commands = sum(n for _, n in outcomes)
    if commands:
        print(f"Recorded success/fail/timeout trajectories only ({commands:,} native commands)")
        for cap in caps:
            lost = sum(status == "success" and n > cap for status, n in outcomes)
            saved = sum(max(0, n - cap) for _, n in outcomes)
            print(f"Cap {cap:4d}: {lost}/{counts['success']} observed successes cut off, "
                  f"{100 * saved / commands:.2f}% fewer native commands")
    for minutes in wall_minutes:
        late = [status for status, seconds in durations if seconds > 60 * minutes]
        print(f"Recorded durations above {minutes} wall minutes: {len(late)}/{len(durations)} episodes, "
              f"including {late.count('success')} successes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="+", type=Path, help="Phase directories containing episode_index.json")
    parser.add_argument("--caps", type=int, nargs="+", default=[1000, 1200], help="Candidate native-command limits")
    parser.add_argument("--wall-minutes", type=int, nargs="+", default=[15, 20, 25], help="Candidate wall-clock limits")
    args = parser.parse_args()
    if any(n <= 0 for n in [*args.caps, *args.wall_minutes]):
        parser.error("limits must be positive integers")
    for phase in args.phases:
        if not (phase / "episode_index.json").is_file():
            parser.error(f"Missing episode_index.json under {phase}; pass a completed evaluation phase")
        inspect(phase, args.caps, args.wall_minutes)
