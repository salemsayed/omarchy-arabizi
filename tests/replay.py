#!/usr/bin/env python3
"""Measure first-choice messages and synchronous character key-downs on a private Fcitx bus."""

import argparse
import math
import shutil
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from compare import external, project, read_pairs, tests


def replay(stage, profile, rows, rounds):
    with tempfile.TemporaryDirectory(prefix="arabizi-replay-") as directory:
        lab = Path(directory)
        home = lab / "home"
        # Use only staged addon files and public dictionaries in the private profile.
        for rel in ("lib/fcitx5", "share/fcitx5"):
            shutil.copytree(stage / ".local" / rel, home / ".local" / rel)
        model = home / ".local/share/fcitx5/arabizi/egyptian-ctc"
        if profile == "light":
            if model.is_dir():
                shutil.rmtree(model)
        elif not (model / "arabizi-ctc").is_file():
            raise ValueError("Smart replay requires a staged Smart build")
        config = home / ".config/fcitx5"
        config.mkdir(parents=True)
        for filename in ("config", "profile"):
            shutil.copy2(tests / "fixtures" / filename, config / filename)
        shutil.copy2(project / "build/cmake/tests/probe", lab / "probe")
        env = dict(
            PATH="/usr/bin:/bin",
            HOME=str(home),
            LANG="C.UTF-8",
            XDG_RUNTIME_DIR=directory,
            USER="test",
            ARABIZI_LAB=directory,
            ARABIZI_COMPARE="1",
            ARABIZI_TIMING="1",
            FCITX_ADDON_DIRS=f"/usr/lib/fcitx5:{home}/.local/lib/fcitx5",
        )
        proc = subprocess.run(
            ["dbus-run-session", "--", "bash", tests / "session.sh"],
            cwd=project,
            env=env,
            text=True,
            input="".join(keys + "\n" for _, keys, _ in rows) * rounds,
            capture_output=True,
            timeout=180 * rounds,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1000:])
        hits = defaultdict(list)
        for (group, word, targets), line in zip(
            rows * rounds, proc.stdout.splitlines(), strict=True
        ):
            key, actual = line.split("\t")
            if key != word:
                raise ValueError(f"Replay order differs at {word}")
            hits[group].append(actual in targets.split("|"))
        delays = [int(s[3:]) for s in proc.stderr.splitlines() if s.startswith("us=")]
        if len(delays) != rounds * sum(len(word) for _, word, _ in rows):
            raise ValueError("Incomplete timings. Build the current probe before replaying.")
        for group, matches in hits.items():
            print(f"{profile} {group}: {sum(matches)}/{len(matches)} exact")
        print(
            f"{len(delays)} character key-downs in µs: mean {statistics.mean(delays):.1f}, "
            f"median {statistics.median(delays):.1f}, p95 {sorted(delays)[math.ceil(0.95 * len(delays)) - 1]}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", type=Path, default=project / "build/home", help="staged build/home"
    )
    parser.add_argument("--profile", choices=["light", "smart"], required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--public", action="store_true", help="replay the existing digit holdout")
    parser.add_argument("--kit", type=Path, help="also include the pinned public Egyptian sample")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.kit and not args.public:
        parser.error("--kit requires --public")
    if args.public:
        groups = {"heldout": read_pairs((tests / "fixtures/heldout.tsv").read_text())}
        if args.kit:
            groups["external"] = external(args.kit)
        rows = [(g, k, v) for g, pairs in groups.items() for k, v in pairs.items()]
    else:
        rows = [
            line.split("\t")
            for line in (tests / "fixtures/messages.tsv").read_text().splitlines()
            if line and not line.startswith("#")
        ]
    replay(args.stage, args.profile, rows, args.rounds)
