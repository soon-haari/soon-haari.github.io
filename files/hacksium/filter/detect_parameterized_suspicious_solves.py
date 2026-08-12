#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = "top50_solve_logs.json"
DEFAULT_A_MINUTES = 10.0
DEFAULT_B_MINUTES = 2.0
DEFAULT_C_MINUTES = 4.0
KST = timezone(timedelta(hours=9))
SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class WhitelistWindow:
    name: str
    start: datetime
    end: datetime

    def contains(self, solves: Iterable["Solve"]) -> bool:
        timestamps = [solve.timestamp for solve in solves]
        return (
            bool(timestamps)
            and self.start <= min(timestamps)
            and max(timestamps) <= self.end
        )


WHITELIST_WINDOWS = (
    WhitelistWindow(
        name="Challenge access recovery notice",
        start=datetime(2026, 8, 8, 11, 24, tzinfo=KST),
        end=datetime(2026, 8, 8, 11, 38, 59, 999999, tzinfo=KST),
    ),
    WhitelistWindow(
        name="Challenge response-delay notice",
        start=datetime(2026, 8, 8, 13, 31, tzinfo=KST),
        end=datetime(2026, 8, 8, 13, 41, 59, 999999, tzinfo=KST),
    ),
    WhitelistWindow(
        name="Dynamic Container fix and automatic rejudging",
        start=datetime(2026, 8, 8, 14, 23, tzinfo=KST),
        end=datetime(2026, 8, 8, 14, 41, 59, 999999, tzinfo=KST),
    ),
)


@dataclass(frozen=True)
class Solve:
    challenge_name: str
    timestamp: datetime


@dataclass(frozen=True)
class Pair:
    first: Solve
    second: Solve
    elapsed: timedelta
    whitelist_name: str | None


@dataclass(frozen=True)
class Triple:
    first: Solve
    second: Solve
    third: Solve
    elapsed: timedelta
    whitelist_name: str | None


@dataclass(frozen=True)
class MemberAnalysis:
    solver_hash: str
    reasons: tuple[str, ...]
    first_evidence_time: datetime
    whitelisted_only: bool
    whitelist_names: tuple[str, ...]


def resolve_local_input(filename: str) -> Path:
    candidate = (BASE_DIR / filename).resolve()
    try:
        candidate.relative_to(BASE_DIR)
    except ValueError as error:
        raise ValueError("The input file must be inside the ./filter directory.") from error
    return candidate


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("solved_at_kst must include timezone information.")
    return parsed.astimezone(KST)


def load_teams(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("The top-level JSON value must be an array of teams.")
    return data


def format_timestamp(timestamp: datetime) -> str:
    return timestamp.strftime("%H:%M:%S")


def format_duration(duration: timedelta) -> str:
    total_seconds = int(duration.total_seconds())
    if total_seconds < 60:
        unit = "second" if total_seconds == 1 else "seconds"
        return f"{total_seconds} {unit}"
    minutes = total_seconds // 60
    seconds = total_seconds - minutes * 60
    minute_unit = "minute" if minutes == 1 else "minutes"
    second_unit = "second" if seconds == 1 else "seconds"
    return f"{minutes} {minute_unit} {seconds} {second_unit}"


def positive_minutes(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("The minute value must be numeric.") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("The minute value must be greater than zero.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate three member-level solve-speed criteria using logical OR."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=DEFAULT_INPUT,
        help=f"input JSON filename inside ./filter (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--a",
        "--two-solves-minutes",
        dest="a_minutes",
        type=positive_minutes,
        default=DEFAULT_A_MINUTES,
        help=(
            "maximum span in minutes for three consecutive logs "
            f"(default: {DEFAULT_A_MINUTES:g})"
        ),
    )
    parser.add_argument(
        "--b",
        "--one-solve-minutes",
        dest="b_minutes",
        type=positive_minutes,
        default=DEFAULT_B_MINUTES,
        help=(
            "maximum span in minutes for two consecutive logs "
            f"(default: {DEFAULT_B_MINUTES:g})"
        ),
    )
    parser.add_argument(
        "--c",
        "--repeated-solve-minutes",
        dest="c_minutes",
        type=positive_minutes,
        default=DEFAULT_C_MINUTES,
        help=(
            "maximum interval in minutes for the repeated-fast-solve criterion "
            f"(default: {DEFAULT_C_MINUTES:g})"
        ),
    )
    parser.add_argument(
        "--show-whitelisted",
        action="store_true",
        help="also display members excluded solely by the whitelist",
    )
    return parser.parse_args()


def format_minutes(value: float) -> str:
    return f"{value:g}"


def matching_whitelist(solves: tuple[Solve, ...]) -> str | None:
    for window in WHITELIST_WINDOWS:
        if window.contains(solves):
            return window.name
    return None


def load_member_solves(team: dict[str, Any]) -> dict[str, list[Solve]]:
    solves_by_member: dict[str, list[Solve]] = {}

    for raw_solve in team.get("solves", []):
        solver_hash = raw_solve.get("solver_name")
        if not isinstance(solver_hash, str) or not SHA256_HEX.fullmatch(solver_hash):
            raise ValueError(
                f"The rank {team.get('rank', '?')} team contains a solver_name "
                "that is not masked as a SHA-256 digest."
            )
        solves_by_member.setdefault(solver_hash, []).append(
            Solve(
                challenge_name=raw_solve["challenge_name"],
                timestamp=parse_timestamp(raw_solve["solved_at_kst"]),
            )
        )

    for solves in solves_by_member.values():
        solves.sort(key=lambda solve: solve.timestamp)
    return solves_by_member


def build_pairs(solves: list[Solve]) -> list[Pair]:
    pairs: list[Pair] = []
    for first, second in zip(solves, solves[1:]):
        sequence = (first, second)
        pairs.append(
            Pair(
                first=first,
                second=second,
                elapsed=second.timestamp - first.timestamp,
                whitelist_name=matching_whitelist(sequence),
            )
        )
    return pairs


def build_triples(solves: list[Solve]) -> list[Triple]:
    triples: list[Triple] = []
    for first, second, third in zip(solves, solves[1:], solves[2:]):
        sequence = (first, second, third)
        triples.append(
            Triple(
                first=first,
                second=second,
                third=third,
                elapsed=third.timestamp - first.timestamp,
                whitelist_name=matching_whitelist(sequence),
            )
        )
    return triples


def format_solve(solve: Solve) -> str:
    return f"{solve.challenge_name}({format_timestamp(solve.timestamp)})"


def triple_reason(triple: Triple, a_minutes: float) -> str:
    return (
        f"Criterion 1: {format_solve(triple.first)} → "
        f"{format_solve(triple.second)} → {format_solve(triple.third)}, "
        f"total span {format_duration(triple.elapsed)} "
        f"(threshold: no more than {format_minutes(a_minutes)} minutes)"
    )


def pair_reason(pair: Pair, b_minutes: float) -> str:
    return (
        f"Criterion 2: {format_solve(pair.first)} → {format_solve(pair.second)}, "
        f"interval {format_duration(pair.elapsed)} "
        f"(threshold: no more than {format_minutes(b_minutes)} minutes)"
    )


def repeated_pairs_reason(pairs: list[Pair], c_minutes: float) -> str:
    examples = "; ".join(
        f"{format_solve(pair.first)} → {format_solve(pair.second)} "
        f"[{format_duration(pair.elapsed)}]"
        for pair in pairs[:2]
    )
    return (
        f"Criterion 3: {len(pairs)} solve intervals were no more than "
        f"{format_minutes(c_minutes)} minutes each (non-adjacent intervals "
        f"are allowed). Examples: {examples}"
    )


def analyze_member(
    solver_hash: str,
    solves: list[Solve],
    a_minutes: float,
    b_minutes: float,
    c_minutes: float,
) -> MemberAnalysis | None:
    a_limit = timedelta(minutes=a_minutes)
    b_limit = timedelta(minutes=b_minutes)
    c_limit = timedelta(minutes=c_minutes)
    pairs = build_pairs(solves)
    triples = build_triples(solves)

    raw_a = [triple for triple in triples if triple.elapsed <= a_limit]
    raw_b = [pair for pair in pairs if pair.elapsed <= b_limit]
    raw_c = [pair for pair in pairs if pair.elapsed <= c_limit]

    eligible_a = [triple for triple in raw_a if triple.whitelist_name is None]
    eligible_b = [pair for pair in raw_b if pair.whitelist_name is None]
    eligible_c = [pair for pair in raw_c if pair.whitelist_name is None]

    reasons: list[str] = []
    evidence_times: list[datetime] = []

    if eligible_a:
        strongest_a = min(eligible_a, key=lambda triple: triple.elapsed)
        reasons.append(triple_reason(strongest_a, a_minutes))
        evidence_times.append(strongest_a.first.timestamp)

    if eligible_b:
        strongest_b = min(eligible_b, key=lambda pair: pair.elapsed)
        reasons.append(pair_reason(strongest_b, b_minutes))
        evidence_times.append(strongest_b.first.timestamp)

    if len(eligible_c) >= 2:
        chronological_c = sorted(eligible_c, key=lambda pair: pair.first.timestamp)
        reasons.append(repeated_pairs_reason(chronological_c, c_minutes))
        evidence_times.append(chronological_c[0].first.timestamp)

    raw_rule_match = bool(raw_a or raw_b or len(raw_c) >= 2)
    if not reasons and not raw_rule_match:
        return None

    all_raw = [*raw_a, *raw_b, *raw_c]
    whitelist_names = tuple(
        sorted(
            {
                item.whitelist_name
                for item in all_raw
                if item.whitelist_name is not None
            }
        )
    )

    if reasons:
        first_evidence_time = min(evidence_times)
        return MemberAnalysis(
            solver_hash=solver_hash,
            reasons=tuple(reasons),
            first_evidence_time=first_evidence_time,
            whitelisted_only=False,
            whitelist_names=whitelist_names,
        )

    first_raw_time = min(
        item.first.timestamp
        for item in all_raw
    )
    return MemberAnalysis(
        solver_hash=solver_hash,
        reasons=(),
        first_evidence_time=first_raw_time,
        whitelisted_only=True,
        whitelist_names=whitelist_names,
    )


def analyze_team(
    team: dict[str, Any],
    a_minutes: float,
    b_minutes: float,
    c_minutes: float,
) -> list[MemberAnalysis]:
    results: list[MemberAnalysis] = []
    for solver_hash, solves in load_member_solves(team).items():
        result = analyze_member(
            solver_hash=solver_hash,
            solves=solves,
            a_minutes=a_minutes,
            b_minutes=b_minutes,
            c_minutes=c_minutes,
        )
        if result is not None:
            results.append(result)
    return sorted(results, key=lambda result: result.first_evidence_time)


def main() -> None:
    args = parse_args()
    input_path = resolve_local_input(args.input)
    teams = load_teams(input_path)

    suspicious_team_count = 0
    entries: list[tuple[list[MemberAnalysis], list[MemberAnalysis]]] = []

    for team in teams:
        analyses = analyze_team(
            team=team,
            a_minutes=args.a_minutes,
            b_minutes=args.b_minutes,
            c_minutes=args.c_minutes,
        )
        suspicious = [result for result in analyses if not result.whitelisted_only]
        whitelisted = [result for result in analyses if result.whitelisted_only]

        if suspicious:
            suspicious_team_count += 1
        entries.append((suspicious, whitelisted))

    print(
        f"{suspicious_team_count} of {len(teams)} teams were flagged as suspicious."
    )
    print(
        "These logs were analyzed against the top 50 teams as of 17:12 "
        "(48 minutes before the contest ended)."
    )
    print(
        "Detection criteria (OR): "
        f"A={format_minutes(args.a_minutes)} minutes, "
        f"B={format_minutes(args.b_minutes)} minutes, "
        f"C={format_minutes(args.c_minutes)} minutes at least twice"
    )
    print()

    for suspicious, whitelisted in entries:
        if suspicious:
            print("Suspicious team.")
            print(
                f"Reason: {len(suspicious)} member(s) met at least one "
                "of the OR criteria."
            )
            for result in suspicious:
                print(
                    f'  Member "{result.solver_hash}" is suspected of cheating.'
                )
                print(f"  Reason: {'; '.join(result.reasons)}")
            print()

        for result in whitelisted:
            if args.show_whitelisted:
                rules = ", ".join(result.whitelist_names)
                print(
                    f'[Whitelisted: {rules}] Member "{result.solver_hash}" '
                    "was excluded."
                )


if __name__ == "__main__":
    main()
