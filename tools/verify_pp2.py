#!/usr/bin/env python3
"""Validate real Flash-Next PP2 inference and optionally compare prefill schedules.

Requires the built g2fn_cli, its two full model packs and PLE metadata. Every
invocation enables the CLI's direct PCIe P2P verification. All commands, logits
and process output are saved in a fresh subdirectory of --output-dir.
"""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time


VOCAB_SIZE = 248_320
PREFILL_CHUNK = 64
PROMPT_TOKENS = re.compile(r"\bPrompt tokens:\s+(\d+)")
DUMP_ARGMAX = re.compile(r"Dumped\s+\d+\s+F32 logits.*\(argmax=(\d+)")
P2P_BYTES = re.compile(r"\[P2P VERIFY\] (\d+) bytes HBM0 -> HBM1, exact match")
PREFILL_STATS = re.compile(r"Prefill: \d+ tok in ([\d.]+) ms .*stage overlap=([\d.]+) ms")
SHORT_CASES = (
    (
        "capital",
        "Question: What is the capital city of France?\nAnswer:",
        re.compile(r"\bParis\b", re.IGNORECASE),
        True,
    ),
    (
        "arithmetic",
        "What is 2 + 2? Reply with the number only.",
        re.compile(r"\b(?:4|four)\b", re.IGNORECASE),
        False,
    ),
)
LONG_PROMPT = (
    "A weekday has office hours and a brief lunch break.\n" * 18
    + "Question: What is the capital city of France?\nAnswer:"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cli", required=True, type=Path, help="Path to built g2fn_cli.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--stage0", required=True, type=Path)
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--ple-meta", required=True, type=Path)
    parser.add_argument("--pci0", required=True, help="Stage 0 PCIe BDF, including domain.")
    parser.add_argument("--pci1", required=True, help="Stage 1 PCIe BDF, including domain.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Parent of a new run directory.")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds allowed per CLI run.")
    parser.add_argument("--max-ctx", type=int, default=512, help="CLI context capacity in tokens.")
    parser.add_argument(
        "--compare-prefill",
        action="store_true",
        help="Compare serial and overlapping schedules on a prompt of at least two chunks.",
    )
    parser.add_argument(
        "--prefill-atol",
        type=float,
        default=0.0,
        help="Maximum permitted absolute logit difference. Zero requires byte-identical F32 dumps.",
    )
    parser.add_argument(
        "--repeat-prefill",
        type=int,
        help="Number of serial/overlap pairs to compare against the first serial run (default: 1).",
    )
    parser.add_argument(
        "--prefill-prompt-file",
        type=Path,
        help="Read a UTF-8 prompt for prefill comparison instead of the built-in prompt.",
    )
    args = parser.parse_args()

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if not math.isfinite(args.prefill_atol) or args.prefill_atol < 0:
        parser.error("--prefill-atol must be finite and non-negative")
    if args.repeat_prefill is not None:
        if not args.compare_prefill:
            parser.error("--repeat-prefill requires --compare-prefill")
        if args.repeat_prefill < 1:
            parser.error("--repeat-prefill must be at least 1")
    else:
        args.repeat_prefill = 1
    args.prefill_prompt = LONG_PROMPT
    if args.prefill_prompt_file is not None:
        if not args.compare_prefill:
            parser.error("--prefill-prompt-file requires --compare-prefill")
        prompt_path = args.prefill_prompt_file.expanduser()
        try:
            args.prefill_prompt = prompt_path.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(f"cannot read UTF-8 prefill prompt {prompt_path}: {error}")
        if not args.prefill_prompt.strip() or "\0" in args.prefill_prompt:
            parser.error("--prefill-prompt-file must contain a nonempty prompt without NUL bytes")
    if args.max_ctx < (256 if args.compare_prefill else 64):
        parser.error("--max-ctx must be at least 256 for comparison and 64 for basic validation")
    for field in ("pci0", "pci1"):
        value = getattr(args, field).lower()
        if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", value) is None:
            parser.error(f"--{field} must be a full PCIe BDF such as 0000:02:00.0")
        setattr(args, field, value)
    if args.pci0 == args.pci1:
        parser.error("the stages must use two distinct PCIe BDFs")

    for field in ("cli", "model_dir", "stage0", "stage1", "ple_meta", "output_dir"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    for path in (args.cli, args.model_dir / "tokenizer.json", args.stage0, args.stage1, args.ple_meta):
        if not path.is_file():
            parser.error(f"required file does not exist: {path}")
    if args.stage0.samefile(args.stage1):
        parser.error("the stages must use two distinct pack files")
    return args


def stop_child(process):
    try:
        if os.name == "posix":
            # g2fn_cli forks a second worker. Terminate the group started below.
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        pass
    process.wait()


def read_logits(path):
    values = array("f")
    if values.itemsize != 4:
        raise ValueError("this Python build does not use 32-bit float arrays")
    if not path.is_file():
        raise ValueError("the CLI did not write the logits dump")
    size = path.stat().st_size
    if size != VOCAB_SIZE * values.itemsize:
        raise ValueError(f"expected {VOCAB_SIZE} F32 logits, received {size} bytes")
    values.frombytes(path.read_bytes())
    if sys.byteorder == "big":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("logits contain NaN or infinity")
    if min(values) == max(values):
        raise ValueError("the logits row is constant")
    return values


def run_case(args, directory, name, prompt, max_tokens, serial=False, raw=True):
    case_dir = directory / name
    case_dir.mkdir()
    stdout_path = case_dir / "stdout.txt"
    stderr_path = case_dir / "stderr.txt"
    logits_path = case_dir / "logits.f32"
    command = [
        str(args.cli),
        "--model-dir", str(args.model_dir),
        "--stage0", str(args.stage0),
        "--stage1", str(args.stage1),
        "--ple-meta", str(args.ple_meta),
        "--pci0", args.pci0,
        "--pci1", args.pci1,
        "--max-ctx", str(args.max_ctx),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temperature", "0",
        "--verify-p2p",
        "--dump-logits", str(logits_path),
    ]
    if raw:
        command.append("--raw-prompt")
    if serial:
        command.append("--serial-prefill")
    (case_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")

    start = time.monotonic()
    print(f"Running {name}", flush=True)
    with stdout_path.open("xb") as stdout_file, stderr_path.open("xb") as stderr_file:
        with subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
            start_new_session=os.name == "posix",
        ) as process:
            try:
                returncode = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired as error:
                stop_child(process)
                raise ValueError(f"{name}: CLI timed out after {args.timeout:g} s. See {stderr_path}") from error
            except KeyboardInterrupt:
                stop_child(process)
                raise
    elapsed = time.monotonic() - start
    if returncode != 0:
        raise ValueError(f"{name}: CLI exited with status {returncode}. See {stderr_path}")

    output = stdout_path.read_text(encoding="utf-8", errors="replace").strip()
    stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    transferred = sorted(int(n) for n in P2P_BYTES.findall(stderr))
    if transferred != [20_480, 1_310_720, 5_242_880]:
        raise ValueError(f"{name}: missing exact PCIe payload verification. See {stderr_path}")
    match = PROMPT_TOKENS.search(stderr)
    prefill = PREFILL_STATS.search(stderr)
    if not match or not prefill:
        raise ValueError(f"{name}: CLI did not report prompt or prefill statistics. See {stderr_path}")
    try:
        logits = read_logits(logits_path)
    except ValueError as error:
        raise ValueError(f"{name}: {error}. See {logits_path}") from error
    maximum = max(logits)
    argmax = logits.index(maximum)
    reported = DUMP_ARGMAX.search(stderr)
    if reported:
        token = int(reported.group(1))
        if token >= VOCAB_SIZE or logits[token] != maximum:
            raise ValueError(f"{name}: model's reported argmax disagrees with dumped logits")

    result = {
        "case": name,
        "prompt_tokens": int(match.group(1)),
        "elapsed_seconds": round(elapsed, 3),
        "prefill_ms": float(prefill.group(1)),
        "stage_overlap_ms": float(prefill.group(2)),
        "verified_p2p_bytes": transferred,
        "argmax": argmax,
        "logits_count": len(logits),
        "output": output,
    }
    (case_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result, logits


def compare_prefill(args, run_dir):
    comparison_path = run_dir / "prefill-comparison.json"
    for repeat in range(1, args.repeat_prefill + 1):
        suffix = "" if repeat == 1 else f"-{repeat}"
        overlapped, overlap_logits = run_case(
            args, run_dir, f"prefill-overlapped{suffix}", args.prefill_prompt, 1
        )
        serial, serial_logits = run_case(
            args, run_dir, f"prefill-serial{suffix}", args.prefill_prompt, 1, serial=True
        )
        if repeat == 1:
            reference = serial
            reference_logits = serial_logits
            reference_bytes = (run_dir / reference["case"] / "logits.f32").read_bytes()
            comparison = {
                "prompt_tokens": reference["prompt_tokens"],
                "overlapped_argmax": overlapped["argmax"],
                "serial_argmax": reference["argmax"],
                "allowed_absolute_difference": args.prefill_atol,
                "overlapped_prefill_ms": overlapped["prefill_ms"],
                "serial_prefill_ms": reference["prefill_ms"],
                "stage_overlap_ms": overlapped["stage_overlap_ms"],
                "reference_case": reference["case"],
                "repeat_prefill": args.repeat_prefill,
                "runs": [],
            }

        if not overlapped["prompt_tokens"] == serial["prompt_tokens"] == reference["prompt_tokens"]:
            raise ValueError("prefill runs reported different input token counts")
        if reference["prompt_tokens"] < 2 * PREFILL_CHUNK:
            raise ValueError("prefill comparison did not exercise at least two full chunks")
        if overlapped["stage_overlap_ms"] <= 0 or serial["stage_overlap_ms"] != 0:
            raise ValueError("prefill comparison did not observe the required overlap and serial schedules")

        for schedule, result, values in (
            ("overlapped", overlapped, overlap_logits), ("serial", serial, serial_logits)
        ):
            max_abs_diff = max(abs(a - b) for a, b in zip(values, reference_logits))
            run_bytes = (run_dir / result["case"] / "logits.f32").read_bytes()
            byte_identical = run_bytes == reference_bytes
            comparison["runs"].append({
                "case": result["case"],
                "repeat": repeat,
                "schedule": schedule,
                "argmax": result["argmax"],
                "prefill_ms": result["prefill_ms"],
                "stage_overlap_ms": result["stage_overlap_ms"],
                "max_abs_logit_difference": max_abs_diff,
                "byte_identical": byte_identical,
                "passed": (
                    result["argmax"] == reference["argmax"]
                    and max_abs_diff <= args.prefill_atol
                    and (args.prefill_atol > 0 or byte_identical)
                ),
            })
        if repeat == 1:
            first_overlap = comparison["runs"][0]
            comparison["max_abs_logit_difference"] = first_overlap["max_abs_logit_difference"]
            comparison["byte_identical"] = first_overlap["byte_identical"]
        comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    failed = [run["case"] for run in comparison["runs"] if not run["passed"]]
    if failed:
        raise ValueError(f"prefill logits differ from the first serial run for {', '.join(failed)}. See {comparison_path}")
    worst_delta = max(run["max_abs_logit_difference"] for run in comparison["runs"])
    print(f"PASS prefill schedules: {reference['prompt_tokens']} input tokens, max logit delta {worst_delta:g}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="verify-pp2-", dir=args.output_dir))
    print(f"Run directory: {run_dir}", flush=True)
    try:
        for name, prompt, expected, raw in SHORT_CASES:
            result, _ = run_case(args, run_dir, name, prompt, 16, raw=raw)
            opening = result["output"][:96]
            if expected.search(opening) is None:
                raise ValueError(f"{name}: expected answer is missing near the start: {opening!r}")
            print(f"PASS {name}: {VOCAB_SIZE} finite logits, answer {opening!r}", flush=True)
        if args.compare_prefill:
            compare_prefill(args, run_dir)
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS PP2 validation. Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
