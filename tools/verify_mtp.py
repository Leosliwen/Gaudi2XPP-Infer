#!/usr/bin/env python3
"""Compare ordinary and native MTP greedy decoding through the PP2 HTTP server."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen


CODE = "Write a Python function that returns the first 20 Fibonacci numbers. Output the Python code only."
PROSE = "Write a surprising two-paragraph story about a clockmaker who inherits a lighthouse."
LONG = "The post office opens every weekday and closes briefly for lunch.\n" * 210 + (
    "What is the capital city of France? Reply with the city name only."
)


def request(base, body=None, timeout=60):
    if body is None:
        return urlopen(base + "/health", timeout=timeout)
    return urlopen(Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json"}), timeout=timeout)


def completion(base, prompt, length, stream=False, temperature=0):
    body = {
        "model": "Qwen3.8-Flash-Next-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": length,
        "stream": stream,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        body["temperature"] = temperature
    with request(base, body) as response:
        if not stream:
            data = json.load(response)
            choice = data["choices"][0]
            return dict(text=choice["message"]["content"], finish=choice["finish_reason"], usage=data["usage"])
        pieces = []
        finish, usage, done = None, None, False
        for row in response:
            if not row.startswith(b"data: "):
                continue
            payload = row[6:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            for choice in chunk["choices"]:
                pieces.append(choice["delta"].get("content", ""))
                finish = choice["finish_reason"] or finish
            usage = chunk.get("usage") or usage
        if not done or usage is None:
            raise RuntimeError("Missing SSE terminal frame or usage")
        return dict(text="".join(pieces), finish=finish, usage=usage)


def run_mode(args, path, mtp):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [str(args.server.resolve()), "--model-dir", args.model_dir,
               "--stage0", args.stage0, "--stage1", args.stage1, "--ple-meta", args.ple_meta,
               "--host", "127.0.0.1", "--port", str(port), "--max-ctx", str(args.max_ctx), "--verify-p2p"]
    if mtp:
        command += ["--mtp", args.mtp, "--mtp-k", str(args.mtp_k)]
    with path.open("wb") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True) as proc:
        try:
            deadline = time.monotonic() + 360
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited, see {path}")
                try:
                    with request(base, timeout=1) as health:
                        if json.load(health).get("status") == "ok":
                            break
                except OSError:
                    time.sleep(0.3)
            else:
                raise TimeoutError(f"Server didn't become ready, see {path}")
            results = {}
            for name, prompt, length, stream in [
                ("code", CODE, 48, False),
                ("code_replay", CODE, 48, True),
                ("prose", PROSE, 70, True),
                ("sparse", LONG, 16, False),
                ("sparse_replay", LONG, 16, True),
            ]:
                # Take the server's default in the MTP run and compare it to
                # explicitly greedy decoding without MTP.
                results[name] = completion(base, prompt, length, stream, None if mtp else 0)
                print(f"{path.stem} {name}: {results[name]['usage']['prompt_tokens']} prompt tokens", flush=True)
            return results
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    for name in ("model-dir", "stage0", "stage1", "ple-meta", "mtp"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-ctx", type=int, default=4096)
    parser.add_argument("--mtp-k", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="mtp-http-", dir=args.output_dir))
    print(run, flush=True)
    reference = run_mode(args, run / "baseline.log", False)
    proposed = run_mode(args, run / "mtp.log", True)
    (run / "responses.json").write_text(json.dumps({"baseline": reference, "mtp": proposed}, indent=2) + "\n")
    for name, expected in reference.items():
        actual = proposed[name]
        for key in ("text", "finish"):
            if expected[key] != actual[key]:
                raise ValueError(f"{name} {key} differs, see {run}")
        for key in ("prompt_tokens", "completion_tokens"):
            if expected["usage"][key] != actual["usage"][key]:
                raise ValueError(f"{name} {key} differs, see {run}")
    if proposed["sparse"]["usage"]["prompt_tokens"] <= 2051:
        raise ValueError("Long prompt did not reach sparse QSA")
    if proposed["sparse_replay"]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0:
        raise ValueError("MTP replay did not exercise the prefix checkpoint")
    stats = re.findall(r"\[MTP\] accepted=(\d+) proposed=(\d+)", (run / "mtp.log").read_text())
    accepted = sum(int(a) for a, _ in stats)
    tried = sum(int(t) for _, t in stats)
    if not 0 < accepted < tried:
        raise ValueError(f"Need both accepted and rejected MTP proposals, got {accepted}/{tried}")
    print(f"PASS greedy HTTP parity, SSE and prefix replay. Accepted {accepted}/{tried}.")


if __name__ == "__main__":
    main()
