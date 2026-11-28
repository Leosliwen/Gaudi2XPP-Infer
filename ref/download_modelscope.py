#!/usr/bin/env python3
import concurrent.futures
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request

REPO = "Qwen/Qwen3.8-Flash-Next-FP8"
DEST = "/nvme/models/Qwen3.8-Flash-Next-FP8"
API_URL = f"https://modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Recursive=True"
BASE_URL = f"https://modelscope.cn/models/{REPO}/resolve/master/"
WORKERS = 6

def fetch_file_list():
    req = urllib.request.Request(API_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    files = [f for f in data["Data"]["Files"] if f.get("Type") == "blob"]
    # Priority: non-safetensors first, then shards 1-5 & 37 (layer 0-3 + PLE metadata), then rest
    def prio(f):
        p = f["Path"]
        if not p.endswith(".safetensors"):
            return (0, p)
        if any(f"-0000{i}-" in p for i in range(1, 6)) or "-00037-" in p or "-00131-" in p:
            return (1, p)
        return (2, p)
    files.sort(key=prio)
    return files

def download_one(finfo):
    rel = finfo["Path"]
    expected = finfo["Size"]
    out_path = os.path.join(DEST, rel)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path) and os.path.getsize(out_path) == expected:
        return (rel, expected, "cached")
    part_path = out_path + ".part"
    url = BASE_URL + urllib.parse.quote(rel)
    for attempt in range(20):
        if os.path.exists(part_path) and os.path.getsize(part_path) > expected:
            os.remove(part_path)
        cmd = [
            "curl", "-fsSL", "-C", "-",
            "--connect-timeout", "20",
            "--speed-time", "30", "--speed-limit", "10240",
            "-o", part_path, url
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(part_path) and os.path.getsize(part_path) == expected:
            os.replace(part_path, out_path)
            return (rel, expected, "downloaded")
        cur = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if attempt % 3 == 2:
            print(f"[RESUME] {rel}: {cur/(1024**2):.1f}/{expected/(1024**2):.1f} MiB (attempt {attempt+1})", flush=True)
        time.sleep(1)
    raise RuntimeError(f"Failed {rel} after retries")

def main():
    os.makedirs(DEST, exist_ok=True)
    files = fetch_file_list()
    total_bytes = sum(f["Size"] for f in files)
    print(f"Starting curl-resumable download of {REPO}: {len(files)} files, {total_bytes/(1024**3):.2f} GiB -> {DEST}", flush=True)
    t0 = time.time()
    done_bytes = 0
    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(download_one, f) for f in files]
        for fut in concurrent.futures.as_completed(futs):
            rel, sz, status = fut.result()
            done_bytes += sz
            done_count += 1
            elapsed = max(time.time() - t0, 1e-3)
            speed_mb = (done_bytes / (1024**2)) / elapsed
            if status == "downloaded" or done_count == len(files):
                print(f"[{done_count}/{len(files)}] {status:10s} {rel:40s} ({done_bytes/(1024**3):.2f}/{total_bytes/(1024**3):.2f} GiB, avg {speed_mb:.1f} MB/s)", flush=True)
    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
