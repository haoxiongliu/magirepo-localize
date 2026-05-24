import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=30)
    return parser.parse_args()


def content_length(url, timeout):
    response = requests.head(url, allow_redirects=True, timeout=timeout)
    response.raise_for_status()
    size = response.headers.get("content-length")
    if not size:
        raise SystemExit(f"missing content-length for {url}")
    return int(size)


def download_part(url, part_path, start, end, timeout, retries):
    expected = end - start + 1
    for attempt in range(retries + 1):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if existing == expected:
                return expected
            if existing > expected:
                part_path.unlink()
                existing = 0

            headers = {"Range": f"bytes={start + existing}-{end}"}
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with part_path.open("ab") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)

            actual = part_path.stat().st_size
            if actual == expected:
                return actual
            raise RuntimeError(f"part size mismatch {part_path}: {actual} != {expected}")
        except Exception:
            if attempt >= retries:
                raise
            time.sleep(min(30, 2 + attempt))


def main():
    args = parse_args()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    total = content_length(args.url, args.timeout)
    if output.exists() and output.stat().st_size == total:
        print(f"already complete: {output} ({total} bytes)")
        return
    if output.exists():
        output.unlink()

    chunk = args.chunk_mib * 1024 * 1024
    parts_dir = output.with_suffix(output.suffix + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for start in range(0, total, chunk):
        end = min(start + chunk - 1, total - 1)
        part_path = parts_dir / f"{start:016d}-{end:016d}.part"
        ranges.append((part_path, start, end))

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(download_part, args.url, part_path, start, end, args.timeout, args.retries)
            for part_path, start, end in ranges
        ]
        for index, future in enumerate(as_completed(futures), 1):
            done += future.result()
            print(f"{index}/{len(futures)} {done / total * 100:.1f}%", flush=True)

    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("wb") as out_file:
        for part_path, _, _ in ranges:
            with part_path.open("rb") as part_file:
                while True:
                    data = part_file.read(1024 * 1024)
                    if not data:
                        break
                    out_file.write(data)
    if tmp.stat().st_size != total:
        raise SystemExit(f"output size mismatch: {tmp.stat().st_size} != {total}")
    os.replace(tmp, output)
    print(f"complete: {output} ({total} bytes)")


if __name__ == "__main__":
    main()
