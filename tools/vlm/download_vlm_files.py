"""Download public dataset files listed in a local JSON plan, with integrity checks.

All outputs stay below this directory. Original archives are retained. This does
not change the project's training loaders or create experimental data splits.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'VLM'


def inspect(path, item):
    size = path.stat().st_size
    hashes = {name: hashlib.new(name) for name in ('sha256', 'md5')}
    blob = hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            for obj in hashes.values():
                obj.update(chunk)
            blob.update(chunk)
    result = {name: obj.hexdigest() for name, obj in hashes.items()}
    result.update(size_bytes=size, git_blob_sha1=blob.hexdigest())
    for key, value in item.get('expected', {}).items():
        if result[key] != value:
            raise ValueError(f'{item["path"]}: {key} mismatch: {result[key]} != {value}')
    return result


def download(item):
    dest = (ROOT / item['path']).resolve()
    if not dest.is_relative_to(ROOT):
        raise ValueError('Output must be inside dataset/VLM')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        result = inspect(dest, item)
        return dict(item, **result, status='verified_existing')
    temp = dest.with_name(dest.name + '.part')
    last_error = None
    for url in item.get('urls', [item.get('url')]):
        if not url:
            continue
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={
                    'User-Agent': 'Mozilla/5.0', 'Cache-Control': 'no-cache'})
                with urllib.request.urlopen(request, timeout=45) as response:
                    if response.status != 200:
                        raise ValueError(f'Unexpected HTTP status {response.status}')
                    if 'text/html' in response.headers.get('Content-Type', '') and dest.suffix.lower() not in {'.html', '.htm'}:
                        raise ValueError('Received an HTML page instead of the requested data')
                    written = 0
                    report_at = 64 * 1024 * 1024
                    with temp.open('wb') as target:
                        for chunk in iter(lambda: response.read(1024 * 1024), b''):
                            target.write(chunk)
                            written += len(chunk)
                            if written >= report_at:
                                print(f'PROGRESS {item["path"]}: {written // (1024*1024)} MiB', flush=True)
                                report_at += 64 * 1024 * 1024
                    length = response.headers.get('Content-Length')
                    if length and written != int(length):
                        raise ValueError(f'Incomplete response: {written}/{length}')
                result = inspect(temp, item)
                temp.replace(dest)
                print(f'OK {item["path"]}: {written} bytes', flush=True)
                return dict(item, downloaded_from=url, **result, status='downloaded')
            except Exception as exc:
                last_error = f'{type(exc).__name__}: {exc}'
                if isinstance(exc, urllib.error.HTTPError) and exc.code in {401, 403, 404}:
                    break
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
    print(f'FAILED {item["path"]}: {last_error}', flush=True)
    return dict(item, status='failed', error=last_error)


def main():
    plan_path = Path(sys.argv[1]).resolve()
    if not plan_path.is_relative_to(ROOT):
        raise ValueError('Plan must be inside dataset/VLM')
    plan = json.loads(plan_path.read_text())
    results_path = plan_path.with_name(plan_path.stem + '.results.json')
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(download, item): item for item in plan}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(dict(futures[future], status='failed', error=str(exc)))
            results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    failures = sum(row['status'] == 'failed' for row in results)
    print(f'Finished {len(results)-failures}/{len(results)}; manifest: {results_path}', flush=True)
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
