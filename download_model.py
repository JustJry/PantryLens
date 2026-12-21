"""Download only the files needed by Qwen3-VL-4B-Instruct. Requires curl."""
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "models" / "Qwen3-VL-4B-Instruct"
URL = "https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct/resolve/master/"
FILES = json.loads((HERE / "weights.json").read_text())


def verify(path, size, checksum):
    if not path.exists() or path.stat().st_size != size:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == checksum


def download(name):
    size, sha = FILES[name]
    dest = TARGET / name
    if dest.exists():
        if not verify(dest, size, sha):
            raise RuntimeError(f"已有文件与清单不符，请移走后再试：{dest}")
        return
    print(f"正在下载 {name} ({size / 1e6:.2f} MB)", flush=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        if not part.exists() or part.stat().st_size < size:
            result = subprocess.run(["curl", "-fsSL", "--connect-timeout", "20",
                                     "--speed-limit", "1024", "--speed-time", "60",
                                     "--retry", "3", "-C", "-", "-o", str(part), URL + name])
            if result.returncode and attempt < 4:
                continue
            result.check_returncode()
        if verify(part, size, sha):
            part.replace(dest)
            print(f"已校验 {name}", flush=True)
            return
        raise RuntimeError(f"下载校验失败，请检查网络并移走 {part} 后重试")


def bytes_on_disk():
    total = 0
    for name, (size, _) in FILES.items():
        for path in (TARGET / name, TARGET / (name + ".part")):
            try:
                total += min(size, path.stat().st_size)
                break
            except FileNotFoundError:
                continue
    return total


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    total = sum(size for size, _ in FILES.values())
    remaining = total - bytes_on_disk()
    if remaining and not shutil.which("curl"):
        raise SystemExit("下载需要 curl。请安装 curl 并重新运行，或设置 PANTRY_MODEL 使用已有基座。")
    if remaining > shutil.disk_usage(TARGET).free:
        raise SystemExit(f"磁盘空间不足。剩余模型文件需要 {remaining / 1e9:.2f} GB。")
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {pool.submit(download, name) for name in sorted(FILES, key=lambda k: -FILES[k][0])}
        while pending:
            finished, pending = wait(pending, timeout=10)
            for task in finished:
                task.result()
            if pending and remaining:
                done = bytes_on_disk()
                print(f"基座文件已下载 {done/1e9:.2f} / {total/1e9:.2f} GB （{100*done/total:.1f}%）", flush=True)
    print(f"模型已就绪：{TARGET}")
