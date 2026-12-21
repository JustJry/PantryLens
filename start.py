"""Cross-platform local launcher. Only the standard library is required to start."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, build_opener
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent
PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
ADAPTER = ROOT / "adapters" / "qwen3_vl_4b_lora_best_ep2.0"
ADAPTER_SHA256 = "c3b12a3d251b24d84b6e6e2049ceb21ebcc69be379399a09b848c6e6dd9945c3"
LOCAL_HTTP = build_opener(ProxyHandler({}))


def ready(url):
    try:
        with LOCAL_HTTP.open(url + "/api/config", timeout=2) as response:
            return json.load(response).get("model") == "Qwen3-VL-4B · LoRA"
    except (OSError, ValueError, AttributeError):
        return False


def open_page(url):
    print(f"PantryLens 已就绪，请访问 {url}", flush=True)
    if os.environ.get("PANTRY_OPEN_BROWSER", "1") != "0":
        webbrowser.open(url)


def wait_for_server(url):
    while not ready(url):
        time.sleep(1)
    open_page(url)


def prepare_python():
    if not Path(PYTHON).is_file():
        print("正在创建独立 Python 环境 .venv …", flush=True)
        venv.create(".venv", with_pip=True)
    pip = [PYTHON, "-m", "pip", "--disable-pip-version-check"]
    installed = json.loads(subprocess.check_output(pip + ["list", "--format=json"]))
    versions = {p["name"].lower().replace("_", "-"): p["version"].split("+")[0]
                for p in installed}
    pins = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for line in pins:
        if not line.strip() or line.startswith("#"):
            continue
        name, version = line.strip().split("==")
        if versions.get(name.lower()) != version:
            print("正在安装依赖。首次安装需要网络，请耐心等待。", flush=True)
            subprocess.run(pip + ["install", "--timeout", "90", "-r", "requirements.txt"], check=True)
            break
    subprocess.run(pip + ["check"], check=True)


def prepare_weights():
    weights = ADAPTER / "adapter_model.safetensors"
    if not weights.is_file() or not (ADAPTER / "adapter_config.json").is_file():
        raise RuntimeError("缺少 LoRA 文件，请完整解压部署包。")
    with weights.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != ADAPTER_SHA256:
            raise RuntimeError("LoRA 文件校验失败，请重新解压部署包。")
    if os.environ.get("PANTRY_MODEL"):
        path = Path(os.environ["PANTRY_MODEL"]).expanduser().resolve()
        if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
            raise RuntimeError("PANTRY_MODEL 应指向包含 config.json 和权重的基座目录。")
        os.environ["PANTRY_MODEL"] = str(path)
        print(f"复用指定的本地基座 {path}", flush=True)
    else:
        print("校验基座文件。首次缺少时将从 ModelScope 下载约 8.9 GB。", flush=True)
        subprocess.run([PYTHON, "download_model.py"], check=True)


def main():
    os.chdir(ROOT)
    if sys.version_info[:2] not in ((3, 11), (3, 12)) or sys.maxsize < 2**32:
        raise RuntimeError("请使用 64 位 Python 3.12 或 3.11。")
    port = int(os.environ.get("PANTRY_PORT", "7860"))
    if not 1 <= port <= 65535:
        raise ValueError("PANTRY_PORT 需在 1 至 65535 之间。")
    url = f"http://127.0.0.1:{port}"
    if ready(url):
        open_page(url)
        return 0
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"端口 {port} 已占用。请按 README 设置其他 PANTRY_PORT。")
    prepare_python()
    prepare_weights()
    print(f"即将启动 {url} 。请保留窗口，按 Ctrl+C 停止。", flush=True)
    threading.Thread(target=wait_for_server, args=(url,), daemon=True).start()
    return subprocess.call([PYTHON, "server.py"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("已停止。")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"启动失败。{exc}\n请查看 README.md 中的常见问题。", file=sys.stderr)
        sys.exit(1)
