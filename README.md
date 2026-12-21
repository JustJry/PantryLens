# PantryLens 水果外观检测网页

深度学习课程项目 · 任务 5 · 王雨辰

上传一张苹果、香蕉或橙子的照片，点击「开始检测」，页面会显示水果类别、外观状态和模型置信度。前端和模型服务在同一台电脑上运行。运行时不需要训练集、在线推理 API 或密钥。

![苹果示例的检测结果](docs/result.png)

[桌面首页](docs/home.png) · [手机布局](docs/mobile.png)

## 第一次启动

1. **完整解压 ZIP**，进入含有 `server.py` 的文件夹。Windows 建议解压到较短的路径，如 `D:\PantryLens_Web`。请勿直接在压缩包内运行，也不要直接打开 HTML。
2. **从 GitHub 获取项目时，先下载 LoRA 权重**：权重不随仓库分发，请到 [Releases](https://github.com/JustJry/PantryLens/releases/latest) 下载 `adapter_model.safetensors`（约 132 MB），放入 `adapters/qwen3_vl_4b_lora_best_ep2.0/` 目录（与 `adapter_config.json` 同目录）。使用已附带权重的完整 ZIP 部署包时可跳过这一步。
3. 准备 **64 位 Python 3.12**（也支持 3.11）和 curl。可从 [Python 官网](https://www.python.org/downloads/) 安装 Python，Windows 安装时勾选 `Add python.exe to PATH`。Linux 还需要对应版本的 venv 模块。
4. 按下表启动。首次运行会在当前目录创建独立的 `.venv` 环境、安装依赖、校验 LoRA 并下载约 **8.9 GB** 的官方基座。请保持联网，预留约 20 GB 可用磁盘空间，安装 CUDA 依赖时可能需要更多。
5. 看到「PantryLens 已就绪」后，浏览器会打开 [http://127.0.0.1:7860/](http://127.0.0.1:7860/)。也可以手动访问这个地址。**使用期间请保持启动窗口开启**。

| 电脑 | 启动方式 | 结束使用 |
| --- | --- | --- |
| Windows x64 | 双击 `start.bat`，或在该文件夹的 PowerShell 运行 `.\start.bat` | 在启动窗口按 Ctrl+C |
| macOS，推荐 Apple 芯片 | 双击 `启动网页.command`，或在该文件夹的终端运行 `sh start.sh` | 双击 `停止网页.command`，或按 Control+C |
| Linux x86_64 | 在该文件夹的终端运行 `sh start.sh` | 在启动窗口按 Ctrl+C |

之后使用同一个启动文件即可。完整下载后可离线运行，无需额外的训练数据。启动器自动打开本机网页，其他电脑需各自部署。浏览器页面关闭后，模型仍会占用内存，停止服务才会释放。

### 硬件与平台

- 实测环境为 Apple M5、24 GB 统一内存、Python 3.12。Windows、Linux 提供启动脚本和手动命令，尚未在对应系统上实机测试。
- 服务自动选择可用的 CUDA、Apple MPS 或 CPU。使用 NVIDIA 显卡时，建议预留约 12 GB 显存。若需特定 CUDA 版本，请先按下文创建虚拟环境，使用与本机驱动兼容的 PyTorch 2.8.0 和 torchvision 0.23.0，再运行启动脚本。
- 纯 CPU 模式使用 FP32，单是基座权重就需要约 18 GB 内存。建议配备 32 GB 系统内存，推理可能明显较慢。磁盘空间与运行内存是两项独立要求。

### 如何确认部署成功

选第一张苹果示例，点击「开始检测」，确认出现水果类别、外观状态、置信度和耗时。再试第四张苹果图，观察状态变化。图片大小、设备和计算精度均可能影响置信度。所有示例都走实际推理接口。

支持点击、拖入或粘贴单张图片，格式为 JPG、PNG 或静态 WebP，大小不超过 10 MB，像素总数不超过 2400 万。尽量只拍一种水果。模型仅能区分苹果、香蕉和橙子的两种外观状态，其他物体也可能被归入其中一类。

**检测边界**　仅基于图像可见外观判断，不作为食品安全、是否可食用或剩余保质期依据。高置信度仍可能误判，可通过「人工核验」确认或修正结果。服务器不留存图片，浏览器保留最近 20 次的缩略图、预测和核验记录，可在「检测记录」中删除。

## 手动安装与启动

已经通过上方启动脚本打开网页的用户，可以跳过本节。以下命令均在解压后的项目目录执行。手动启动后请自行访问 [本机网页](http://127.0.0.1:7860/)。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe server.py
```

**macOS 或 Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_model.py
.venv/bin/python server.py
```

### 常见问题

| 情况 | 解决方法 |
| --- | --- |
| 已有基座模型 | 将完整的官方 Qwen3-VL-4B-Instruct 文件夹放入 `models/`，确保存在 `models/Qwen3-VL-4B-Instruct/config.json`。也可设置 `PANTRY_MODEL` 指向现有模型目录，启动器将跳过基座下载与校验。手动安装时可跳过下载步骤。 |
| Python 依赖安装超时 | 使用上面的手动安装步骤，在 pip 安装命令末尾添加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 后重试。 |
| 基座下载中断 | 重新启动，脚本会使用已有的 `.part` 文件续传。若校验失败，移走报错指明的损坏文件再重试。每个文件的大小和 SHA-256 记录在 `weights.json`。 |
| 找不到 curl | 确认终端能执行 `curl --version`，Windows 请用 `curl.exe --version`。如果缺少，请安装 curl 或复用已有基座。 |
| 端口已被占用 | 按下文指定另一个 `PANTRY_PORT`，浏览器使用相同的端口。 |
| 内存不足或启动慢 | 先关闭多余的推理进程和大程序。一次只启动一个本项目服务。若使用 CPU，确保有足够内存。 |
| 首次启动报路径或权限错误 | 把完整目录解压到有写入权限的本地路径。macOS 可以在终端执行 `sh start.sh`。拷贝项目到别的机器时，请在目标机重新创建 `.venv`。 |

例如将端口改为 7861。可选变量还有 `PANTRY_DEVICE`（`auto`、`mps`、`cuda:0` 或 `cpu`）和 `PANTRY_OPEN_BROWSER`（设为 `0` 时不自动打开浏览器）。

```powershell
# Windows PowerShell
$env:PANTRY_PORT = "7861"
.\start.bat
```

```bash
# macOS 或 Linux
PANTRY_PORT=7861 sh start.sh
```

## 项目来源与依赖

- 基座模型来自 [ModelScope 的 Qwen3-VL-4B-Instruct 仓库](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct)。压缩包附带任务 2 的 4B LoRA 权重，基座由 `download_model.py` 获取。
- 视觉预处理由 [qwen-vl-utils](https://pypi.org/project/qwen-vl-utils/) 提供，组员的推理服务调用其中的 `process_vision_info`。
- 分工表中的 [Gradio 示例](https://github.com/QwenLM/Qwen3-VL/blob/main/web_demo_mm.py) 和 [vLLM 文档](https://docs.vllm.ai/en/latest/) 属于可选参考。本项目使用原生网页、FastAPI、Uvicorn 和 Transformers + PEFT，无需安装 Gradio 或 vLLM。

## 实现与接口

| 文件 | 作用 |
| --- | --- |
| `static/index.html`、`style.css`、`app.js` | 原生 HTML、CSS、JavaScript，适配桌面和手机，无需前端构建 |
| `server.py` | FastAPI 接收图片，校验输入，启动时加载一次模型，串行执行单图推理 |
| `scripts/common.py`、`scripts/infer_service.py` | 复用任务 2 的统一提示词、输出解析与 PantryLensPredictor 推理服务 |
| `adapters/qwen3_vl_4b_lora_best_ep2.0/` | 任务 2 的 Exp1 主模型，启动时与官方 4B 基座合并到内存 |
| `static/samples/` | 选自任务 3 家庭实拍样本的 6 张缩略图，与上传文件走同一接口 |
| `tests/test_web.py` | 访问运行中的服务，验证页面、统一提示词、非法输入和真实推理结果 |

1. `GET /api/config` 读取共用的 `PROMPT`、声明和上传限制。页面不另写提示词。
2. `POST /api/predict` 接收 `multipart/form-data`，字段为图片 `image` 和原样传回的 `prompt`。服务端统一浏览器表单换行符后逐字校验，按训练时的图片、文本顺序送入模型。
3. 接口返回 `fruit`（apple、banana、orange）、`state`（fresh、rotten）和 `confidence`（0 到 1），同时保留原始标签、有效性、核验提示、耗时和声明。无效输出显示「未识别」，不会填入猜测类别。

置信度按生成标签各 token 的对数概率求和后取指数，略去结束符，属于未校准的序列概率。低于 0.85 或输出无效时提示人工核验。页面始终提供核验入口。检测耗时来自模型服务，不含网络及页面渲染。

本机 PyTorch 2.8 的 MPS 默认 SDPA 路径实测会生成无效文本，故在 MPS 上切换为 eager 注意力。支持时使用 BF16，并将输出分数转到 CPU 以 FP32 计算对数概率。CUDA 和 CPU 沿用组员推理服务的默认注意力实现。前端不启用模拟预测。

## 运行检查

服务启动后，在第二个终端进入项目目录，按系统运行测试。使用自定义端口时，在测试终端中设置相同的 `PANTRY_PORT`。

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```bash
# macOS 或 Linux
.venv/bin/python -m unittest discover -s tests -v
```

测试覆盖网页访问、统一提示词校验、非法图片拦截和六张实拍示例的真实推理。演示图经过缩放，测试结果仅用于验证软件功能。
