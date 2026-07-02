# Oreo 部署指南

全新电脑上搭建 Oreo（多智能体聊天 + ComfyUI 图片生成）开发/运行环境。

---

## 环境要求

| 组件 | 用途 | 最低版本 |
|------|------|----------|
| Python | ComfyUI 运行 | 3.11+ |
| Docker Desktop | 容器化部署 | 最新版 |
| Ollama | 本地 LLM | 最新版 |
| ComfyUI | 图片生成 | 最新版 |

---

## 第一步：安装基础软件

### Windows

```powershell
# 1. 安装 Python（勾选 "Add Python to PATH"）
winget install Python.Python.3.13

# 2. 安装 Ollama
winget install Ollama.Ollama

# 3. 安装 Docker Desktop
winget install Docker.DockerDesktop
```

### macOS

```bash
brew install python@3.13 ollama docker
# Docker Desktop 还需从官网下载或 brew install --cask docker
```

### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y python3 python3-pip
curl -fsSL https://ollama.com/install.sh | sh
# Docker: https://docs.docker.com/engine/install/
```

---

## 第二步：拉取 LLM 模型

```bash
ollama pull qwen3-vl:8b
```

验证：`ollama list` 应看到 `qwen3-vl:8b`。

---

## 第三步：安装 ComfyUI

### 3.1 安装 ComfyUI 本体

```bash
cd C:\Users\<你的用户名>\Documents   # 或任意目录
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt
```

### 3.2 下载 Workflow 所需模型

当前 workflow 使用 **Z-Image-Turbo** 模型（快速出图，8 步即可）。

下载以下文件并放入 ComfyUI 对应目录：

| 文件 | 放入位置 | 用途 |
|------|----------|------|
| `z_image_turbo_bf16.safetensors` | `ComfyUI/models/unet/` | 主生成模型 |
| `ae.safetensors` | `ComfyUI/models/vae/` | VAE 编解码 |
| `qwen_3_4b.safetensors` | `ComfyUI/models/clip/` | 文本编码器 |

**下载地址**：[Z-Image-Turbo on HuggingFace](https://huggingface.co/THUDM/Z-Image-Turbo/tree/main)

也可以使用 `huggingface-cli` 命令行下载：

```bash
pip install huggingface_hub

# 下载 UNet
huggingface-cli download THUDM/Z-Image-Turbo z_image_turbo_bf16.safetensors --local-dir ./models/unet/

# 下载 VAE
huggingface-cli download THUDM/Z-Image-Turbo ae.safetensors --local-dir ./models/vae/

# 下载 CLIP
huggingface-cli download THUDM/Z-Image-Turbo qwen_3_4b.safetensors --local-dir ./models/clip/
```

最终 ComfyUI 目录结构：
```
ComfyUI/
├── models/
│   ├── unet/
│   │   └── z_image_turbo_bf16.safetensors
│   ├── vae/
│   │   └── ae.safetensors
│   └── clip/
│       └── qwen_3_4b.safetensors
├── main.py
└── ...
```

### 3.3 启动 ComfyUI（必须保持运行）：
```bash
python main.py --listen 127.0.0.1 --port 8188
```

验证：浏览器打开 `http://127.0.0.1:8188`，能看到 ComfyUI 界面。

---

## 第四步：部署 Oreo

### 4.1 复制项目

将整个 `Oreo/` 目录复制到新电脑。

### 4.2 修改配置

编辑 `.env`，设置密钥：

```env
# 强随机密钥（可以用 python -c "import secrets; print(secrets.token_hex(32))" 生成）
OREO_AUTH_SECRET=你的64位随机字符串
```

其余配置默认可用，无需修改。

### 4.3 检查 ComfyUI Workflow

确保 `workflows/remot-comfy.json` 存在。这是 ComfyUI 的工作流模板文件。

### 4.4 Docker 启动

```bash
cd Oreo

# 仅本地使用
docker compose up --build -d

# 需要外网访问（手机等）—— 启动后日志中会出现 trycloudflare.com 地址
docker compose --profile tunnel up --build -d
```

### 4.5 验证

```bash
# 检查服务状态
curl http://127.0.0.1:8000/api/comfy/health
# 应返回 {"status":"connected","base_url":"..."}
```

浏览器打开 `http://127.0.0.1:8000/app`。

---

## 不使用 Docker

如果不想用 Docker，可以直接 Python 运行：

```bash
cd Oreo
pip install -r requirements-docker.txt
python -m uvicorn src.server.oreo_server:app --host 0.0.0.0 --port 8000
```

但需要确保 `.env` 中 `OREO_COMFY_BASE_URL` 已设置（或用 `config.yaml` 默认的 `127.0.0.1:8188`）。

---

## 启动顺序总结

```
┌─ 1 ─┐  Ollama（开机自启，或 ollama serve）
├─ 2 ─┤  ComfyUI（python main.py --listen 127.0.0.1 --port 8188）
├─ 3 ─┤  Oreo（docker compose up --build -d）
└─ 4 ─┘  浏览器 → http://127.0.0.1:8000/app
```

---

## 常用命令

```bash
# 查看日志
docker compose logs -f oreo-web

# 查看外网地址
docker compose logs cloudflared | grep trycloudflare

# 重启
docker compose down
docker compose up --build -d

# 停止
docker compose down
```

---

## 故障排查

| 症状 | 可能原因 | 解决 |
|------|----------|------|
| `ComfyUI NOT reachable` | ComfyUI 没启动 | 启动 ComfyUI，确认 `127.0.0.1:8188` 可访问 |
| 聊天无回复 | Ollama 没启动或模型未下载 | `ollama list` 确认，`ollama serve` 启动 |
| 图片生成空白 | ComfyUI workflow 不匹配 | 检查 `workflows/remot-comfy.json` |
| Docker Hub 拉取失败 | 国内网络 | 配置 Docker 镜像加速器 |
| cloudflared 拉取失败 | 同上 | 先 `docker pull cloudflare/cloudflared:latest` 再启动 |
