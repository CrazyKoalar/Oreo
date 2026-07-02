#!/usr/bin/env bash
# Oreo 一键部署脚本（Linux / macOS / WSL）
# 用法: chmod +x setup.sh && ./setup.sh
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[OK]${NC} $1"; }
warn()  { echo -e "${YELLOW}[!!]${NC} $1"; }
error() { echo -e "${RED}[ERR]${NC} $1"; exit 1; }

echo "========================================"
echo "  Oreo 部署脚本"
echo "========================================"
echo ""

# ── 1. 检查 Docker ──────────────────────────────────────────
echo ">>> 检查 Docker..."
if ! command -v docker &>/dev/null; then
    error "Docker 未安装。请先安装 Docker Desktop: https://www.docker.com/products/docker-desktop/"
fi
if ! docker info &>/dev/null 2>&1; then
    error "Docker 未运行。请启动 Docker Desktop。"
fi
info "Docker 已就绪"

# ── 2. 检查 Ollama ──────────────────────────────────────────
echo ">>> 检查 Ollama..."
OLLAMA_OK=true
if ! command -v ollama &>/dev/null; then
    warn "Ollama 未安装，跳过模型检查"
    OLLAMA_OK=false
elif ! curl -s -o /dev/null http://127.0.0.1:11434/ 2>/dev/null; then
    warn "Ollama 未运行，尝试启动..."
    ollama serve &
    sleep 3
    if ! curl -s -o /dev/null http://127.0.0.1:11434/ 2>/dev/null; then
        warn "Ollama 启动失败，请手动启动"
        OLLAMA_OK=false
    fi
fi

if $OLLAMA_OK; then
    if ollama list 2>/dev/null | grep -q "qwen3-vl:8b"; then
        info "模型 qwen3-vl:8b 已就绪"
    else
        echo ">>> 正在拉取模型 qwen3-vl:8b（约 5GB，可能需要几分钟）..."
        ollama pull qwen3-vl:8b && info "模型拉取完成" || warn "模型拉取失败，请手动: ollama pull qwen3-vl:8b"
    fi
fi

# ── 3. 检查 ComfyUI ─────────────────────────────────────────
echo ">>> 检查 ComfyUI..."
COMFY_DIR="${COMFYUI_DIR:-$HOME/ComfyUI}"
if [ ! -d "$COMFY_DIR" ]; then
    # Also try common locations
    for d in "$HOME/ComfyUI" "$HOME/Documents/ComfyUI" "/opt/ComfyUI"; do
        if [ -d "$d" ]; then COMFY_DIR="$d"; break; fi
    done
fi

if curl -s -o /dev/null http://127.0.0.1:8188/ 2>/dev/null; then
    info "ComfyUI 已运行在 127.0.0.1:8188"
else
    warn "ComfyUI 未运行。图片生成功能不可用。"
    echo "    安装方法:"
    echo "    git clone https://github.com/comfyanonymous/ComfyUI.git"
    echo "    cd ComfyUI && pip install -r requirements.txt"
    echo ""
    echo "    # 下载模型（约 20GB）："
    echo "    pip install huggingface_hub"
    echo "    huggingface-cli download THUDM/Z-Image-Turbo z_image_turbo_bf16.safetensors --local-dir ./models/unet/"
    echo "    huggingface-cli download THUDM/Z-Image-Turbo ae.safetensors --local-dir ./models/vae/"
    echo "    huggingface-cli download THUDM/Z-Image-Turbo qwen_3_4b.safetensors --local-dir ./models/clip/"
    echo ""
    echo "    启动: python main.py --listen 127.0.0.1 --port 8188"
fi

# Check workflow models
echo ">>> 检查 ComfyUI 模型..."
MISSING_MODELS=""
for model in "unet/z_image_turbo_bf16.safetensors" "vae/ae.safetensors" "clip/qwen_3_4b.safetensors"; do
    if [ -f "$COMFY_DIR/models/$model" ]; then
        info "模型就绪: $model"
    else
        warn "缺少模型: $model"
        MISSING_MODELS="$MISSING_MODELS $model"
    fi
done

if [ -n "$MISSING_MODELS" ]; then
    echo ""
    warn "缺少 ComfyUI 模型，图片生成将无法工作。"
    echo "    下载地址: https://huggingface.co/THUDM/Z-Image-Turbo"
    echo "    安装命令:"
    echo "    pip install huggingface_hub"
    for m in $MISSING_MODELS; do
        fname=$(basename "$m")
        subdir=$(dirname "$m")
        echo "    huggingface-cli download THUDM/Z-Image-Turbo $fname --local-dir $COMFY_DIR/models/$subdir/"
    done
fi

# ── 4. 生成 .env ────────────────────────────────────────────
echo ">>> 检查配置..."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f .env ]; then
    warn ".env 不存在，正在创建默认配置..."
    cat > .env << 'ENVEOF'
END_POINT=http://127.0.0.1:11434/v1
API_KEY=ollama
OREO_CHAT_MODEL=qwen3-vl:8b
OREO_DEFAULT_MODEL_ID=ollama-default
OREO_BIND_HOST=0.0.0.0
OREO_BIND_PORT=8000
OREO_COMFY_CONFIG=config.yaml
OREO_OUTPUT_DIR=outputs
OREO_AUTH_SECRET=
ENVEOF
fi

# 检查 OREO_AUTH_SECRET
if ! grep -q "OREO_AUTH_SECRET=." .env 2>/dev/null || grep -q 'OREO_AUTH_SECRET=$' .env 2>/dev/null; then
    SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))" 2>/dev/null || openssl rand -hex 32 2>/dev/null || echo "")
    if [ -n "$SECRET" ]; then
        if grep -q "OREO_AUTH_SECRET=" .env 2>/dev/null; then
            sed -i.bak "s/OREO_AUTH_SECRET=.*/OREO_AUTH_SECRET=$SECRET/" .env
        else
            echo "OREO_AUTH_SECRET=$SECRET" >> .env
        fi
        info "已生成 OREO_AUTH_SECRET"
    else
        warn "无法生成 OREO_AUTH_SECRET，请手动设置强随机字符串"
    fi
fi

# ── 5. 拉取 Cloudflare Tunnel 镜像（可选）──────────────────
echo ">>> 拉取 cloudflared 镜像..."
if docker pull cloudflare/cloudflared:latest 2>/dev/null; then
    CLOUDFLARED_OK=true
    info "cloudflared 镜像就绪"
else
    CLOUDFLARED_OK=false
    warn "cloudflared 拉取失败（可能网络问题），外网隧道不可用"
fi

# ── 6. 启动服务 ─────────────────────────────────────────────
echo ""
echo "========================================"
echo "  启动 Oreo"
echo "========================================"

if $CLOUDFLARED_OK; then
    echo ">>> 使用 tunnel 模式（外网可访问）..."
    docker compose --profile tunnel up --build -d
    sleep 5
    echo ""
    TUNNEL_URL=$(docker compose --profile tunnel logs cloudflared 2>/dev/null | grep -oP 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1)
    if [ -n "$TUNNEL_URL" ]; then
        info "外网地址: $TUNNEL_URL"
    fi
else
    echo ">>> 使用本地模式..."
    docker compose up --build -d
fi

echo ""
info "本地地址: http://127.0.0.1:8000/app"
info "健康检查: http://127.0.0.1:8000/api/comfy/health"
echo ""
echo "========================================"
echo "  部署完成！"
echo "  确保以下服务在运行:"
echo "    1. Ollama    (127.0.0.1:11434)"
echo "    2. ComfyUI   (127.0.0.1:8188)"
echo "    3. Oreo      (127.0.0.1:8000)"
echo "========================================"
