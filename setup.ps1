# Oreo 一键部署脚本（Windows PowerShell）
# 用法: 右键 → "使用 PowerShell 运行"，或在终端中 .\setup.ps1
# 如果执行策略不允许，先运行: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

function Info  { Write-Host "[OK] $args" -ForegroundColor Green }
function Warn  { Write-Host "[!!] $args" -ForegroundColor Yellow }
function Error { Write-Host "[ERR] $args" -ForegroundColor Red }

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Oreo 部署脚本 (Windows)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ── 1. 检查 Docker ──────────────────────────────────────────
Write-Host ">>> 检查 Docker..."
$dockerRunning = $false
try {
    $null = docker info 2>&1
    if ($LASTEXITCODE -eq 0) {
        $dockerRunning = $true
        Info "Docker 已就绪"
    }
} catch {}
if (-not $dockerRunning) {
    Error "Docker 未运行。请启动 Docker Desktop 后重试。"
    pause
    exit 1
}

# ── 2. 检查 Ollama ──────────────────────────────────────────
Write-Host ">>> 检查 Ollama..."
$ollamaRunning = $false
try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/" -UseBasicParsing -TimeoutSec 3
    if ($resp.StatusCode -eq 200) { $ollamaRunning = $true }
} catch {}

if (-not $ollamaRunning) {
    Warn "Ollama 未运行，尝试启动..."
    Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/" -UseBasicParsing -TimeoutSec 3
        if ($resp.StatusCode -eq 200) {
            $ollamaRunning = $true
            Info "Ollama 已启动"
        }
    } catch {
        Warn "Ollama 启动失败，请手动启动 Ollama"
    }
}

if ($ollamaRunning) {
    $models = ollama list 2>&1 | Out-String
    if ($models -match "qwen3-vl:8b") {
        Info "模型 qwen3-vl:8b 已就绪"
    } else {
        Write-Host ">>> 正在拉取模型 qwen3-vl:8b（约 5GB，可能需要几分钟）..."
        ollama pull qwen3-vl:8b
        if ($LASTEXITCODE -eq 0) { Info "模型拉取完成" } else { Warn "模型拉取失败，请手动: ollama pull qwen3-vl:8b" }
    }
} else {
    Warn "Ollama 不可用，聊天功能将无法工作"
}

# ── 3. 检查 ComfyUI ─────────────────────────────────────────
Write-Host ">>> 检查 ComfyUI..."
$comfyDir = if ($env:COMFYUI_DIR) { $env:COMFYUI_DIR } else { "$env:USERPROFILE\Documents\ComfyUI" }
if (-not (Test-Path $comfyDir)) {
    # Try common locations
    foreach ($d in @("$env:USERPROFILE\ComfyUI", "$env:USERPROFILE\Documents\ComfyUI", "C:\ComfyUI")) {
        if (Test-Path $d) { $comfyDir = $d; break }
    }
}

try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8188/" -UseBasicParsing -TimeoutSec 3
    if ($resp.StatusCode -eq 200) {
        Info "ComfyUI 已运行在 127.0.0.1:8188"
    }
} catch {
    Warn "ComfyUI 未运行。图片生成功能不可用。"
    Write-Host "    安装方法:"
    Write-Host "    git clone https://github.com/comfyanonymous/ComfyUI.git"
    Write-Host "    cd ComfyUI; pip install -r requirements.txt"
    Write-Host ""
    Write-Host "    # 下载模型（约 20GB）："
    Write-Host "    pip install huggingface_hub"
    Write-Host "    huggingface-cli download THUDM/Z-Image-Turbo z_image_turbo_bf16.safetensors --local-dir ./models/unet/"
    Write-Host "    huggingface-cli download THUDM/Z-Image-Turbo ae.safetensors --local-dir ./models/vae/"
    Write-Host "    huggingface-cli download THUDM/Z-Image-Turbo qwen_3_4b.safetensors --local-dir ./models/clip/"
    Write-Host ""
    Write-Host "    启动: python main.py --listen 127.0.0.1 --port 8188"
}

# Check workflow models
Write-Host ">>> 检查 ComfyUI 模型..."
$models = @(
    @{Path="models\unet\z_image_turbo_bf16.safetensors"; Name="UNet (主生成模型)"},
    @{Path="models\vae\ae.safetensors"; Name="VAE"},
    @{Path="models\clip\qwen_3_4b.safetensors"; Name="CLIP (文本编码器)"}
)
$missingModels = @()
foreach ($m in $models) {
    $fullPath = Join-Path $comfyDir $m.Path
    if (Test-Path $fullPath) {
        Info "模型就绪: $($m.Name)"
    } else {
        Warn "缺少模型: $($m.Name) -> $fullPath"
        $missingModels += $m
    }
}

if ($missingModels.Count -gt 0) {
    Write-Host ""
    Warn "缺少 ComfyUI 模型，图片生成将无法工作。"
    Write-Host "    下载地址: https://huggingface.co/THUDM/Z-Image-Turbo"
    Write-Host "    安装命令:"
    Write-Host "    pip install huggingface_hub"
    foreach ($m in $missingModels) {
        $fname = Split-Path $m.Path -Leaf
        $subdir = Split-Path $m.Path -Parent
        Write-Host "    huggingface-cli download THUDM/Z-Image-Turbo $fname --local-dir $comfyDir\$subdir\"
    }
}

# ── 4. 生成 .env ────────────────────────────────────────────
Write-Host ">>> 检查配置..."
if (-not (Test-Path ".env")) {
    Warn ".env 不存在，正在创建默认配置..."
    @"
END_POINT=http://127.0.0.1:11434/v1
API_KEY=ollama
OREO_CHAT_MODEL=qwen3-vl:8b
OREO_DEFAULT_MODEL_ID=ollama-default
OREO_BIND_HOST=0.0.0.0
OREO_BIND_PORT=8000
OREO_COMFY_CONFIG=config.yaml
OREO_OUTPUT_DIR=outputs
OREO_AUTH_SECRET=
"@ | Out-File -FilePath ".env" -Encoding UTF8
}

# 检查 OREO_AUTH_SECRET
$envContent = Get-Content ".env" -Raw -ErrorAction SilentlyContinue
if ($envContent -notmatch "OREO_AUTH_SECRET=." -or $envContent -match "OREO_AUTH_SECRET=`r?`n" -or $envContent -match "OREO_AUTH_SECRET=$") {
    $secret = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 64 | ForEach-Object { [char]$_ })
    if ($envContent -match "OREO_AUTH_SECRET=") {
        $newContent = $envContent -replace "OREO_AUTH_SECRET=.*", "OREO_AUTH_SECRET=$secret"
        $newContent | Out-File -FilePath ".env" -Encoding UTF8
    } else {
        Add-Content ".env" "OREO_AUTH_SECRET=$secret"
    }
    Info "已生成 OREO_AUTH_SECRET"
}

# ── 5. 拉取 Cloudflare Tunnel 镜像 ──────────────────────────
Write-Host ">>> 拉取 cloudflared 镜像..."
docker pull cloudflare/cloudflared:latest 2>&1 | Out-Null
if ($LASTEXITCODE -eq 0) {
    $cloudflaredOk = $true
    Info "cloudflared 镜像就绪"
} else {
    $cloudflaredOk = $false
    Warn "cloudflared 拉取失败（可能网络问题），外网隧道不可用"
}

# ── 6. 启动服务 ─────────────────────────────────────────────
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  启动 Oreo" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

if ($cloudflaredOk) {
    Write-Host ">>> 使用 tunnel 模式（外网可访问）..."
    docker compose --profile tunnel up --build -d 2>&1 | Out-Null
    Start-Sleep -Seconds 5
    $logs = docker compose --profile tunnel logs cloudflared 2>&1 | Out-String
    if ($logs -match 'https://[a-z0-9-]+\.trycloudflare\.com') {
        Info "外网地址: $($matches[0])"
    }
} else {
    Write-Host ">>> 使用本地模式..."
    docker compose up --build -d 2>&1 | Out-Null
}

Write-Host ""
Info "本地地址: http://127.0.0.1:8000/app"
Info "健康检查: http://127.0.0.1:8000/api/comfy/health"
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  部署完成！" -ForegroundColor Cyan
Write-Host "  确保以下服务在运行:"
Write-Host "    1. Ollama    (127.0.0.1:11434)"
Write-Host "    2. ComfyUI   (127.0.0.1:8188)"
Write-Host "    3. Oreo      (127.0.0.1:8000)"
Write-Host "========================================" -ForegroundColor Cyan

pause
