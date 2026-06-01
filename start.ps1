# ════════════════════════════════════════════════════════════════════════
#  RAG System — Start Script (Windows PowerShell)
# ════════════════════════════════════════════════════════════════════════
[CmdletBinding()]
param()

# ── CONFIG ──────────────────────────────────────────────────────────────
if (-not $env:TEXT_EMBED_MODEL_PATH) {
    $env:TEXT_EMBED_MODEL_PATH = "C:\Users\$env:USERNAME\Downloads\nomic-embed-text-v2-moe.Q8_0.gguf"
}
if (-not $env:VISION_EMBED_MODEL) {
    $env:VISION_EMBED_MODEL = "nomic-ai/nomic-embed-vision-v1.5"
}
if (-not $env:LLM_MODEL) {
    $env:LLM_MODEL = "qwen3:14b"
}
if (-not $env:OLLAMA_HOST) {
    $env:OLLAMA_HOST = "http://localhost:11434"
}
if (-not $env:CHROMA_DB_PATH) {
    $env:CHROMA_DB_PATH = Join-Path $PSScriptRoot "data\chroma_db"
}
if (-not $env:HF_CACHE_DIR) {
    $env:HF_CACHE_DIR = ""
}
if (-not $env:HOST)  { $env:HOST  = "127.0.0.1" }
if (-not $env:PORT)  { $env:PORT  = "7860"       }
if (-not $env:MAX_UPLOAD_MB) { $env:MAX_UPLOAD_MB = "100" }

$PYTHON = if ($env:PYTHON) { $env:PYTHON } else { "python" }

# ── VALIDATION ─────────────────────────────────────────────────────────
Write-Host ""
Write-Host "══════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "  RAG System — Starting" -ForegroundColor Cyan
Write-Host "══════════════════════════════════════════" -ForegroundColor Cyan

if (-not (Test-Path $env:TEXT_EMBED_MODEL_PATH)) {
    Write-Host "❌  ERROR: GGUF file not found: $($env:TEXT_EMBED_MODEL_PATH)" -ForegroundColor Red
    exit 1
}

Write-Host "✅  Text embed model : $($env:TEXT_EMBED_MODEL_PATH)"
Write-Host "    LLM model         : $($env:LLM_MODEL)  (via Ollama at $($env:OLLAMA_HOST))"
Write-Host "    Server            : http://$($env:HOST):$($env:PORT)"
Write-Host ""

New-Item -ItemType Directory -Force -Path $env:CHROMA_DB_PATH | Out-Null

# ── Check Ollama (simple test) ─────────────────────────────────────────
Write-Host "🔍  Checking Ollama…"
$ollamaOk = $false
try {
    $response = Invoke-WebRequest -Uri "$($env:OLLAMA_HOST)/api/tags" -TimeoutSec 5 -UseBasicParsing -ErrorAction Stop
    $ollamaOk = $true
    Write-Host "✅  Ollama reachable" -ForegroundColor Green
    $tags = ($response.Content | ConvertFrom-Json).models.name
    if ($tags -notcontains $env:LLM_MODEL) {
        Write-Host "⚠  Model '$($env:LLM_MODEL)' not found — pulling now…" -ForegroundColor Yellow
        & ollama pull $env:LLM_MODEL
    } else {
        Write-Host "✅  Model '$($env:LLM_MODEL)' is available" -ForegroundColor Green
    }
}
catch {
    Write-Host "⚠  Ollama not reachable. Start it with: ollama serve" -ForegroundColor Yellow
    Write-Host "    Then pull model: ollama pull $($env:LLM_MODEL)" -ForegroundColor Yellow
}

# ── Python dependencies ───────────────────────────────────────────────
Write-Host ""
Write-Host "🔍  Checking Python dependencies…"
Set-Location $PSScriptRoot
$check = & $PYTHON -c "import flask, chromadb, PIL, fitz, transformers, llama_cpp, numpy" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "📦  Installing missing dependencies…" -ForegroundColor Yellow
    & $PYTHON -m pip install -r requirements.txt
}
Write-Host "✅  Dependencies OK" -ForegroundColor Green

# ── Launch ────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "🚀  Launching RAG server at http://$($env:HOST):$($env:PORT) …" -ForegroundColor Green
Write-Host "    Press Ctrl+C to stop."
Write-Host ""
& $PYTHON server.py --host $env:HOST --port $env:PORT