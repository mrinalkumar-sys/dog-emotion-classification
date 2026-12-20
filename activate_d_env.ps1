# Activates .venv and pins all project caches, downloads, and temp dirs to Drive D.
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CacheRoot = Join-Path $ProjectRoot ".cache"
$TmpRoot = Join-Path $ProjectRoot ".tmp"

$EnvDirs = @{
    "XDG_CACHE_HOME"          = $CacheRoot
    "TORCH_HOME"              = (Join-Path $CacheRoot "torch")
    "TORCHINDUCTOR_CACHE_DIR" = (Join-Path $CacheRoot "torchinductor")
    "TRITON_CACHE_DIR"        = (Join-Path $CacheRoot "triton")
    "CUDA_CACHE_PATH"         = (Join-Path $CacheRoot "cuda")
    "HF_HOME"                 = (Join-Path $CacheRoot "huggingface")
    "MPLCONFIGDIR"            = (Join-Path $CacheRoot "matplotlib")
    "PIP_CACHE_DIR"           = (Join-Path $CacheRoot "pip")
    "TEMP"                    = $TmpRoot
    "TMP"                     = $TmpRoot
    "TMPDIR"                  = $TmpRoot
}

foreach ($k in $EnvDirs.Keys) {
    $dir = $EnvDirs[$k]
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Set-Item -Path "Env:$k" -Value $dir
}
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

# Activate virtual environment in this session
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass | Out-Null
& (Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1")

Write-Host "Drive-D environment ready. TORCH_HOME=$env:TORCH_HOME | TEMP=$env:TEMP | PIP_CACHE_DIR=$env:PIP_CACHE_DIR" -ForegroundColor Green
