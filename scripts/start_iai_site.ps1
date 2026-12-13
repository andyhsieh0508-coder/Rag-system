$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
$stdoutPath = Join-Path $env:TEMP "news-rag-iai.stdout.log"
$stderrPath = Join-Path $env:TEMP "news-rag-iai.stderr.log"
$healthUrl = "http://127.0.0.1:8080/health/ready"
$siteUrl = "http://127.0.0.1:8080/"

if (-not (Test-Path -LiteralPath $pythonPath)) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "找不到 .venv\Scripts\python.exe，請先建立專案虛擬環境。",
        "新聞 RAG 啟動失敗"
    ) | Out-Null
    exit 1
}

try {
    Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 | Out-Null
    Start-Process -FilePath $siteUrl
    exit 0
} catch {
    # No ready server is running yet; start the project below.
}

$previousPythonPath = $env:PYTHONPATH
$previousPythonUtf8 = $env:PYTHONUTF8
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"

Start-Process `
    -FilePath $pythonPath `
    -ArgumentList @(
        "-X", "utf8", "-m", "news_rag.interfaces.cli",
        "serve", "--host", "127.0.0.1", "--port", "8080"
    ) `
    -WorkingDirectory $projectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath

$env:PYTHONPATH = $previousPythonPath
$env:PYTHONUTF8 = $previousPythonUtf8

for ($attempt = 0; $attempt -lt 120; $attempt++) {
    try {
        Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 | Out-Null
        Start-Process -FilePath $siteUrl
        exit 0
    } catch {
        Start-Sleep -Seconds 1
    }
}

Add-Type -AssemblyName PresentationFramework
[System.Windows.MessageBox]::Show(
    "服務在 120 秒內未完成啟動。請查看 $stderrPath",
    "新聞 RAG 啟動失敗"
) | Out-Null
exit 1
