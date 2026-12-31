<#
.SYNOPSIS
Build Meeting Transcriber into a Windows folder and a per-user installer.

.DESCRIPTION
Runs the whole packaging pipeline from the project folder:
  1. Generates the app icon and version resource from core.__version__.
  2. Runs PyInstaller into build\pyinstaller and dist\MeetingTranscriber.
  3. Copies the local faster-whisper models (base.en + tiny.en) into
     dist\MeetingTranscriber\models so the installed app needs no internet
     and no Hugging Face cache.
  4. Compiles packaging\MeetingTranscriber.iss with Inno Setup (ISCC) into
     dist\installer\MeetingTranscriber-Setup-<version>.exe.

Requirements:
  - .venv with pyinstaller installed
  - Inno Setup 6 (ISCC.exe). Set $env:ISCC to its path or install it in a
    default location.
  - Models in the Hugging Face cache ($env:USERPROFILE\.cache\huggingface\hub)
    or a folder given with $env:MT_HF_CACHE.

.EXAMPLE
.\packaging\build.ps1
#>

param(
    [switch]$SkipInstaller,
    [switch]$SkipModels
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "Python not found at $python. Run this from the project with its .venv folder."
}

function Find-Iscc {
    $candidates = @()
    if ($env:ISCC) { $candidates += $env:ISCC }
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    $candidates += (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe')
    $candidates += (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe')
    $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    return $null
}

# ---------------------------------------------------------------- 1. assets
Write-Host '== 1/4 Generating icon and version resource ==' -ForegroundColor Cyan
$assetOutput = & $python (Join-Path $PSScriptRoot 'make_assets.py')
if ($LASTEXITCODE -ne 0) { throw 'make_assets.py failed.' }
$versionLine = ($assetOutput | Select-String -Pattern '^version=' | Select-Object -First 1).Line
$version = $versionLine.Substring('version='.Length).Trim()
Write-Host "App version: $version"

# ------------------------------------------------------------- 2. pyinstaller
Write-Host '== 2/4 Running PyInstaller ==' -ForegroundColor Cyan
$distDir = Join-Path $root 'dist'
$workDir = Join-Path $root 'build\pyinstaller'
& $python -m PyInstaller --noconfirm --clean --distpath $distDir --workpath $workDir (Join-Path $PSScriptRoot 'meeting_transcriber.spec')
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
$appDir = Join-Path $distDir 'MeetingTranscriber'
$exePath = Join-Path $appDir 'MeetingTranscriber.exe'
if (-not (Test-Path $exePath)) { throw "PyInstaller did not produce $exePath." }
Write-Host "Built: $exePath"

# ------------------------------------------------------------- 3. models
if (-not $SkipModels) {
    Write-Host '== 3/4 Copying bundled speech models ==' -ForegroundColor Cyan
    $cacheRoot = if ($env:MT_HF_CACHE) { $env:MT_HF_CACHE } else { Join-Path $env:USERPROFILE '.cache\huggingface\hub' }
    $modelsDir = Join-Path $appDir 'models'
    if (Test-Path $modelsDir) { Remove-Item -Recurse -Force $modelsDir }
    $modelFiles = @('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt')
    foreach ($name in @('base.en', 'tiny.en')) {
        $snapRoot = Join-Path $cacheRoot "models--Systran--faster-whisper-$name\snapshots"
        $snapshot = $null
        if (Test-Path $snapRoot) {
            $snapshot = Get-ChildItem $snapRoot -Directory | Where-Object {
                Test-Path (Join-Path $_.FullName 'model.bin')
            } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        }
        if (-not $snapshot) {
            throw "Model '$name' was not found in $snapRoot. Run the app once so it downloads to the cache, or set MT_HF_CACHE."
        }
        $target = Join-Path $modelsDir $name
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        foreach ($file in $modelFiles) {
            $source = Join-Path $snapshot.FullName $file
            if (-not (Test-Path $source)) { throw "Missing $file in $($snapshot.FullName)." }
            Copy-Item -LiteralPath $source -Destination (Join-Path $target $file) -Force
        }
        $sizeMb = [math]::Round(((Get-ChildItem $target -File | Measure-Object Length -Sum).Sum / 1MB), 1)
        Write-Host "  bundled $name ($sizeMb MB)"
    }
} else {
    Write-Host '== 3/4 Skipping models (-SkipModels) ==' -ForegroundColor Yellow
}

# ------------------------------------------------------------ 4. installer
if ($SkipInstaller) {
    Write-Host '== 4/4 Skipping installer (-SkipInstaller) ==' -ForegroundColor Yellow
} else {
    Write-Host '== 4/4 Building installer with Inno Setup ==' -ForegroundColor Cyan
    $iscc = Find-Iscc
    if (-not $iscc) {
        throw 'ISCC.exe (Inno Setup 6) was not found. Install Inno Setup or set $env:ISCC to ISCC.exe.'
    }
    Write-Host "Using $iscc"
    & $iscc "/DMyAppVersion=$version" (Join-Path $PSScriptRoot 'MeetingTranscriber.iss')
    if ($LASTEXITCODE -ne 0) { throw 'Inno Setup failed.' }
    $installer = Join-Path $distDir "installer\MeetingTranscriber-Setup-$version.exe"
    if (-not (Test-Path $installer)) { throw "Installer was not created at $installer." }
    $installerMb = [math]::Round((Get-Item $installer).Length / 1MB, 1)
    Write-Host ''
    Write-Host "Installer ready: $installer ($installerMb MB)" -ForegroundColor Green
}

$totalMb = [math]::Round(((Get-ChildItem $appDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
Write-Host "App folder: $appDir ($totalMb MB)"
