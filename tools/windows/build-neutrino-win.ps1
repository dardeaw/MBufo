# One-click Windows HIP build for MBufo (experimental path).
# For newcomers: no manual arch, SDK patching, or env juggling.
#   powershell -ExecutionPolicy Bypass -File tools\windows\build-neutrino-win.ps1
# Env overrides: HIP_PATH (TheRock dist root), VCPKG_ROOT (default C:\vcpkg),
# MBUFO_HIP_ARCH (force arch, e.g. gfx1151; unset = auto-detect via probe).
param(
  [string]$WorkDir = "C:\mbufo-work",
  [switch]$SkipDeps
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$therockUrl = "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1150-10.2.0.tar.gz"

function Step($msg) { Write-Host "== $msg ==" -ForegroundColor Cyan }

if (-not $env:HIP_PATH) { $env:HIP_PATH = "$WorkDir\therock" }
if (-not $env:VCPKG_ROOT) { $env:VCPKG_ROOT = "C:\vcpkg" }
$env:TEMP = "$WorkDir\tmp"; $env:TMP = "$WorkDir\tmp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
New-Item -ItemType Directory -Force $WorkDir | Out-Null

Step "TheRock SDK ($env:HIP_PATH)"
if (-not (Test-Path "$env:HIP_PATH\include\hip\hip_runtime.h")) {
  $tar = "$WorkDir\therock-gfx1150.tar.gz"
  if (-not (Test-Path $tar)) {
    Write-Host "downloading TheRock dist (one-time, ~2GB)..."
    curl.exe -L --fail -o $tar $therockUrl
  }
  New-Item -ItemType Directory -Force $env:HIP_PATH | Out-Null
  tar -xzf $tar -C $env:HIP_PATH
}
python "$repo\tools\windows\patch_sdk_math.py" $env:HIP_PATH

Step "vcpkg dependencies"
if (-not (Test-Path "$env:VCPKG_ROOT\vcpkg.exe")) {
  git clone --depth 1 https://github.com/microsoft/vcpkg.git $env:VCPKG_ROOT
  & "$env:VCPKG_ROOT\bootstrap-vcpkg.bat" -disableMetrics | Out-Null
}
$installed = "$env:VCPKG_ROOT\installed-mbufo\x64-windows\share\icu"
if (-not $SkipDeps -and -not (Test-Path $installed)) {
  Push-Location $repo
  & "$env:VCPKG_ROOT\vcpkg.exe" install --triplet x64-windows --x-install-root="$env:VCPKG_ROOT\installed-mbufo"
  if ($LASTEXITCODE -ne 0) { throw "vcpkg install failed" }
  Pop-Location
} else { Write-Host "deps cached, skipping" }

Step "configure + build (arch auto-detected in CMake when MBUFO_HIP_ARCH unset)"
$buildCmd = @"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set TEMP=$WorkDir\tmp
set TMP=$WorkDir\tmp
cd /d $repo
cmake -S . -B build\windows-hip -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENGINE_ENABLE_HIP=ON -DMBUFO_WINDOWS_HIP_EXPERIMENTAL=ON -DMBUFO_ENABLE_NPU=OFF -DBUILD_TESTING=OFF -DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_HOST_TRIPLET=x64-windows -DVCPKG_CHAINLOAD_TOOLCHAIN_FILE=$repo\cmake\toolchains\windows-therock.cmake -DVCPKG_INSTALLED_DIR=$env:VCPKG_ROOT\installed-mbufo -DHIP_PATH=$env:HIP_PATH
if errorlevel 1 exit /b %errorlevel%
cmake --build build\windows-hip --target mbufo -j 8
exit /b %errorlevel%
"@
$buildCmd | Out-File -Encoding ascii "$WorkDir\_build_inner.cmd"
cmd /c "$WorkDir\_build_inner.cmd"
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "DONE: $repo\build\windows-hip\mbufo.exe" -ForegroundColor Green
