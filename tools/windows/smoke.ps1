<#
.SYNOPSIS
  One-click Windows smoke test for a running MBufo server (default 127.0.0.1:8741).

.DESCRIPTION
  Drives the server purely over HTTP (/health, /admin/load, /admin/eject and the
  OpenAI-style endpoints), so it validates exactly what production serves:
    llm      GPU chat completion (a small GGUF, only if the catalog has one)
    whisper  Whisper-V3-Turbo NPU sidecar        -> /v1/audio/transcriptions
    cohere   Cohere Transcribe 2 Nano sidecar    -> /v1/audio/transcriptions
    asr      Qwen3-ASR-1.7B NPU sidecar          -> /v1/audio/transcriptions
    tts      Qwen3-TTS-1.7B NPU sidecar          -> /v1/audio/speech (voice clone)
    vision   Qwen3.5-4B NPU in-process           -> /v1/vision (chart reading)

  Every NPU model is ejected again after its check so the run leaves the server
  in the state it found it (models that were already loaded are left alone).
  The script never kills processes; it only talks to the server it is pointed at.
  Exit code 0 = every selected check passed, 1 = at least one failed.

.EXAMPLE
  powershell -File tools\windows\smoke.ps1
  powershell -File tools\windows\smoke.ps1 -Only whisper,asr
  powershell -File tools\windows\smoke.ps1 -Base http://127.0.0.1:8741 -Skip vision
#>
[CmdletBinding()]
param(
  [string]$Base = 'http://127.0.0.1:8741',
  [string]$Wav = 'C:\mt\hiptest\jfk.wav',
  [string]$WavText = 'ask not what your country can do for you',
  [string]$Chart = 'C:\mt\hiptest\chart.png',
  [string[]]$Only = @(),
  [string[]]$Skip = @(),
  [int]$WhisperRuns = 3,
  # Qwen3.5-4B reasons before answering; ~200 tokens are needed before every bar value appears.
  [int]$VisionMaxTokens = 200
)

$ErrorActionPreference = 'Continue'
# `powershell -File smoke.ps1 -Only a,b` delivers "a,b" as one string; split it.
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$script:Results = New-Object System.Collections.Generic.List[object]
$script:TmpDir = if (Test-Path 'C:\mt\hiptest') { 'C:\mt\hiptest' } else { $env:TEMP }

function Add-Result([string]$Name, [bool]$Ok, [string]$Detail, [double]$Ms) {
  $script:Results.Add([pscustomobject]@{ Check = $Name; Pass = $Ok; Ms = [math]::Round($Ms); Detail = $Detail })
  $tag = if ($Ok) { 'PASS' } else { 'FAIL' }
  Write-Host ("[{0}] {1,-18} {2,8:N0} ms  {3}" -f $tag, $Name, $Ms, $Detail)
}

function Want([string]$Name) {
  if ($Only.Count -gt 0 -and $Only -notcontains $Name) { return $false }
  return ($Skip -notcontains $Name)
}

function Invoke-Admin([string]$Path, $Body, [int]$TimeoutSec = 900) {
  try {
    return Invoke-RestMethod -Uri "$Base$Path" -Method Post -ContentType 'application/json' `
      -Body ($Body | ConvertTo-Json -Depth 8) -TimeoutSec $TimeoutSec
  } catch {
    return [pscustomobject]@{ error = "$($_.Exception.Message) $($_.ErrorDetails.Message)" }
  }
}

function Get-Catalog {
  try { return Invoke-RestMethod -Uri "$Base/admin/catalog" -TimeoutSec 20 } catch { return $null }
}

function Test-Loaded($Catalog, [string]$Id) {
  if ($null -eq $Catalog) { return $false }
  $row = @($Catalog.models) | Where-Object { $_.id -eq $Id } | Select-Object -First 1
  return ($null -ne $row -and ($row.loaded -eq $true -or $row.running -eq $true))
}

# Load an NPU model, run $Check, then eject it again (unless it was already loaded).
function Invoke-NpuCheck([string]$Name, [string]$Id, [scriptblock]$Check) {
  $cat = Get-Catalog
  $row = @($cat.models) | Where-Object { $_.id -eq $Id } | Select-Object -First 1
  if ($null -eq $row) { Add-Result $Name $false "model '$Id' not in catalog" 0; return }
  $was = Test-Loaded $cat $Id
  $sw = [Diagnostics.Stopwatch]::StartNew()
  if (-not $was) {
    $r = Invoke-Admin '/admin/load' @{ id = $Id }
    if ($r.error) { Add-Result "$Name.load" $false $r.error $sw.Elapsed.TotalMilliseconds; return }
    Add-Result "$Name.load" $true "status=$($r.status) load_ms=$($r.load_ms)" $sw.Elapsed.TotalMilliseconds
  }
  try { & $Check } catch { Add-Result $Name $false $_.Exception.Message 0 }
  if (-not $was) { $null = Invoke-Admin '/admin/eject' @{ id = $Id } 120 }
}

function Post-Wav([string]$Model, [string]$Lang) {
  $args2 = @('-s', '--max-time', '600', '-X', 'POST', "$Base/v1/audio/transcriptions",
    '-F', "file=@$Wav", '-F', "model=$Model")
  if ($Lang) { $args2 += @('-F', "language=$Lang") }
  return (& curl.exe @args2)
}

Write-Host "== MBufo Windows smoke against $Base =="

# --- health ---
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
  $h = Invoke-RestMethod -Uri "$Base/health" -TimeoutSec 10
  Add-Result 'health' ($h.status -eq 'ok') "status=$($h.status)" $sw.Elapsed.TotalMilliseconds
} catch {
  Add-Result 'health' $false $_.Exception.Message $sw.Elapsed.TotalMilliseconds
  Write-Host 'Server is not reachable; aborting.'
  exit 1
}

# --- llm (GPU) ---
if (Want 'llm') {
  $cat = Get-Catalog
  $gguf = @($cat.models) | Where-Object { $_.task -eq 'chat' -and $_.execution_kind -eq 'gguf' } |
    Sort-Object { $_.size_mib } | Select-Object -First 1
  if ($null -eq $gguf) {
    Add-Result 'llm' $false 'no chat GGUF in catalog' 0
  } else {
    $was = $gguf.loaded -eq $true
    $sw = [Diagnostics.Stopwatch]::StartNew()
    if (-not $was) {
      $r = Invoke-Admin '/admin/load' @{ path = $gguf.path; id = $gguf.id; device = 'gpu' }
      if ($r.error) { Add-Result 'llm.load' $false $r.error $sw.Elapsed.TotalMilliseconds }
      else { Add-Result 'llm.load' $true "id=$($gguf.id) load_ms=$($r.load_ms)" $sw.Elapsed.TotalMilliseconds }
    }
    $sw.Restart()
    try {
      $body = @{ model = $gguf.id; max_tokens = 24; temperature = 0
        messages = @(@{ role = 'user'; content = 'Reply with exactly: pong' }) }
      $c = Invoke-RestMethod -Uri "$Base/v1/chat/completions" -Method Post -ContentType 'application/json' `
        -Body ($body | ConvertTo-Json -Depth 6) -TimeoutSec 120
      # Qwen3.5 reasons first, so a short budget may end inside reasoning_content; any
      # generated text proves the GPU decode path works.
      $msg = $c.choices[0].message
      $txt = ([string]$msg.content + [string]$msg.reasoning_content).Trim()
      $tps = [math]::Round([double]$c.usage.completion_tokens_per_second, 1)
      Add-Result 'llm' ($c.usage.completion_tokens -gt 0 -and $txt.Length -gt 0) "model=$($gguf.id) decode=$tps tok/s" $sw.Elapsed.TotalMilliseconds
    } catch { Add-Result 'llm' $false $_.Exception.Message $sw.Elapsed.TotalMilliseconds }
    if (-not $was) { $null = Invoke-Admin '/admin/eject' @{ id = $gguf.id } 120 }
  }
}

# --- whisper ---
if (Want 'whisper') {
  Invoke-NpuCheck 'whisper' 'whisper-turbo-npu' {
    $times = @(); $last = ''
    for ($i = 0; $i -lt $WhisperRuns; $i++) {
      $s = [Diagnostics.Stopwatch]::StartNew()
      $last = Post-Wav 'whisper-turbo-npu' ''
      $times += $s.Elapsed.TotalMilliseconds
    }
    $med = ($times | Sort-Object)[[math]::Floor($times.Count / 2)]
    Add-Result 'whisper' ($last -match [regex]::Escape($WavText)) "median of $WhisperRuns, FLM ref ~1664 ms" $med
  }
}

# --- cohere transcribe ---
if (Want 'cohere') {
  Invoke-NpuCheck 'cohere' 'cohere-transcribe-2-nano-npu' {
    $null = Post-Wav 'cohere-transcribe-2-nano-npu' 'en'
    $s = [Diagnostics.Stopwatch]::StartNew()
    $out = Post-Wav 'cohere-transcribe-2-nano-npu' 'en'
    Add-Result 'cohere' ($out -match [regex]::Escape($WavText)) ([string]$out).Substring(0, [math]::Min(80, ([string]$out).Length)) $s.Elapsed.TotalMilliseconds
  }
}

# --- qwen3-asr ---
if (Want 'asr') {
  Invoke-NpuCheck 'asr' 'qwen3-asr-1.7b-npu' {
    $s = [Diagnostics.Stopwatch]::StartNew()
    $out = Post-Wav 'qwen3-asr-1.7b-npu' 'English'
    Add-Result 'asr' ($out -match [regex]::Escape($WavText)) ([string]$out).Substring(0, [math]::Min(80, ([string]$out).Length)) $s.Elapsed.TotalMilliseconds
  }
}

# --- qwen3-tts (voice clone needs a reference clip) ---
if (Want 'tts') {
  Invoke-NpuCheck 'tts' 'qwen3-tts-1.7b-npu' {
    $bodyFile = Join-Path $script:TmpDir 'smoke-tts-body.json'
    $outFile = Join-Path $script:TmpDir 'smoke-tts-out.wav'
    $payload = @{ model = 'qwen3-tts-1.7b-npu'; input = 'Hello world, this is a text to speech test.'
      language = 'English'; reference_text = $WavText
      reference_audio = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Wav)) }
    ($payload | ConvertTo-Json) | Set-Content -Path $bodyFile -Encoding Ascii
    $s = [Diagnostics.Stopwatch]::StartNew()
    $meta = & curl.exe -s --max-time 900 -X POST "$Base/v1/audio/speech" -H 'Content-Type: application/json' `
      -d "@$bodyFile" -o $outFile -w 'HTTP=%{http_code}'
    $bytes = if (Test-Path $outFile) { [IO.File]::ReadAllBytes($outFile) } else { @() }
    $riff = ($bytes.Length -gt 44) -and ([Text.Encoding]::ASCII.GetString($bytes[0..3]) -eq 'RIFF')
    Add-Result 'tts' ($meta -eq 'HTTP=200' -and $riff -and $bytes.Length -gt 20000) "$meta bytes=$($bytes.Length)" $s.Elapsed.TotalMilliseconds
    Remove-Item $bodyFile -ErrorAction SilentlyContinue
  }
}

# --- vision (Qwen3.5-4B, reads a bar chart) ---
if (Want 'vision') {
  Invoke-NpuCheck 'vision' 'qwen3.5-4b-npu' {
    $s = [Diagnostics.Stopwatch]::StartNew()
    try {
      $body = @{ model = 'qwen3.5-4b-npu'; image = $Chart; max_tokens = $VisionMaxTokens
        prompt = 'List the title and the value of each bar.' }
      $v = Invoke-RestMethod -Uri "$Base/v1/vision" -Method Post -ContentType 'application/json' `
        -Body ($body | ConvertTo-Json -Depth 6) -TimeoutSec 900
      $txt = [string]$v.text
      $ok = ($txt -match '28') -and ($txt -match '83') -and ($txt -match '15')
      Add-Result 'vision' $ok ($txt.Replace("`n", ' ').Substring(0, [math]::Min(80, $txt.Length))) $s.Elapsed.TotalMilliseconds
    } catch { Add-Result 'vision' $false $_.Exception.Message $s.Elapsed.TotalMilliseconds }
  }
}

Write-Host ''
$script:Results | Format-Table Check, Pass, Ms, Detail -AutoSize | Out-String -Width 200 | Write-Host
$failed = @($script:Results | Where-Object { -not $_.Pass }).Count
if ($failed -eq 0) { Write-Host 'SMOKE PASS' ; exit 0 }
Write-Host "SMOKE FAIL ($failed)"; exit 1
