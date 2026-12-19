<#
.SYNOPSIS
  Sync the git work tree into the non-git Windows build tree (default C:\mt\mbufo-latest).

.DESCRIPTION
  The MinGW/clang toolchain needs an ASCII-only path, so the Windows build runs
  from a plain copy of the work tree. This script keeps that copy in step:

    * copies every file whose content differs (size, then SHA-256),
    * sets LastWriteTime = now on each copied file. Copy-Item/robocopy keep the
      source mtime, so an older source file would otherwise look up to date to
      ninja and silently skip the rebuild,
    * never deletes anything; files only present in the destination are listed,
    * skips .git and build/.

  Run with -DryRun first to see what would change.

.EXAMPLE
  powershell -File tools\windows\sync-build-tree.ps1 -DryRun
  powershell -File tools\windows\sync-build-tree.ps1
#>
[CmdletBinding()]
param(
  [string]$Source,
  [string]$Dest = 'C:\mt\mbufo-latest',
  [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if (-not $Source) {
  $here = Split-Path -Parent $MyInvocation.MyCommand.Path
  $Source = (Resolve-Path (Join-Path $here '..\..')).Path
}
if (-not (Test-Path $Dest)) { throw "destination not found: $Dest" }

$skipTop = @('.git', 'build')
$srcRoot = $Source.TrimEnd('\')
$dstRoot = $Dest.TrimEnd('\')

function Get-RelFiles([string]$root) {
  Get-ChildItem -LiteralPath $root -Recurse -File -Force | ForEach-Object {
    $rel = $_.FullName.Substring($root.Length + 1)
    $top = $rel.Split('\')[0]
    if ($skipTop -notcontains $top) { [pscustomobject]@{ Rel = $rel; File = $_ } }
  }
}

$sha = [System.Security.Cryptography.SHA256]::Create()
function Get-NormHash([string]$path) {
  $bytes = [System.IO.File]::ReadAllBytes($path)
  $text = [System.Text.Encoding]::GetEncoding(28591).GetString($bytes).Replace("`r`n", "`n")
  [System.BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::GetEncoding(28591).GetBytes($text)))
}

$src = Get-RelFiles $srcRoot
$dstIndex = @{}
Get-RelFiles $dstRoot | ForEach-Object { $dstIndex[$_.Rel] = $_.File }

$changed = New-Object System.Collections.Generic.List[string]
$added = New-Object System.Collections.Generic.List[string]
$srcSet = @{}
foreach ($e in $src) {
  $srcSet[$e.Rel] = $true
  $d = $dstIndex[$e.Rel]
  if ($null -eq $d) { $added.Add($e.Rel); continue }
  # The work tree is CRLF (core.autocrlf) while the build tree may be LF:
  # compare content with CR/LF differences ignored so a line-ending-only
  # difference does not touch the file and force a rebuild.
  if ((Get-NormHash $e.File.FullName) -ne (Get-NormHash $d.FullName)) { $changed.Add($e.Rel) }
}
$destOnly = @($dstIndex.Keys | Where-Object { -not $srcSet.ContainsKey($_) })

"changed: $($changed.Count)  new: $($added.Count)  dest-only (kept): $($destOnly.Count)"
$changed | ForEach-Object { "  M $_" }
$added | ForEach-Object { "  A $_" }
$destOnly | Select-Object -First 20 | ForEach-Object { "  ? $_ (only in destination, not touched)" }
if ($destOnly.Count -gt 20) { "  ... $($destOnly.Count - 20) more dest-only files" }

if ($DryRun) { 'dry run: nothing copied'; return }

$now = Get-Date
foreach ($rel in @($changed) + @($added)) {
  $to = Join-Path $dstRoot $rel
  New-Item -ItemType Directory -Force -Path (Split-Path $to) | Out-Null
  Copy-Item -LiteralPath (Join-Path $srcRoot $rel) -Destination $to -Force
  (Get-Item -LiteralPath $to).LastWriteTime = $now
}
"synced $($changed.Count + $added.Count) file(s) into $dstRoot"
