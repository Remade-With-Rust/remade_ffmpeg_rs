# Windows half of the NVENC layout proof. Developer tool, never part of the build.
#
#   powershell -File tools\nvenc\dump.ps1 [-Header <dir holding include\ffnvcodec>]
#
# Compiles layout_dump.c against the real header with MSVC (cl.exe from the
# Visual Studio Build Tools, found through vswhere) and writes
# crates\rusty_nvenc\src\abi\layout\windows_x86_64.in.
#
# Run tools/nvenc/dump.sh first (on Linux or WSL): it fetches the pinned header
# into tools/nvenc/.hdr and generates enums.inc.c, which this script reuses.
param([string]$Header = "$PSScriptRoot\.hdr")

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$api = Join-Path $Header 'include\ffnvcodec\nvEncodeAPI.h'
if (-not (Test-Path $api)) { throw "header not found: $api (run dump.sh first, or pass -Header)" }
$want = 'ffd219487aba9f2318989eb62657aae2f7ee984dfea6d245f81ae4f29d21c153'
$got = (Get-FileHash -Algorithm SHA256 $api).Hash.ToLower()
if ($got -ne $want) { throw "nvEncodeAPI.h sha256 is $got, want $want" }
$cuda = Join-Path $Header 'include\ffnvcodec\dynlink_cuda.h'
$wantCuda = 'd8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1'
$gotCuda = (Get-FileHash -Algorithm SHA256 $cuda).Hash.ToLower()
if ($gotCuda -ne $wantCuda) { throw "dynlink_cuda.h sha256 is $gotCuda, want $wantCuda" }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -property installationPath
if (-not $vs) { throw 'no Visual Studio installation found by vswhere' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("nvenc-layout-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $tmp | Out-Null
$exe = Join-Path $tmp 'layout_dump.exe'
$out = Join-Path $repo 'crates\rusty_nvenc\src\abi\layout\windows_x86_64.in'
try {
    $build = "`"$vcvars`" >nul && cl /nologo /W3 /std:c11 /I `"$Header\include`" " +
        "`"$PSScriptRoot\layout_dump.c`" /Fo`"$tmp\\`" /Fe`"$exe`" >nul"
    cmd /c $build
    if ($LASTEXITCODE -ne 0) { throw "cl failed with exit code $LASTEXITCODE" }
    # cmd redirection, not PowerShell's: the dump must stay UTF-8 without a BOM.
    cmd /c "`"$exe`" > `"$out`""
    if ($LASTEXITCODE -ne 0) { throw "layout_dump.exe failed with exit code $LASTEXITCODE" }
    Write-Host "wrote $out ($((Get-Content $out | Measure-Object -Line).Lines) lines)"
}
finally {
    Remove-Item -Recurse -Force $tmp -Confirm:$false
}
