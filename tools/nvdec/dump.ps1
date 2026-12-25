# Windows half of the NVDEC layout proof. Developer tool, never part of the build.
#
#   powershell -File tools\nvdec\dump.ps1 [-Header <checkout of nv-codec-headers>]
#
# Compiles layout_dump.c against the real headers with MSVC (cl.exe from the
# Visual Studio Build Tools, found through vswhere) and writes
# crates\rusty_nvdec\src\abi\layout\windows_x86_64.in. Run dump.sh first (on
# Linux or WSL): it fetches the pinned headers and generates fields.inc.c.
param([string]$Header = "$PSScriptRoot\.hdr")

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$want = @{
    'dynlink_cuviddec.h' = '3a0e292708037cc5adeff656aeb42e0bda08d0ba1a39848a40ab6a48b079dc89'
    'dynlink_nvcuvid.h'  = '12d37365b9b1860b07a5e4173e040b6a731a97e169ed883027e5123f760c3003'
    'dynlink_cuda.h'     = 'd8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1'
}
foreach ($name in $want.Keys) {
    $path = Join-Path $Header "include\ffnvcodec\$name"
    if (-not (Test-Path $path)) { throw "header not found: $path (run dump.sh first, or pass -Header)" }
    $got = (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower()
    if ($got -ne $want[$name]) { throw "$name sha256 is $got, want $($want[$name])" }
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'no Visual Studio Build Tools with the x64 C++ compiler found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("nvdec-layout-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $tmp | Out-Null
$exe = Join-Path $tmp 'layout_dump.exe'
$out = Join-Path $repo 'crates\rusty_nvdec\src\abi\layout\windows_x86_64.in'
try {
    $build = "`"$vcvars`" >nul && cl /nologo /W3 /std:c11 /I `"$Header\include`" " +
        "`"$PSScriptRoot\layout_dump.c`" /Fo`"$tmp\\`" /Fe`"$exe`""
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
