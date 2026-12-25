# The layout proof for the API versions above 12.1. Developer tool, never part
# of the build.
#
#   powershell -File tools\nvenc\dump_newer.ps1 -Headers <dir>
#
# <dir> holds checkouts of https://github.com/FFmpeg/nv-codec-headers named after
# their tags, n12.2.72.0 and n13.0.19.0. Compiles layout_newer.c against each with
# MSVC and writes crates\rusty_nvenc\src\abi\layout\v12_2.in and v13_0.in. Then run
# linux_layout.py, which asks clang whether Linux x86-64 has the same layout.
param([Parameter(Mandatory = $true)][string]$Headers)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -property installationPath
if (-not $vs) { throw 'no Visual Studio installation found by vswhere' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("nvenc-layout-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $tmp | Out-Null
$exe = Join-Path $tmp 'layout_newer.exe'
try {
    foreach ($v in @(
            @('n12.2.72.0', 'v12_2', '9425f03bc0357c9dcd3bdc6fcbce5c3401899a843b5ac6f9a8faa5cf561c9327'),
            @('n13.0.19.0', 'v13_0', '6cca5db41ba7a3120de9987f9ce5c54ac9089da97a7faa6a3a81fae62b9c4269'))) {
        $include = Join-Path $Headers "$($v[0])\include"
        $got = (Get-FileHash -Algorithm SHA256 "$include\ffnvcodec\nvEncodeAPI.h").Hash.ToLower()
        if ($got -ne $v[2]) { throw "$($v[0]): nvEncodeAPI.h sha256 is $got, want $($v[2])" }
        cmd /c ("`"$vcvars`" >nul && cl /nologo /W3 /std:c11 /I `"$include`" " +
            "`"$PSScriptRoot\layout_newer.c`" /Fo`"$tmp\\`" /Fe`"$exe`"")
        if ($LASTEXITCODE -ne 0) { throw "cl failed with exit code $LASTEXITCODE" }
        $out = Join-Path $repo "crates\rusty_nvenc\src\abi\layout\$($v[1]).in"
        cmd /c "`"$exe`" > `"$out`""
        if ($LASTEXITCODE -ne 0) { throw "layout_newer.exe failed with exit code $LASTEXITCODE" }
        Write-Host "wrote $out"
    }
}
finally {
    Remove-Item -Recurse -Force $tmp -Confirm:$false
}
