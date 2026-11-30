param(
    [string]$PythonExecutable = 'python',
    [switch]$Compile
)

$ErrorActionPreference = 'Stop'
$packageDirectory = $PSScriptRoot
$workspaceDirectory = Split-Path -Parent $packageDirectory
$environmentDirectory = Join-Path $workspaceDirectory '.ieee_tc_venv'
$environmentPython = Join-Path $environmentDirectory 'Scripts\python.exe'
$dependencyCache = Join-Path $workspaceDirectory '.pip_cache'
$env:PIP_CACHE_DIR = $dependencyCache
$env:PYTHONDONTWRITEBYTECODE = '1'

if (-not (Test-Path -LiteralPath $environmentPython -PathType Leaf)) {
    $creatorVersion = (& $PythonExecutable -c 'import platform; print(platform.python_version())').Trim()
    if ($LASTEXITCODE -ne 0 -or $creatorVersion -ne '3.12.14') {
        throw 'Python 3.12.14 is required. The -PythonExecutable argument specifies its executable path.'
    }
    & $PythonExecutable -m venv $environmentDirectory
    if ($LASTEXITCODE -ne 0) { throw 'The isolated Python environment could not be created.' }
}

$version = (& $environmentPython -c 'import platform; print(platform.python_version())').Trim()
if ($version -ne '3.12.14') { throw 'The existing environment does not use Python 3.12.14.' }
& $environmentPython -m pip install -r (Join-Path $packageDirectory 'reproducibility\requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

$workflow = Join-Path $packageDirectory 'reproducibility\run_all.py'
if ($Compile) { & $environmentPython $workflow --compile }
else { & $environmentPython $workflow }
if ($LASTEXITCODE -ne 0) { throw 'The reproduction workflow failed; see the preceding diagnostics.' }
