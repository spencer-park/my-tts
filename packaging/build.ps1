<#
.SYNOPSIS
    Builds the Windows app folder of MyTTS (packaging\output\dist\MyTTS) and checks that it starts.

.DESCRIPTION
    1. Checks the Python interpreter: version, PyInstaller and the TTS packages.
    2. With -VoiceFolder, validates the voice folder before the long build.
    3. Writes the app icon to packaging\output\mytts.ico.
    4. Runs PyInstaller with packaging\mytts.spec (work files in packaging\output\build).
    5. Runs "MyTTS.exe --self-test" with a fresh temporary data folder and shows the log.
    6. With -VoiceFolder, copies the voice to dist\MyTTS\voices\<folder name>.
    7. With -Zip, packs dist\MyTTS into packaging\output\MyTTS-<version>-<cpu|cuda>.zip.

    The build uses whatever torch the interpreter has: the PyPI wheel is CPU-only on Windows. For an
    NVIDIA build, install torch and torchaudio from https://download.pytorch.org/whl/cu128 into a
    separate environment and pass its python.exe with -Python.

.PARAMETER Python
    python.exe with requirements.txt, requirements-nodeps.txt and PyInstaller installed.
    Default: .venv\Scripts\python.exe in the repository.

.PARAMETER VoiceFolder
    Optional fine-tuned checkpoint folder (checkpoint-epoch-N) to ship next to MyTTS.exe.

.PARAMETER Zip
    Also create a zip archive of the app folder (ZIP64, so it may exceed 4 GB).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1 -VoiceFolder D:\train\output\checkpoint-epoch-9 -Zip
#>
[CmdletBinding()]
param(
    # Empty means the default; Windows PowerShell leaves $PSScriptRoot unset in the defaults here.
    [string]$Python = "",
    [string]$VoiceFolder = "",
    [switch]$Zip
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
}
$SrcDir = Join-Path $RepoRoot "src"
$SpecFile = Join-Path $PSScriptRoot "mytts.spec"
$OutputDir = Join-Path $PSScriptRoot "output"
$IconFile = Join-Path $OutputDir "mytts.ico"
$DistRoot = Join-Path $OutputDir "dist"
$WorkRoot = Join-Path $OutputDir "build"
$AppDir = Join-Path $DistRoot "MyTTS"
$AppExe = Join-Path $AppDir "MyTTS.exe"
$SelfTestTimeoutSeconds = 900
$LogLinesShown = 25

# Python snippets run with -c. Windows PowerShell does not escape double quotes in native
# arguments, so they only use single quotes.
$CheckInterpreterCode = @'
import importlib.util, platform, struct, sys
sys.path.insert(0, sys.argv[1])
required = ('PyInstaller', 'PySide6', 'numpy', 'scipy', 'torch', 'torchaudio', 'transformers', 'accelerate',
            'qwen_tts', 'librosa', 'onnxruntime', 'sox', 'einops', 'soundfile', 'sounddevice')
problems = []
if sys.version_info < (3, 12) or struct.calcsize('P') != 8:
    problems.append('a 64-bit Python 3.12 or newer is required, found ' + platform.python_version())
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    problems.append('missing packages: ' + ', '.join(missing))
if problems:
    sys.exit('Unsuitable interpreter ' + sys.executable + ': ' + '; '.join(problems))
import PyInstaller, torch, mytts
print('python=' + platform.python_version())
print('pyinstaller=' + PyInstaller.__version__)
print('torch=' + torch.__version__)
print('flavor=' + ('cuda' if torch.version.cuda else 'cpu'))
print('version=' + mytts.__version__)
'@

$CheckVoiceCode = @'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from mytts.voices import VoiceFolderError, inspect_voice_folder
try:
    info = inspect_voice_folder(Path(sys.argv[2]))
except VoiceFolderError as exc:
    sys.exit('Not a usable voice folder: ' + str(exc))
print('Voice folder OK: speaker ' + ', '.join(info.speakers) + ', model size ' + (info.model_size or 'unknown'))
'@

$ZipCode = @'
import os, sys, zipfile
app_dir, archive = sys.argv[1], sys.argv[2]
base = os.path.dirname(app_dir)
partial = archive + '.partial'
count = 0
with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                     allowZip64=True, strict_timestamps=False) as archive_file:
    for root, dirs, files in os.walk(app_dir):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            archive_file.write(path, os.path.relpath(path, base))
            count += 1
os.replace(partial, archive)
print('Zipped ' + str(count) + ' files, ' + format(os.path.getsize(archive) / 2**30, '.2f') + ' GB')
'@

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Invoke-Python {
    <# Runs the build interpreter; throws if it fails. stderr is printed. stdout is printed, or
       returned as lines with -Capture. #>
    param(
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage,
        [switch]$Capture
    )
    # Windows PowerShell turns every stderr line of a native program into an error record, which
    # "Stop" would treat as fatal (PyInstaller logs to stderr). Print those lines as plain text.
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $lines = @(& $script:PythonExe @Arguments 2>&1 | ForEach-Object {
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    Write-Host $_.ToString()
                } elseif ($Capture) {
                    $_
                } else {
                    Write-Host $_
                }
            })
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit code $exitCode)"
    }
    return $lines
}

function Invoke-SelfTest {
    <# Runs MyTTS.exe --self-test with a fresh data folder; returns the "Self-test passed" log line. #>
    $dataDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mytts-selftest-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $dataDir | Out-Null
    $logFile = Join-Path $dataDir "local\logs\mytts.log"

    # MyTTS.exe is a windowed program: "&" would not wait for it, so start it as a process.
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $AppExe
    $startInfo.Arguments = "--self-test"
    $startInfo.WorkingDirectory = $AppDir
    $startInfo.UseShellExecute = $false
    $startInfo.EnvironmentVariables["MYTTS_DATA_DIR"] = $dataDir
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $process = [System.Diagnostics.Process]::Start($startInfo)
    try {
        $finished = $process.WaitForExit($SelfTestTimeoutSeconds * 1000)
        if ($finished) {
            $exitCode = $process.ExitCode
        } else {
            $process.Kill()
            $process.WaitForExit()
            $exitCode = $null
        }
    } finally {
        $process.Dispose()
    }
    Write-Host ("Self-test finished in {0:N0} s with exit code {1}" -f $timer.Elapsed.TotalSeconds, $exitCode)

    $logTail = @()
    if (Test-Path -LiteralPath $logFile) {
        $logTail = @(Get-Content -LiteralPath $logFile -Encoding UTF8 -Tail $LogLinesShown)
    }
    Write-Host "Last lines of ${logFile}:"
    foreach ($line in $logTail) {
        Write-Host "    $line"
    }
    $passedLine = @($logTail | Where-Object { $_ -match "Self-test passed" }) | Select-Object -Last 1
    if (-not $finished) {
        throw "The self-test did not finish within $SelfTestTimeoutSeconds s. Data folder kept: $dataDir"
    }
    if ($exitCode -ne 0 -or -not $passedLine) {
        throw "The self-test failed (exit code $exitCode). Data folder kept: $dataDir"
    }
    Remove-Item -LiteralPath $dataDir -Recurse -Force
    return $passedLine
}

$buildTimer = [System.Diagnostics.Stopwatch]::StartNew()

# Resolve the arguments against the caller's folder, before switching to the repository root.
$pythonCommand = Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $pythonCommand) {
    throw "Python interpreter not found: $Python (pass -Python <path to python.exe>)"
}
$script:PythonExe = $pythonCommand.Path
$voicePath = $null
if ($VoiceFolder) {
    $voiceItem = Get-Item -LiteralPath $VoiceFolder -Force -ErrorAction SilentlyContinue
    if (-not $voiceItem -or -not $voiceItem.PSIsContainer) {
        throw "Voice folder not found: $VoiceFolder"
    }
    if (-not $voiceItem.Parent) {
        throw "A drive root cannot be a voice folder: $($voiceItem.FullName)"
    }
    $voicePath = $voiceItem.FullName.TrimEnd("\")
}

$savedPythonPath = $env:PYTHONPATH
$savedPythonIoEncoding = $env:PYTHONIOENCODING
$savedConsoleEncoding = $null
$pushedLocation = $false
try {
    # Read Python's output as UTF-8 so Korean messages (voice check, log) print correctly.
    $env:PYTHONIOENCODING = "utf-8"
    try {
        $savedConsoleEncoding = [Console]::OutputEncoding
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    } catch {
        $savedConsoleEncoding = $null  # no console attached; keep the default
    }
    Push-Location $RepoRoot
    $pushedLocation = $true

    Write-Step "Checking the Python interpreter"
    $info = @{}
    foreach ($line in (Invoke-Python -Arguments @("-c", $CheckInterpreterCode, $SrcDir) -Capture -FailureMessage "The interpreter check failed")) {
        $key, $value = "$line" -split "=", 2
        if ($null -ne $value) {
            $info[$key.Trim()] = $value.Trim()
        }
    }
    foreach ($key in @("python", "pyinstaller", "torch", "flavor", "version")) {
        if (-not $info.ContainsKey($key)) {
            throw "The interpreter check did not report '$key'"
        }
    }
    Write-Host ("{0}: Python {1}, PyInstaller {2}, torch {3} ({4}); MyTTS {5}" -f $script:PythonExe, $info.python, $info.pyinstaller, $info.torch, $info.flavor, $info.version)

    if ($voicePath) {
        # Checked before the build, so a wrong folder fails in seconds instead of minutes.
        Write-Step "Checking the voice folder"
        Invoke-Python -Arguments @("-c", $CheckVoiceCode, $SrcDir, $voicePath) -FailureMessage "Voice folder check failed for $voicePath"
    }

    Write-Step "Writing the app icon"
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
    $env:PYTHONPATH = $SrcDir
    try {
        Invoke-Python -Arguments @("-m", "mytts.ui.icon", $IconFile) -FailureMessage "Could not write the app icon"
    } finally {
        $env:PYTHONPATH = $savedPythonPath
    }

    Write-Step "Running PyInstaller (takes several minutes)"
    $pyinstallerTimer = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-Python -Arguments @("-m", "PyInstaller", $SpecFile, "--noconfirm", "--clean", "--distpath", $DistRoot, "--workpath", $WorkRoot) -FailureMessage "PyInstaller failed"
    Write-Host ("PyInstaller finished in {0:N1} min. Missing-module report: {1}" -f $pyinstallerTimer.Elapsed.TotalMinutes, (Join-Path $WorkRoot "mytts\warn-mytts.txt"))
    if (-not (Test-Path -LiteralPath $AppExe)) {
        throw "PyInstaller did not produce $AppExe"
    }

    Write-Step "Running the self-test of the built app"
    $selfTestLine = Invoke-SelfTest

    if ($voicePath) {
        Write-Step "Adding the voice folder"
        $voicesDir = Join-Path $AppDir "voices"
        $voiceTarget = Join-Path $voicesDir (Split-Path -Leaf $voicePath)
        New-Item -ItemType Directory -Force -Path $voicesDir | Out-Null
        if (Test-Path -LiteralPath $voiceTarget) {
            Remove-Item -LiteralPath $voiceTarget -Recurse -Force
        }
        Copy-Item -LiteralPath $voicePath -Destination $voiceTarget -Recurse -Force
        Write-Host "Copied to $voiceTarget"
    }

    $archive = $null
    if ($Zip) {
        Write-Step "Creating the zip archive"
        $archive = Join-Path $OutputDir ("MyTTS-{0}-{1}.zip" -f $info.version, $info.flavor)
        Invoke-Python -Arguments @("-c", $ZipCode, $AppDir, $archive) -FailureMessage "Could not create $archive"
    }

    Write-Step ("Done in {0:N1} min" -f $buildTimer.Elapsed.TotalMinutes)
    $appFiles = @(Get-ChildItem -LiteralPath $AppDir -Recurse -File -Force)
    $appBytes = ($appFiles | Measure-Object -Property Length -Sum).Sum
    Write-Host ("App folder: {0} ({1:N2} GB, {2} files)" -f $AppDir, ($appBytes / 1GB), $appFiles.Count)
    Write-Host "Executable: $AppExe"
    if ($archive) {
        Write-Host ("Archive:    {0} ({1:N2} GB)" -f $archive, ((Get-Item -LiteralPath $archive).Length / 1GB))
    }
    Write-Host "Self-test:  $selfTestLine"
} finally {
    if ($pushedLocation) {
        Pop-Location
    }
    $env:PYTHONPATH = $savedPythonPath
    $env:PYTHONIOENCODING = $savedPythonIoEncoding
    if ($savedConsoleEncoding) {
        try {
            [Console]::OutputEncoding = $savedConsoleEncoding
        } catch {
            Write-Verbose "Could not restore the console encoding"
        }
    }
}
