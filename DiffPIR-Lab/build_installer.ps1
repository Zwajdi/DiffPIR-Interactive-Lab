param(
    [switch]$IncludeLocalCheckpoints
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$InnoCompiler = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
if ($InnoCompiler) {
    $CompilerPath = $InnoCompiler.Source
} else {
    $ProgramFilesX86 = [Environment]::GetEnvironmentVariable("ProgramFiles(x86)")
    $CompilerCandidates = @(
        (Join-Path $ProgramFilesX86 "Inno Setup 7\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 7\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 7\ISCC.exe"),
        (Join-Path $ProgramFilesX86 "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($uninstallRoot in @(
        "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"
    )) {
        if (Test-Path $uninstallRoot) {
            foreach ($entryKey in Get-ChildItem $uninstallRoot -ErrorAction SilentlyContinue) {
                $entry = Get-ItemProperty $entryKey.PSPath -ErrorAction SilentlyContinue
                if ($entry.DisplayName -like "Inno Setup*") {
                    if ($entry.InstallLocation) {
                        $CompilerCandidates += Join-Path $entry.InstallLocation "ISCC.exe"
                    }
                    if ($entry.UninstallString -match '^"?([^"]*\\)unins\d+\.exe') {
                        $CompilerCandidates += Join-Path $Matches[1] "ISCC.exe"
                    }
                }
            }
        }
    }
    $CompilerPath = $CompilerCandidates |
        Where-Object { $_ -and (Test-Path $_) } |
        Select-Object -First 1
}
if (-not $CompilerPath) {
    throw "Inno Setup compiler ISCC.exe was not found. Reinstall Inno Setup 6/7 or add its folder to PATH."
}

$DiffPIRSource = Join-Path $Root "DiffPIR"
if (-not (Test-Path (Join-Path $DiffPIRSource "main_ddpir.py"))) {
    throw "Official DiffPIR source is missing. Clone it into the DiffPIR folder first."
}

$BuildRoot = Join-Path $Root "build\desktop"
$PayloadRoot = Join-Path $BuildRoot "payload\DiffPIR"
$VenvPython = Join-Path $Root ".venv-desktop\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    & py -3.10 -m venv (Join-Path $Root ".venv-desktop")
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.10 is required. Install it, then rerun this script."
    }
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
& $VenvPython -m pip install -r (Join-Path $Root "requirements-desktop.txt")
if ($LASTEXITCODE -ne 0) { throw "Installing build dependencies failed." }

New-Item -ItemType Directory -Force -Path $PayloadRoot | Out-Null
$DemoImageSource = Join-Path $Root "assets\demo-default.jpg"
if (-not (Test-Path $DemoImageSource)) {
    throw "The demo image is missing: $DemoImageSource"
}
$DemoAssets = Join-Path $PayloadRoot "demo_assets"
New-Item -ItemType Directory -Force -Path $DemoAssets | Out-Null
Copy-Item $DemoImageSource -Destination $DemoAssets -Force
foreach ($file in @("main_ddpir.py", "LICENSE", "README.md")) {
    Copy-Item (Join-Path $DiffPIRSource $file) -Destination $PayloadRoot -Force
}
foreach ($directory in @("configs", "guided_diffusion", "kernels", "motionblur", "utils")) {
    $source = Join-Path $DiffPIRSource $directory
    $destination = Join-Path $PayloadRoot $directory
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    Copy-Item (Join-Path $source "*") -Destination $destination -Recurse -Force
}
$ModelDestination = Join-Path $PayloadRoot "model_zoo"
New-Item -ItemType Directory -Force -Path $ModelDestination | Out-Null
Get-ChildItem $ModelDestination -Filter "*.pt" -File -ErrorAction SilentlyContinue |
   Remove-Item -Force
$ModelReadme = Join-Path $DiffPIRSource "model_zoo\README.md"
if (Test-Path $ModelReadme) {
   Copy-Item $ModelReadme -Destination (Join-Path $ModelDestination "README.md") -Force
}
$LpipsWeightSource = Join-Path $Root ".venv-desktop\Lib\site-packages\lpips\weights\v0.1\vgg.pth"
if (Test-Path $LpipsWeightSource) {
   $LpipsWeightDestination = Join-Path $PayloadRoot "lpips\weights\v0.1"
   New-Item -ItemType Directory -Force -Path $LpipsWeightDestination | Out-Null
   Copy-Item $LpipsWeightSource -Destination $LpipsWeightDestination -Force
}
if ($IncludeLocalCheckpoints) {
    $Checkpoints = Get-ChildItem (Join-Path $DiffPIRSource "model_zoo") -Filter "*.pt" -File
    if (-not $Checkpoints) {
        throw "No local .pt checkpoint was found to include in the installer."
    }
    foreach ($checkpoint in $Checkpoints) {
        $checkpointName = if ($checkpoint.Name -eq "ffhq_10m.pt") {
            "diffusion_ffhq_10m.pt"
        } else {
            $checkpoint.Name
        }
        Copy-Item $checkpoint.FullName -Destination (Join-Path $ModelDestination $checkpointName) -Force
    }
    if (-not (Test-Path (Join-Path $ModelDestination "diffusion_ffhq_10m.pt"))) {
        throw "The default FFHQ checkpoint is missing. Include diffusion_ffhq_10m.pt or ffhq_10m.pt."
    }
}

$DistRoot = Join-Path $BuildRoot "dist"
$WorkRoot = Join-Path $BuildRoot "pyinstaller-work"
$PyInstallerArgs = @(
    "--noconfirm",
    "--onedir",
    "--name", "DiffPIRLab",
    "--distpath", $DistRoot,
    "--workpath", $WorkRoot,
    "--specpath", $BuildRoot,
    "--add-data", "$PayloadRoot;DiffPIR",
    "--collect-all", "torch",
    "--collect-all", "torchvision",
    "--collect-all", "cv2",
    "--collect-all", "hdf5storage",
    "--collect-all", "blobfile",
    "--collect-all", "lpips",
    "--collect-all", "matplotlib",
    "--collect-all", "scipy",
    "--copy-metadata", "torch",
    "--copy-metadata", "torchvision",
    (Join-Path $Root "desktop_app.py")
)

& $VenvPython -m PyInstaller @PyInstallerArgs
if ($LASTEXITCODE -ne 0) { throw "Building the Windows application failed." }

$AppExe = Join-Path $DistRoot "DiffPIRLab\DiffPIRLab.exe"
if (-not (Test-Path $AppExe)) { throw "DiffPIRLab.exe was not created." }
Copy-Item (Join-Path $Root "launch_desktop.vbs") -Destination (Join-Path $DistRoot "DiffPIRLab\launch_desktop.vbs") -Force

& $CompilerPath (Join-Path $Root "installer.iss")
if ($LASTEXITCODE -ne 0) { throw "Compiling Setup.exe failed." }
Write-Host "Installateur créé : $(Join-Path $Root 'build\installer-output\DiffPIR-Lab-Setup.exe')"

$PackagedCheckpoints = Get-ChildItem (Join-Path $PayloadRoot "model_zoo") -Filter "*.pt" -File -ErrorAction SilentlyContinue
if ($PackagedCheckpoints) {
    Write-Host "Checkpoint(s) inclus : $($PackagedCheckpoints.Name -join ', ')"
} else {
    Write-Warning "Model weights were not included. Download them from DiffPIR\model_zoo\README.md."
}
