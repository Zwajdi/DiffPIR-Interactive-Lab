#define AppName "DiffPIR Interactive Lab"
#define AppVersion "1.0.1"
#define AppPublisher "DiffPIR Interactive Lab"
#define AppExeName "DiffPIRLab.exe"

[Setup]
AppId={{5B9B0A70-6F7C-4AD4-8B1F-4F6A12689C27}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\DiffPIRLab
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=build\installer-output
OutputBaseFilename=DiffPIR-Lab-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}

[Files]
Source: "build\desktop\dist\DiffPIRLab\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\launch_desktop.vbs"""; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\launch_desktop.vbs"""; WorkingDir: "{app}"; IconFilename: "{app}\{#AppExeName}"

[Run]
Filename: "{sys}\wscript.exe"; Parameters: """{app}\launch_desktop.vbs"""; Description: "Lancer {#AppName}"; Flags: postinstall nowait skipifsilent
