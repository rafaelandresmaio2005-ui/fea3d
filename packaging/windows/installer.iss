; Inno Setup script of the FEA3D installer for Windows.
; Built by build.ps1 after PyInstaller: ISCC /DVersion=1.0.0 installer.iss
; Installing a newer version over an older one replaces it in place (same AppId), so an
; update is just running the new installer.
#ifndef Version
  #define Version "1.0.0"
#endif

[Setup]
AppId={{6D3C2E1A-6F3B-4E7A-9B2D-FEA3D0000001}
AppName=FEA3D
AppVersion={#Version}
AppPublisher=FEA3D
DefaultDirName={autopf}\FEA3D
DefaultGroupName=FEA3D
OutputDir=..\..\dist
OutputBaseFilename=FEA3D-{#Version}-setup
SetupIconFile=FEA3D.ico
UninstallDisplayIcon={app}\FEA3D.exe
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "portuguese"; MessagesFile: "compiler:Languages\Portuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "..\..\dist\FEA3D\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\FEA3D"; Filename: "{app}\FEA3D.exe"
Name: "{autodesktop}\FEA3D"; Filename: "{app}\FEA3D.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Registry]
Root: HKA; Subkey: "Software\Classes\.3mf\OpenWithProgids"; ValueType: string; ValueName: "FEA3D.3mf"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\FEA3D.3mf\shell\open\command"; ValueType: string; ValueData: """{app}\FEA3D.exe"" ""%1"""; Flags: uninsdeletekey

[Run]
Filename: "{app}\FEA3D.exe"; Description: "{cm:LaunchProgram,FEA3D}"; Flags: nowait postinstall skipifsilent
