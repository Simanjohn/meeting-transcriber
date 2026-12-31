; Inno Setup script for Meeting Transcriber (per-user install, no admin needed).
;
; Built by packaging\build.ps1:
;   ISCC.exe /DMyAppVersion=1.1.0 packaging\MeetingTranscriber.iss
;
; Uninstall removes only the program files. User data stays where the app keeps
; it: Documents\MeetingTranscriber and %LOCALAPPDATA%\MeetingTranscriber
; (settings, meeting history, encrypted API keys).

#ifndef MyAppVersion
  #define MyAppVersion "1.1.0"
#endif

#define MyAppName "Meeting Transcriber"
#define MyAppExeName "MeetingTranscriber.exe"
#define MyAppPublisher "MeetingTranscriber"
#define MySourceDir "..\dist\MeetingTranscriber"

[Setup]
; A stable AppId keeps upgrades in the same install folder and uninstall entry.
AppId={{B7E4C2A9-5D3F-4A81-9C6E-2F1D8B7A4E60}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
VersionInfoVersion={#MyAppVersion}.0
VersionInfoDescription={#MyAppName} Setup
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
DefaultDirName={localappdata}\Programs\Meeting Transcriber
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
; Per-user install: never asks for administrator rights.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist\installer
OutputBaseFilename=MeetingTranscriber-Setup-{#MyAppVersion}
SetupIconFile=generated\MeetingTranscriber.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
UsePreviousAppDir=yes
UsePreviousGroup=yes
UsePreviousTasks=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Program + _internal runtime + bundled models (models\base.en, models\tiny.en).
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Comment: "Private meeting transcription"; WorkingDir: "{app}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Comment: "Private meeting transcription"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

; Deliberately no [UninstallDelete] entries for user data: uninstalling keeps
; Documents\MeetingTranscriber and %LOCALAPPDATA%\MeetingTranscriber.
