; Windows installer for Volura (Inno Setup 6; uses the 6.3 download and archive functions).
;
;   python packaging/build.py      builds dist\Volura and calls ISCC with the version:
;   ISCC /DAppVersion=0.1.0 packaging\windows\volura.iss
;
; By default Volura installs for the current user only (no administrator rights needed),
; so the automatic update can run silently. An update runs the same installer with
; /SILENT; afterwards Volura starts again by itself (the [Run] entry without skipifsilent).
;
; Two things happen on top of the plain "copy everything":
; - The AI models are not inside the installer. A page that only appears in a windowed
;   setup offers to download them into the user's own folder when the PC can run them;
;   the same files and the same SHA-256 sums as the download in Window > Preferences AI
;   assistant. build\ai_files.iss (made by packaging/build.py from volura/ai_models.json)
;   says what is on offer; a failed download never stops the installation.
; - The printer profiles are only brought in on a clean install or when the build ships
;   new files (profiles.stamp), and never over a file that is already there: your own
;   edits to a printer profile survive an update.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Volura"
#define AppExe "Volura.exe"
#ifndef Root
  #define Root "..\.."
#endif
#define Repo "https://github.com/Lexvdpoel/Volura"

; what the AI page offers and downloads; the fallbacks below keep a manual ISCC run
; working when build\ai_files.iss and build\profiles.iss are not there
#define AiInc AddBackslash(SourcePath) + "..\..\build\ai_files.iss"
#if FileExists(AiInc)
  #include AiInc
#endif
#ifndef AiBase
  #define AiBase "https://github.com/Lexvdpoel/Volura/releases/download/ai-1/"
#endif
#ifndef AiGpuLabel
  #define AiGpuLabel "NVIDIA Nemotron 3.5 Bolt E4B (GPU)"
#endif
#ifndef AiGpuLicence
  #define AiGpuLicence "OpenMDW-1.1"
#endif
#ifndef AiGpuModelBytes
  #define AiGpuModelBytes 0
#endif
#ifndef AiGpuModelPublished
  #define AiGpuModelPublished "no"
#endif
#ifndef AiGpuModelFiles
  #define AiGpuModelFiles ""
#endif
#ifndef AiCpuLabel
  #define AiCpuLabel "Qwen3.8-4B (CPU)"
#endif
#ifndef AiCpuLicence
  #define AiCpuLicence "Apache-2.0"
#endif
#ifndef AiCpuModelBytes
  #define AiCpuModelBytes 0
#endif
#ifndef AiCpuModelPublished
  #define AiCpuModelPublished "no"
#endif
#ifndef AiCpuModelFiles
  #define AiCpuModelFiles ""
#endif
#ifndef AiRtWinCudaBytes
  #define AiRtWinCudaBytes 0
#endif
#ifndef AiRtWinCudaPublished
  #define AiRtWinCudaPublished "no"
#endif
#ifndef AiRtWinCudaFiles
  #define AiRtWinCudaFiles ""
#endif
#ifndef AiRtWinVulkanBytes
  #define AiRtWinVulkanBytes 0
#endif
#ifndef AiRtWinVulkanPublished
  #define AiRtWinVulkanPublished "no"
#endif
#ifndef AiRtWinVulkanFiles
  #define AiRtWinVulkanFiles ""
#endif
#ifndef AiRtWinCpuBytes
  #define AiRtWinCpuBytes 0
#endif
#ifndef AiRtWinCpuPublished
  #define AiRtWinCpuPublished "no"
#endif
#ifndef AiRtWinCpuFiles
  #define AiRtWinCpuFiles ""
#endif
#define ProfilesInc AddBackslash(SourcePath) + "..\..\build\profiles.iss"
#if FileExists(ProfilesInc)
  #include ProfilesInc
#endif
#ifndef ProfilesStamp
  #define ProfilesStamp ""
#endif

[Setup]
; ExtractArchive unpacks the llama.cpp runtime zips; basic extraction only knows .7z
ArchiveExtraction=enhanced/nopassword
AppId={{244C4CBE-5970-47BE-9726-9CC6F712B186}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=L. van der Poel
AppPublisherURL=https://volura.dev
AppSupportURL={#Repo}/issues
AppUpdatesURL={#Repo}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#Root}\dist
OutputBaseFilename=Volura-windows-setup
SetupIconFile={#Root}\assets\volura.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
LicenseFile={#Root}\LICENSE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
; every run leaves "Setup Log <date> #nnn.txt" in %TEMP%: a silent update that rolls back
; shows nothing on screen, and the log is the only place that says why
SetupLogging=yes
ChangesAssociations=yes
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
; the same version information that packaging/build.py puts into Volura.exe itself
VersionInfoCompany={#AppName}
VersionInfoDescription={#AppName}
VersionInfoCopyright=(c) 2026 L. van der Poel, MIT License

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "dutch"; MessagesFile: "compiler:Languages\Dutch.isl"

[CustomMessages]
english.AssocVolura=Open .volura files with Volura
dutch.AssocVolura=.volura-bestanden openen met Volura
english.AiUnavailable=That model cannot be downloaded yet. Choose the other model, or No AI; you can try again later in Volura via Window > Preferences.
dutch.AiUnavailable=Dat model kan nu nog niet gedownload worden. Kies het andere model, of Geen AI; je kunt het later opnieuw proberen in Volura via Venster > Voorkeuren.
english.VoluraModel=Volura model
dutch.VoluraModel=Volura-model
english.AiTitle=AI assistant
dutch.AiTitle=AI-assistent
english.AiQuestion=Would you like to use the AI assistant too?
dutch.AiQuestion=Wil je de AI-assistent erbij?
english.AiDesc=Volura can run a small AI model locally on this PC so the assistant can think along. Download it now, or do it later via Window > Preferences. Completely optional.
dutch.AiDesc=Volura kan een klein AI-model lokaal op deze pc draaien zodat de assistent kan meedenken. Download het nu, of doe het later via Venster > Voorkeuren. Helemaal optioneel.
english.AiKeep=Keep the installed model (%s)
dutch.AiKeep=Geïnstalleerd model behouden (%s)
english.AiRecommended=recommended
dutch.AiRecommended=aanbevolen
english.AiNotPublished=not downloadable yet
dutch.AiNotPublished=nog niet te downloaden
english.AiNoAI=No AI
dutch.AiNoAI=Geen AI
english.AiDownloadDesc=Downloading the AI models; this can take a while.
dutch.AiDownloadDesc=De AI-modellen worden gedownload; dit kan even duren.
english.AiFailed=Downloading the AI models did not work out. You can try again later in Volura via Window > Preferences.
dutch.AiFailed=De AI-modellen konden niet gedownload worden. Probeer het later opnieuw in Volura via Venster > Voorkeuren.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "assoc"; Description: "{cm:AssocVolura}"; GroupDescription: "{cm:AssocingFileExtension,{#AppName},.volura}"

[InstallDelete]
; an update replaces the whole program folder, so no old libraries are left behind;
; the printer profiles stay on purpose, see the Checks below and profiles.stamp
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#Root}\dist\Volura\*"; DestDir: "{app}"; Excludes: "curaengine\resources\*,uvtools\profiles\*,profiles.stamp"; Flags: ignoreversion recursesubdirs createallsubdirs
; the printer profiles: only on a clean install or when this build ships new files, and
; only where nothing is in the way, so your own edits to a profile are never lost
Source: "{#Root}\dist\Volura\curaengine\resources\*"; DestDir: "{app}\curaengine\resources"; Check: ProfilesChanged; Flags: ignoreversion recursesubdirs createallsubdirs onlyifdoesntexist skipifsourcedoesntexist
Source: "{#Root}\dist\Volura\uvtools\profiles\*"; DestDir: "{app}\uvtools\profiles"; Check: ProfilesChanged; Flags: ignoreversion recursesubdirs createallsubdirs onlyifdoesntexist skipifsourcedoesntexist
Source: "{#Root}\dist\Volura\profiles.stamp"; DestDir: "{app}"; Check: ProfilesChanged; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.volura"; ValueType: string; ValueName: ""; ValueData: "Volura.Model"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Volura.Model"; ValueType: string; ValueName: ""; ValueData: "{cm:VoluraModel}"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Volura.Model\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Volura.Model\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: assoc

[Run]
; also after a silent update: Volura starts again
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall

[Code]
var
  AiPage: TInputOptionWizardPage;
  AiDownloadPage: TDownloadWizardPage;
  AiChoice: array of String;      // what each radio button stands for: keep/gpu/cpu/none
  AiRoot: String;                 // the user's own AI folder, never inside {app}
  AiNvidiaVram: Int64;            // MB of the biggest NVIDIA card; > 0 also means "has NVIDIA"
  AiMaxVram: Int64;               // MB of the biggest card whose memory is known
  AiRamMB: Int64;                 // total memory; 0 when the PC did not tell us

// --------------------------------------------------------------------- helpers

function AiLoadText(const Filename: String): String;
var
  Raw: AnsiString;
begin
  // raw bytes in, UTF-8 out; everything this script reads is ASCII or UTF-8
  Result := '';
  if LoadStringFromFile(Filename, Raw) then Result := String(Raw);
end;

function AiSaveText(const Filename, Text: String): Boolean;
var
  Lines: TArrayOfString;
begin
  SetArrayLength(Lines, 1);
  Lines[0] := Text;
  Result := SaveStringsToUTF8File(Filename, Lines, False);
end;

function AiSizeText(Bytes: Int64): String;
begin
  // the same counting as volura/ai_models.py: GB of a billion bytes, one decimal
  if Bytes >= 1000000000 then
    Result := IntToStr(Bytes div 100000000) + '.' + IntToStr((Bytes div 10000000) mod 10) + ' GB'
  else if Bytes >= 1000000 then
    Result := IntToStr((Bytes + 500000) div 1000000) + ' MB'
  else
    Result := IntToStr(Bytes) + ' B';
end;

function AiNextToken(var Rest: String; const Sep: String): String;
var
  P: Integer;
begin
  P := Pos(Sep, Rest);
  if P = 0 then
  begin
    Result := Rest;
    Rest := '';
  end
  else
  begin
    Result := Copy(Rest, 1, P - 1);
    Delete(Rest, 1, P + Length(Sep) - 1);
  end;
end;

function AiJsonString(const Json, Key: String): String;
var
  P: Integer;
  Rest: String;
begin
  Result := '';
  P := Pos('"' + Key + '"', Json);
  if P = 0 then Exit;
  Rest := Copy(Json, P + Length(Key) + 2, MaxInt);
  P := Pos('"', Rest);
  if P = 0 then Exit;
  Rest := Copy(Rest, P + 1, MaxInt);
  P := Pos('"', Rest);
  if P = 0 then Exit;
  Result := Copy(Rest, 1, P - 1);
end;

function AiModelFilesFor(const Option: String): String;
begin
  if Option = 'gpu' then Result := '{#AiGpuModelFiles}' else Result := '{#AiCpuModelFiles}';
end;

function AiRuntimeFilesFor(const Runtime: String): String;
begin
  if Runtime = 'win-cuda' then Result := '{#AiRtWinCudaFiles}'
  else if Runtime = 'win-vulkan' then Result := '{#AiRtWinVulkanFiles}'
  else if Runtime = 'win-cpu' then Result := '{#AiRtWinCpuFiles}'
  else Result := '';
end;

function AiFilesFor(const Option, Runtime: String): String;
begin
  Result := AiModelFilesFor(Option);
  if AiRuntimeFilesFor(Runtime) <> '' then
  begin
    if Result <> '' then Result := Result + ';';
    Result := Result + AiRuntimeFilesFor(Runtime);
  end;
end;

function AiOptionLabel(const Option: String): String;
begin
  if Option = 'gpu' then Result := '{#AiGpuLabel}' else Result := '{#AiCpuLabel}';
end;

function AiOptionLicence(const Option: String): String;
begin
  if Option = 'gpu' then Result := '{#AiGpuLicence}' else Result := '{#AiCpuLicence}';
end;

function AiRuntimeFor(const Option: String): String;
begin
  if Option = 'cpu' then Result := 'win-cpu'
  else if AiNvidiaVram > 0 then Result := 'win-cuda'
  else Result := 'win-vulkan';
end;

function AiSizeFor(const Option, Runtime: String): Int64;
var
  Rt: Int64;
begin
  if Option = 'gpu' then Result := {#AiGpuModelBytes} else Result := {#AiCpuModelBytes};
  Rt := 0;
  if Runtime = 'win-cuda' then Rt := {#AiRtWinCudaBytes}
  else if Runtime = 'win-vulkan' then Rt := {#AiRtWinVulkanBytes}
  else if Runtime = 'win-cpu' then Rt := {#AiRtWinCpuBytes};
  Result := Result + Rt;
end;

function AiPublished(const Option, Runtime: String): Boolean;
begin
  Result := True;
  if Option = 'gpu' then
  begin
    if '{#AiGpuModelPublished}' <> 'yes' then Result := False;
  end
  else if '{#AiCpuModelPublished}' <> 'yes' then Result := False;
  if Runtime = 'win-cuda' then
  begin
    if '{#AiRtWinCudaPublished}' <> 'yes' then Result := False;
  end
  else if Runtime = 'win-vulkan' then
  begin
    if '{#AiRtWinVulkanPublished}' <> 'yes' then Result := False;
  end
  else if Runtime = 'win-cpu' then
  begin
    if '{#AiRtWinCpuPublished}' <> 'yes' then Result := False;
  end
  else Result := False;
end;

function AiInstalledOption: String;
var
  Data: String;
begin
  Result := '';
  Data := AiLoadText(AiRoot + '\choice.json');
  if Data = '' then Exit;
  Result := AiJsonString(Data, 'option');
  if (Result <> 'gpu') and (Result <> 'cpu') then Result := '';
end;

// ---------------------------------------------------------------- hardware scan

procedure AiHandleHwLine(const Source: String);
var
  Line: String;
  P: Integer;
  Value: Int64;
begin
  Line := Source;
  if Copy(Line, 1, 2) = 'N|' then
  begin
    // "N|NVIDIA GeForce RTX 4090, 24564" - nvidia-smi knows the memory best
    P := Pos(',', Line);
    if P = 0 then Exit;
    Value := StrToInt64Def(Copy(Line, P + 1, MaxInt), 0);
    if Value > AiNvidiaVram then AiNvidiaVram := Value;
  end
  else if Copy(Line, 1, 2) = 'G|' then
  begin
    // "G|NVIDIA GeForce RTX 4090|25769803776" - WMI, AdapterRAM in bytes
    Line := Copy(Line, 3, MaxInt);
    P := Pos('|', Line);
    if P = 0 then Exit;
    if Pos('NVIDIA', UpperCase(Copy(Line, 1, P - 1))) > 0 then
    begin
      if AiNvidiaVram = 0 then AiNvidiaVram := 1;      // an NVIDIA card, size unknown
    end;
    Value := StrToInt64Def(Copy(Line, P + 1, MaxInt), 0) div 1048576;
    if Value > AiMaxVram then AiMaxVram := Value;
  end
  else if Copy(Line, 1, 2) = 'R|' then
    AiRamMB := StrToInt64Def(Copy(Line, 3, MaxInt), 0);
end;

procedure AiDetectHardware;
var
  Ps1, OutTxt, Script, Data, Line: String;
  Rc: Integer;
begin
  AiNvidiaVram := 0;
  AiMaxVram := 0;
  AiRamMB := 0;
  Ps1 := ExpandConstant('{tmp}\volura-hardware.ps1');
  OutTxt := ExpandConstant('{tmp}\volura-hardware.txt');
  Script :=
    '$ErrorActionPreference=''SilentlyContinue''' #13#10 +
    '$lines = @(''X'')' #13#10 +
    'foreach ($c in Get-CimInstance Win32_VideoController) { $lines += (''G|'' + $c.Name + ''|'' + $c.AdapterRAM) }' #13#10 +
    '$lines += (''R|'' + [int]((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1048576))' #13#10 +
    'if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {' #13#10 +
    '  foreach ($l in @(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null)) { $lines += (''N|'' + $l) }' #13#10 +
    '}' #13#10 +
    'Set-Content -LiteralPath ''' + OutTxt + ''' -Value $lines -Encoding UTF8';
  if not AiSaveText(Ps1, Script) then Exit;
  // what cannot be found stays unknown: the page then only preselects what the PC proves
  if not Exec('powershell.exe', '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' +
      Ps1 + '"', '', SW_HIDE, ewWaitUntilTerminated, Rc) then Exit;
  Data := AiLoadText(OutTxt);
  if Data = '' then Exit;
  StringChangeEx(Data, #13#10, #10, True);
  while Data <> '' do
    AiHandleHwLine(AiNextToken(Data, #10));
  if AiNvidiaVram > AiMaxVram then AiMaxVram := AiNvidiaVram;
end;

// --------------------------------------------------------------------- the page

procedure AiAddRadio(const Option, Role: String);
var
  Runtime, Text: String;
  Ok: Boolean;
begin
  Runtime := AiRuntimeFor(Option);
  Ok := AiPublished(Option, Runtime);
  Text := AiOptionLabel(Option);
  if Ok then Text := Text + ' - ' + AiSizeText(AiSizeFor(Option, Runtime));
  Text := Text + ' - ' + AiOptionLicence(Option);
  if not Ok then Text := Text + ' (' + CustomMessage('AiNotPublished') + ')';
  if Role = 'rec' then Text := Text + ' (' + CustomMessage('AiRecommended') + ')';
  AiPage.Add(Text);
  SetArrayLength(AiChoice, GetArrayLength(AiChoice) + 1);
  AiChoice[GetArrayLength(AiChoice) - 1] := Option;
end;

procedure AiMakePage;
var
  Installed, Rec, Other, Text: String;
  Index: Integer;
begin
  Installed := AiInstalledOption;
  Rec := '';
  if AiMaxVram >= 6144 then Rec := 'gpu'
  else if AiRamMB >= 8192 then Rec := 'cpu';
  Other := '';
  if Rec = 'gpu' then Other := 'cpu'
  else if Rec = 'cpu' then Other := 'gpu';
  AiPage := CreateInputOptionPage(wpSelectTasks, CustomMessage('AiTitle'),
    CustomMessage('AiQuestion'), CustomMessage('AiDesc'), True, False);
  SetArrayLength(AiChoice, 0);
  Index := -1;
  if Installed <> '' then
  begin
    Text := Format(CustomMessage('AiKeep'), [AiOptionLabel(Installed)]);
    AiPage.Add(Text);
    SetArrayLength(AiChoice, 1);
    AiChoice[0] := 'keep';
    Index := 0;
  end;
  if Rec <> '' then
  begin
    AiAddRadio(Rec, 'rec');
    if Other <> '' then AiAddRadio(Other, 'other');
  end
  else
  begin
    AiAddRadio('gpu', '');
    AiAddRadio('cpu', '');
  end;
  AiPage.Add(CustomMessage('AiNoAI'));
  SetArrayLength(AiChoice, GetArrayLength(AiChoice) + 1);
  AiChoice[GetArrayLength(AiChoice) - 1] := 'none';
  if Index < 0 then
  begin
    if (Rec <> '') and AiPublished(Rec, AiRuntimeFor(Rec)) then Index := 1
    else if (Other <> '') and AiPublished(Other, AiRuntimeFor(Other)) then Index := 2;
  end;
  if Index < 0 then Index := GetArrayLength(AiChoice) - 1;      // No AI
  AiPage.SelectedValueIndex := Index;
end;

// -------------------------------------------------------------------- downloading

procedure AiAddDownloads(const FileList: String);
var
  Rest, Item, Name, Sha: String;
  P: Integer;
begin
  Rest := FileList;
  while Rest <> '' do
  begin
    Item := AiNextToken(Rest, ';');
    P := Pos('|', Item);
    if P = 0 then Continue;
    Name := Copy(Item, 1, P - 1);
    Sha := Copy(Item, P + 1, MaxInt);
    if Sha = '' then Continue;                 // not published: never download
    AiDownloadPage.Add('{#AiBase}' + Name, Name, Sha);
  end;
end;

procedure AiCopyFiles(const FileList, Dest: String);
var
  Rest, Item, Name: String;
  P: Integer;
begin
  Rest := FileList;
  while Rest <> '' do
  begin
    Item := AiNextToken(Rest, ';');
    P := Pos('|', Item);
    if P = 0 then Continue;
    Name := Copy(Item, 1, P - 1);
    if not FileCopy(ExpandConstant('{tmp}\') + Name, Dest + '\' + Name, True) then
      RaiseException('Could not copy ' + Name + ' to ' + Dest);
  end;
end;

procedure AiPlaceRuntime(const FileList, Dest: String);
var
  Rest, Item, Name: String;
  P: Integer;
begin
  Rest := FileList;
  while Rest <> '' do
  begin
    Item := AiNextToken(Rest, ';');
    P := Pos('|', Item);
    if P = 0 then Continue;
    Name := Copy(Item, 1, P - 1);
    if Lowercase(Copy(Name, Length(Name) - 3, 4)) = '.zip' then
    begin
      // the zip itself may stay behind: Inno clears {tmp} when the setup ends
      ExtractArchive(ExpandConstant('{tmp}\') + Name, Dest, '', True, nil);
    end
    else if not FileCopy(ExpandConstant('{tmp}\') + Name, Dest + '\' + Name, True) then
      RaiseException('Could not copy ' + Name + ' to ' + Dest);
  end;
end;

procedure AiPlaceFiles(const Option, Runtime: String);
begin
  ForceDirectories(AiRoot + '\models');
  ForceDirectories(AiRoot + '\runtimes\' + Runtime);
  AiCopyFiles(AiModelFilesFor(Option), AiRoot + '\models');
  AiPlaceRuntime(AiRuntimeFilesFor(Runtime), AiRoot + '\runtimes\' + Runtime);
  // written last, so a half download never looks installed (choice.json says what runs)
  if not AiSaveText(AiRoot + '\choice.json',
      '{"option": "' + Option + '", "runtime": "' + Runtime + '"}') then
    RaiseException('Could not write choice.json');
end;

// ---------------------------------------------------------------- wizard events

function ProfilesChanged: Boolean;
var
  Lines: TArrayOfString;
  Installed: String;
begin
  if Trim('{#ProfilesStamp}') = '' then
  begin
    Result := False;                    // this build ships no printer profiles
    Exit;
  end;
  if not LoadStringsFromFile(ExpandConstant('{app}\profiles.stamp'), Lines) then
  begin
    Result := True;                     // clean install, or an old version without stamp
    Exit;
  end;
  Installed := '';
  if GetArrayLength(Lines) > 0 then Installed := Trim(Lines[0]);
  Result := Installed <> Trim('{#ProfilesStamp}');
end;

// The updater starts this Setup and then closes Volura; the worker processes of Volura follow
// a moment later. A file of the program folder that is still in use when the old version is
// removed makes a silent update roll back, so first wait for them, and in a silent update
// close what is still running after half a minute. A windowed setup leaves that to the
// "close the applications" page of Setup itself.
function VoluraRunning: Boolean;
var
  Code: Integer;
  Listing: AnsiString;
  Tmp: String;
begin
  Result := False;
  Tmp := ExpandConstant('{tmp}\volura-tasks.txt');
  if Exec(ExpandConstant('{cmd}'), '/C tasklist /FI "IMAGENAME eq {#AppExe}" /NH > "' + Tmp + '"',
          '', SW_HIDE, ewWaitUntilTerminated, Code) then
    if LoadStringFromFile(Tmp, Listing) then
      Result := Pos(Lowercase('{#AppExe}'), Lowercase(String(Listing))) > 0;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  I, Code: Integer;
begin
  Result := '';
  for I := 1 to 60 do
  begin
    if not VoluraRunning then Exit;
    Log('Volura is still running; waiting for it to close');
    Sleep(500);
  end;
  if WizardSilent then
  begin
    Log('Volura did not close in 30 seconds; closing it');
    Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM {#AppExe}', '', SW_HIDE,
         ewWaitUntilTerminated, Code);
    Sleep(1500);
  end;
end;

procedure InitializeWizard;
begin
  AiRoot := ExpandConstant('{localappdata}\Volura\ai');
  if WizardSilent then Exit;            // updates run silently: the assistant stays optional
  AiDownloadPage := CreateDownloadPage(CustomMessage('AiTitle'),
    CustomMessage('AiDownloadDesc'), nil);
  AiDownloadPage.ShowBaseNameInsteadOfUrl := True;
  AiDetectHardware;
  AiMakePage;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := (AiPage <> nil) and (PageID = AiPage.ID) and WizardSilent;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Index: Integer;
  Option, Runtime, Installed: String;
  Ok: Boolean;
begin
  Result := True;
  if (AiPage = nil) or (CurPageID <> AiPage.ID) then Exit;
  Option := '';
  Index := AiPage.SelectedValueIndex;
  if (Index >= 0) and (Index < GetArrayLength(AiChoice)) then Option := AiChoice[Index];
  if (Option = '') or (Option = 'keep') or (Option = 'none') then Exit;
  Runtime := AiRuntimeFor(Option);
  Installed := AiInstalledOption;
  if Installed = Option then Exit;      // that model is there already
  if not AiPublished(Option, Runtime) then
  begin
    SuppressibleMsgBox(CustomMessage('AiUnavailable'), mbInformation, MB_OK, IDOK);
    Result := False;                    // stay on the page, the choice was not possible
    Exit;
  end;
  Ok := False;
  AiDownloadPage.Clear;
  AiAddDownloads(AiFilesFor(Option, Runtime));
  AiDownloadPage.Show;
  try
    try
      AiDownloadPage.Download;
      Ok := True;
    except
      if AiDownloadPage.AbortedByUser then
        Log('Volura: the AI download was cancelled.')
      else
        Log('Volura: the AI download failed: ' + GetExceptionMessage);
    end;
  finally
    AiDownloadPage.Hide;
  end;
  if Ok then
  begin
    try
      AiPlaceFiles(Option, Runtime);
    except
      Ok := False;
      Log('Volura: placing the AI files failed: ' + GetExceptionMessage);
    end;
  end;
  if not Ok then
    SuppressibleMsgBox(CustomMessage('AiFailed'), mbInformation, MB_OK, IDOK);
end;
