; Inno Setup script for bg-be-gone (Windows).
; Compiled by packaging/package-windows.ps1, which passes these defines:
;   AppVer, Variant, Bundle (dist\BgBeGone), Icon (.ico), OutDir, OutName
; Variant is directml (the release for every PC, with the PyTorch add-on) or
; cuda (for NVIDIA cards PyTorch's build doesn't run on).
;
; Per-user install by default (no admin). The release lives in {app}\runtime:
; Setup extracts each one into a new folder beside it, and
; tools\setup-runtime.ps1 probes it and swaps it in, or removes it and keeps
; the old one. Uninstall removes the runtime by its inventory, so files
; bg-be-gone didn't write stay. Shortcuts and Open with run the bundled
; MSYS2 pythonw.exe on the bg_be_gone_launch module; models download to
; %LOCALAPPDATA%\bg-be-gone.

#ifndef AppVer
  #define AppVer "0.0.0"
#endif
#ifndef Variant
  #define Variant "directml"
#endif
; The longest path inside the bundle, measured by package-windows.ps1.
#ifndef LongestPath
  #define LongestPath "0"
#endif

; A test build (package-windows.ps1 -TestName X) installs as an app of its
; own: its AppId, Start Menu entry, Open with ProgID and default folder, so
; it can't change the real install's.
#ifdef TestName
  #define AppKey "bg-be-gone-" + TestName
  #define AppIdValue "io.github.cristeigabriela.BgBeGone." + TestName
#else
  #define AppKey "bg-be-gone"
  #define AppIdValue "io.github.cristeigabriela.BgBeGone"
#endif
#define ProgId AppKey + ".Image"

#define Launcher "{app}\runtime\bin\pythonw.exe"
#define LaunchArgs "-m bg_be_gone_launch"
#define AppIcon "{app}\runtime\bg-be-gone.ico"
#define PowerShell "{sys}\WindowsPowerShell\v1.0\powershell.exe"
; Bypass is scoped to the one process: Windows' default policy refuses every .ps1.
#define PsArgs "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File"
; For a console the user reads: Enable-PyTorch.ps1 -WaitOnExit waits for Enter,
; which -NonInteractive refuses, and the console would close on a failure.
#define PsConsoleArgs "-NoProfile -ExecutionPolicy Bypass -File"

[Setup]
AppId={#AppIdValue}
AppName={#AppKey}
AppVersion={#AppVer}
AppVerName={#AppKey} {#AppVer} ({#Variant})
AppPublisher=cristeigabriela
AppPublisherURL=https://github.com/cristeigabriela/bg-be-gone
DefaultDirName={autopf}\{#AppKey}
DefaultGroupName={#AppKey}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#OutDir}
OutputBaseFilename={#OutName}
SetupIconFile={#Icon}
UninstallDisplayIcon={#AppIcon}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
ArchitecturesAllowed=x64compatible
; Every install leaves a log in %TEMP% (Setup Log <date> #<n>.txt), for a bug report.
SetupLogging=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked
Name: "model"; Description: "Download the default background-removal model now (BiRefNet General, about 1 GB). Otherwise the app downloads it on first use."; GroupDescription: "Models:"
#if Variant == "directml"
; Shown, and ticked, when bg-be-gone has a PyTorch build for this PC's GPU
; (tools\Find-PyTorchGpu.ps1). Setup always installs a new worker, so PyTorch
; goes into it on every install and upgrade that keeps this ticked.
Name: "pytorch"; Description: "{code:PyTorchTaskText}"; GroupDescription: "GPU:"; Check: PyTorchOffered
#endif

[Files]
#if Variant == "directml"
; The GPU check, run from {tmp} before anything is installed (InitializeSetup).
; First, so with solid compression Setup reaches them without unpacking the
; whole release.
Source: "{#Bundle}\tools\Find-PyTorchGpu.ps1"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\BgBeGone.Windows.psm1"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\DxgiAdapters.cs"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\locks\windows-torch-*.txt"; DestDir: "{tmp}\gpu\locks"; Flags: dontcopy
#endif
; Into a new folder of this run's own; CurStepChanged swaps it in. Setup's
; own uninstall leaves these alone: the files move, and setup-runtime.ps1
; removes the runtime by its inventory.
Source: "{#Bundle}\*"; DestDir: "{code:StagingDir}"; Flags: recursesubdirs createallsubdirs ignoreversion uninsneveruninstall

[Icons]
; No working folder: the shell would expand a %NAME% in it.
Name: "{group}\{#AppKey}"; Filename: "{#Launcher}"; Parameters: "{#LaunchArgs}"; IconFilename: "{#AppIcon}"
Name: "{group}\Uninstall {#AppKey}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppKey}"; Filename: "{#Launcher}"; Parameters: "{#LaunchArgs}"; IconFilename: "{#AppIcon}"; Tasks: desktopicon
#if Variant == "directml"
; Adds PyTorch later, or retries it: in a console that stays open to read.
; The app's notice of a failed PyTorch install names this entry
; (worker.py, _RETRY_SHORTCUT).
Name: "{group}\Add PyTorch to {#AppKey}"; Filename: "{#PowerShell}"; Parameters: "{#PsConsoleArgs} ""{app}\runtime\tools\Enable-PyTorch.ps1"" -WaitOnExit"; IconFilename: "{#AppIcon}"; Check: PyTorchOffered
#endif

[Registry]
; A ProgID and OpenWithProgids entries, so bg-be-gone appears under Open with
; for the image types it reads, without taking over the default handler.
Root: HKCU; Subkey: "Software\Classes\{#ProgId}"; ValueType: string; ValueName: ""; ValueData: "bg-be-gone image"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\{#ProgId}\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{#AppIcon}"
Root: HKCU; Subkey: "Software\Classes\{#ProgId}\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{#Launcher}"" {#LaunchArgs} ""%1"""
Root: HKCU; Subkey: "Software\Classes\.png\OpenWithProgids";  ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.jpg\OpenWithProgids";  ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.jpeg\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.webp\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.gif\OpenWithProgids";  ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.avif\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.heic\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.heif\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.bmp\OpenWithProgids";  ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.tif\OpenWithProgids";  ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\.tiff\OpenWithProgids"; ValueType: string; ValueName: "{#ProgId}"; ValueData: ""; Flags: uninsdeletevalue

[Run]
; PyTorch and the model it decides go in from CurStepChanged, not here:
; Setup runs these entries before ssPostInstall, so before the runtime swap.
Filename: "{#Launcher}"; Parameters: "{#LaunchArgs}"; Description: "Launch bg-be-gone"; Check: RuntimeInstalled; Flags: postinstall nowait skipifsilent

[UninstallRun]
; From {app}, not from the runtime: a process's current folder can't be removed.
Filename: "{#PowerShell}"; Parameters: "{#PsArgs} ""{app}\runtime\tools\setup-runtime.ps1"" -Action Uninstall -App ""{app}"""; WorkingDir: "{app}"; Flags: runhidden waituntilterminated; RunOnceId: "RemoveRuntime"

[Code]
const
  // rembg 2.0.76's own URL and checksum for birefnet-general (the version the
  // worker locks pin). rembg re-checks the file when it loads it.
  ModelUrl = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx';
  ModelMd5 = '7a35a0141cbbc80de11d9c9a28f52697';
  ModelFile = 'birefnet-general.onnx';
  InventoryName = 'bg-be-gone-files.txt';
  // A GB as the prompts count it (2^30 bytes), as PowerShell's 1GB does.
  BytesPerGB = 1073741824.0;
  NotOurFolder = 'This folder is not empty and holds no bg-be-gone install. ' +
                 'Choose a new or empty folder, or the one bg-be-gone is installed in.';

type
  // Where the runtime swap got to: not yet run, in place, or refused.
  TRuntimeState = (rsPending, rsInstalled, rsFailed);
  // What became of the PyTorch task: not run, PyTorch in, or failed (PyTorchWhy).
  TPyTorchState = (ptNotRun, ptInstalled, ptFailed);

var
  DownloadPage: TDownloadWizardPage;
  ModelDownloaded: Boolean;
  Staging: String;
  RuntimeState: TRuntimeState;
  // What tools\Find-PyTorchGpu.ps1 found (CheckGpu).
  GpuSupported: Boolean;
  GpuNameText, GpuBytes, GpuReason: String;
  PyTorchState: TPyTorchState;
  PyTorchWhy: String;

function IsEmptyDir(const Dir: String): Boolean;
var
  FindRec: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Dir) + '*', FindRec) then
  try
    repeat
      if (FindRec.Name <> '.') and (FindRec.Name <> '..') then begin
        Result := False;
        Break;
      end;
    until not FindNext(FindRec);
  finally
    FindClose(FindRec);
  end;
end;

// A new or empty folder, or one with bg-be-gone's runtime in it. Setup only
// ever removes files a runtime's inventory lists, but it won't move into a
// folder that is someone else's.
function IsOurFolder(const Dir: String): Boolean;
begin
  Result := (not DirExists(Dir)) or IsEmptyDir(Dir) or
            FileExists(AddBackslash(Dir) + 'runtime\' + InventoryName);
end;

// {app}\runtime.new-<8 hex>, a name no folder has yet; fixed for the run.
function StagingDir(Param: String): String;
begin
  if Staging = '' then
    repeat
      Staging := ExpandConstant('{app}\runtime.new-') + Format('%.8x', [Random($7FFFFFFF)]);
    until not DirExists(Staging);
  Result := Staging;
end;

function RuntimeInstalled: Boolean;
begin
  Result := RuntimeState = rsInstalled;
end;

#if Variant == "directml"
// Which PyTorch build, if any, this PC's GPU runs: tools\Find-PyTorchGpu.ps1,
// the same check install.ps1 and Enable-PyTorch.ps1 make, run from {tmp}.
// Any failure leaves PyTorch unoffered; DirectML runs BiRefNet anyway.
procedure CheckGpu;
var
  OutFile, Params, Key, Value: String;
  Lines: TArrayOfString;
  I, Code, Eq: Integer;
begin
  GpuSupported := False;
  try
    ExtractTemporaryFiles('{tmp}\gpu\*');
    ExtractTemporaryFiles('{tmp}\gpu\locks\*');
  except
    Log('GPU check not run: ' + GetExceptionMessage);
    Exit;
  end;
  OutFile := ExpandConstant('{tmp}\gpu\result.txt');
  Params := '{#PsArgs} "' + ExpandConstant('{tmp}\gpu\Find-PyTorchGpu.ps1') + '" -OutFile "' + OutFile + '"';
  if not Exec(ExpandConstant('{#PowerShell}'), Params, ExpandConstant('{tmp}'), SW_HIDE,
              ewWaitUntilTerminated, Code) or not LoadStringsFromFile(OutFile, Lines) then begin
    Log('GPU check failed to run');
    Exit;
  end;
  for I := 0 to GetArrayLength(Lines) - 1 do begin
    Eq := Pos('=', Lines[I]);
    if Eq = 0 then
      Continue;
    Key := Copy(Lines[I], 1, Eq - 1);
    Value := Copy(Lines[I], Eq + 1, Length(Lines[I]));
    if Key = 'status' then
      GpuSupported := Value = 'Supported'
    else if Key = 'name' then
      GpuNameText := Value
    else if Key = 'bytes' then
      GpuBytes := Value
    else if Key = 'reason' then
      GpuReason := Value;
  end;
  if GpuSupported then
    Log('GPU check: PyTorch offered for ' + GpuNameText + ', ' + GpuBytes + ' bytes')
  else
    Log('GPU check: no PyTorch for ' + GpuNameText + ': ' + GpuReason);
end;

function PyTorchOffered: Boolean;
begin
  Result := GpuSupported;
end;

function PyTorchSize(Param: String): String;
var
  Bytes: Int64;
begin
  Bytes := StrToInt64Def(GpuBytes, 0);
  if Bytes <= 0 then
    Result := 'a few GB'
  else
    Result := Format('about %.1f GB', [Bytes / BytesPerGB]);
end;

function PyTorchTaskText(Param: String): String;
begin
  Result := 'Install PyTorch for ' + GpuNameText + ' (' + PyTorchSize('') + ' download, recommended). ' +
            'BiRefNet runs faster on it; DirectML stays as the fallback.';
end;

// Enable-PyTorch.ps1 lists torch in the worker's profile only once it runs.
function WorkerHasPyTorch: Boolean;
var
  Profile: AnsiString;
begin
  Result := LoadStringFromFile(ExpandConstant('{app}\runtime\worker\profile.json'), Profile) and
            (Pos('"torch"', Profile) > 0);
end;

// Enable-PyTorch.ps1's -WaitOnExit keeps its console open for the user to
// read; a silent install has no one to press Enter, so it would never end.
function WaitOnExitArg: String;
begin
  Result := ' -WaitOnExit';
  if WizardSilent then
    Result := '';
end;

// tools\Enable-PyTorch.ps1 on the worker just swapped in, in a console the
// user can read: the download shows its progress, and a failure stays on
// screen. Its output goes to Setup's log, and its "!! <why>" line to the
// finished page. On any failure the directml worker stays as it was, and
// DirectML runs BiRefNet.
procedure AddPyTorch;
var
  Params, LogFile: String;
  Lines: TArrayOfString;
  I, Code: Integer;
begin
  PyTorchWhy := 'Enable-PyTorch.ps1 failed';
  LogFile := ExpandConstant('{tmp}\enable-pytorch.log');
  WizardForm.StatusLabel.Caption := 'Installing PyTorch for ' + GpuNameText + ' (downloading ' + PyTorchSize('') + ')...';
  Params := '{#PsConsoleArgs} "' + ExpandConstant('{app}\runtime\tools\Enable-PyTorch.ps1') + '"' +
            WaitOnExitArg + ' -LogFile "' + LogFile + '"';
  if not Exec(ExpandConstant('{#PowerShell}'), Params, ExpandConstant('{app}'), SW_SHOWNORMAL,
              ewWaitUntilTerminated, Code) then begin
    PyTorchWhy := 'PowerShell didn''t start: ' + SysErrorMessage(Code);
    Code := -1;
  end;
  if LoadStringsFromFile(LogFile, Lines) then
    for I := 0 to GetArrayLength(Lines) - 1 do begin
      Log('enable-pytorch: ' + Lines[I]);
      if Copy(Lines[I], 1, 3) = '!! ' then
        PyTorchWhy := Copy(Lines[I], 4, Length(Lines[I]));
    end;
  if (Code = 0) and WorkerHasPyTorch then begin
    PyTorchState := ptInstalled;
    Log('PyTorch installed');
    Exit;
  end;
  PyTorchState := ptFailed;
  Log('PyTorch not installed (exit ' + IntToStr(Code) + '): ' + PyTorchWhy);
end;

// The default model, once PyTorch's result is known: the PyTorch engine
// loads BiRefNet's original checkpoint; without PyTorch, DirectML runs
// rembg's ONNX file. (With PyTorch unticked, the ONNX file downloads before
// the install, in NextButtonClick.)
procedure PrefetchModel;
var
  Engine, Dest, Params: String;
  Code: Integer;
begin
  Engine := 'onnx';
  Dest := '{localappdata}\bg-be-gone\u2net';
  if WorkerHasPyTorch then begin
    Engine := 'torch';
    Dest := '{localappdata}\bg-be-gone\models\birefnet';
  end;
  WizardForm.StatusLabel.Caption := 'Downloading BiRefNet General (about 1 GB)...';
  Params := '-I "' + ExpandConstant('{app}\runtime\app\src\bgbg\plat\windows.py') + '" "' +
            ExpandConstant('{app}\runtime\app\src\bgbg\prefetch.py') + '" ' + Engine +
            ' birefnet-general "' + ExpandConstant(Dest) + '"';
  if Exec(ExpandConstant('{app}\runtime\worker\python.exe'), Params, ExpandConstant('{app}'), SW_HIDE,
          ewWaitUntilTerminated, Code) then
    Log('Model download (' + Engine + ') exited ' + IntToStr(Code))
  else
    Log('Model download (' + Engine + ') didn''t start: ' + SysErrorMessage(Code));
end;

// The finished page says PyTorch didn't go in, why, and how to retry.
procedure ShowPyTorchFailure;
var
  Why: String;
  Grown: Integer;
begin
  Why := PyTorchWhy;
  if Copy(Why, Length(Why), 1) = '.' then
    Why := Copy(Why, 1, Length(Why) - 1);
  WizardForm.FinishedLabel.Caption := WizardForm.FinishedLabel.Caption + #13#10#13#10 +
    'PyTorch wasn''t installed, so DirectML runs BiRefNet. Why: ' + Why + '.' + #13#10#13#10 +
    'To retry, close {#AppKey} and run "Add PyTorch to {#AppKey}" from the Start menu.';
  // AdjustLabelHeight returns how much taller the label got.
  Grown := WizardForm.AdjustLabelHeight(WizardForm.FinishedLabel);
  // What sits below the label moves down with it.
  WizardForm.RunList.Top := WizardForm.RunList.Top + Grown;
  WizardForm.YesRadio.Top := WizardForm.YesRadio.Top + Grown;
  WizardForm.NoRadio.Top := WizardForm.NoRadio.Top + Grown;
end;
#endif

function ModelTarget: String;
begin
  Result := ExpandConstant('{localappdata}\bg-be-gone\u2net\') + ModelFile;
end;

function WantsOnnxModel: Boolean;
begin
  Result := WizardIsTaskSelected('model');
#if Variant == "directml"
  Result := Result and not WizardIsTaskSelected('pytorch');
#endif
end;

function InitializeSetup: Boolean;
begin
  Result := True;
#if Variant == "directml"
  // Before the wizard: the tasks page needs the answer, and a silent install too.
  CheckGpu;
#endif
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage('Downloading the default model',
    'BiRefNet General, about 1 GB. Abort skips it; bg-be-gone then downloads it on first use.', nil);
end;

// Setup's log says what the tasks page showed, for a bug report.
procedure CurPageChanged(CurPageID: Integer);
var
  I: Integer;
begin
  if CurPageID = wpSelectTasks then
    for I := 0 to WizardForm.TasksList.Items.Count - 1 do
      Log('Task shown: ' + WizardForm.TasksList.ItemCaption[I] + ' [ticked: ' +
          IntToStr(Ord(WizardForm.TasksList.Checked[I])) + ']');
#if Variant == "directml"
  if (CurPageID = wpFinished) and (PyTorchState = ptFailed) then
    ShowPyTorchFailure;
#endif
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectDir) and not IsOurFolder(WizardDirValue) then begin
    MsgBox(NotOurFolder, mbError, MB_OK);
    Result := False;
    Exit;
  end;
  // Before the files go in, into {tmp}; ssPostInstall moves it into place.
  // A failed or aborted download never stops the install.
  if (CurPageID = wpReady) and WantsOnnxModel and not FileExists(ModelTarget) then begin
    DownloadPage.Clear;
    DownloadPage.Add(ModelUrl, ModelFile, '');
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        ModelDownloaded := GetMD5OfFile(ExpandConstant('{tmp}\') + ModelFile) = ModelMd5;
        if not ModelDownloaded then
          Log('The model download failed its MD5 check; the app will download it again.');
      except
        Log('Model download skipped: ' + GetExceptionMessage);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;

// The same guard for /SILENT and /DIR=, which skip the wizard pages and so
// NextButtonClick. It runs before anything is written.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Room: Integer;
begin
  Result := '';
  if not IsOurFolder(ExpandConstant('{app}')) then begin
    Result := NotOurFolder;
    Exit;
  end;
  // Windows refuses paths of 260 characters and more (MAX_PATH), and the
  // runtime's longest file sits {#LongestPath} characters below the staging folder.
  Room := 259 - {#LongestPath} - Length(AddBackslash(StagingDir('')));
  if Room < 0 then
    Result := Format('This folder''s path is too long for bg-be-gone''s files. ' +
                     'Choose one of at most %d characters.', [Length(ExpandConstant('{app}')) + Room]);
end;

// Probe the extracted release and swap it in (tools\setup-runtime.ps1). Its
// output goes to Setup's log, and its last line to the user on failure.
procedure SwitchRuntime;
var
  Params, LogFile, Why: String;
  Lines: TArrayOfString;
  I, Code: Integer;
begin
  Why := 'setup-runtime.ps1 failed';
  LogFile := ExpandConstant('{tmp}\setup-runtime.log');
  Params := '{#PsArgs} "' + Staging + '\tools\setup-runtime.ps1" -Action Install' +
            ' -App "' + RemoveBackslash(ExpandConstant('{app}')) + '" -Staged "' + Staging + '"' +
            ' -LogFile "' + LogFile + '"';
  if not Exec(ExpandConstant('{#PowerShell}'), Params, ExpandConstant('{app}'), SW_HIDE,
              ewWaitUntilTerminated, Code) then
    Code := -1;
  if LoadStringsFromFile(LogFile, Lines) then
    for I := 0 to GetArrayLength(Lines) - 1 do begin
      Log('setup-runtime: ' + Lines[I]);
      // The script prints its error as "!! <message>".
      if Copy(Lines[I], 1, 3) = '!! ' then
        Why := Copy(Lines[I], 4, Length(Lines[I]));
    end;
  if Code = 0 then begin
    RuntimeState := rsInstalled;
    Exit;
  end;
  RuntimeState := rsFailed;
  SuppressibleMsgBox('bg-be-gone could not be installed (exit ' + IntToStr(Code) + '): ' + Why,
                     mbError, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
#if Variant == "directml"
  if CurStep = ssInstall then
    Log('PyTorch task selected: ' + IntToStr(Ord(WizardIsTaskSelected('pytorch'))));
#endif
  if CurStep <> ssPostInstall then
    Exit;
  SwitchRuntime;
  if (RuntimeState = rsInstalled) and ModelDownloaded then begin
    ForceDirectories(ExtractFileDir(ModelTarget));
    if not FileCopy(ExpandConstant('{tmp}\') + ModelFile, ModelTarget, False) then
      Log('Could not copy the model to ' + ModelTarget);
  end;
#if Variant == "directml"
  // Here, on the runtime just swapped in. [Run] entries can't do it: Setup
  // runs them before ssPostInstall, so before SwitchRuntime.
  if (RuntimeState = rsInstalled) and WizardIsTaskSelected('pytorch') then begin
    AddPyTorch;
    if WizardIsTaskSelected('model') then
      PrefetchModel;
  end;
#endif
end;

// Nonzero when the runtime didn't go in, so a silent install can tell.
function GetCustomSetupExitCode: Integer;
begin
  Result := 0;
  if RuntimeState = rsFailed then
    Result := 1;
end;
