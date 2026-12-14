; Inno Setup script for bg-be-gone (Windows).
; Compiled by packaging/package-windows.ps1, which passes these defines:
;   AppVer, Variant, Bundle (dist\BgBeGone), Icon (.ico), OutDir, OutName
; Variant is directml (the release for every PC, with the PyTorch add-on) or
; cuda (for NVIDIA cards PyTorch's build doesn't run on).
;
; Per-user install by default (no admin). The release lives in {app}\runtime:
; Setup builds each one in a new folder beside it, and
; tools\setup-runtime.ps1 probes it and swaps it in, or removes it and keeps
; the old one. Parts of the installed runtime that match the release's
; parts.json are hard-linked into the new folder instead of extracted.
; Uninstall removes the runtime by its inventory, so files bg-be-gone didn't
; write stay. Shortcuts and Open with run the bundled MSYS2 pythonw.exe on the
; bg_be_gone_launch module; models download to %LOCALAPPDATA%\bg-be-gone.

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
;
; An isolated build (package-windows.ps1 -IsolatedName X) is a release in
; every other way, for testing upgrades end to end: its own AppId, Start Menu
; entry, Open with ProgID and default folder, and a data folder that follows
; %LOCALAPPDATA% as Setup's environment has it, so a test points it at a
; scratch folder. ({localappdata} asks Windows, and ignores the environment.)
#if defined(TestName) && defined(IsolatedName)
  #error TestName and IsolatedName are two kinds of build; pass one
#endif
#ifdef TestName
  #define AppKey "bg-be-gone-" + TestName
  #define AppIdValue "io.github.cristeigabriela.BgBeGone." + TestName
#elif defined(IsolatedName)
  #define AppKey "bg-be-gone-" + IsolatedName
  #define AppIdValue "io.github.cristeigabriela.BgBeGone." + IsolatedName
#else
  #define AppKey "bg-be-gone"
  #define AppIdValue "io.github.cristeigabriela.BgBeGone"
#endif
#ifdef IsolatedName
  #define LocalAppData "{%LOCALAPPDATA}"
#else
  #define LocalAppData "{localappdata}"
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
; The runtime's files no part holds: each install writes its own (parts.json's
; "records"). Relative to the bundle, as [Files] Excludes reads them.
#define TopRecords "\versions.json,\parts.json,\bg-be-gone-files.txt"
#define WorkerRecords "\profile.json,\versions.json,\bg-be-gone-files.txt"
; Each part's [Files] entry, in a solid block of its own: a part linked from
; the installed runtime is skipped without decompressing it (E5: 0.2 s, against
; 19.7 s extracted). setup-runtime.ps1 -Action Prepare decides which.
#define PartFlags "recursesubdirs createallsubdirs ignoreversion uninsneveruninstall solidbreak"
; A second entry of the same part: in the block the entry before it started.
#define SamePartFlags "recursesubdirs createallsubdirs ignoreversion uninsneveruninstall"
; The app's release notes, which share\ holds: the app's part, not GTK's
; (BgBeGone.Windows.psm1, PartRules). Every release changes them.
#define AppNotes "\share\metainfo"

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
; The app's update passes the install's own scope, /ALLUSERS or /CURRENTUSER
; (tools\Apply-Update.ps1); a person running Setup picks it in the dialog.
PrivilegesRequiredOverridesAllowed=commandline dialog
OutputDir={#OutDir}
OutputBaseFilename={#OutName}
SetupIconFile={#Icon}
UninstallDisplayIcon={#AppIcon}
; One Setup at a time: a second one refuses to start while this one runs.
SetupMutex={#AppIdValue}.Setup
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
; Run from {tmp} before anything is installed. First, so with solid
; compression Setup reaches them without unpacking the whole release.
; The step that links the parts that didn't change (PrepareToInstall):
Source: "{#Bundle}\tools\setup-runtime.ps1"; DestDir: "{tmp}\setup"; Flags: dontcopy
Source: "{#Bundle}\tools\BgBeGone.Windows.psm1"; DestDir: "{tmp}\setup"; Flags: dontcopy
Source: "{#Bundle}\parts.json"; DestDir: "{tmp}\setup"; Flags: dontcopy
#if Variant == "directml"
; The GPU check (InitializeSetup):
Source: "{#Bundle}\tools\Find-PyTorchGpu.ps1"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\BgBeGone.Windows.psm1"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\DxgiAdapters.cs"; DestDir: "{tmp}\gpu"; Flags: dontcopy
Source: "{#Bundle}\tools\locks\windows-torch-*.txt"; DestDir: "{tmp}\gpu\locks"; Flags: dontcopy
#endif
; Into a new folder of this run's own; CurStepChanged swaps it in. Setup's
; own uninstall leaves these alone: the files move, and setup-runtime.ps1
; removes the runtime by its inventory. Each part as parts.json splits them
; (BgBeGone.Windows.psm1, PartRules):
Source: "{#Bundle}\*"; Excludes: "\worker,\app,\tools,{#AppNotes},{#TopRecords}"; DestDir: "{code:StagingDir}"; Check: ExtractPart('gtk'); Flags: {#PartFlags}
Source: "{#Bundle}\worker\*"; Excludes: "{#WorkerRecords}"; DestDir: "{code:StagingDir}\worker"; Check: ExtractPart('worker'); Flags: {#PartFlags}
Source: "{#Bundle}\app\*"; DestDir: "{code:StagingDir}\app"; Check: ExtractPart('app'); Flags: {#PartFlags}
Source: "{#Bundle}{#AppNotes}\*"; DestDir: "{code:StagingDir}{#AppNotes}"; Check: ExtractPart('app'); Flags: {#SamePartFlags}
Source: "{#Bundle}\tools\*"; DestDir: "{code:StagingDir}\tools"; Check: ExtractPart('tools'); Flags: {#PartFlags}
; The records, which every install writes for itself. A worker whose PyTorch
; stays brings its own (setup-runtime.ps1 copies them).
Source: "{#Bundle}\versions.json"; DestDir: "{code:StagingDir}"; Check: ExtractRecords; Flags: ignoreversion uninsneveruninstall solidbreak
Source: "{#Bundle}\parts.json"; DestDir: "{code:StagingDir}"; Check: ExtractRecords; Flags: ignoreversion uninsneveruninstall
Source: "{#Bundle}\bg-be-gone-files.txt"; DestDir: "{code:StagingDir}"; Check: ExtractRecords; Flags: ignoreversion uninsneveruninstall
Source: "{#Bundle}\worker\profile.json"; DestDir: "{code:StagingDir}\worker"; Check: ExtractWorkerRecords; Flags: ignoreversion uninsneveruninstall
Source: "{#Bundle}\worker\versions.json"; DestDir: "{code:StagingDir}\worker"; Check: ExtractWorkerRecords; Flags: ignoreversion uninsneveruninstall
Source: "{#Bundle}\worker\bg-be-gone-files.txt"; DestDir: "{code:StagingDir}\worker"; Check: ExtractWorkerRecords; Flags: ignoreversion uninsneveruninstall

[Icons]
; No working folder: the shell would expand a %NAME% in it.
Name: "{group}\{#AppKey}"; Filename: "{#Launcher}"; Parameters: "{#LaunchArgs}"; IconFilename: "{#AppIcon}"
Name: "{group}\Uninstall {#AppKey}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppKey}"; Filename: "{#Launcher}"; Parameters: "{#LaunchArgs}"; IconFilename: "{#AppIcon}"; Tasks: desktopicon
#if Variant == "directml"
; Adds PyTorch later, or retries it: in a console that stays open to read.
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

[UninstallDelete]
; Setup's staging record and lock (setup-runtime.ps1), once the runtime is gone.
Type: files; Name: "{app}\setup-staging.txt"
Type: files; Name: "{app}\update.staging.lock"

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
  // setup-runtime.ps1 -Action Install's exit code when bg-be-gone is open, or
  // another program holds its folder: the probed copy waits, ready, for the
  // next Setup to swap it in.
  InstallExitWaiting = 2;
  // Setup's own exit code for that case, so a silent run can tell (Inno's
  // own codes are 1 to 8).
  SetupExitWaiting = 10;
  // How long Setup waits for an app start's cleanup to let go of the staging lock.
  LockWaitMs = 60000;
  LockPollMs = 500;
  // Said when the script gave no reason of its own.
  WaitingText = 'The update is ready but not in place yet. ' +
                'Close bg-be-gone, then run Setup again: it only swaps the new version in.';
  // The switch tools\Apply-Update.ps1 passes: this run updates the install
  // in {app}, for the scope it was given, and nothing else (CheckAppUpdate).
  AppUpdateSwitch = '/APPUPDATE';
  // Where Inno Setup registers an install for uninstall, under HKA: HKLM for
  // all users, HKCU for one. The value names its folder.
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#AppIdValue}_is1';
  AppPathValue = 'Inno Setup: App Path';

type
  // Where the runtime swap got to: not yet run, in place, refused, or ready
  // and waiting for bg-be-gone to close.
  TRuntimeState = (rsPending, rsInstalled, rsFailed, rsWaiting);
  // What became of the PyTorch task: not run, PyTorch in, or failed (PyTorchWhy).
  TPyTorchState = (ptNotRun, ptInstalled, ptFailed);
  // What setup-runtime.ps1 -Action Prepare decided: build the copy (linking
  // what it could), or swap in the one an earlier run left ready.
  TStageMode = (smStage, smSwap);
  // What becomes of PyTorch: not wanted, kept from the installed worker, or
  // staged into the copy before the swap.
  TPyTorchPlan = (ppNone, ppKept, ppStage);

var
  DownloadPage: TDownloadWizardPage;
  ModelDownloaded: Boolean;
  Staging: String;
  RuntimeState: TRuntimeState;
  // What tools\Find-PyTorchGpu.ps1 found (CheckGpu).
  GpuSupported: Boolean;
  GpuNameText, GpuBytes, GpuReason, GpuLock: String;
  PyTorchState: TPyTorchState;
  PyTorchWhy: String;
  // Held from PrepareToInstall until Setup ends (setup-runtime.ps1, Enter-StagingLock).
  StagingLock: TFileStream;
  StageMode: TStageMode;
  PyTorchPlan: TPyTorchPlan;
  // The parts Prepare linked, each as ',<part>,'.
  LinkedParts: String;
  // A PyTorch worker staged in the copy (StagePyTorch), for the swap to put in.
  StagedPyTorch: String;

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

// A new or empty folder, or one with bg-be-gone's runtime in it, or what an
// interrupted Setup left there (its staging record or lock). Setup only ever
// removes files a runtime's inventory lists, or its own staging folder, but
// it won't move into a folder that is someone else's.
function IsOurFolder(const Dir: String): Boolean;
begin
  Result := (not DirExists(Dir)) or IsEmptyDir(Dir) or
            FileExists(AddBackslash(Dir) + 'runtime\' + InventoryName) or
            FileExists(AddBackslash(Dir) + 'setup-staging.txt') or
            FileExists(AddBackslash(Dir) + 'update.staging.lock');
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

// [Files] checks: a part is extracted unless Prepare linked it, and nothing
// is when an earlier run's copy is only swapped in.
function ExtractPart(Part: String): Boolean;
begin
  Result := (StageMode = smStage) and (Pos(',' + Part + ',', LinkedParts) = 0);
end;

function ExtractRecords: Boolean;
begin
  Result := StageMode = smStage;
end;

// A worker whose PyTorch stays brings its own records; Prepare copied them.
function ExtractWorkerRecords: Boolean;
begin
  Result := (StageMode = smStage) and (PyTorchPlan <> ppKept);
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
      GpuReason := Value
    else if Key = 'lock' then
      GpuLock := Value;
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

// The copy's tools\Enable-PyTorch.ps1 builds a PyTorch worker beside the
// copy's own (-Stage), before anything is swapped in. The swap then puts it
// in (SwitchRuntime).
//
// - It runs in a console the user can read: the download shows its
//   progress, and a failure stays on screen.
// - Its output goes to Setup's log, and its "!! <why>" line to the
//   finished page.
// - On a failure the copy keeps its DirectML worker, whose profile records
//   why, so the app says so.
procedure StagePyTorch;
var
  Params, LogFile, Dest: String;
  Lines: TArrayOfString;
  I, Code, Show: Integer;
begin
  PyTorchWhy := 'Enable-PyTorch.ps1 failed';
  LogFile := ExpandConstant('{tmp}\enable-pytorch.log');
  repeat
    Dest := Staging + '\worker.new-' + Format('%.8x', [Random($7FFFFFFF)]);
  until not DirExists(Dest);
  WizardForm.StatusLabel.Caption := 'Installing PyTorch for ' + GpuNameText + ' (downloading ' + PyTorchSize('') + ')...';
  Params := '{#PsConsoleArgs} "' + Staging + '\tools\Enable-PyTorch.ps1" -Stage "' + Dest + '"' +
            WaitOnExitArg + ' -LogFile "' + LogFile + '"';
  Show := SW_SHOWNORMAL;
  if WizardSilent then
    Show := SW_HIDE;
  if not Exec(ExpandConstant('{#PowerShell}'), Params, ExpandConstant('{app}'), Show,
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
  if (Code = 0) and DirExists(Dest) then begin
    StagedPyTorch := Dest;
    Log('PyTorch staged in ' + Dest);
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
  Dest := '{#LocalAppData}\bg-be-gone\u2net';
  if WorkerHasPyTorch then begin
    Engine := 'torch';
    Dest := '{#LocalAppData}\bg-be-gone\models\birefnet';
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

function HasSwitch(const Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Name) = 0 then begin
      Result := True;
      Exit;
    end;
end;

function ModelTarget: String;
begin
  Result := ExpandConstant('{#LocalAppData}\bg-be-gone\u2net\') + ModelFile;
end;

function WantsOnnxModel: Boolean;
begin
  Result := not HasSwitch(AppUpdateSwitch) and WizardIsTaskSelected('model');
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

// Hold {app}\update.staging.lock until Setup ends, so the app's start-up
// cleanup or an uninstall never works on the staging folders meanwhile.
// Windows lets go of it when Setup exits, killed or not. Waits a while for
// an app start's cleanup to finish.
function TakeStagingLock: Boolean;
var
  Path: String;
  Waited: Integer;
begin
  Result := StagingLock <> nil;
  if Result then
    Exit;
  Path := ExpandConstant('{app}\update.staging.lock');
  ForceDirectories(ExpandConstant('{app}'));
  Waited := 0;
  repeat
    try
      if not FileExists(Path) then
        SaveStringToFile(Path, '', False);
      StagingLock := TFileStream.Create(Path, fmOpenReadWrite or fmShareExclusive);
      Result := True;
      Exit;
    except
      Log('The staging lock is held: ' + GetExceptionMessage);
    end;
    Sleep(LockPollMs);
    Waited := Waited + LockPollMs;
  until Waited >= LockWaitMs;
end;

// setup-runtime.ps1 -Action Prepare, from {tmp}, inside the staging lock:
// finish what an interrupted Setup left, then link each installed part that
// didn't change into the staging folder. Returns why it failed, or ''.
function PrepareStaging: String;
var
  Dir, Params, LogFile, ResultFile, Key, Value: String;
  Lines: TArrayOfString;
  I, Code, Eq: Integer;
begin
  Result := 'setup-runtime.ps1 -Action Prepare failed';
  Dir := ExpandConstant('{tmp}\setup');
  ExtractTemporaryFiles('{tmp}\setup\*');
  LogFile := ExpandConstant('{tmp}\setup-prepare.log');
  ResultFile := Dir + '\prepare.txt';
  Params := '{#PsArgs} "' + Dir + '\setup-runtime.ps1" -Action Prepare' +
            ' -App "' + RemoveBackslash(ExpandConstant('{app}')) + '" -Staged "' + Staging + '"' +
            ' -Manifest "' + Dir + '\parts.json" -ResultFile "' + ResultFile + '"' +
            ' -LogFile "' + LogFile + '"';
#if Variant == "directml"
  if WizardIsTaskSelected('pytorch') and (GpuLock <> '') then
    Params := Params + ' -PyTorchLock "' + GpuLock + '"';
#endif
  if not Exec(ExpandConstant('{#PowerShell}'), Params, ExpandConstant('{tmp}'), SW_HIDE,
              ewWaitUntilTerminated, Code) then
    Code := -1;
  if LoadStringsFromFile(LogFile, Lines) then
    for I := 0 to GetArrayLength(Lines) - 1 do begin
      Log('setup-prepare: ' + Lines[I]);
      if Copy(Lines[I], 1, 3) = '!! ' then
        Result := Copy(Lines[I], 4, Length(Lines[I]));
    end;
  if (Code <> 0) or not LoadStringsFromFile(ResultFile, Lines) then
    Exit;
  StageMode := smStage;
  PyTorchPlan := ppNone;
  LinkedParts := ',';
  for I := 0 to GetArrayLength(Lines) - 1 do begin
    Eq := Pos('=', Lines[I]);
    if Eq = 0 then
      Continue;
    Key := Copy(Lines[I], 1, Eq - 1);
    Value := Copy(Lines[I], Eq + 1, Length(Lines[I]));
    if Key = 'staging' then
      // An earlier run's ready copy has its own name.
      Staging := ExpandConstant('{app}\') + Value
    else if (Key = 'mode') and (Value = 'swap') then
      StageMode := smSwap
    else if Key = 'linked' then
      LinkedParts := LinkedParts + Value + ','
    else if (Key = 'pytorch') and (Value = 'kept') then
      PyTorchPlan := ppKept
    else if (Key = 'pytorch') and (Value = 'stage') then
      PyTorchPlan := ppStage;
  end;
  Log('Prepared ' + Staging + ': mode ' + IntToStr(Ord(StageMode)) + ', linked ' + LinkedParts +
      ', PyTorch plan ' + IntToStr(Ord(PyTorchPlan)));
  Result := '';
end;

function ScopeName: String;
begin
  Result := 'this user';
  if IsAdminInstallMode then
    Result := 'all users';
end;

// An update the app started (/APPUPDATE) installs over that install alone:
// this scope's uninstall registration must name {app}. Otherwise the scope
// or the folder it was given is wrong, and Setup would install a second copy
// beside the first. Returns why it can't go on, or ''.
function CheckAppUpdate: String;
var
  Registered: String;
begin
  Result := '';
  if not HasSwitch(AppUpdateSwitch) then
    Exit;
  if not RegQueryStringValue(HKA, UninstallKey, AppPathValue, Registered) then
    Registered := '';
  Log('App update: registered for ' + ScopeName + ' in "' + Registered + '", asked for "' + ExpandConstant('{app}') + '"');
  if (Registered <> '') and
     (CompareText(RemoveBackslash(Registered), RemoveBackslash(ExpandConstant('{app}'))) = 0) then
    Exit;
  if Registered = '' then
    Registered := 'no folder';
  // One line: Inno Setup reads a line that starts with "[" as a section tag, in [Code] too.
  Result := Format('This update is for the bg-be-gone in %s, installed for %s, but its registration for %s names %s. Nothing was changed.', [ExpandConstant('{app}'), ScopeName, ScopeName, Registered]);
end;

// The same guard for /SILENT and /DIR=, which skip the wizard pages and so
// NextButtonClick. Then the staging folder, before any file is extracted.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Room: Integer;
begin
  // First: an app update with the wrong scope or folder changes nothing.
  Result := CheckAppUpdate;
  if Result <> '' then
    Exit;
  if not IsOurFolder(ExpandConstant('{app}')) then begin
    Result := NotOurFolder;
    Exit;
  end;
  // Windows refuses paths of 260 characters and more (MAX_PATH), and the
  // runtime's longest file sits {#LongestPath} characters below the staging folder.
  Room := 259 - {#LongestPath} - Length(AddBackslash(StagingDir('')));
  if Room < 0 then begin
    Result := Format('This folder''s path is too long for bg-be-gone''s files. ' +
                     'Choose one of at most %d characters.', [Length(ExpandConstant('{app}')) + Room]);
    Exit;
  end;
  if not TakeStagingLock then begin
    Result := 'bg-be-gone is still cleaning up after an update. Wait a minute, then run Setup again.';
    Exit;
  end;
#if Variant == "directml"
  // GPU support can change after Setup. An update follows the live worker,
  // not the tasks remembered from the last install.
  if HasSwitch(AppUpdateSwitch) and PyTorchOffered then begin
    if WorkerHasPyTorch then
      WizardSelectTasks('pytorch')
    else
      WizardSelectTasks('!pytorch');
  end;
#endif
  Result := PrepareStaging;
  if Result <> '' then
    Result := 'Setup could not prepare bg-be-gone''s new version: ' + Result;
end;

// Probe the new runtime and swap it in (the copy's tools\setup-runtime.ps1).
// Its output goes to Setup's log, and its last line to the user on failure.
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
  if StagedPyTorch <> '' then
    Params := Params + ' -PyTorch "' + StagedPyTorch + '"';
  if HasSwitch(AppUpdateSwitch) then
    Params := Params + ' -InstallMode AppUpdate';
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
  if Code = InstallExitWaiting then begin
    RuntimeState := rsWaiting;
    // The script's reason names what holds the folder; bg-be-gone only when it is.
    if Why = 'setup-runtime.ps1 failed' then
      Why := WaitingText;
    SuppressibleMsgBox(Why, mbInformation, MB_OK, IDOK);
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
#if Variant == "directml"
  // Into the copy, before the swap, so the old version keeps running meanwhile.
  if (StageMode = smStage) and (PyTorchPlan = ppStage) then
    StagePyTorch;
#endif
  SwitchRuntime;
  if (RuntimeState = rsInstalled) and ModelDownloaded then begin
    ForceDirectories(ExtractFileDir(ModelTarget));
    if not FileCopy(ExpandConstant('{tmp}\') + ModelFile, ModelTarget, False) then
      Log('Could not copy the model to ' + ModelTarget);
  end;
#if Variant == "directml"
  // The probe falls back to the DirectML worker when PyTorch's won't start.
  if (RuntimeState = rsInstalled) and (StagedPyTorch <> '') then
    if WorkerHasPyTorch then
      PyTorchState := ptInstalled
    else begin
      PyTorchState := ptFailed;
      PyTorchWhy := 'the new version didn''t start with PyTorch (Setup''s log says why)';
    end;
  // Here, once PyTorch's result is known. [Run] entries can't do it: Setup
  // runs them before ssPostInstall, so before SwitchRuntime.
  if (RuntimeState = rsInstalled) and not HasSwitch(AppUpdateSwitch) and
     WizardIsTaskSelected('pytorch') and WizardIsTaskSelected('model') then
    PrefetchModel;
#endif
end;

// Nonzero when the runtime didn't go in, so a silent install can tell.
function GetCustomSetupExitCode: Integer;
begin
  Result := 0;
  if RuntimeState = rsFailed then
    Result := 1
  else if RuntimeState = rsWaiting then
    Result := SetupExitWaiting;
end;

procedure DeinitializeSetup;
begin
  if StagingLock <> nil then
    StagingLock.Free;
end;
