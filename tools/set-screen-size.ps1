<#
.SYNOPSIS
  Set this session's screen size, so the UI suite's windows fit on a CI runner.

.DESCRIPTION
  GitHub's Windows runners have a 1024x768 screen, and Windows keeps a window
  inside the screen's work area. There the UI suite's 1460x845 window came out
  1024x720, and Batch's Format row sat under the Run batch bar, where its
  clicks landed on the bar instead. A hidden desktop has its session's screen
  size, so this runs before the suite.

  The change lasts until the session ends; nothing is saved.

  -Mode Test asks Windows whether the size would work, and changes nothing.

.PARAMETER Width
  The screen's width, in pixels.

.PARAMETER Height
  The screen's height, in pixels.

.PARAMETER Mode
  Apply (the default) or Test.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][int]$Width,
    [Parameter(Mandatory = $true)][int]$Height,
    [ValidateSet('Apply', 'Test')][string]$Mode = 'Apply'
)

$ErrorActionPreference = 'Stop'

# EnumDisplaySettingsW and ChangeDisplaySettingsW, with DEVMODEW's display
# fields (wingdi.h): .NET has no managed way to change the screen mode.
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;

public static class ScreenMode {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct DEVMODE {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmDeviceName;
        public short dmSpecVersion;
        public short dmDriverVersion;
        public short dmSize;
        public short dmDriverExtra;
        public int dmFields;
        public int dmPositionX;
        public int dmPositionY;
        public int dmDisplayOrientation;
        public int dmDisplayFixedOutput;
        public short dmColor;
        public short dmDuplex;
        public short dmYResolution;
        public short dmTTOption;
        public short dmCollate;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmFormName;
        public short dmLogPixels;
        public int dmBitsPerPel;
        public int dmPelsWidth;
        public int dmPelsHeight;
        public int dmDisplayFlags;
        public int dmDisplayFrequency;
        public int dmICMMethod;
        public int dmICMIntent;
        public int dmMediaType;
        public int dmDitherType;
        public int dmReserved1;
        public int dmReserved2;
        public int dmPanningWidth;
        public int dmPanningHeight;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern bool EnumDisplaySettings(string deviceName, int modeNum, ref DEVMODE devMode);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern int ChangeDisplaySettings(ref DEVMODE devMode, int flags);
}
'@

# From winuser.h and wingdi.h; no .NET assembly defines them.
# https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-changedisplaysettingsw
$ENUM_CURRENT_SETTINGS = -1
$DM_PELSWIDTH = 0x00080000
$DM_PELSHEIGHT = 0x00100000
$CDS_DYNAMIC = 0         # for this session only, not saved in the registry
$CDS_TEST = 0x00000002
$DISP_CHANGE_SUCCESSFUL = 0

# The primary display. PowerShell hands a string parameter "" for $null, which
# names no display.
$PRIMARY_DISPLAY = [NullString]::Value

function New-DevMode {
    $devMode = New-Object ScreenMode+DEVMODE
    $devMode.dmSize = [Runtime.InteropServices.Marshal]::SizeOf($devMode)
    $devMode
}

$current = New-DevMode
if (-not [ScreenMode]::EnumDisplaySettings($PRIMARY_DISPLAY, $ENUM_CURRENT_SETTINGS, [ref]$current)) {
    throw 'EnumDisplaySettings could not read the current screen mode'
}
$was = "$($current.dmPelsWidth)x$($current.dmPelsHeight)"

$wanted = $current
$wanted.dmPelsWidth = $Width
$wanted.dmPelsHeight = $Height
$wanted.dmFields = $DM_PELSWIDTH -bor $DM_PELSHEIGHT
$flags = if ($Mode -eq 'Test') { $CDS_TEST } else { $CDS_DYNAMIC }
$result = [ScreenMode]::ChangeDisplaySettings([ref]$wanted, $flags)
if ($result -ne $DISP_CHANGE_SUCCESSFUL) {
    $sizes = New-Object System.Collections.Generic.SortedSet[string]
    $probe = New-DevMode
    for ($i = 0; [ScreenMode]::EnumDisplaySettings($PRIMARY_DISPLAY, $i, [ref]$probe); $i++) {
        $null = $sizes.Add("$($probe.dmPelsWidth)x$($probe.dmPelsHeight)")
    }
    throw "The screen can't be ${Width}x${Height} (ChangeDisplaySettings returned $result). It is $was; it can be: $($sizes -join ', ')"
}
if ($Mode -eq 'Test') {
    "The screen can be ${Width}x${Height}; it stays $was."
} else {
    "The screen was $was; it is ${Width}x${Height} now."
}
