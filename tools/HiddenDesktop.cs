// Start a program on a desktop of its own, which no one sees, for
// smoke-hidden-desktop.ps1.
//
// A window there never takes the user's focus or covers their screen, and
// closing it (WM_CLOSE) goes through the app's own close path. It shares the
// user's window station, and so the clipboard: a test there must not use it.
using System;
using System.Runtime.InteropServices;
using System.Text;

namespace BgBeGone
{
    public sealed class HiddenDesktop : IDisposable
    {
        // GENERIC_ALL (winnt.h): every right on the desktop it makes. .NET ships no binding.
        const uint GenericAll = 0x10000000;
        // WM_CLOSE (winuser.h): what the title bar's close button sends.
        const uint WmClose = 0x0010;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct StartupInfo
        {
            public int cb;
            public string lpReserved;
            public string lpDesktop;
            public string lpTitle;
            public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars;
            public int dwFillAttribute, dwFlags;
            public short wShowWindow, cbReserved2;
            public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct ProcessInformation
        {
            public IntPtr hProcess, hThread;
            public int dwProcessId, dwThreadId;
        }

        delegate bool EnumWindowsProc(IntPtr hwnd, IntPtr lParam);

        [DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern IntPtr CreateDesktopW(string name, IntPtr device, IntPtr devmode,
                                            uint flags, uint access, IntPtr attributes);

        [DllImport("user32.dll", SetLastError = true)]
        static extern bool CloseDesktop(IntPtr desktop);

        [DllImport("user32.dll")]
        static extern bool EnumDesktopWindows(IntPtr desktop, EnumWindowsProc callback, IntPtr lParam);

        [DllImport("user32.dll")]
        static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint processId);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern int GetClassNameW(IntPtr hwnd, StringBuilder name, int size);

        // The window class of a GTK 4 toplevel on Windows, as listed off bg-be-gone's
        // windows; its others (GdkWin32GL, GdkClipboardNotification, ...) are GTK's own.
        const string GtkToplevelClass = "gdkSurfaceToplevel";

        [DllImport("user32.dll")]
        static extern bool PostMessageW(IntPtr hwnd, uint message, IntPtr wParam, IntPtr lParam);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern bool CreateProcessW(string application, StringBuilder commandLine,
                                          IntPtr processAttributes, IntPtr threadAttributes,
                                          bool inheritHandles, uint flags, IntPtr environment,
                                          string directory, ref StartupInfo startup,
                                          out ProcessInformation info);

        [DllImport("kernel32.dll")]
        static extern bool CloseHandle(IntPtr handle);

        readonly IntPtr desktop;
        public readonly string Name;

        public HiddenDesktop(string name)
        {
            Name = name;
            desktop = CreateDesktopW(name, IntPtr.Zero, IntPtr.Zero, 0, GenericAll, IntPtr.Zero);
            if (desktop == IntPtr.Zero)
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(),
                                                               "CreateDesktop " + name);
        }

        // Starts `commandLine` there, with this process's environment; returns its pid.
        public int Start(string commandLine, string directory)
        {
            var startup = new StartupInfo();
            startup.cb = Marshal.SizeOf(typeof(StartupInfo));
            startup.lpDesktop = Name;      // a bare name: a desktop of this window station
            ProcessInformation info;
            if (!CreateProcessW(null, new StringBuilder(commandLine), IntPtr.Zero, IntPtr.Zero,
                                false, 0, IntPtr.Zero, directory, ref startup, out info))
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error(),
                                                               "CreateProcess " + commandLine);
            CloseHandle(info.hThread);
            CloseHandle(info.hProcess);
            return info.dwProcessId;
        }

        // Asks each GTK window of process `pid` on this desktop to close; returns how many.
        // Only those: a WM_CLOSE to GTK's own helper windows (its GL one) crashed the app.
        public int Close(int pid)
        {
            int asked = 0;
            EnumDesktopWindows(desktop, (hwnd, _) =>
            {
                uint owner;
                GetWindowThreadProcessId(hwnd, out owner);
                var name = new StringBuilder(64);
                GetClassNameW(hwnd, name, name.Capacity);
                if (owner == (uint)pid && name.ToString() == GtkToplevelClass
                        && PostMessageW(hwnd, WmClose, IntPtr.Zero, IntPtr.Zero))
                    asked++;
                return true;
            }, IntPtr.Zero);
            return asked;
        }

        public void Dispose()
        {
            CloseDesktop(desktop);
        }
    }
}
