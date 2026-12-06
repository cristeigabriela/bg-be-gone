// Which processes have a file open, through Windows' Restart Manager, for
// BgBeGone.Windows.psm1 (Get-FolderHolder).
//
// Setup's swap renames the installed runtime, which Windows refuses while any
// file inside it is open. When that refusal outlasts its retries, Setup names
// the program holding a file there instead of guessing it's bg-be-gone.
// Restart Manager only looks: it never restarts or ends anything here.
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

namespace BgBeGone
{
    public sealed class FileHolder
    {
        public int ProcessId;
        public string AppName;      // what Restart Manager calls it: a window title or a description
        public string ServiceName;  // the service's short name, or "" for a plain process
    }

    public static class RestartManager
    {
        // CCH_RM_SESSION_KEY, CCH_RM_MAX_APP_NAME and CCH_RM_MAX_SVC_NAME from
        // RestartManager.h; .NET ships no binding for them.
        // https://learn.microsoft.com/windows/win32/api/restartmanager/ns-restartmanager-rm_process_info
        const int CCH_RM_SESSION_KEY = 32;
        const int CCH_RM_MAX_APP_NAME = 255;
        const int CCH_RM_MAX_SVC_NAME = 63;

        [StructLayout(LayoutKind.Sequential)]
        struct RM_UNIQUE_PROCESS
        {
            public int dwProcessId;
            public System.Runtime.InteropServices.ComTypes.FILETIME ProcessStartTime;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct RM_PROCESS_INFO
        {
            public RM_UNIQUE_PROCESS Process;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = CCH_RM_MAX_APP_NAME + 1)] public string strAppName;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = CCH_RM_MAX_SVC_NAME + 1)] public string strServiceShortName;
            public int ApplicationType;
            public uint AppStatus;
            public uint TSSessionId;
            [MarshalAs(UnmanagedType.Bool)] public bool bRestartable;
        }

        [DllImport("rstrtmgr.dll", CharSet = CharSet.Unicode)]
        static extern int RmStartSession(out uint pSessionHandle, int dwSessionFlags, StringBuilder strSessionKey);

        [DllImport("rstrtmgr.dll")]
        static extern int RmEndSession(uint dwSessionHandle);

        [DllImport("rstrtmgr.dll", CharSet = CharSet.Unicode)]
        static extern int RmRegisterResources(uint dwSessionHandle, uint nFiles, string[] rgsFilenames,
            uint nApplications, RM_UNIQUE_PROCESS[] rgApplications, uint nServices, string[] rgsServiceNames);

        [DllImport("rstrtmgr.dll")]
        static extern int RmGetList(uint dwSessionHandle, out uint pnProcInfoNeeded, ref uint pnProcInfo,
            [In, Out] RM_PROCESS_INFO[] rgAffectedApps, ref uint lpdwRebootReasons);

        // The processes that have one of these files open, or loaded. Files
        // only: Restart Manager refuses a folder, so a process whose current
        // folder is in there isn't found. Throws Win32Exception on a failure.
        public static FileHolder[] Find(string[] paths)
        {
            uint session;
            int rc = RmStartSession(out session, 0, new StringBuilder(CCH_RM_SESSION_KEY + 1));
            if (rc != 0) throw new Win32Exception(rc);
            try
            {
                rc = RmRegisterResources(session, (uint)paths.Length, paths, 0, null, 0, null);
                if (rc != 0) throw new Win32Exception(rc);
                var info = new RM_PROCESS_INFO[0];
                while (true)
                {
                    uint needed, count = (uint)info.Length, reasons = 0;
                    rc = RmGetList(session, out needed, ref count, info, ref reasons);
                    if (rc == 0)
                    {
                        var found = new List<FileHolder>();
                        for (int i = 0; i < count; i++)
                        {
                            found.Add(new FileHolder
                            {
                                ProcessId = info[i].Process.dwProcessId,
                                AppName = info[i].strAppName ?? "",
                                ServiceName = info[i].strServiceShortName ?? "",
                            });
                        }
                        return found.ToArray();
                    }
                    // Too small an array: grow it to what Restart Manager asked
                    // for (a holder may come or go between calls). Else a failure.
                    if (needed <= info.Length) throw new Win32Exception(rc);
                    info = new RM_PROCESS_INFO[needed];
                }
            }
            finally
            {
                RmEndSession(session);
            }
        }
    }
}
