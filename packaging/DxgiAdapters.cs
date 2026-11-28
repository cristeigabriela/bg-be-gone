// The display adapters DXGI lists, for BgBeGone.Windows.psm1's GPU detection.
//
// The same enumeration src/bgbg/plat/winvram.py does from Python, so the
// installer and the app see the same adapters in the same order. Setup runs
// before any Python is on the PC, hence C# here.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace BgBeGone
{
    public sealed class DxgiAdapter
    {
        public int Index;               // its place in DXGI's list, as DirectML's device_id counts
        public string Name;
        public uint VendorId;           // PCI vendor id
        public uint DeviceId;           // PCI device id
        public ulong DedicatedVideoMemory;
        public uint LuidLow;
        public int LuidHigh;
        public bool Software;           // a software adapter, like the Basic Render Driver
    }

    public static class Dxgi
    {
        // DXGI_ADAPTER_FLAG_SOFTWARE from dxgi.h; .NET ships no binding for it.
        const uint AdapterFlagSoftware = 2;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct AdapterDesc1
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
            public uint VendorId, DeviceId, SubSysId, Revision;
            public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
            public uint LuidLow;
            public int LuidHigh;
            public uint Flags;
        }

        // IID_IDXGIFactory1 and IID_IDXGIAdapter1 from dxgi.h. Only the slots
        // called are declared with their real signature; the others hold
        // their place in the vtable and are never called.
        [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("770aae78-f26f-4dba-a829-253c83d1b387")]
        interface IDXGIFactory1
        {
            void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
            void EnumAdapters(); void MakeWindowAssociation(); void GetWindowAssociation();
            void CreateSwapChain(); void CreateSoftwareAdapter();
            [PreserveSig] int EnumAdapters1(uint index, out IDXGIAdapter1 adapter);
        }

        [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("29038f61-3839-4626-91fd-086879011a05")]
        interface IDXGIAdapter1
        {
            void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
            void EnumOutputs(); void GetDesc(); void CheckInterfaceSupport();
            [PreserveSig] int GetDesc1(out AdapterDesc1 desc);
        }

        [DllImport("dxgi.dll")]
        static extern int CreateDXGIFactory1(ref Guid riid, [MarshalAs(UnmanagedType.Interface)] out IDXGIFactory1 factory);

        // Every adapter, hardware and software, in DXGI's order. None when
        // DXGI itself can't start (no display driver at all).
        public static DxgiAdapter[] List()
        {
            var found = new List<DxgiAdapter>();
            Guid iid = typeof(IDXGIFactory1).GUID;
            IDXGIFactory1 factory;
            if (CreateDXGIFactory1(ref iid, out factory) < 0 || factory == null) return found.ToArray();
            try
            {
                for (uint i = 0; ; i++)
                {
                    IDXGIAdapter1 adapter;
                    // DXGI_ERROR_NOT_FOUND ends the list; any other failure ends it too.
                    if (factory.EnumAdapters1(i, out adapter) < 0 || adapter == null) break;
                    try
                    {
                        AdapterDesc1 d;
                        if (adapter.GetDesc1(out d) < 0) continue;
                        found.Add(new DxgiAdapter
                        {
                            Index = (int)i,
                            Name = d.Description,
                            VendorId = d.VendorId,
                            DeviceId = d.DeviceId,
                            DedicatedVideoMemory = d.DedicatedVideoMemory.ToUInt64(),
                            LuidLow = d.LuidLow,
                            LuidHigh = d.LuidHigh,
                            Software = (d.Flags & AdapterFlagSoftware) != 0,
                        });
                    }
                    finally
                    {
                        Marshal.ReleaseComObject(adapter);
                    }
                }
            }
            finally
            {
                Marshal.ReleaseComObject(factory);
            }
            return found.ToArray();
        }
    }
}
