# Diagnose a slow guest screen in iris-win32 on a Windows virtual machine.
#
# Run this in PowerShell (it starts IRIS if IRIS is not open), then press
# Power On within ten seconds. It measures this computer's clock and sleeps,
# then prints which IRIS threads used the processor, once a second for 30
# seconds. Paste the output (also saved to iris-vm-diag.txt beside this
# script) back.
#
#   powershell -ExecutionPolicy Bypass -File win32-vm-threads.ps1
#
# It asks for administrator rights first (one UAC prompt) and goes on in an
# administrator window: an IRIS running as administrator cannot be read from
# an ordinary PowerShell. IRIS_DIAG_NO_ELEVATE=1 skips that.

$ErrorActionPreference = "Stop"
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin -and -not $env:IRIS_DIAG_NO_ELEVATE) {
    Write-Host "Asking Windows to run this as administrator; it goes on in a new window."
    Start-Process powershell -Verb RunAs -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"")
    exit
}
Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
public static class IrisDiag {
    [DllImport("kernel32.dll")] static extern IntPtr OpenThread(int access, bool inherit, int id);
    [DllImport("kernel32.dll")] static extern int GetThreadDescription(IntPtr h, out IntPtr desc);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll")] static extern IntPtr LocalFree(IntPtr p);
    [DllImport("kernel32.dll")] static extern bool SwitchToThread();
    [DllImport("winmm.dll")] static extern uint timeBeginPeriod(uint ms);
    [DllImport("winmm.dll")] static extern uint timeEndPeriod(uint ms);
    public static string Name(int id) {
        IntPtr h = OpenThread(0x0800, false, id);
        if (h == IntPtr.Zero) return "";
        string n = "";
        IntPtr p;
        if (GetThreadDescription(h, out p) >= 0 && p != IntPtr.Zero) { n = Marshal.PtrToStringUni(p); LocalFree(p); }
        CloseHandle(h);
        return n;
    }
    // Nanoseconds per clock read (QueryPerformanceCounter, as Rust's Instant).
    public static double ClockReadNs() {
        const int N = 2000000;
        long t0 = Stopwatch.GetTimestamp();
        long x = 0;
        for (int i = 0; i < N; i++) x ^= Stopwatch.GetTimestamp();
        long t1 = Stopwatch.GetTimestamp();
        GC.KeepAlive(x);
        return (t1 - t0) * 1e9 / Stopwatch.Frequency / N;
    }
    // Nanoseconds per SwitchToThread with nothing else to run.
    public static double YieldNs() {
        const int N = 200000;
        long t0 = Stopwatch.GetTimestamp();
        for (int i = 0; i < N; i++) SwitchToThread();
        return (Stopwatch.GetTimestamp() - t0) * 1e9 / Stopwatch.Frequency / N;
    }
    // Median microseconds a 1 ms sleep takes, with the 1 ms timer period IRIS asks for.
    public static double Sleep1Us() {
        timeBeginPeriod(1);
        double[] s = new double[41];
        for (int i = 0; i < s.Length; i++) {
            long t0 = Stopwatch.GetTimestamp();
            Thread.Sleep(1);
            s[i] = (Stopwatch.GetTimestamp() - t0) * 1e6 / Stopwatch.Frequency;
        }
        timeEndPeriod(1);
        Array.Sort(s);
        return s[s.Length / 2];
    }
    // Median microseconds for another thread to wake from a wait after being signalled.
    public static double WakeUs() {
        double[] s = new double[201];
        var go = new AutoResetEvent(false);
        var done = new AutoResetEvent(false);
        long sent = 0, seen = 0;
        var t = new Thread(() => { for (int i = 0; i < s.Length; i++) { go.WaitOne(); seen = Stopwatch.GetTimestamp(); done.Set(); } });
        t.Start();
        for (int i = 0; i < s.Length; i++) {
            Thread.Sleep(2);
            sent = Stopwatch.GetTimestamp();
            go.Set();
            done.WaitOne();
            s[i] = (seen - sent) * 1e6 / Stopwatch.Frequency;
        }
        t.Join();
        Array.Sort(s);
        return s[s.Length / 2];
    }
}
'@

$out = Join-Path $PSScriptRoot "iris-vm-diag.txt"
$lines = New-Object System.Collections.Generic.List[string]
function Say($s) { $lines.Add($s); Write-Host $s }

Say ("win32-vm-threads 6{0}" -f $(if ($admin) { ", administrator" } else { "" }))
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
Say ("machine: {0}; {1} logical processors; {2}" -f $cpu.Name.Trim(), [Environment]::ProcessorCount, $os.Caption)
Say ("clock: {0:N0} Hz, {1:N0} ns a read" -f [Diagnostics.Stopwatch]::Frequency, [IrisDiag]::ClockReadNs())
# Windows 11 gives a process without a visible window the 15.6 ms system tick
# whatever it asks for, so the sleep here is that tick, not what IRIS gets.
Say ("yield: {0:N0} ns; 1 ms sleep, windowless: {1:N0} us; wake another thread: {2:N0} us" -f [IrisDiag]::YieldNs(), [IrisDiag]::Sleep1Us(), [IrisDiag]::WakeUs())

# The oldest IRIS this PowerShell can open (a second launch hands over to
# the first and exits), and how many it cannot: an IRIS running as
# administrator cannot be read from a PowerShell that is not. Opening the
# handle now also keeps the exit code readable once IRIS has gone.
function Find-Iris {
    $all = @(Get-Process iris-win32 -ErrorAction SilentlyContinue)
    # Each read can be refused on its own (a handle, yet no start time), so
    # a process counts as readable only when every one went through.
    # An IRIS that has exited can stay listed for a moment: skip it.
    $open = @(foreach ($q in $all) { try { $null = $q.Handle; if (-not $q.HasExited) { [pscustomobject]@{ P = $q; T = $q.StartTime } } } catch {} })
    [pscustomobject]@{ Proc = ($open | Sort-Object T | Select-Object -First 1).P; Hidden = $all.Count - $open.Count }
}
function Say-Hidden($n) {
    Say ("{0} IRIS process(es) running as administrator cannot be read from here: open PowerShell with Run as administrator and run this again." -f $n)
}

$f = Find-Iris
if ($f.Hidden -gt 0) { Say-Hidden $f.Hidden; $lines | Set-Content $out; exit 1 }
$p = $f.Proc
if (-not $p) {
    # Not running: start it from where the installer puts it.
    $exe = @("$env:ProgramFiles\IRIS\iris-win32.exe", "$env:LOCALAPPDATA\Programs\IRIS\iris-win32.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $exe) { Say "IRIS (iris-win32) is not running and is not installed in Program Files: open it and run this again."; $lines | Set-Content $out; exit 1 }
    $p = Start-Process -FilePath $exe -PassThru
    $null = $p.Handle
    Start-Sleep -Seconds 3
    Say "started IRIS"
}
Say ("iris-win32 {0} at {1}" -f $p.Id, $p.Path)
Write-Host "Press Power On in IRIS now."

function Snap { $p.Refresh(); $h = @{}; foreach ($t in $p.Threads) { try { $h[$t.Id] = $t.TotalProcessorTime.TotalMilliseconds } catch {} }; $h }
$names = @{}
$a = Snap; $ta = Get-Date
for ($s = 1; $s -le 30; $s++) {
    Start-Sleep -Milliseconds 1000
    if ($p.HasExited) {
        # A crash shows as an NTSTATUS code (0xC0000005 is an access violation).
        Say ("t={0,2}s  IRIS exited, code 0x{1:X8}" -f $s, $p.ExitCode)
        $p = $null
        while (-not $p -and $s -le 30) {
            $f = Find-Iris
            if ($f.Hidden -gt 0) { Say-Hidden $f.Hidden; break }
            $p = $f.Proc
            if (-not $p) { Start-Sleep -Milliseconds 1000; $s++ }
        }
        if (-not $p) { break }
        Say ("t={0,2}s  iris-win32 {1} running" -f $s, $p.Id)
        $names = @{}
        $a = Snap; $ta = Get-Date
        continue
    }
    $b = Snap; $tb = Get-Date
    $dt = ($tb - $ta).TotalMilliseconds
    $row = foreach ($id in $b.Keys) {
        if ($a.ContainsKey($id)) {
            $pct = 100 * ($b[$id] - $a[$id]) / $dt
            if ($pct -ge 2) {
                if (-not $names.ContainsKey($id)) { $n = [IrisDiag]::Name($id); $names[$id] = if ($n) { $n } else { "thread $id" } }
                [pscustomobject]@{ N = $names[$id]; P = $pct }
            }
        }
    }
    $text = ($row | Sort-Object P -Descending | ForEach-Object { "{0} {1:N0}%" -f $_.N, $_.P }) -join ", "
    Say ("t={0,2}s  {1}" -f $s, $text)
    $a = $b; $ta = $tb
}
$lines | Set-Content $out
Write-Host "Saved to $out"
