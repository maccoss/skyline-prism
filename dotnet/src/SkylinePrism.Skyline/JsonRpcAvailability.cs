#nullable enable

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using SkylineTool;

namespace SkylinePrism.Skyline;

/// <summary>What the Skyline that launched the tool is listening on.</summary>
public enum JsonRpcState
{
    /// <summary>The JSON-RPC pipe is there: connect as usual.</summary>
    Available,

    /// <summary>
    /// Only the legacy tool-service pipe is there. The launching Skyline predates the JSON-RPC interface -
    /// every Skyline release so far, and older Skyline-daily builds (25.1.1.213 has none; 26.1.1.309 has it) -
    /// so no amount of waiting will make it answer.
    /// </summary>
    LegacyOnly,

    /// <summary>Neither pipe: the Skyline that launched the tool has gone, or never started its service.</summary>
    NoPipes,

    /// <summary>The pipe list could not be read, so nothing is known: carry on as if it were available.</summary>
    Unknown,
}

/// <summary>
/// Tells a Skyline that has no JSON-RPC interface apart from one that is merely busy, and says what to do
/// about it.
/// </summary>
/// <remarks>
/// <para>When Skyline launches a tool whose arguments contain <c>$(SkylineConnection)</c>, it starts its
/// tool service and passes the tool that service's LEGACY pipe name. A Skyline with the JSON-RPC interface
/// starts a second pipe beside it, named by <see cref="JsonToolConstants.GetJsonPipeName"/>; one without it
/// starts only the legacy pipe. Connecting cannot tell the two apart - a pipe that does not exist and a pipe
/// whose one instance is busy both time out the same way - but the pipe namespace can, and listing it opens
/// nothing.</para>
///
/// <para>The legacy pipe itself is no help: its protocol is BinaryFormatter, which .NET 9 removed, so even
/// asking it for its version is not possible from this tool. The launching Skyline's version comes from its
/// executable instead (<see cref="SkylineHost.Launching"/>).</para>
///
/// <para>The gate is the pipe, never the version number, so a future Skyline release that has the interface
/// passes without this code knowing its version.</para>
/// </remarks>
public static class JsonRpcAvailability
{
    /// <summary>
    /// How long to watch for the JSON pipe before deciding it is not coming. Skyline starts the JSON server on
    /// a thread of its own just before it launches the tool, so the pipe is normally there by the time the tool
    /// looks; this covers a slow start. Only a Skyline without the interface ever waits it out.
    /// </summary>
    public static readonly TimeSpan DefaultWait = TimeSpan.FromSeconds(3);

    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(100);

    private const string PipeNamespace = @"\\.\pipe\";

    /// <summary>
    /// What the Skyline that passed <paramref name="legacyPipeName"/> (the tool's <c>args[0]</c>) is listening
    /// on. Returns <see cref="JsonRpcState.Available"/> at once when the JSON pipe is there; otherwise watches
    /// for up to <paramref name="wait"/>.
    /// </summary>
    public static JsonRpcState Probe(string legacyPipeName, TimeSpan wait) =>
        Probe(legacyPipeName, wait, ListPipes, Thread.Sleep);

    /// <summary><see cref="Probe(string, TimeSpan)"/> with the pipe list and the wait supplied, for tests.</summary>
    internal static JsonRpcState Probe(string legacyPipeName, TimeSpan wait,
        Func<IReadOnlyCollection<string>?> listPipes, Action<TimeSpan> sleep)
    {
        if (string.IsNullOrWhiteSpace(legacyPipeName))
            throw new ArgumentException("Pipe name is required.", nameof(legacyPipeName));
        // Already the JSON name (a tool started by hand from ~/.skyline-mcp): there is no legacy name to look for.
        if (legacyPipeName.StartsWith(JsonToolConstants.JSON_PIPE_PREFIX, StringComparison.Ordinal))
            return JsonRpcState.Available;

        var jsonPipeName = JsonToolConstants.GetJsonPipeName(legacyPipeName);
        var polls = Math.Max(0, (int)Math.Ceiling(wait.TotalMilliseconds / PollInterval.TotalMilliseconds));
        for (var poll = 0; ; poll++)
        {
            var pipes = listPipes();
            if (pipes is null)
                return JsonRpcState.Unknown;
            if (pipes.Contains(jsonPipeName))
                return JsonRpcState.Available;
            // The legacy pipe alone is not decided on early: the two servers start on separate threads, so the
            // legacy one can be listening a moment before the JSON one.
            if (poll >= polls)
                return pipes.Contains(legacyPipeName) ? JsonRpcState.LegacyOnly : JsonRpcState.NoPipes;
            sleep(PollInterval);
        }
    }

    /// <summary>The names of the pipes on this machine (case-insensitive, as Windows treats them), or null.</summary>
    internal static IReadOnlyCollection<string>? ListPipes()
    {
        try
        {
            return Directory.GetFiles(PipeNamespace)
                .Select(p => p.StartsWith(PipeNamespace, StringComparison.OrdinalIgnoreCase)
                    ? p.Substring(PipeNamespace.Length)
                    : Path.GetFileName(p))
                .ToHashSet(StringComparer.OrdinalIgnoreCase);
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    /// What to tell the user when the launching Skyline has no JSON-RPC interface: which Skyline they started
    /// <paramref name="toolName"/> from, and what to install or update. Says nothing about working without
    /// Skyline; the caller adds that, since each tool's standalone mode is its own.
    /// </summary>
    public static string Explain(string toolName, SkylineHost? host)
    {
        if (host is { IsDaily: true })
        {
            // Not "Help > Check for Updates": Skyline hides that menu item (Skyline.cs sets it invisible and
            // nothing shows it). A ClickOnce Skyline-daily offers its update when it starts instead.
            // And not "too old" outright: a build that has the interface but whose JSON server failed to start
            // looks exactly the same from here.
            return $"{toolName} was started from Skyline-daily {host.VersionText}, which is not offering the "
                   + $"JSON-RPC interface {toolName} uses to talk to Skyline: it is an older build, or its tool "
                   + "service did not start.\n\n"
                   + "Restart Skyline-daily so it can offer its latest update, or install the latest Skyline-daily "
                   + $"from skyline.ms, then start {toolName} again from its Tools menu.";
        }

        var started = host is { IsRelease: true }
            ? $"{toolName} was started from Skyline {host.VersionText}. "
            : $"{toolName} was started by a program that does not offer Skyline's JSON-RPC interface. ";
        return started
               + $"{toolName} talks to Skyline through its JSON-RPC interface, which so far only Skyline-daily has; "
               + "a future Skyline release will include it.\n\n"
               + $"To use {toolName} with Skyline now, install Skyline-daily from skyline.ms (it installs beside "
               + $"Skyline and does not replace it), then install {toolName} into Skyline-daily from Tools > Tool Store.";
    }

    /// <summary>One line for a status bar: the short form of <see cref="Explain"/>.</summary>
    public static string StatusLine(SkylineHost? host) => host is { IsDaily: true }
        ? $"Not connected: Skyline-daily {host.VersionText} is not offering a JSON-RPC interface. Restart or update Skyline-daily."
        : host is { IsRelease: true }
            ? $"Not connected: Skyline {host.VersionText} has no JSON-RPC interface. Skyline-daily is needed for now."
            : "Not connected: the launching program has no Skyline JSON-RPC interface. Skyline-daily is needed for now.";

    /// <summary>
    /// One line for <see cref="JsonRpcState.NoPipes"/>: neither pipe is there, so the Skyline that launched the
    /// tool has closed (or something else passed the argument). Waiting for it, or calling it connected, only
    /// hides that.
    /// </summary>
    public static string NoSkylineLine(string toolName) =>
        $"Not connected: the Skyline that started {toolName} is no longer listening for tools (it may have closed). "
        + $"Start {toolName} again from Skyline's Tools menu.";
}

/// <summary>The Skyline executable that launched the tool: which edition, and which version.</summary>
/// <param name="ExeName">The executable's file name: <c>Skyline.exe</c> for a release, <c>Skyline-daily.exe</c>
/// for Skyline-daily (the ClickOnce installs name them so; both report the product name "Skyline").</param>
/// <param name="Version">The executable's file version, e.g. <c>26.1.0.142</c>, or null if it has none.</param>
public sealed record SkylineHost(string ExeName, string? Version)
{
    /// <summary>Skyline-daily.</summary>
    public bool IsDaily => string.Equals(ExeName, "Skyline-daily.exe", StringComparison.OrdinalIgnoreCase);

    /// <summary>A Skyline release (or a developer build, which is named the same).</summary>
    public bool IsRelease => string.Equals(ExeName, "Skyline.exe", StringComparison.OrdinalIgnoreCase);

    /// <summary>The version for a message, or "(version unknown)".</summary>
    public string VersionText => string.IsNullOrWhiteSpace(Version) ? "(version unknown)" : Version!;

    /// <summary>The host described by an executable path, or null if it is not a Skyline executable.</summary>
    public static SkylineHost? FromExecutable(string? path, string? version)
    {
        if (string.IsNullOrWhiteSpace(path))
            return null;
        var name = Path.GetFileName(path);
        var host = new SkylineHost(name, string.IsNullOrWhiteSpace(version) ? null : version!.Trim());
        return host.IsDaily || host.IsRelease ? host : null;
    }

    /// <summary>
    /// The Skyline that launched this process - its parent, since Skyline starts a tool directly - or null if
    /// the parent is not Skyline, has exited, or cannot be read.
    /// </summary>
    public static SkylineHost? Launching()
    {
        try
        {
            using var self = Process.GetCurrentProcess();
            var parentId = ParentProcessId(self);
            if (parentId is null)
                return null;
            using var parent = Process.GetProcessById(parentId.Value);
            // A parent that started after this process is a later process that reused the id.
            if (parent.StartTime > self.StartTime)
                return null;
            var path = parent.MainModule?.FileName;
            return FromExecutable(path, path is null ? null : FileVersionInfo.GetVersionInfo(path).FileVersion);
        }
        catch (Exception)
        {
            return null;
        }
    }

    internal static int? ParentProcessId(Process process)
    {
        var info = new ProcessBasicInformation();
        var status = NtQueryInformationProcess(process.Handle, 0, ref info, Marshal.SizeOf<ProcessBasicInformation>(), out _);
        return status == 0 ? (int)info.InheritedFromUniqueProcessId : null;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessBasicInformation
    {
        public IntPtr ExitStatus;
        public IntPtr PebBaseAddress;
        public IntPtr AffinityMask;
        public IntPtr BasePriority;
        public IntPtr UniqueProcessId;
        public IntPtr InheritedFromUniqueProcessId;
    }

    [DllImport("ntdll.dll")]
    private static extern int NtQueryInformationProcess(IntPtr processHandle, int processInformationClass,
        ref ProcessBasicInformation processInformation, int processInformationLength, out int returnLength);
}
