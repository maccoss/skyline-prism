using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO.Pipes;
using SkylinePrism.Skyline;
using SkylineTool;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// Telling a Skyline without the JSON-RPC interface (a Skyline release, or an old Skyline-daily) apart from
/// one that has it, and what the user is told (JsonRpcAvailability, SkylineHost).
/// </summary>
public class JsonRpcAvailabilityTests
{
    // The shape Skyline gives the legacy tool-service name: a GUID, dashes and all.
    private const string Legacy = "1f0c8a4e-5b7d-4c1e-9a3f-2d6b8e0c4a71";
    private static readonly string Json = JsonToolConstants.GetJsonPipeName(Legacy);

    private static JsonRpcState ProbeWith(TimeSpan wait, Func<int, IReadOnlyCollection<string>?> pipesAtPoll,
        out int polls, out int sleeps)
    {
        var listed = 0;
        var slept = 0;
        var state = JsonRpcAvailability.Probe(Legacy, wait, () => pipesAtPoll(listed++), _ => slept++);
        polls = listed;
        sleeps = slept;
        return state;
    }

    [Fact]
    public void JsonPipePresent_IsAvailable_WithoutWaiting()
    {
        var state = ProbeWith(TimeSpan.FromSeconds(3), _ => new[] { Legacy, Json }, out var polls, out var sleeps);
        Assert.Equal(JsonRpcState.Available, state);
        Assert.Equal(1, polls);
        Assert.Equal(0, sleeps);
    }

    [Fact]
    public void JsonPipeThatAppearsLate_IsAvailable()
    {
        // Skyline starts the JSON server on its own thread, so the legacy pipe can be up first.
        var state = ProbeWith(TimeSpan.FromSeconds(3), poll => poll < 4 ? new[] { Legacy } : new[] { Legacy, Json },
            out var polls, out _);
        Assert.Equal(JsonRpcState.Available, state);
        Assert.Equal(5, polls);
    }

    [Fact]
    public void LegacyPipeAlone_IsLegacyOnly_AfterTheWholeWait()
    {
        var state = ProbeWith(TimeSpan.FromSeconds(1), _ => new[] { Legacy, "some-other-pipe" }, out var polls, out var sleeps);
        Assert.Equal(JsonRpcState.LegacyOnly, state);
        // 1 s at 100 ms: a look at the start and after each of ten waits.
        Assert.Equal(11, polls);
        Assert.Equal(10, sleeps);
    }

    [Fact]
    public void NeitherPipe_IsNoPipes()
    {
        var state = ProbeWith(TimeSpan.FromMilliseconds(200), _ => new[] { "some-other-pipe" }, out _, out _);
        Assert.Equal(JsonRpcState.NoPipes, state);
    }

    [Fact]
    public void UnreadablePipeList_IsUnknown_SoTheCallerCarriesOn()
    {
        var state = ProbeWith(TimeSpan.FromSeconds(3), _ => null, out var polls, out _);
        Assert.Equal(JsonRpcState.Unknown, state);
        Assert.Equal(1, polls);
    }

    [Fact]
    public void AJsonPipeNameArgument_IsAvailable_WithoutLooking()
    {
        var listed = 0;
        var state = JsonRpcAvailability.Probe(Json, TimeSpan.FromSeconds(3), () => { listed++; return null; }, _ => { });
        Assert.Equal(JsonRpcState.Available, state);
        Assert.Equal(0, listed);
    }

    [Fact]
    public void RealPipes_LegacyAloneThenBoth()
    {
        // The real pipe namespace, with real server pipes: what Skyline 25.1 offers, then what 26.1.1 offers.
        var legacy = Guid.NewGuid().ToString();
        using var legacyServer = new NamedPipeServerStream(legacy, PipeDirection.InOut, 1,
            PipeTransmissionMode.Message, PipeOptions.Asynchronous);
        Assert.Equal(JsonRpcState.LegacyOnly, JsonRpcAvailability.Probe(legacy, TimeSpan.FromMilliseconds(300)));

        using var jsonServer = new NamedPipeServerStream(JsonToolConstants.GetJsonPipeName(legacy), PipeDirection.InOut, 1,
            PipeTransmissionMode.Message, PipeOptions.Asynchronous);
        Assert.Equal(JsonRpcState.Available, JsonRpcAvailability.Probe(legacy, TimeSpan.FromMilliseconds(300)));
    }

    [Fact]
    public void RealPipes_NeitherPipe_IsNoPipes()
        => Assert.Equal(JsonRpcState.NoPipes,
            JsonRpcAvailability.Probe(Guid.NewGuid().ToString(), TimeSpan.FromMilliseconds(200)));

    [Theory]
    [InlineData(@"C:\Users\x\AppData\Local\Apps\2.0\a\b\skyl..tion_1\Skyline.exe", true, false)]
    [InlineData(@"C:\Users\x\AppData\Local\Apps\2.0\a\b\skyl..tion_1\Skyline-daily.exe", false, true)]
    [InlineData(@"C:\Users\x\AppData\Local\Apps\2.0\a\b\skyl..tion_1\SKYLINE-DAILY.EXE", false, true)]
    public void SkylineExecutables_AreRecognized(string path, bool release, bool daily)
    {
        var host = SkylineHost.FromExecutable(path, "26.1.0.142");
        Assert.NotNull(host);
        Assert.Equal(release, host!.IsRelease);
        Assert.Equal(daily, host.IsDaily);
        Assert.Equal("26.1.0.142", host.VersionText);
    }

    [Theory]
    [InlineData(@"C:\Program Files\dotnet\dotnet.exe")]
    [InlineData(@"C:\Windows\explorer.exe")]
    [InlineData(@"C:\tools\SkylineRunner.exe")]
    [InlineData(null)]
    [InlineData("")]
    public void OtherExecutables_AreNotSkyline(string? path)
        => Assert.Null(SkylineHost.FromExecutable(path, "1.0"));

    [Fact]
    public void ReleaseSkyline_IsToldToInstallSkylineDaily_WithItsVersion()
    {
        var message = JsonRpcAvailability.Explain("PRISM", new SkylineHost("Skyline.exe", "26.1.0.142"));
        Assert.Contains("started from Skyline 26.1.0.142", message);
        Assert.Contains("install Skyline-daily from skyline.ms", message);
        Assert.Contains("does not replace it", message);
        Assert.Contains("install PRISM into Skyline-daily", message);
        Assert.Contains("future Skyline release", message);
        Assert.Contains("Skyline 26.1.0.142", JsonRpcAvailability.StatusLine(new SkylineHost("Skyline.exe", "26.1.0.142")));
    }

    [Fact]
    public void OldSkylineDaily_IsToldToUpdate_NotToInstallBesideARelease()
    {
        var host = new SkylineHost("Skyline-daily.exe", "25.1.1.213");
        var message = JsonRpcAvailability.Explain("Glimpse", host);
        Assert.Contains("Skyline-daily 25.1.1.213", message);
        Assert.Contains("Restart Skyline-daily so it can offer its latest update", message);
        Assert.Contains("install the latest Skyline-daily from skyline.ms", message);
        // Skyline hides its Help > Check for Updates item, so naming it would send the user nowhere.
        Assert.DoesNotContain("Check for Updates", message);
        Assert.DoesNotContain("beside", message);
        // A new build whose JSON server failed to start looks the same, so it is not called old outright.
        Assert.Contains("an older build, or its tool service did not start", message);
        Assert.Contains("Restart or update Skyline-daily", JsonRpcAvailability.StatusLine(host));
    }

    [Fact]
    public void NoPipes_SaysTheSkylineHasGone()
    {
        var line = JsonRpcAvailability.NoSkylineLine("PRISM");
        Assert.Contains("no longer listening", line);
        Assert.Contains("Start PRISM again from Skyline's Tools menu", line);
        Assert.All(line, c => Assert.True(c < 128));
    }

    [Fact]
    public void UnknownLauncher_StillPointsAtSkylineDaily()
    {
        var message = JsonRpcAvailability.Explain("PRISM", null);
        Assert.Contains("does not offer Skyline's JSON-RPC interface", message);
        Assert.Contains("install Skyline-daily from skyline.ms", message);
    }

    [Fact]
    public void UnknownVersion_IsSaidPlainly()
        => Assert.Contains("Skyline (version unknown)",
            JsonRpcAvailability.Explain("PRISM", new SkylineHost("Skyline.exe", null)));

    [Fact]
    public void Messages_ArePlainAscii()
    {
        foreach (var host in new[] { null, new SkylineHost("Skyline.exe", "26.1.0.142"), new SkylineHost("Skyline-daily.exe", "25.1.1.213") })
        {
            foreach (var text in new[] { JsonRpcAvailability.Explain("PRISM", host), JsonRpcAvailability.StatusLine(host) })
                Assert.All(text, c => Assert.True(c < 128, $"non-ASCII character U+{(int)c:X4} in: {text}"));
        }
    }

    [Fact]
    public void ParentProcessId_IsTheProcessThatStartedIt()
    {
        using var child = Process.Start(new ProcessStartInfo("cmd.exe", "/c ping -n 30 127.0.0.1 > nul")
        {
            CreateNoWindow = true,
            UseShellExecute = false,
        })!;
        try
        {
            Assert.Equal(Environment.ProcessId, SkylineHost.ParentProcessId(child));
        }
        finally
        {
            child.Kill(entireProcessTree: true);
        }
    }

    [Fact]
    public void Launching_IsNull_WhenTheParentIsNotSkyline()
        => Assert.Null(SkylineHost.Launching()); // the test host is started by dotnet, not Skyline
}
