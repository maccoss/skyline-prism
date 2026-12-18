using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// The window tests' UI thread: a window that never finishes building fails its test instead of
/// holding the CI job until someone cancels it, and no test builds windows on a thread of its own.
/// </summary>
[Collection(WpfThread.Collection)]
public class WpfThreadTests
{
    /// <summary>
    /// What hung CI for two hours: a window body that does not return, waited on with no limit. The
    /// old per-test helper Joined its thread forever; this must fail within the bound, and say where.
    /// </summary>
    [Fact]
    public void ABodyThatNeverReturns_FailsItsTest_AndLaterCallsFailAtOnce()
    {
        var ui = new WpfThread("stuck test thread");
        using var gate = new ManualResetEventSlim();
        try
        {
            var clock = Stopwatch.StartNew();
            var hung = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
                ui.Invoke(() => { gate.Wait(); return 0; }, TimeSpan.FromMilliseconds(300), "TheHangingTest"));
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10), $"waited {clock.Elapsed}");
            Assert.Contains("TheHangingTest did not finish", hung.Message, StringComparison.Ordinal);

            // The dispatcher is still inside the first body: a second call must not queue behind it.
            clock.Restart();
            var next = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
                ui.Invoke(() => 0, TimeSpan.FromSeconds(30), "TheNextTest"));
            Assert.True(clock.Elapsed < TimeSpan.FromSeconds(5), $"waited {clock.Elapsed}");
            Assert.Contains("still stuck in TheHangingTest", next.Message, StringComparison.Ordinal);
        }
        finally
        {
            gate.Set(); // let the background thread go
        }
    }

    [Fact]
    public void ABodyThatThrows_FailsWithItsException_AndTheThreadCarriesOn()
    {
        var ui = new WpfThread("throwing test thread");

        var failed = Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
            ui.Invoke<int>(() => throw new InvalidOperationException("InitializeComponent blew up"), null, "Throws"));
        Assert.Contains("InitializeComponent blew up", failed.Message, StringComparison.Ordinal);

        Assert.Equal(42, ui.Invoke(() => 42, null, "AfterTheThrow"));
    }

    [Fact]
    public void EveryBodyRunsOnOneStaThread()
    {
        var first = WpfThread.Run(() => (Environment.CurrentManagedThreadId, Thread.CurrentThread.GetApartmentState()));
        var second = WpfThread.Run(() => Environment.CurrentManagedThreadId);

        Assert.Equal(ApartmentState.STA, first.Item2);
        Assert.Equal(first.CurrentManagedThreadId, second);
        Assert.NotEqual(Environment.CurrentManagedThreadId, second);
    }

    /// <summary>
    /// Two UI threads initializing WPF at once is what hung; a test class that starts its own again,
    /// or uses the shared thread outside its collection, would bring that back unnoticed.
    /// </summary>
    [Fact]
    public void NoTestStartsAUiThreadOfItsOwn_AndEveryWindowTestIsInTheCollection()
    {
        var sources = Directory.GetFiles(ProjectDirectory, "*.cs", SearchOption.TopDirectoryOnly)
            .Where(f => Path.GetFileName(f) is not ("WpfThread.cs" or "WpfThreadTests.cs"))
            .Select(f => (Name: Path.GetFileName(f), Text: File.ReadAllText(f)))
            .ToArray();
        Assert.Contains(sources, s => s.Name == "PanoramaPublishWindowTests.cs"); // the scan found the sources

        var ownThread = sources.Where(s => s.Text.Contains("SetApartmentState(", StringComparison.Ordinal)).Select(s => s.Name);
        Assert.True(!ownThread.Any(), "Build windows with WpfThread.Run, not on a thread of your own: " + string.Join(", ", ownThread));

        var outside = sources
            .Where(s => s.Text.Contains("WpfThread.Run(", StringComparison.Ordinal)
                        && !Regex.IsMatch(s.Text, @"\[Collection\(WpfThread\.Collection\)\]"))
            .Select(s => s.Name);
        Assert.True(!outside.Any(), "A class using WpfThread.Run needs [Collection(WpfThread.Collection)]: " + string.Join(", ", outside));
    }

    private static string ProjectDirectory => Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
}
