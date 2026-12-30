using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using SkylinePrism.Core.IO;
using Xunit;

namespace SkylinePrism.Tests.IO;

/// <summary>
/// Two DuckDB reads at once crash the process, so the gate lets one through at a time. A mistake in it shows
/// as a crash or as a reader that waits forever, so every wait here has a limit.
/// </summary>
public class DuckDbGateTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    [Fact]
    public async Task ReadersOnManyThreads_TakeTurns()
    {
        int reading = 0, most = 0;
        var readers = Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
        {
            using var conn = DuckDbGate.Open();
            var now = Interlocked.Increment(ref reading);
            InterlockedMax(ref most, now);
            using (var cmd = conn.CreateCommand())
            {
                cmd.CommandText = "SELECT sum(i) FROM range(200000) t(i)";
                Assert.Equal(19999900000d, Convert.ToDouble(cmd.ExecuteScalar()!.ToString()));
            }

            Interlocked.Decrement(ref reading);
        })).ToArray();

        await Task.WhenAll(readers).WaitAsync(Limit);
        Assert.Equal(1, most);
    }

    /// <summary>A reader that opens a second connection part way waits for itself if it has to take a turn.</summary>
    [Fact]
    public async Task AConnectionInsideARead_SharesItsTurn_AndHoldsItToTheLast()
    {
        await Task.Run(() =>
        {
            var outer = DuckDbGate.Open();
            var inner = DuckDbGate.Open();
            outer.Dispose();
            var other = OpenElsewhere();
            Assert.False(other.Wait(200), "the inner connection still reads");
            inner.Dispose();
            Assert.True(other.Wait(Limit));
        }).WaitAsync(Limit);
    }

    [Fact]
    public async Task DisposingTwice_GivesUpOneTurn()
    {
        await Task.Run(() =>
        {
            var first = DuckDbGate.Open();
            first.Dispose();
            first.Dispose();

            using var second = DuckDbGate.Open();
            var other = OpenElsewhere();
            Assert.False(other.Wait(200), "a second turn was handed out");
            second.Dispose();
            Assert.True(other.Wait(Limit));
        }).WaitAsync(Limit);
    }

    /// <summary>The rollup's readers are iterators, which may be moved on by one thread and ended by another.</summary>
    [Fact]
    public async Task AnIteratorEndedEarlyOnAnotherThread_GivesUpItsTurn()
    {
        var rows = Rows().GetEnumerator();
        await Task.Run(() => Assert.True(rows.MoveNext())).WaitAsync(Limit);
        await Task.Run(rows.Dispose).WaitAsync(Limit);
        await OpenElsewhere().WaitAsync(Limit);

        static IEnumerable<int> Rows()
        {
            using var conn = DuckDbGate.Open();
            yield return 1;
            yield return 2;
        }
    }

    /// <summary>Work on the files themselves, as a merge's last step is, needs the turn with no connection open.</summary>
    [Fact]
    public async Task Hold_KeepsTheTurnBetweenConnections()
    {
        await Task.Run(() =>
        {
            Task other;
            using (DuckDbGate.Hold())
            {
                DuckDbGate.Open().Dispose();
                other = OpenElsewhere();
                Assert.False(other.Wait(200), "the turn ended with the connection");
            }

            Assert.True(other.Wait(Limit));
        }).WaitAsync(Limit);
    }

    [Fact]
    public async Task AWait_SaysThatItWaits_AndEndsWhenCancelled()
    {
        using var holding = new ManualResetEventSlim();
        using var done = new ManualResetEventSlim();
        var holder = Elsewhere(() =>
        {
            using var turn = DuckDbGate.Hold();
            holding.Set();
            done.Wait(Limit);
        });
        Assert.True(holding.Wait(Limit));

        using var stop = new CancellationTokenSource();
        var said = new List<string>();
        var waiter = Elsewhere(() =>
        {
            using var waiting = DuckDbGate.Waiting(stop.Token, line =>
            {
                said.Add(line);
                stop.Cancel();
            });
            DuckDbGate.Open().Dispose();
        });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiter.WaitAsync(Limit));
        Assert.Contains("Waiting", Assert.Single(said));

        done.Set();
        await holder.WaitAsync(Limit);
        await OpenElsewhere().WaitAsync(Limit); // the cancelled wait took no turn with it
    }

    /// <summary>A connection left open by a failed setup would keep every later reader waiting.</summary>
    [Fact]
    public async Task AFailedSetup_GivesUpItsTurn()
    {
        var file = Path.GetTempFileName();
        try
        {
            await Elsewhere(() => Assert.ThrowsAny<IOException>(
                () => DuckDbTuning.Open(256, Path.Combine(file, "under-a-file")))).WaitAsync(Limit);
            await OpenElsewhere().WaitAsync(Limit);
        }
        finally
        {
            File.Delete(file);
        }
    }

    /// <summary>A connection opened beside the gate takes no turn, and is the crash again.</summary>
    [Fact]
    public void NothingOpensDuckDbBesideTheGate()
    {
        var root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
        Assert.True(Directory.Exists(Path.Combine(root, "src")), root);
        var opens = new[] { "src", "tests" }
            .SelectMany(d => Directory.EnumerateFiles(Path.Combine(root, d), "*.cs", SearchOption.AllDirectories))
            .Where(f => Path.GetFileName(f) is not ("DuckDbGate.cs" or "DuckDbGateTests.cs")
                && Regex.IsMatch(File.ReadAllText(f), @"new\s+[\w.]*DuckDBConnection\s*\("))
            .Select(Path.GetFileName);
        Assert.Empty(opens);
    }

    /// <summary>A reader that is not part of this flow, as another pane's is not.</summary>
    private static Task OpenElsewhere() => Elsewhere(() => DuckDbGate.Open().Dispose());

    private static Task Elsewhere(Action read)
    {
        using (ExecutionContext.SuppressFlow())
            return Task.Run(read);
    }

    private static void InterlockedMax(ref int target, int value)
    {
        int seen;
        while (value > (seen = Volatile.Read(ref target)) && Interlocked.CompareExchange(ref target, value, seen) != seen)
        {
        }
    }
}
