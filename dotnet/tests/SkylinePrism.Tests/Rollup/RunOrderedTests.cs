using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SkylinePrism.Core.Rollup;
using Xunit;

namespace SkylinePrism.Tests.Rollup;

/// <summary>
/// The rollup's queues. Their source holds a DuckDB connection, so whichever part fails, the source must have
/// ended by the time the stage does; one left blocked on a full queue would keep every later read waiting.
/// </summary>
public class RunOrderedTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);
    private bool _ended;

    private IEnumerable<int> Source()
    {
        try
        {
            for (var i = 0; i < 100_000; i++)
                yield return i;
        }
        finally
        {
            _ended = true;
        }
    }

    [Fact]
    public async Task EmitsInOrder_AndCountsWhatWasFiltered()
    {
        var seen = new List<string>();
        var filtered = await Task.Run(() => TransitionRollup.RunOrdered(
            Enumerable.Range(0, 500), 4, i =>
            {
                Thread.SpinWait(i % 7 * 500);
                return i % 5 == 0 ? null : i.ToString();
            }, seen.Add, default)).WaitAsync(Limit);

        Assert.Equal(100, filtered);
        Assert.Equal(Enumerable.Range(0, 500).Where(i => i % 5 != 0).Select(i => i.ToString()), seen);
    }

    [Fact]
    public async Task AFailingWriter_EndsTheSource_AndKeepsItsOwnException()
    {
        await Assert.ThrowsAsync<IOException>(() => Task.Run(() => TransitionRollup.RunOrdered<int, string>(
            Source(), 2, i =>
            {
                Thread.Sleep(20); // slow, so the source is blocked on a full queue when the writer fails
                return i.ToString();
            }, _ => throw new IOException("disk full"), default)).WaitAsync(Limit));
        Assert.True(_ended);
    }

    [Fact]
    public async Task FailingWorkers_EndTheSource()
    {
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => Task.Run(
            () => TransitionRollup.RunOrdered<int, string>(
                Source(), 2, _ => throw new FormatException("bad peptide"), _ => { }, default)).WaitAsync(Limit));
        Assert.IsType<FormatException>(ex.InnerException);
        Assert.True(_ended);
    }

    [Fact]
    public async Task Cancelling_EndsTheSource()
    {
        using var stop = new CancellationTokenSource();
        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => Task.Run(
            () => TransitionRollup.RunOrdered<int, string>(
                Source(), 2, i => i.ToString(), _ => stop.Cancel(), stop.Token)).WaitAsync(Limit));
        Assert.IsAssignableFrom<OperationCanceledException>(ex.InnerException);
        Assert.True(_ended);
    }
}
