using System;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Threading;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// The UI thread every test that builds a real WPF window runs on, and the bound on how long it may
/// take.
/// </summary>
/// <remarks>
/// <para>Each window test used to start an STA thread of its own and <c>Join</c> it with no limit,
/// and xUnit ran <see cref="PanoramaPublishWindowTests"/> and <see cref="PrismMessageWindowTests"/>
/// in parallel - so two threads were initializing WPF (theme resources, fonts, the system-resource
/// listener) at the same moment. On GitHub's windows-latest runners that hung both classes, twice on
/// 2026-12-18: not one of their ten tests reported, and the job held its runner for more than two
/// hours until it was cancelled. A rerun of the same commit passed in four minutes, and the tests
/// never failed on a desktop.</para>
/// <para>So there is one STA thread with one dispatcher for the test process, as in the tool itself,
/// and every window is built on it in turn; <see cref="Collection"/> also keeps the classes that use
/// it from running beside each other, so one test's wait never includes another's work. And the wait
/// is bounded: a body that does not finish fails its test, naming it, and every later call fails at
/// once rather than queueing behind a thread that is stuck. No test starts a UI thread of its own -
/// <see cref="WpfThreadTests"/> checks the sources for one.</para>
/// </remarks>
internal sealed class WpfThread
{
    /// <summary>The xUnit collection every class that uses <see cref="Run{T}(Func{T}, TimeSpan?, string)"/> belongs to.</summary>
    public const string Collection = "WPF windows";

    /// <summary>
    /// How long one body may take. Building a window cold is well under a second on a desktop and a
    /// few seconds on a hosted runner; this is far past either, and far short of a job timeout.
    /// </summary>
    public static readonly TimeSpan DefaultTimeout = TimeSpan.FromSeconds(60);

    private static readonly Lazy<WpfThread> SharedThread = new(() => new WpfThread("WPF test UI thread"),
        LazyThreadSafetyMode.ExecutionAndPublication);

    private readonly Dispatcher _dispatcher;

    // Set when a body overran: the dispatcher is still inside it, so nothing queued behind it can run.
    private string? _stuckIn;

    /// <summary>Starts a UI thread. Tests other than <see cref="WpfThreadTests"/> use the shared one.</summary>
    internal WpfThread(string name)
    {
        Dispatcher? dispatcher = null;
        using var ready = new ManualResetEventSlim();
        var thread = new Thread(() =>
        {
            dispatcher = Dispatcher.CurrentDispatcher;
            ready.Set();
            Dispatcher.Run();
        })
        {
            // A background thread, so a body that never returns cannot keep the test host alive after
            // the run has failed it.
            IsBackground = true,
            Name = name,
        };
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        ready.Wait();
        _dispatcher = dispatcher!;
    }

    /// <summary>
    /// Runs <paramref name="body"/> on the shared UI thread and returns its result, or fails the
    /// calling test if it throws or does not finish within <paramref name="timeout"/>
    /// (<see cref="DefaultTimeout"/> when null).
    /// </summary>
    public static T Run<T>(Func<T> body, TimeSpan? timeout = null,
        [System.Runtime.CompilerServices.CallerMemberName] string caller = "") =>
        SharedThread.Value.Invoke(body, timeout, caller);

    /// <summary>Runs <paramref name="body"/> on this UI thread; see <see cref="Run{T}"/>.</summary>
    internal T Invoke<T>(Func<T> body, TimeSpan? timeout, string caller)
    {
        if (Volatile.Read(ref _stuckIn) is { } stuck)
            throw new Xunit.Sdk.XunitException(
                $"The WPF test thread is still stuck in {stuck}, so {caller} cannot run on it.");

        var limit = timeout ?? DefaultTimeout;
        // The exception is caught on the UI thread and handed back, rather than left to the
        // dispatcher: one escaping a dispatcher operation goes to Dispatcher.UnhandledException and,
        // unhandled there, takes down the thread every later test needs.
        var outcome = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        _dispatcher.InvokeAsync(() =>
        {
            try { outcome.SetResult(body()); }
            catch (Exception ex) { outcome.SetException(ex); }
        });

        // A wait on the handle, not Task.Wait, which would throw a faulted body's exception from here.
        if (!((IAsyncResult)outcome.Task).AsyncWaitHandle.WaitOne(limit))
        {
            Volatile.Write(ref _stuckIn, caller);
            throw new Xunit.Sdk.XunitException(
                $"{caller} did not finish on the WPF test thread within {limit.TotalSeconds:0.#} s - a window "
                + "that waits for input, or a dispatcher deadlock. Rerun with --blame-hang-timeout for its stack.");
        }

        if (outcome.Task.Exception is { } failed)
            throw new Xunit.Sdk.XunitException("The window threw while being built: " + failed.InnerException);
        return outcome.Task.Result;
    }
}

/// <summary>
/// The classes that build WPF windows: run one at a time, never beside each other.
/// </summary>
[CollectionDefinition(WpfThread.Collection, DisableParallelization = true)]
public sealed class WpfWindowCollection
{
}
