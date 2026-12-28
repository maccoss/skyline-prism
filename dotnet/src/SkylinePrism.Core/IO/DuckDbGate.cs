using System.Threading;
using DuckDB.NET.Data;

namespace SkylinePrism.Core.IO;

/// <summary>
/// The one place this process opens DuckDB, one reader at a time: whoever asks next waits until the
/// connection before is disposed.
/// </summary>
/// <remarks>
/// <para>Two reads on two threads corrupt memory and end the process with an access violation that no catch
/// block sees, however the connections are set up (CLAUDE.md, the DuckDB.NET caution). Each reader was
/// careful within itself, but two panes of the tool, or a pane and a run, could still read together.</para>
/// <para>A connection opened while the same flow of control already holds one shares its turn, since waiting
/// would be for itself: a reader that looks up a column type part way does this. "The same flow" follows an
/// iterator from thread to thread. It also follows a task started inside the read, so do not open a
/// connection in one of those.</para>
/// <para>The wait blocks, so never open a connection on the tool's UI thread.</para>
/// </remarks>
public static class DuckDbGate
{
    private static readonly SemaphoreSlim Turn = new(1, 1);
    private static readonly AsyncLocal<Lease?> Current = new();

    /// <summary>Whether a read is going on now, so that a new one would wait. For telling the user why.</summary>
    public static bool IsBusy => Turn.CurrentCount == 0;

    /// <summary>An open in-memory connection. Dispose it as soon as the read is done: others may be waiting.</summary>
    public static DuckDBConnection Open()
    {
        var lease = Current.Value;
        if (lease is null || !lease.TryShare())
        {
            Turn.Wait();
            lease = new Lease();
            Current.Value = lease;
        }

        GatedConnection? conn = null;
        try
        {
            conn = new GatedConnection(lease);
            conn.Open();
            return conn;
        }
        catch
        {
            if (conn is null)
                lease.Release();
            else
                conn.Dispose();
            throw;
        }
    }

    /// <summary>One turn, held until every connection that shares it is disposed.</summary>
    private sealed class Lease
    {
        private int _holders = 1;

        public bool TryShare()
        {
            lock (this)
            {
                if (_holders == 0)
                    return false; // over: what is left in this flow is only a trace of it
                _holders++;
                return true;
            }
        }

        public void Release()
        {
            lock (this)
            {
                if (--_holders > 0)
                    return;
            }

            Turn.Release();
        }
    }

    private sealed class GatedConnection(Lease lease) : DuckDBConnection("Data Source=:memory:")
    {
        private Lease? _lease = lease;

        protected override void Dispose(bool disposing)
        {
            try
            {
                base.Dispose(disposing);
            }
            finally
            {
                // Once, however often it is disposed; and from the finalizer too, so that a connection
                // someone forgot does not leave every later reader waiting.
                Interlocked.Exchange(ref _lease, null)?.Release();
            }
        }
    }
}
