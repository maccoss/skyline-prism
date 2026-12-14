using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using pwiz.SkylineAlgorithms.Formats.Sky;

namespace SkylinePrism.Core.Remote;

/// <summary>
/// Streams a Skyline <c>.sky</c> and produces the rows of the PRISM transition report: one row per
/// transition per peak, or one row with empty result columns for a transition with no peaks - the
/// rows Skyline's own export of <c>Skyline-PRISM.skyr</c> gives.
/// <para>
/// The document is read by ProteoWizard.SkylineAlgorithms' <see cref="SkyDocumentReader"/>, split the
/// way Skyline splits it: one thread reads the XML a &lt;peptide&gt; at a time, and worker threads
/// parse each peptide and make its rows. Rows come back in document order, and at most four peptides
/// per worker are in flight, so memory does not grow with the document.
/// </para>
/// <para>
/// Not handled, where Skyline's export would differ: small molecules (the reader skips
/// &lt;molecule&gt;), crosslinked peptides (linked peptides and crosslinkers are left out of Peptide
/// and UnimodIds), and custom ion names.
/// </para>
/// </summary>
public static class TransitionReportReader
{
    /// <summary>Each peptide's rows, in document order.</summary>
    /// <param name="reader">The document, with its header already read.</param>
    /// <param name="threadCount">The worker threads that make rows from peptides.</param>
    public static async IAsyncEnumerable<List<TransitionReportRow>> ReadPeptideRowsAsync(SkyDocumentReader reader,
        int threadCount, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        using var cancel = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var token = cancel.Token;
        // The parser adds each peptide to both: workers take them from "work" in any order, the caller
        // takes them from "ordered" in document order. "ordered" being bounded is what keeps the parser
        // from running ahead of the writer.
        var work = new BlockingCollection<PeptideWorkItem>();
        var ordered = Channel.CreateBounded<PeptideWorkItem>(new BoundedChannelOptions(Math.Max(16, threadCount * 4))
        {
            SingleReader = true,
            SingleWriter = true,
        });

        var parser = Task.Factory.StartNew(() => Parse(reader, work, ordered.Writer, token),
            token, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        var workers = Enumerable.Range(0, threadCount).Select(_ => Task.Factory.StartNew(() =>
        {
            foreach (var item in work.GetConsumingEnumerable(token))
                item.Run();
        }, token, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();

        try
        {
            await foreach (var item in ordered.Reader.ReadAllAsync(token))
                yield return await item.Rows.WaitAsync(token);
            // The parser completes "ordered" whether or not it succeeded; this throws its error (a
            // failed download, bad XML) after the rows before it have been handed out.
            await parser;
        }
        finally
        {
            // On an early exit, stop everything: a waiting parser or worker sees the cancellation.
            cancel.Cancel();
            try
            {
                await Task.WhenAll(workers.Append(parser));
            }
            catch
            {
                // Already thrown above, or a consequence of the cancellation.
            }
            work.Dispose();
        }
    }

    /// <summary>
    /// One peptide's rows, ordered by transition, then by replicate, then by document order within a
    /// replicate - the order Skyline's export gives.
    /// </summary>
    public static List<TransitionReportRow> GetRows(SkyPeptide peptide, SkyDocumentSettings settings)
    {
        var rows = new List<TransitionReportRow>();
        var group = peptide.Group;
        var unimodIds = peptide.GetUnimodIdSequence(settings);
        foreach (var precursor in peptide.Precursors)
        {
            // The first precursor peak for each replicate, file and step
            var precursorPeaks = new Dictionary<SkyResultKey, SkyPrecursorPeak>();
            foreach (var precursorPeak in precursor.Peaks)
                precursorPeaks.TryAdd(precursorPeak.Key, precursorPeak);
            foreach (var transition in precursor.Transitions)
            {
                var row = new TransitionReportRow
                {
                    Protein = group.DisplayName,
                    ProteinAccession = group.DisplayAccession,
                    ProteinGene = group.DisplayGene,
                    Peptide = peptide.Sequence,
                    PeptideModifiedSequenceUnimodIds = unimodIds,
                    PrecursorCharge = precursor.Charge,
                    PrecursorMz = precursor.PrecursorMz,
                    FragmentIon = transition.FragmentIon,
                    ProductCharge = transition.ProductCharge,
                    ProductMz = transition.ProductMz,
                };
                if (transition.Peaks.Count == 0)
                {
                    rows.Add(row);
                    continue;
                }
                // OrderBy is stable, keeping document order within a replicate
                foreach (var peak in transition.Peaks.OrderBy(p => p.Key.ReplicateIndex))
                {
                    var replicate = settings.Replicates[peak.Key.ReplicateIndex];
                    var file = replicate.Files[peak.Key.FileIndex];
                    var resultRow = row;
                    if (precursorPeaks.TryGetValue(peak.Key, out var precursorPeak))
                    {
                        resultRow.IsotopeDotProduct = precursorPeak.IsotopeDotProduct;
                        resultRow.DetectionQValue = precursorPeak.QValue;
                    }
                    resultRow.Area = peak.Area;
                    resultRow.Background = peak.Background;
                    resultRow.RetentionTime = peak.RetentionTime;
                    resultRow.StartTime = peak.StartTime;
                    resultRow.EndTime = peak.EndTime;
                    resultRow.Fwhm = peak.Fwhm;
                    resultRow.ShapeCorrelation = peak.ShapeCorrelation;
                    resultRow.Truncated = peak.Truncated;
                    resultRow.ReplicateName = replicate.Name;
                    resultRow.FileName = file.FileName;
                    resultRow.TicArea = file.TicArea;
                    resultRow.AcquiredTime = file.AcquiredTime;
                    rows.Add(resultRow);
                }
            }
        }
        return rows;
    }

    private static void Parse(SkyDocumentReader reader, BlockingCollection<PeptideWorkItem> work,
        ChannelWriter<PeptideWorkItem> ordered, CancellationToken token)
    {
        try
        {
            foreach (var entry in reader.ReadPeptides())
            {
                var item = new PeptideWorkItem(entry);
                // Room in "ordered" first, so that "work" never holds more than it does
                ordered.WriteAsync(item, token).AsTask().GetAwaiter().GetResult();
                work.Add(item, token);
            }
        }
        finally
        {
            work.CompleteAdding();
            ordered.Complete();
        }
    }

    /// <summary>One peptide, waiting for a worker to make its rows.</summary>
    private sealed class PeptideWorkItem(SkyPeptideEntry entry)
    {
        private SkyPeptideEntry? _entry = entry;
        private readonly TaskCompletionSource<List<TransitionReportRow>> _rows =
            new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Task<List<TransitionReportRow>> Rows => _rows.Task;

        public void Run()
        {
            try
            {
                _rows.SetResult(GetRows(_entry!.Parse(), _entry.Settings));
            }
            catch (Exception e)
            {
                _rows.SetException(e);
            }
            // The rows may wait a while for the writer; the XML is no longer needed
            _entry = null;
        }
    }
}
