using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Library;
using SkylinePrism.Core.Numerics;

namespace SkylinePrism.Core.Rollup;

/// <summary>
/// Stage 2 transition-&gt;peptide rollup driver, porting chunked_processing.rollup_transitions_sorted
/// + _process_single_peptide. A DuckDB reader streams the merged dataset one partition at a time
/// (one <see cref="PeptideBlock"/> per peptide); blocks are processed by a
/// bounded pool of worker threads (per-peptide rollup is pure/thread-safe) and results are streamed to
/// the wide LOG2 parquet via a single writer thread that flushes row groups periodically. This keeps
/// CPU busy while holding only a bounded number of in-flight peptides in memory (no
/// accumulate-all-then-write).
/// <para>
/// The single reader is this stage's bottleneck (62 minutes at 1.2 of 32 cores on a 20-document
/// cohort). Reading partitions concurrently is the obvious fix and is blocked by a use-after-free in
/// the DuckDB binding, not by anything in the data model - see RunParallel.
/// </para>
/// Output row order IS the input peptide order, at any worker count, and that is a correctness
/// requirement rather than tidiness. This comment used to say the opposite - that order did not
/// matter because downstream stages key by peptide. They do, but ComBat's cross-feature reductions
/// sum over rows in FILE order, and floating-point addition is not associative, so a varying row
/// order changed the reported quantities in their last bits: on a 2-plate cohort only 17% of
/// corrected_proteins cells were bit-identical between two runs of the same binary on the same
/// input. See the reorder buffer in RunParallel, and Stats.NanMeanOrderInvariant for the matching
/// hazard WITHIN a peptide (DuckDB promises no row order there either).
/// </summary>
public sealed class TransitionRollup
{
    /// <param name="ConflictingCells">
    /// Transition x sample cells that more than one row filled with DIFFERENT areas; the largest was
    /// kept (see <see cref="SortRowsCanonically"/>). Zero on an ordinary export - see
    /// <see cref="CountConflict"/> for what makes it nonzero.
    /// </param>
    /// <param name="ConflictExamples">Up to five peptides with a conflicting cell, in output order.</param>
    public sealed record Result(
        int NPeptides, int NFiltered, IReadOnlyList<string> Samples,
        long ConflictingCells = 0, IReadOnlyList<string>? ConflictExamples = null);

    private sealed record PeptideResult(
        string Pep, long Nt, double Rt, double[] Vals, List<(string Tid, double[] Res)>? Residuals,
        List<PrecisionRow>? Precision = null, int Matched = 0, int Conflicts = 0);

    public static Result Run(
        MergedDataset dataset,
        SkylineColumns cols,
        TransitionRollupConfig cfg,
        string outputPath,
        IReadOnlyList<string>? samples = null,
        CancellationToken cancellationToken = default)
    {
        samples ??= MergedParquetReader.GetSortedSamples(dataset, cols.Sample, cfg.MemoryBudgetMb);
        var isLibrary = cfg.Method == TransitionRollupMethod.LibraryAssist;
        IRollupMethod? method = cfg.Method switch
        {
            TransitionRollupMethod.Sum => new SumRollup(),
            TransitionRollupMethod.MedianPolish =>
                new MedianPolishRollup(addLog2NOffset: true, minTransitions: cfg.MinTransitions),
            TransitionRollupMethod.TopN =>
                new TopNRollup(cfg.TopNCount, cfg.MinTransitions, cfg.TopNSelection, cfg.TopNWeighting),
            TransitionRollupMethod.Consensus => new ConsensusRollup(cfg.MinTransitions, cfg.ConsensusRegularization),
            TransitionRollupMethod.LibraryAssist => null,
            _ => throw new NotSupportedException($"Unsupported method {cfg.Method}"),
        };

        SpectralLibrary? library = null;
        if (isLibrary)
        {
            if (string.IsNullOrWhiteSpace(cfg.LibraryPath))
                throw new InvalidOperationException(
                    "Library-assisted rollup requires a spectral library path (.blib or Carafe/DIA-NN .tsv).");
            library = SpectralLibrary.Load(cfg.LibraryPath);
        }

        var captureResiduals = !isLibrary && cfg.Method == TransitionRollupMethod.MedianPolish
            && !string.IsNullOrEmpty(cfg.ResidualsPath);
        var topNCorr = cfg.Method == TransitionRollupMethod.TopN
            && cfg.TopNSelection == "correlation" && cols.ShapeCorrelation is not null;

        var pepMeta = new (string, Type)[]
        {
            (cols.Peptide, typeof(string)), ("n_transitions", typeof(long)), ("mean_rt", typeof(double)),
        };
        var pepWriter = StreamingWideWriter.Create(outputPath, pepMeta, samples);
        var resWriter = captureResiduals
            ? StreamingWideWriter.Create(cfg.ResidualsPath!,
                new (string, Type)[] { (cols.Peptide, typeof(string)), ("transition_id", typeof(string)) }, samples)
            : null;

        try
        {
            var sink = new PeptideStreamSink(
                pepWriter, resWriter, samples.Count, FlushRowsFor(cfg.FlushRows, samples.Count));
            var nFiltered = 0;
            var dop = ResolveDop(cfg.MaxDegreeOfParallelism);

            PeptideResult? Process(PeptideBlock block) => isLibrary
                ? ProcessPeptideLibrary(block, cfg, samples.Count, library!)
                : topNCorr
                    ? ProcessPeptideTopNCorr(block, cfg, samples.Count)
                    : ProcessPeptide(block, cfg, samples.Count, method!, captureResiduals);

            if (dop <= 1)
            {
                foreach (var block in MergedParquetReader.StreamPeptideBlocks(
                    dataset, cols, samples, includeProductMz: isLibrary, includeShapeCorr: topNCorr,
                    memoryBudgetMb: cfg.MemoryBudgetMb))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var r = Process(block);
                    if (r is null)
                        nFiltered++;
                    else
                        sink.Add(r);
                }
            }
            else
            {
                RunParallel(dataset, cols, samples, isLibrary, topNCorr, dop, cfg.MemoryBudgetMb,
                    Process, sink, ref nFiltered, cancellationToken);
            }

            sink.FlushAll();
            if (isLibrary && cfg.PrecisionPath is not null)
                LibraryAssistPrecision.Write(cfg.PrecisionPath, sink.Precision);
            return new Result(
                (int)sink.NPeptides, nFiltered, samples, sink.ConflictingCells, sink.ConflictExamples);
        }
        finally
        {
            pepWriter.Dispose();
            resWriter?.Dispose();
        }
    }

    private static void RunParallel(
        MergedDataset dataset, SkylineColumns cols, IReadOnlyList<string> samples, bool isLibrary,
        bool topNCorr, int dop, int memoryBudgetMb, Func<PeptideBlock, PeptideResult?> process,
        PeptideStreamSink sink, ref int nFiltered, CancellationToken cancellationToken) =>
        nFiltered += RunOrdered(
            MergedParquetReader.StreamPeptideBlocks(
                dataset, cols, samples, includeProductMz: isLibrary, includeShapeCorr: topNCorr,
                memoryBudgetMb: memoryBudgetMb),
            dop, process, sink.Add, cancellationToken);

    /// <summary>
    /// Process <paramref name="source"/> on <paramref name="dop"/> workers and emit the results on this
    /// thread, in the source's order. The source is read, and ended, on one thread. However this ends, the
    /// source has been disposed by then: it may hold a DuckDB connection.
    /// </summary>
    /// <returns>How many items <paramref name="process"/> returned null for; those are not emitted.</returns>
    internal static int RunOrdered<TIn, TOut>(
        IEnumerable<TIn> source, int dop, Func<TIn, TOut?> process, Action<TOut> emit,
        CancellationToken cancellationToken)
        where TOut : class
    {
        // ONE producer -> bounded queue -> N consumers -> single writer (this thread). The bounded
        // capacities cap the number of in-flight peptides so RAM stays flat.
        //
        // The single producer is the stage's bottleneck and is known to be so: reading a partition is a
        // DuckDB sort followed by a row-at-a-time walk of the result, and that walk is serial, so on a
        // 20-document cohort this stage ran 62 minutes at 1.2 of 32 cores with the workers starved.
        // Partitions are independent, so reading several at once is the obvious fix and was tried.
        //
        // It is NOT SAFE with this DuckDB binding, and the failure is memory corruption rather than an
        // exception. Four configurations were tried and all crash:
        //   * a connection per partition, concurrent      -> AccessViolationException, ~2 runs in 3
        //   * every connection opened up front and none closed mid-stage, with a keepalive connection
        //     pinning the instance refcount above zero    -> segfault
        //   * genuinely isolated FILE-BACKED databases,
        //     one per reader (distinct cache keys)        -> segfault
        //   * DuckDB.NET 1.5.5 rather than 1.5.3          -> segfault
        // The first suggested the cause was Connection.ConnectionManager tearing a shared refcounted
        // instance down under a live reader; the second and third rule that out, since it fails with no
        // teardown possible and no shared instance at all. Concurrent streaming readers are simply
        // unsafe here, and a version bump does not fix it.
        //
        // Not worked around, because this is the stage that computes the reported quantities and the
        // failure mode is wrong numbers as readily as a crash.
        //
        // dotnet/STAGE2_THROUGHPUT.md has the plan for lifting this ceiling - including the cheap
        // measurement that should come before any of it, and the bar this has to clear to ship.
        // Results are emitted in the PRODUCER's order, not in completion order, via the reorder
        // buffer below. This is a correctness requirement, not tidiness: consumers finish out of
        // order, so writing as they finish made peptides_rollup.parquet's row order vary run to run.
        // Values were stable, but ComBat's cross-feature reductions sum over rows in file order and
        // floating-point addition is not associative, so identical inputs produced outputs that
        // differed in the last bits - and through two ComBat passes only 17% of corrected_proteins
        // cells were bit-identical between two runs of the same binary on the same input. Measured
        // on a 2-plate cohort; n_workers=1 was byte-identical, which is what localized it here.
        using var inputQ = new BlockingCollection<(long Seq, TIn Block)>(dop * 4);
        using var outputQ = new BlockingCollection<(long Seq, TOut? Result)>(dop * 4);

        // Sliding window over IN-FLIGHT peptides. The queue capacities alone do NOT bound the
        // reorder buffer: if the block holding the next sequence number is a straggler, the writer
        // keeps draining outputQ into `pending` (it must - the missing result may be behind others
        // in the queue), which frees consumers to keep running, which lets the producer keep
        // reading. Nothing then stops `pending` from growing to the whole cohort, and each entry is
        // a peptide x samples row. The producer takes a slot per block and the writer returns it
        // once that sequence has been emitted, so in-flight work - and therefore `pending` - is
        // capped regardless of how uneven the per-peptide cost is.
        using var window = new SemaphoreSlim(dop * 8);
        Exception? error = null;
        var filtered = 0;

        // Ends every wait on a queue once any part fails. Without it a producer blocked on a full queue that
        // nobody empties would never end, and with it its connection: every later read would wait for that.
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        void Fail(Exception ex)
        {
            Interlocked.CompareExchange(ref error, ex, null); // before Cancel, which makes the others throw too
            stop.Cancel();
        }

        var producer = Task.Run(() =>
        {
            try
            {
                long seq = 0;
                foreach (var b in source)
                {
                    // Stopping the producer drains the queue and ends the consumers, so one check here
                    // stops the whole stage rather than needing one per worker.
                    stop.Token.ThrowIfCancellationRequested();
                    window.Wait(stop.Token);
                    inputQ.Add((seq++, b), stop.Token);
                }
            }
            catch (Exception ex) { Fail(ex); }
            finally { inputQ.CompleteAdding(); }
        });

        var consumers = new Task[dop];
        for (var i = 0; i < dop; i++)
        {
            consumers[i] = Task.Run(() =>
            {
                try
                {
                    foreach (var (seq, block) in inputQ.GetConsumingEnumerable(stop.Token))
                    {
                        var r = process(block);
                        if (r is null)
                            Interlocked.Increment(ref filtered);
                        // Filtered peptides still carry their sequence number through, so the
                        // reorder buffer can advance past them instead of waiting forever.
                        outputQ.Add((seq, r), stop.Token);
                    }
                }
                catch (Exception ex) { Fail(ex); }
            });
        }

        var closer = Task.Run(() =>
        {
            try { Task.WaitAll(consumers); }
            finally { outputQ.CompleteAdding(); }
        });

        // Reorder buffer: emit strictly in producer order. Bounded by the in-flight count, which the
        // two queue capacities already cap at (dop * 4) + dop, so this cannot grow with the cohort.
        var pending = new Dictionary<long, TOut?>();
        long next = 0;
        try
        {
            foreach (var (seq, result) in outputQ.GetConsumingEnumerable())
            {
                pending[seq] = result;
                while (pending.Remove(next, out var ready))
                {
                    if (ready is not null)
                        emit(ready);
                    next++;
                    window.Release();
                }
            }
        }
        catch (Exception ex)
        {
            Fail(ex);
            Task.WaitAll(producer, closer); // the queues they use, and the producer's connection, end with this
            throw;
        }

        Task.WaitAll(producer, closer);
        if (pending.Count > 0 && error is null)
            throw new InvalidOperationException(
                $"Transition rollup lost ordering: {pending.Count} result(s) never became emittable "
                + $"(next expected sequence {next}). This would silently reorder the output.");
        if (error is not null)
            throw new InvalidOperationException("Transition rollup failed: " + error.Message, error);
        return filtered;
    }

    private static int ResolveDop(int configured)
    {
        var cores = Math.Max(1, Environment.ProcessorCount);
        return configured <= 0 ? cores : Math.Min(configured, cores);
    }

    /// <summary>
    /// Peptides to buffer per output row group. <c>processing.peptide_batch_size</c> counts PEPTIDES,
    /// but the buffer is peptides x samples doubles, so its size also depends on how many runs were
    /// merged - and the sample count is exactly what grows when a cohort goes from two documents to a
    /// hundred. Capping the product keeps the write buffer flat instead of letting a batch size chosen
    /// for a small cohort turn into hundreds of MB on a large one. Small cohorts are unaffected: 2,000
    /// peptides x 192 samples is well under the cap, so the configured value stands.
    /// </summary>
    internal static int FlushRowsFor(int configured, int sampleCount)
    {
        const int maxCellsPerFlush = 4_000_000; // ~32 MB of doubles
        var requested = Math.Max(1, configured);
        if (sampleCount <= 0)
            return requested;
        return Math.Max(1, Math.Min(requested, maxCellsPerFlush / sampleCount));
    }

    /// <summary>
    /// Put one peptide's rows in an order that depends only on their CONTENT.
    /// <para>
    /// The reader orders by peptide alone, so the rows of a peptide arrive in whatever order DuckDB's
    /// sort happened to leave them - which differs from run to run. Transition indexes are assigned
    /// first-seen, so that arrival order became the row order of the transition matrix, and every
    /// order-sensitive step downstream inherited it: the sum rollup adds in row order (floating-point
    /// addition is not associative, so the last bit of ~1.6% of peptide x sample cells flipped between
    /// identical runs), and the residual files list transitions in that order. Sorting here makes all
    /// of them a function of the data.
    /// </para>
    /// <para>
    /// The order also decides DUPLICATE cells, because the matrix keeps the first row with an area for
    /// each transition x sample. Within a cell, rows are ordered by area DESCENDING, so the largest area
    /// is the one kept. That is a deliberate rule, not a side effect: a peptide listed under several
    /// proteins arrives once per protein, and those copies are normally identical (on a 23.7M-row,
    /// 4-batch cohort 4.4M rows were such copies and not one disagreed), so the rule only matters when
    /// copies differ - a copy integrated with different peak boundaries, or the light and heavy forms of
    /// a transition, which share a transition id because the export carries no isotope label. A copy
    /// that differs has more often lost signal (a truncated or mis-picked peak) than gained it, and any
    /// difference is counted and reported (<see cref="CountConflict"/>) rather than resolved silently.
    /// The remaining keys only make the order total, so the shape correlation and product m/z that the
    /// top-N and library paths also take first-wins are a function of the data too.
    /// </para>
    /// </summary>
    private static void SortRowsCanonically(PeptideBlock block, List<int> rowIdxs)
    {
        var hasShape = block.ShapeCorrelation.Count == block.RowCount;
        var hasMz = block.ProductMz.Count == block.RowCount;
        rowIdxs.Sort((a, b) =>
        {
            var c = string.CompareOrdinal(block.TransitionId[a], block.TransitionId[b]);
            if (c != 0) return c;
            c = block.SampleIndex[a].CompareTo(block.SampleIndex[b]);
            if (c != 0) return c;
            c = CompareDescendingNaNLast(block.Area[a], block.Area[b]);
            if (c != 0) return c;
            c = block.RetentionTime[a].CompareTo(block.RetentionTime[b]);
            if (c != 0) return c;
            if (hasShape)
            {
                c = CompareDescendingNaNLast(block.ShapeCorrelation[a], block.ShapeCorrelation[b]);
                if (c != 0) return c;
            }
            if (hasMz)
            {
                c = block.ProductMz[a].CompareTo(block.ProductMz[b]);
                if (c != 0) return c;
            }
            return block.PrecursorCharge[a].CompareTo(block.PrecursorCharge[b]);
        });
    }

    private static int CompareDescendingNaNLast(double a, double b)
    {
        var na = double.IsNaN(a);
        var nb = double.IsNaN(b);
        if (na || nb)
            return na == nb ? 0 : (na ? 1 : -1);
        return b.CompareTo(a);
    }

    /// <summary>
    /// 1 when a row arrives for a cell that already holds a DIFFERENT area, else 0. Called only for a
    /// row the matrix does not keep. Rows are sorted so the kept area is the largest
    /// (<see cref="SortRowsCanonically"/>); a later row with a smaller area means two rows claimed to be
    /// the same transition in the same run and disagreed. On an ordinary export that never happens:
    /// a peptide under several proteins repeats identical rows. It does when a document holds an
    /// isotope-labelled (heavy) form of a peptide - the light and heavy transitions share a fragment
    /// ion and both charges, so they share a transition id - or when two copies of a peptide were
    /// integrated differently.
    /// </summary>
    private static int CountConflict(bool alreadyFilled, double kept, double area)
        => alreadyFilled && !double.IsNaN(area) && area != kept ? 1 : 0;

    private static PeptideResult? ProcessPeptide(
        PeptideBlock block,
        TransitionRollupConfig cfg,
        int nSamples,
        IRollupMethod method,
        bool captureResiduals)
    {
        var tidIndex = new Dictionary<string, int>(StringComparer.Ordinal);
        var tidNames = new List<string>();
        var rowIdxs = new List<int>(block.RowCount);
        for (var i = 0; i < block.RowCount; i++)
        {
            if (cfg.ExcludePrecursor && block.IsPrecursor[i])
                continue;
            rowIdxs.Add(i);
        }

        SortRowsCanonically(block, rowIdxs);
        foreach (var i in rowIdxs)
        {
            var tid = block.TransitionId[i];
            if (!tidIndex.ContainsKey(tid))
            {
                tidIndex[tid] = tidIndex.Count;
                tidNames.Add(tid);
            }
        }

        var nt = tidIndex.Count;
        if (nt < cfg.MinTransitions)
            return null;

        var matrix = new double[nt, nSamples];
        var filled = new bool[nt, nSamples];
        for (var a = 0; a < nt; a++)
            for (var b = 0; b < nSamples; b++)
                matrix[a, b] = double.NaN;

        var conflicts = 0;
        var rtBuf = new List<double>(rowIdxs.Count);
        foreach (var i in rowIdxs)
        {
            var ti = tidIndex[block.TransitionId[i]];
            var si = block.SampleIndex[i];
            var area = block.Area[i];
            if (!filled[ti, si] && !double.IsNaN(area))
            {
                matrix[ti, si] = area;
                filled[ti, si] = true;
            }
            else
            {
                conflicts += CountConflict(filled[ti, si], matrix[ti, si], area);
            }
            rtBuf.Add(block.RetentionTime[i]);
        }

        var meanRt = Stats.NanMeanOrderInvariant(rtBuf.ToArray());
        var pre = RollupPreprocess.ImputeAndLog2(matrix, cfg.LogTransform);

        if (captureResiduals)
        {
            // Median-polish residuals path: capture per-transition residuals (interference /
            // proteoform signal) alongside the peptide abundance (col effects + log2(n)).
            var polish = TukeyMedianPolish.Run(pre.Log2Matrix);
            var scale = Math.Log2(nt);
            var vals = new double[nSamples];
            for (var j = 0; j < nSamples; j++)
                vals[j] = polish.ColEffects[j] + scale;

            var residuals = new List<(string, double[])>(nt);
            for (var r = 0; r < nt; r++)
            {
                var row = new double[nSamples];
                for (var j = 0; j < nSamples; j++)
                    row[j] = polish.Residuals[r, j];
                residuals.Add((tidNames[r], row));
            }
            return new PeptideResult(block.Peptide, nt, meanRt, vals, residuals, Conflicts: conflicts);
        }

        var v = method.Aggregate(pre.Log2Matrix);
        return new PeptideResult(block.Peptide, nt, meanRt, v, null, Conflicts: conflicts);
    }

    /// <summary>
    /// Top-N rollup with CORRELATION selection: builds the transition x sample shape-correlation
    /// matrix (first-non-null, missing = 0) alongside the imputed intensity matrix and selects the
    /// top-N transitions by median shape correlation.
    /// </summary>
    private static PeptideResult? ProcessPeptideTopNCorr(
        PeptideBlock block, TransitionRollupConfig cfg, int nSamples)
    {
        var tidIndex = new Dictionary<string, int>(StringComparer.Ordinal);
        var rowIdxs = new List<int>(block.RowCount);
        for (var i = 0; i < block.RowCount; i++)
        {
            if (cfg.ExcludePrecursor && block.IsPrecursor[i])
                continue;
            rowIdxs.Add(i);
        }

        SortRowsCanonically(block, rowIdxs);
        foreach (var i in rowIdxs)
        {
            var tid = block.TransitionId[i];
            if (!tidIndex.ContainsKey(tid))
                tidIndex[tid] = tidIndex.Count;
        }

        var nt = tidIndex.Count;
        if (nt < cfg.MinTransitions)
            return null;

        var matrix = new double[nt, nSamples];
        var shape = new double[nt, nSamples]; // default 0 = low correlation
        var filled = new bool[nt, nSamples];
        var shapeFilled = new bool[nt, nSamples];
        for (var a = 0; a < nt; a++)
            for (var b = 0; b < nSamples; b++)
                matrix[a, b] = double.NaN;

        var conflicts = 0;
        var rtBuf = new List<double>(rowIdxs.Count);
        foreach (var i in rowIdxs)
        {
            var ti = tidIndex[block.TransitionId[i]];
            var si = block.SampleIndex[i];
            var area = block.Area[i];
            if (!filled[ti, si] && !double.IsNaN(area))
            {
                matrix[ti, si] = area;
                filled[ti, si] = true;
            }
            else
            {
                conflicts += CountConflict(filled[ti, si], matrix[ti, si], area);
            }
            if (i < block.ShapeCorrelation.Count)
            {
                var sc = block.ShapeCorrelation[i];
                if (!shapeFilled[ti, si] && !double.IsNaN(sc))
                {
                    shape[ti, si] = sc;
                    shapeFilled[ti, si] = true;
                }
            }
            rtBuf.Add(block.RetentionTime[i]);
        }

        var meanRt = Stats.NanMeanOrderInvariant(rtBuf.ToArray());
        var pre = RollupPreprocess.ImputeAndLog2(matrix, cfg.LogTransform);
        var vals = TopNRollup.Compute(
            pre.Log2Matrix, shape, cfg.TopNCount, cfg.MinTransitions, "correlation", cfg.TopNWeighting);
        return new PeptideResult(block.Peptide, nt, meanRt, vals, null, Conflicts: conflicts);
    }

    /// <summary>
    /// Library-assisted per-peptide rollup: impute to LINEAR, group transitions by precursor
    /// charge, match each to the library by product m/z, fit each charge (noise-gated ratio, or the
    /// original median of log ratios), sum charge abundances (LINEAR), then log2. With the
    /// noise-gated fit and replicate pools, also the peptide's precision check in each pool.
    /// </summary>
    private static PeptideResult? ProcessPeptideLibrary(
        PeptideBlock block,
        TransitionRollupConfig cfg,
        int nSamples,
        SpectralLibrary library)
    {
        var tidIndex = new Dictionary<string, int>(StringComparer.Ordinal);
        var tidCharge = new List<int>();
        var tidMz = new List<double>();
        var rowIdxs = new List<int>(block.RowCount);
        for (var i = 0; i < block.RowCount; i++)
        {
            if (cfg.ExcludePrecursor && block.IsPrecursor[i])
                continue;
            rowIdxs.Add(i);
        }

        SortRowsCanonically(block, rowIdxs);
        foreach (var i in rowIdxs)
        {
            var tid = block.TransitionId[i];
            if (!tidIndex.ContainsKey(tid))
            {
                tidIndex[tid] = tidIndex.Count;
                tidCharge.Add(block.PrecursorCharge[i]);
                tidMz.Add(i < block.ProductMz.Count ? block.ProductMz[i] : double.NaN);
            }
        }

        var nt = tidIndex.Count;
        if (nt < cfg.MinTransitions)
            return null;

        var matrix = new double[nt, nSamples];
        var filled = new bool[nt, nSamples];
        for (var a = 0; a < nt; a++)
            for (var b = 0; b < nSamples; b++)
                matrix[a, b] = double.NaN;

        var conflicts = 0;
        var rtBuf = new List<double>(rowIdxs.Count);
        foreach (var i in rowIdxs)
        {
            var ti = tidIndex[block.TransitionId[i]];
            var si = block.SampleIndex[i];
            var area = block.Area[i];
            if (!filled[ti, si] && !double.IsNaN(area))
            {
                matrix[ti, si] = area;
                filled[ti, si] = true;
            }
            else
            {
                conflicts += CountConflict(filled[ti, si], matrix[ti, si], area);
            }
            rtBuf.Add(block.RetentionTime[i]);
        }
        var meanRt = Stats.NanMeanOrderInvariant(rtBuf.ToArray());

        var pre = RollupPreprocess.ImputeAndLog2(matrix, logTransform: true);
        var linear = new double[nt, nSamples];
        for (var a = 0; a < nt; a++)
            for (var b = 0; b < nSamples; b++)
                linear[a, b] = Math.Pow(2, pre.Log2Matrix[a, b]);

        var charges = tidCharge.Where(c => c > 0).Distinct().OrderBy(c => c).ToList();
        if (charges.Count == 0)
            charges.Add(2);

        var final = new double[nSamples];
        var hasValue = new bool[nSamples];
        var retained = new double[nSamples];
        var kept = new double[nSamples];
        var matched = 0;
        var precisionCheck = cfg.LibraryFitting == LibraryFitting.NoiseGatedRatio
            && cfg.PrecisionGroups is { Count: > 0 }
            && cfg.LibraryNoise is { HasExpectedCv: true };
        foreach (var charge in charges)
        {
            var idxs = new List<int>();
            for (var tt = 0; tt < nt; tt++)
                if (tidCharge[tt] == charge)
                    idxs.Add(tt);
            if (idxs.Count == 0)
                continue;

            var obs = new double[idxs.Count, nSamples];
            var mz = new double[idxs.Count];
            for (var r = 0; r < idxs.Count; r++)
            {
                mz[r] = tidMz[idxs[r]];
                for (var b = 0; b < nSamples; b++)
                    obs[r, b] = linear[idxs[r], b];
            }

            if (cfg.LibraryFitting == LibraryFitting.MedianPolish)
            {
                var abund = LibraryRollup.RollupCharge(
                    library, block.Peptide, charge, mz, obs,
                    cfg.LibraryMinFragments, cfg.LibraryMzTolerance, cfg.LibraryOutlierThreshold,
                    cfg.LibraryRemoveOutliers);
                for (var b = 0; b < nSamples; b++)
                {
                    var val = abund[b];
                    if (!double.IsNaN(val) && val > 0)
                    {
                        final[b] += val;
                        hasValue[b] = true;
                    }
                }
                continue;
            }

            // noise_gated_ratio. The fit sees the same floored values SumRollup sums; the RAW areas
            // (zeros as 0) are what the retained signal is counted from - only the precision check
            // reads it, so it is built only when there is one.
            double[,]? raw = null;
            if (precisionCheck)
            {
                raw = new double[idxs.Count, nSamples];
                for (var r = 0; r < idxs.Count; r++)
                    for (var b = 0; b < nSamples; b++)
                        raw[r, b] = CleanArea(matrix[idxs[r], b]);
            }
            var lib = LibraryRollup.MatchFragments(
                library, block.Peptide, charge, mz, cfg.LibraryMzTolerance, out var nMatched);
            if (lib is null)
            {
                // Not in the library: a plain sum, as the median fit does, with every fragment kept.
                for (var b = 0; b < nSamples; b++)
                {
                    double acc = 0, rawAcc = 0;
                    var any = false;
                    for (var r = 0; r < idxs.Count; r++)
                    {
                        var v = obs[r, b];
                        if (!double.IsNaN(v) && v > 0)
                        {
                            acc += v;
                            any = true;
                        }
                        if (raw is not null)
                            rawAcc += raw[r, b];
                    }
                    if (any)
                    {
                        final[b] += acc;
                        hasValue[b] = true;
                    }
                    retained[b] += rawAcc;
                    kept[b] += idxs.Count;
                }
                matched += idxs.Count;
                continue;
            }
            if (nMatched < cfg.LibraryMinFragments)
                continue;
            matched += nMatched;

            var fit = LibraryRollup.NoiseGatedRatio(
                obs, lib, cfg.LibraryMinFragments, cfg.LibraryOutlierThreshold, cfg.LibraryNoiseSigma,
                cfg.LibraryNoise is { HasNoise: true } noise ? noise.SdAt : null,
                cfg.LibraryRemoveOutliers, retainedSource: raw);
            for (var b = 0; b < nSamples; b++)
            {
                var val = fit.Abundance[b];
                if (!double.IsFinite(val))
                    continue;
                if (val > 0)
                {
                    final[b] += val;
                    hasValue[b] = true;
                }
                retained[b] += fit.Retained[b];
                kept[b] += fit.Kept[b];
            }
        }

        var vals = new double[nSamples];
        for (var b = 0; b < nSamples; b++)
            vals[b] = hasValue[b] ? Math.Log2(final[b]) : double.NaN;

        List<PrecisionRow>? precision = null;
        if (precisionCheck
            && cfg.PrecisionGroups is { } groups
            && cfg.LibraryNoise is { } curve)
        {
            var abundance = new double[nSamples];
            var signal = new double[nSamples];
            for (var b = 0; b < nSamples; b++)
            {
                abundance[b] = hasValue[b] ? final[b] : double.NaN;
                for (var a = 0; a < nt; a++)
                    signal[b] += CleanArea(matrix[a, b]);
            }
            precision = groups
                .Select(g => LibraryAssistPrecision.Row(g.Name, g.SampleIndices, abundance, retained, kept, signal, curve))
                .ToList();
        }
        return new PeptideResult(block.Peptide, nt, meanRt, vals, null, precision, matched, conflicts);
    }

    private static double CleanArea(double v) => double.IsNaN(v) ? 0.0 : Math.Max(v, 0.0);

    // ParseChargeOrDefault and TransitionId used to live here, composing the id and parsing the charge
    // from three string columns on every transition row. Both moved into the reader's SQL, where they
    // cost one expression per row instead of three string allocations - see
    // MergedParquetReader.TransitionIdSql for why the rendering has to stay byte-identical.

    /// <summary>
    /// Batches peptide (and residual) rows and flushes them to the streaming writers every
    /// <c>flushRows</c> peptides. Driven by ONE thread (the writer), so it needs no locking.
    /// </summary>
    private sealed class PeptideStreamSink
    {
        private readonly StreamingWideWriter _pep;
        private readonly StreamingWideWriter? _res;
        private readonly int _nSamples;
        private readonly int _flush;

        private readonly List<string> _bPep = new();
        private readonly List<long> _bNt = new();
        private readonly List<double> _bRt = new();
        private readonly List<double>[] _bSamp;

        private readonly List<string> _rPep = new();
        private readonly List<string> _rTid = new();
        private readonly List<double>[] _rSamp;

        public long NPeptides { get; private set; }

        public long ConflictingCells { get; private set; }

        public List<string> ConflictExamples { get; } = new();

        /// <summary>The precision check's rows, in output (peptide) order. Small: peptides x pools.</summary>
        public List<(string Peptide, int Matched, PrecisionRow Row)> Precision { get; } = new();

        public PeptideStreamSink(StreamingWideWriter pep, StreamingWideWriter? res, int nSamples, int flush)
        {
            _pep = pep;
            _res = res;
            _nSamples = nSamples;
            _flush = flush;
            _bSamp = new List<double>[nSamples];
            _rSamp = new List<double>[nSamples];
            for (var s = 0; s < nSamples; s++)
            {
                _bSamp[s] = new List<double>();
                _rSamp[s] = new List<double>();
            }
        }

        public void Add(PeptideResult r)
        {
            _bPep.Add(r.Pep);
            _bNt.Add(r.Nt);
            _bRt.Add(r.Rt);
            for (var s = 0; s < _nSamples; s++)
                _bSamp[s].Add(r.Vals[s]);
            NPeptides++;
            if (r.Conflicts > 0)
            {
                ConflictingCells += r.Conflicts;
                if (ConflictExamples.Count < 5)
                    ConflictExamples.Add(r.Pep);
            }
            if (r.Precision is not null)
                foreach (var row in r.Precision)
                    Precision.Add((r.Pep, r.Matched, row));

            if (_res is not null && r.Residuals is not null)
            {
                foreach (var (tid, res) in r.Residuals)
                {
                    _rPep.Add(r.Pep);
                    _rTid.Add(tid);
                    for (var s = 0; s < _nSamples; s++)
                        _rSamp[s].Add(res[s]);
                }
            }

            if (_bPep.Count >= _flush)
                FlushPep();
            if (_rPep.Count >= _flush)
                FlushRes();
        }

        public void FlushAll()
        {
            FlushPep();
            FlushRes();
        }

        private void FlushPep()
        {
            if (_bPep.Count == 0)
                return;
            var meta = new Array[] { _bPep.ToArray(), _bNt.ToArray(), _bRt.ToArray() };
            var samp = new double[_nSamples][];
            for (var s = 0; s < _nSamples; s++)
                samp[s] = _bSamp[s].ToArray();
            _pep.WriteRowGroup(meta, samp);

            _bPep.Clear();
            _bNt.Clear();
            _bRt.Clear();
            for (var s = 0; s < _nSamples; s++)
                _bSamp[s].Clear();
        }

        private void FlushRes()
        {
            if (_res is null || _rPep.Count == 0)
                return;
            var meta = new Array[] { _rPep.ToArray(), _rTid.ToArray() };
            var samp = new double[_nSamples][];
            for (var s = 0; s < _nSamples; s++)
                samp[s] = _rSamp[s].ToArray();
            _res.WriteRowGroup(meta, samp);

            _rPep.Clear();
            _rTid.Clear();
            for (var s = 0; s < _nSamples; s++)
                _rSamp[s].Clear();
        }
    }
}
