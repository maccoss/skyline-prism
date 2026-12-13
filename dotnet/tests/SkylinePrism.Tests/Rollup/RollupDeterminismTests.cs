using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using DuckDB.NET.Data;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Rollup;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.Rollup;

/// <summary>
/// The rollup must emit peptides in the same order every run, at any worker count.
/// <para>
/// This is a correctness requirement, not cosmetics. The parallel path used to write results in
/// COMPLETION order, so <c>peptides_rollup.parquet</c>'s row order varied run to run. Per-peptide
/// values were stable and the old serial-vs-parallel test keyed by peptide, explicitly noting that
/// "only row order differs" - judging that harmless. It is not: ComBat's cross-feature reductions
/// sum over rows in file order, floating-point addition is not associative, and through two ComBat
/// passes only <b>17%</b> of <c>corrected_proteins</c> cells came back bit-identical between two
/// runs of the same binary on the same input (2-plate cohort, 192 samples; max 105 ulp). At
/// <c>n_workers=1</c> the same runs were byte-identical, which is what localized it to the
/// completion-order write.
/// </para>
/// <para>
/// The mini fixture has too few peptides for completion order to vary reliably, so these tests
/// build a wider transition-level dataset first - with enough peptides that out-of-order completion
/// is essentially certain without the reorder buffer.
/// </para>
/// </summary>
public class RollupDeterminismTests : IDisposable
{
    private readonly string _dir = Path.Combine(
        Path.GetTempPath(), "prism_det_" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    /// <summary>
    /// Widen the mini merged fixture to <paramref name="copies"/> distinct peptides by suffixing the
    /// peptide column, so there is enough work for the workers to finish out of order.
    /// </summary>
    private string WideMergedDataset(int copies = 200)
    {
        Directory.CreateDirectory(_dir);
        var src = Path.Combine(Fixtures.Path2("mini", "merge"), "merged_data.parquet").Replace('\\', '/');
        var outPath = Path.Combine(_dir, "wide.parquet").Replace('\\', '/');

        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText =
            $"COPY (SELECT * REPLACE (\"Peptide Modified Sequence Unimod Ids\" || '_c' || c.i "
            + "AS \"Peptide Modified Sequence Unimod Ids\") "
            + $"FROM read_parquet('{src}'), (SELECT unnest(range({copies})) AS i) c) "
            + $"TO '{outPath}' (FORMAT PARQUET)";
        cmd.ExecuteNonQuery();
        return outPath;
    }

    /// <summary>
    /// The same rows as <paramref name="merged"/>, written in a different (seeded) order. Same
    /// multiset of rows, so any quantity computed from it must come out the same.
    /// </summary>
    private string ShuffledCopy(string merged, string name, string seed)
    {
        var outPath = Path.Combine(_dir, name + ".parquet").Replace('\\', '/');
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText =
            $"COPY (SELECT * EXCLUDE (k) FROM (SELECT *, md5(CAST(row_number() OVER () AS VARCHAR) "
            + $"|| '{seed}') AS k FROM read_parquet('{merged}')) ORDER BY k) "
            + $"TO '{outPath}' (FORMAT PARQUET)";
        cmd.ExecuteNonQuery();
        return outPath;
    }

    private static string RunRollup(
        string merged, string outDir, int workers,
        TransitionRollupMethod method = TransitionRollupMethod.MedianPolish)
        => RunRollup(merged, outDir, workers, method, out _);

    private static string RunRollup(
        string merged, string outDir, int workers, TransitionRollupMethod method,
        out TransitionRollup.Result result, string topNSelection = "correlation")
    {
        var cols = SkylineColumns.Detect(MergedColumns(merged).ToHashSet());
        var cfg = new TransitionRollupConfig
        {
            Method = method,
            MinTransitions = 1,
            UseMs1 = false,
            MaxDegreeOfParallelism = workers,
            TopNSelection = topNSelection,
        };
        Directory.CreateDirectory(outDir);
        var outPath = Path.Combine(outDir, "p.parquet");
        result = TransitionRollup.Run(MergedDataset.Open(merged), cols, cfg, outPath);
        return outPath;
    }

    /// <summary>Run one DuckDB statement and return the first column of the first row.</summary>
    private static object? Scalar(string sql)
    {
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText = sql;
        return cmd.ExecuteScalar();
    }

    /// <summary>
    /// <paramref name="merged"/> with every row repeated once, the copy's area set by
    /// <paramref name="copyArea"/> (a SQL expression over <c>"Area"</c>). <paramref name="copyFirst"/>
    /// writes the copies before the originals, so the two arrival orders can be compared.
    /// </summary>
    private string WithDuplicates(string merged, string name, string copyArea, bool copyFirst)
    {
        var outPath = Path.Combine(_dir, name + ".parquet").Replace('\\', '/');
        Scalar(
            $"COPY (SELECT * EXCLUDE (o) FROM ("
            + $"SELECT *, 1 AS o FROM read_parquet('{merged}') UNION ALL "
            + $"SELECT * REPLACE ({copyArea} AS \"Area\"), 0 AS o FROM read_parquet('{merged}')) "
            + $"ORDER BY o {(copyFirst ? "ASC" : "DESC")}) TO '{outPath}' (FORMAT PARQUET)");
        return outPath;
    }

    private static List<string> MergedColumns(string path)
    {
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText =
            $"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{path.Replace('\\', '/')}'))";
        using var r = cmd.ExecuteReader();
        var cols = new List<string>();
        while (r.Read())
            cols.Add(r.GetString(0));
        return cols;
    }

    /// <summary>Compare two outputs as data: same column order, same row order, same exact bits.</summary>
    private static void AssertSameTable(string pathA, string pathB, string? ignoreColumn = null)
    {
        var a = ParquetTable.Load(pathA);
        var b = ParquetTable.Load(pathB);
        Assert.Equal(a.ColumnNames, b.ColumnNames);
        Assert.Equal(a.RowCount, b.RowCount);
        var diffs = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var col in a.ColumnNames.Where(c => c != ignoreColumn))
        {
            var ca = a.Column(col);
            var cb = b.Column(col);
            for (var i = 0; i < a.RowCount; i++)
            {
                var x = ca.GetValue(i);
                var y = cb.GetValue(i);
                var same = x is double dx && y is double dy
                    ? BitConverter.DoubleToInt64Bits(dx) == BitConverter.DoubleToInt64Bits(dy)
                    : Equals(x, y);
                if (!same) { diffs.TryGetValue(col, out var c); diffs[col] = c + 1; }
            }
        }
        Assert.True(diffs.Count == 0,
            $"{diffs.Values.Sum():n0} differing cells in {diffs.Count} column(s) of "
            + $"{a.ColumnNames.Count}: " + string.Join(", ", diffs.OrderByDescending(d => d.Value)
                .Take(6).Select(d => $"{d.Key}={d.Value}")));
    }

    /// <summary>Repeated runs at the same worker count must produce byte-identical files.</summary>
    [Fact]
    public void RepeatedParallelRuns_AreByteIdentical()
    {
        var merged = WideMergedDataset();
        var a = RunRollup(merged, Path.Combine(_dir, "a"), workers: 8);
        var b = RunRollup(merged, Path.Combine(_dir, "b"), workers: 8);
        AssertSameTable(a, b);
        Assert.Equal(File.ReadAllBytes(a), File.ReadAllBytes(b));
    }

    /// <summary>
    /// The order a peptide's transition rows ARRIVE in must not reach the output.
    /// <para>
    /// The reader sorts by peptide only, so within a peptide the rows come back however DuckDB's sort
    /// left them, and on a real-sized cohort that differs between two runs of the same binary on the
    /// same input. Transition indexes were assigned first-seen, so arrival order became the row order
    /// of the transition matrix - and the sum rollup adds down the rows. Floating-point addition is
    /// not associative: on a 4-batch, 72-sample, 23.7M-row cohort 1.6% of <c>peptides_rollup</c> cells
    /// differed in the last bit between identical runs, and every downstream table inherited it.
    /// </para>
    /// <para>
    /// The fixtures are too small for DuckDB to reorder on its own (which is why the committed-digest
    /// tests never saw this), so the two arrival orders are constructed: the same rows, written in two
    /// different orders. The serial path is used so nothing but arrival order differs.
    /// </para>
    /// </summary>
    [Theory]
    [InlineData(TransitionRollupMethod.Sum)]
    [InlineData(TransitionRollupMethod.MedianPolish)]
    [InlineData(TransitionRollupMethod.TopN)]
    [InlineData(TransitionRollupMethod.Consensus)]
    public void RowArrivalOrder_DoesNotChangeOutput(TransitionRollupMethod method)
    {
        var merged = WideMergedDataset(copies: 20);
        var first = ShuffledCopy(merged, "order1", "a");
        var second = ShuffledCopy(merged, "order2", "b");
        var a = RunRollup(first, Path.Combine(_dir, "o1" + method), workers: 1, method);
        var b = RunRollup(second, Path.Combine(_dir, "o2" + method), workers: 1, method);
        AssertSameTable(a, b);
    }

    /// <summary>
    /// When two rows fill the same transition x sample cell, the LARGEST area is kept - whichever
    /// arrives first - and every cell where the rows disagree is counted, so the pipeline can warn.
    /// <para>
    /// Before the canonical row order, the first row to ARRIVE was kept, which was arbitrary; the first
    /// version of the canonical order sorted by area ascending and so kept the SMALLEST, silently. Real
    /// exports repeat a peptide once per protein it is listed under, with identical rows, which is why
    /// none of this shows on an ordinary cohort. Rows disagree when a document holds the heavy form of
    /// a peptide: light and heavy transitions share a fragment ion and both charges, so they share a
    /// transition id, and the report carries no isotope label to separate them.
    /// </para>
    /// </summary>
    [Fact]
    public void DisagreeingDuplicateCells_KeepTheLargestArea_AndAreCounted()
    {
        var merged = WideMergedDataset(copies: 5);
        var original = RunRollup(merged, Path.Combine(_dir, "orig"), 1, TransitionRollupMethod.Sum, out var r0);
        Assert.Equal(0, r0.ConflictingCells);

        // Halved copies: smaller than every non-zero original, so the originals must be the ones kept.
        // Each non-zero, non-precursor cell then has one disagreeing copy (precursor rows are dropped
        // when use_ms1 is off, which RunRollup sets).
        var expected = Convert.ToInt64(Scalar(
            $"SELECT count(*) FROM read_parquet('{merged}') WHERE \"Area\" IS NOT NULL "
            + "AND \"Area\" <> \"Area\" // 2 AND NOT starts_with(\"Fragment Ion\", 'precursor')"));
        Assert.True(expected > 0);
        foreach (var copyFirst in new[] { true, false })
        {
            var dup = WithDuplicates(merged, "half" + copyFirst, "\"Area\" // 2", copyFirst);
            var outPath = RunRollup(dup, Path.Combine(_dir, "half" + copyFirst), 1, TransitionRollupMethod.Sum, out var r);
            // mean_rt averages EVERY row, copies included, so doubling the rows moves it in the last
            // bit. That is unrelated to which area is kept, so only the abundances are compared here.
            AssertSameTable(original, outPath, ignoreColumn: "mean_rt");
            Assert.Equal(expected, r.ConflictingCells);
            Assert.NotNull(r.ConflictExamples);
            Assert.InRange(r.ConflictExamples!.Count, 1, 5);
        }
    }

    /// <summary>
    /// Identical duplicate rows - a peptide listed under two proteins - are the ordinary case: they
    /// collapse to one value and are NOT reported as a conflict.
    /// </summary>
    [Fact]
    public void IdenticalDuplicateCells_CollapseWithoutAConflict()
    {
        var merged = WideMergedDataset(copies: 5);
        var original = RunRollup(merged, Path.Combine(_dir, "orig"), 1, TransitionRollupMethod.Sum, out _);
        var dup = WithDuplicates(merged, "same", "\"Area\"", copyFirst: true);
        var outPath = RunRollup(dup, Path.Combine(_dir, "same"), 1, TransitionRollupMethod.Sum, out var r);
        AssertSameTable(original, outPath, ignoreColumn: "mean_rt"); // see the test above
        Assert.Equal(0, r.ConflictingCells);
    }

    /// <summary>
    /// Top-N by correlation, end to end, where every transition ties: with no shape correlation the
    /// value is filled with 0, so the selection rests entirely on the tie-break. Two arrival orders of
    /// the same rows must select the same transitions. (The <c>TopN</c> arm of
    /// <see cref="RowArrivalOrder_DoesNotChangeOutput"/> does not reach this: on the fixture's real
    /// shape correlations the ranking has no ties for arrival order to decide.)
    /// </summary>
    [Fact]
    public void TopNCorrelation_AllTied_DoesNotDependOnArrivalOrder()
    {
        var wide = WideMergedDataset(copies: 20);
        var noShape = Path.Combine(_dir, "noshape.parquet").Replace('\\', '/');
        Scalar($"COPY (SELECT * REPLACE (CAST(NULL AS DOUBLE) AS \"Shape Correlation\") "
            + $"FROM read_parquet('{wide}')) TO '{noShape}' (FORMAT PARQUET)");
        var first = ShuffledCopy(noShape, "tie1", "a");
        var second = ShuffledCopy(noShape, "tie2", "b");
        var a = RunRollup(first, Path.Combine(_dir, "t1"), 1, TransitionRollupMethod.TopN, out _);
        var b = RunRollup(second, Path.Combine(_dir, "t2"), 1, TransitionRollupMethod.TopN, out _);
        AssertSameTable(a, b);
    }

    /// <summary>
    /// The worker count must be a performance knob only. Byte equality (not just per-peptide value
    /// equality) is the assertion, because row ORDER is what leaked into downstream reductions.
    /// </summary>
    [Theory]
    [InlineData(2)]
    [InlineData(8)]
    public void WorkerCount_DoesNotChangeOutput(int workers)
    {
        var merged = WideMergedDataset();
        var serial = RunRollup(merged, Path.Combine(_dir, "s" + workers), workers: 1);
        var parallel = RunRollup(merged, Path.Combine(_dir, "p" + workers), workers);
        Assert.Equal(File.ReadAllBytes(serial), File.ReadAllBytes(parallel));
    }

    /// <summary>
    /// The peptide sequence itself, spelled out - so a failure says "the order changed" rather than
    /// "the bytes changed", which is the part that matters and the part a future refactor is most
    /// likely to break.
    /// </summary>
    [Fact]
    public void ParallelRollup_PreservesProducerOrder()
    {
        var merged = WideMergedDataset();
        var serial = ParquetTable.Load(RunRollup(merged, Path.Combine(_dir, "os"), workers: 1));
        var parallel = ParquetTable.Load(RunRollup(merged, Path.Combine(_dir, "op"), workers: 8));

        var key = serial.ColumnNames[0];
        Assert.True(serial.RowCount > 100, $"fixture too small to detect reordering ({serial.RowCount} rows)");
        Assert.Equal(serial.GetString(key), parallel.GetString(key));
    }
}
