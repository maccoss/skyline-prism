using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using DuckDB.NET.Data;
using SkylinePrism.Core.IO;
using Xunit;

namespace SkylinePrism.Tests.IO;

/// <summary>
/// Streams a small parquet through MergedParquetReader: peptide-block grouping, the tolerant
/// numeric parsing (VARCHAR area with a "#N/A" token -> NaN), and the optional product-m/z +
/// shape-correlation columns - the reader's low-branch parsing paths.
/// </summary>
public class MergedParquetReaderTests
{
    private static readonly SkylineColumns Cols = new()
    {
        Peptide = "pep", Sample = "samp", Abundance = "area", Transition = "ion",
        PrecursorCharge = "pz", ProductCharge = "zz", RetentionTime = "rt",
        ProductMz = "mz", ShapeCorrelation = "shape",
    };

    private static List<string> Samples(string path)
        => MergedParquetReader.GetSortedSamples(MergedDataset.Open(path), Cols.Sample);

    // area is VARCHAR (mixes a number with "#N/A"); pz/zz are integers; rt/mz/shape are doubles.
    private static string WriteParquet()
    {
        var path = Path.Combine(Path.GetTempPath(), "prism_mpr_" + Guid.NewGuid().ToString("N") + ".parquet");
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText =
            "COPY (SELECT * FROM (VALUES "
            + "('PEPA', 'y1', 2, 1, 'S1', '100.5', 10.0, 200.1, 0.95), "
            + "('PEPA', 'y2', 2, 1, 'S1', '#N/A',  10.0, 300.2, 0.80), "
            + "('PEPB', 'y1', 2, 1, 'S2', '50.0',  12.0, 200.1, 0.90)) "
            + "AS t(pep, ion, pz, zz, samp, area, rt, mz, shape)) "
            + $"TO '{path.Replace("'", "''")}' (FORMAT PARQUET)";
        cmd.ExecuteNonQuery();
        return path;
    }

    // Written in the order a broken sort returned: PEPA's rows are not adjacent.
    private static string WriteInterleavedParquet()
    {
        var path = Path.Combine(Path.GetTempPath(), "prism_mpr_" + Guid.NewGuid().ToString("N") + ".parquet");
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText =
            "COPY (SELECT * FROM (VALUES "
            + "('PEPA', 'y1', 2, 1, 'S1', 100.0, 10.0, 200.1, 0.9), "
            + "('PEPB', 'y1', 2, 1, 'S1', 200.0, 12.0, 300.1, 0.9), "
            + "('PEPA', 'y1', 2, 1, 'S2', 110.0, 10.0, 200.1, 0.9)) "
            + "AS t(pep, ion, pz, zz, samp, area, rt, mz, shape)) "
            + $"TO '{path.Replace("'", "''")}' (FORMAT PARQUET)";
        cmd.ExecuteNonQuery();
        return path;
    }

    [Fact]
    public void GetSortedSamples_ReturnsDistinctSorted()
    {
        var path = WriteParquet();
        try
        {
            Assert.Equal(new[] { "S1", "S2" }, MergedParquetReader.GetSortedSamples(MergedDataset.Open(path), "samp"));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void StreamPeptideBlocks_GroupsByPeptide_ParsesNaN_AndOptionalColumns()
    {
        var path = WriteParquet();
        try
        {
            var blocks = MergedParquetReader
                .StreamPeptideBlocks(MergedDataset.Open(path), Cols, Samples(path),
                    includeProductMz: true, includeShapeCorr: true)
                .ToList();

            Assert.Equal(2, blocks.Count);
            var a = blocks.Single(b => b.Peptide == "PEPA");
            var b = blocks.Single(x => x.Peptide == "PEPB");

            Assert.Equal(2, a.Area.Count);
            Assert.Equal(100.5, a.Area[0], 9);
            Assert.True(double.IsNaN(a.Area[1]));      // "#N/A" -> NaN
            Assert.Equal(new[] { 200.1, 300.2 }, a.ProductMz);
            Assert.Equal(new[] { 0.95, 0.80 }, a.ShapeCorrelation);
            Assert.Single(b.Area);
            Assert.Equal(50.0, b.Area[0], 9);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void StreamPeptideBlocks_WithoutOptionalColumns_LeavesThemEmpty()
    {
        var path = WriteParquet();
        try
        {
            var a = MergedParquetReader.StreamPeptideBlocks(MergedDataset.Open(path), Cols, Samples(path)).First(x => x.Peptide == "PEPA");
            Assert.Empty(a.ProductMz);
            Assert.Empty(a.ShapeCorrelation);
            Assert.Equal(2, a.Area.Count); // still reads the core columns
        }
        finally { File.Delete(path); }
    }

    /// <summary>
    /// A peptide whose rows come back after its block has closed is refused, not split.
    /// <para>
    /// This happened for real: DuckDB.NET 2.0.1 did not honor the per-partition <c>ORDER BY</c> with
    /// <c>preserve_insertion_order=false</c>, the reader split peptides into partial blocks, and two
    /// runs of one binary wrote 1205 and 1267 peptide rows with nothing failing. A correct sort cannot
    /// produce that order, so the test orders by sample first, which interleaves PEPA around PEPB
    /// deterministically: (PEPA, S1), (PEPB, S1), (PEPA, S2).
    /// </para>
    /// </summary>
    [Fact]
    public void StreamPeptideBlocks_PeptideReturningAfterItsBlockClosed_Throws()
    {
        var path = WriteInterleavedParquet();
        try
        {
            var dataset = MergedDataset.Open(path);

            var ex = Assert.Throws<InvalidOperationException>(() => MergedParquetReader
                .StreamPeptideBlocks(dataset, Cols, Samples(path), includeProductMz: false,
                    includeShapeCorr: false, memoryBudgetMb: 0, orderBy: "m.s_idx, p.\"pep\"")
                .ToList());

            Assert.Contains("'PEPA'", ex.Message);
            Assert.Contains(dataset.Partitions[0], ex.Message);
            Assert.Contains("not grouped by peptide", ex.Message);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void StreamPeptideBlocks_DefaultOrder_ReadsTheSameRowsAsOneBlockPerPeptide()
    {
        // The guard's counterpart: the same file read with the shipped ORDER BY is one block per peptide.
        var path = WriteInterleavedParquet();
        try
        {
            var blocks = MergedParquetReader
                .StreamPeptideBlocks(MergedDataset.Open(path), Cols, Samples(path), includeProductMz: false,
                    includeShapeCorr: false, memoryBudgetMb: 0, orderBy: null)
                .ToList();
            Assert.Equal(new[] { "PEPA", "PEPB" }, blocks.Select(b => b.Peptide));
            Assert.Equal(new[] { 2, 1 }, blocks.Select(b => b.Area.Count));
        }
        finally { File.Delete(path); }
    }
}
