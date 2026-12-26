using System;
using System.Collections.Generic;
using System.Linq;
using DuckDB.NET.Data;

namespace SkylinePrism.Core.IO;

/// <summary>
/// Each sample's MS1 total ion current area, as Skyline exported it (<c>Total Ion Current Area</c> in a
/// CSV report, <c>TicArea</c> in a parquet one): the integral of the MS1 TIC over the whole run, one
/// value per result file, repeated on every transition row of that file.
/// </summary>
public sealed class SampleTicAreas
{
    /// <summary>
    /// The distinct usable TIC areas of every sample, ascending. A sample with none is absent.
    /// </summary>
    /// <remarks>
    /// Normally one value per sample. Two mean that a Skyline replicate holds more than one result file;
    /// both are returned, because which of them the sample's areas came from is not this reader's to
    /// guess. A blank, <c>#N/A</c>, NaN or zero is not a value: Skyline writes no TIC area for a file it
    /// has none for, and a transition with no result in a run carries no file columns at all.
    /// </remarks>
    public required IReadOnlyDictionary<string, IReadOnlyList<double>> Areas { get; init; }

    /// <summary>
    /// Fraction of each sample's transition rows with no signal: an area that is blank, NaN, zero or
    /// negative. The rollup fills those with a low value
    /// (<see cref="Rollup.RollupPreprocess.ImputeAndLog2"/>), which normalization then scales as if it
    /// had been measured. Counted over the whole report, whatever the rollup goes on to select.
    /// </summary>
    public required IReadOnlyDictionary<string, double> NoSignalFraction { get; init; }

    public static SampleTicAreas Read(
        MergedDataset dataset, string sampleCol, string ticAreaCol, string abundanceCol)
    {
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        DuckDbTuning.Apply(
            conn, DuckDbMerge.AutoMemoryBudgetMb(), DuckDbMerge.ResolveTempDirectory(dataset.Root));
        // TRY_CAST: a CSV cohort with an #N/A in this column has it as text.
        using var cmd = DuckDbTuning.StreamingCommand(conn,
            "SELECT s, t, count(*), count(*) FILTER (WHERE a IS NULL OR isnan(a) OR a <= 0) FROM ("
            + $"SELECT CAST(\"{sampleCol}\" AS VARCHAR) AS s, TRY_CAST(\"{ticAreaCol}\" AS DOUBLE) AS t, "
            + $"TRY_CAST(\"{abundanceCol}\" AS DOUBLE) AS a "
            + $"FROM {MergedParquetReader.Scan(dataset.ScanTarget)}) GROUP BY s, t");
        using var reader = cmd.ExecuteReader();
        var found = new Dictionary<string, SortedSet<double>>(StringComparer.Ordinal);
        var rows = new Dictionary<string, (long All, long NoSignal)>(StringComparer.Ordinal);
        while (reader.Read())
        {
            if (reader.IsDBNull(0))
                continue;
            var sample = reader.GetString(0);
            var soFar = rows.GetValueOrDefault(sample);
            rows[sample] = (soFar.All + reader.GetInt64(2), soFar.NoSignal + reader.GetInt64(3));
            if (reader.IsDBNull(1))
                continue;
            var area = reader.GetDouble(1);
            if (!double.IsFinite(area) || area <= 0)
                continue;
            if (!found.TryGetValue(sample, out var areas))
                found[sample] = areas = new SortedSet<double>();
            areas.Add(area);
        }
        return new SampleTicAreas
        {
            Areas = found.ToDictionary(
                kv => kv.Key, kv => (IReadOnlyList<double>)kv.Value.ToArray(), StringComparer.Ordinal),
            NoSignalFraction = rows.ToDictionary(
                kv => kv.Key, kv => (double)kv.Value.NoSignal / kv.Value.All, StringComparer.Ordinal),
        };
    }
}
