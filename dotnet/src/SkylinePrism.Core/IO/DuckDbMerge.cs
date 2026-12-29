using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using DuckDB.NET.Data;

namespace SkylinePrism.Core.IO;

/// <summary>
/// Streaming CSV/parquet merge, ported from data_io.py:merge_and_sort_streaming.
/// Issues the same DuckDB SQL as the Python pipeline (via the DuckDB.NET binding to the
/// same libduckdb engine), so the merged parquet has identical row CONTENT: the
/// synthesized Batch / Source Document / Sample ID columns (with the "__@__" join),
/// UNION ALL of all files, zstd output. Row content is the parity contract; row ORDER
/// is not, and deliberately differs from Python - see below.
///
/// <para>
/// <b>This stage does not sort, by design.</b> It used to close with
/// <c>ORDER BY &lt;peptide column&gt;</c> over the full union, on the theory that the
/// downstream transition rollup needs to see one peptide at a time. It does - but it gets
/// that from its OWN <c>ORDER BY</c> in
/// <see cref="MergedParquetReader.StreamPeptideBlocks"/>, which DuckDB issues regardless of
/// how the file is laid out (parquet carries no sortedness the optimizer will trust). So the
/// rows were being sorted twice, and the sort here was the expensive one: it is a blocking
/// operator over EVERY column of a transition-level report - ~26 of them, half wide repeated
/// strings (protein name, accession, gene, peptide, modified sequence, fragment ion,
/// replicate, file name, and the synthesized Sample ID) - while the reader's sort projects
/// the 8 narrow columns the rollup actually reads. Measured on a 2-plate cohort
/// (3.7 GB of parquet in): the wide sort peaked at ~35 GB RSS and spilled 31 GB; the
/// identical ordering, done narrow in the reader, fits in ~8 GB.
/// </para>
/// <para>
/// Dropping it makes this stage a single streaming <c>COPY</c> - readers feed the parquet
/// writer with no pipeline breaker in between - so memory is bounded by the reader and
/// writer buffers rather than by the size of the cohort, and the unsorted intermediate
/// (a full extra write plus a full extra read of the whole dataset) disappears with it.
/// Python still sorts here because its rollup consumes the file positionally
/// (<c>rollup_transitions_sorted(pre_sorted=True)</c>) and so genuinely depends on the
/// order; the C# reader does not. Do not "restore parity" by adding the sort back without
/// first removing the reader's.
/// </para>
/// <para>
/// What the write DOES do is hash each row into a peptide bucket and let parquet
/// <c>PARTITION_BY</c> fan it out - free here, since it rides on a pass that was happening
/// anyway, and it is what removes the last unbounded operator downstream. See
/// <see cref="MergedDataset"/> for why the rollup needs it.
/// </para>
/// </summary>
public static class DuckDbMerge
{
    // Peptide column preference order (data_io.py:1216). First match wins.
    private static readonly string[] PeptideColumnNames =
    {
        "Peptide Modified Sequence",
        "Peptide_Modified_Sequence",
        "Peptide Modified Sequence Unimod Ids",
        "Peptide_Modified_Sequence_Unimod_Ids",
        "Modified Sequence",
        "Modified_Sequence",
        "Peptide Sequence",
        "Peptide_Sequence",
        "Peptide",
    };

    private static readonly string[] ReplicateColumnNames =
    {
        "Replicate Name", "Replicate_Name", "ReplicateName",
    };

    private static readonly HashSet<string> SynthMetadataCols = new()
    {
        "Batch", "Source Document", "Sample ID",
    };

    /// <param name="PeptideColumn">
    /// The peptide column, which rows are hashed on to choose a partition. Nothing SORTS by it here
    /// (see the type remarks) - but it is what makes the partitioning correct, since every row of a
    /// peptide must land in the same bucket for the rollup to see them together.
    /// </param>
    /// <param name="Partitions">Number of buckets written; 1 on a cohort small enough not to need more.</param>
    /// <param name="NonQuantitative">
    /// What Skyline's Quantitative flag left out, or null when no report carries the flag.
    /// </param>
    public sealed record MergeResult(
        string OutputPath, string PeptideColumn, long TotalRows, string TempDirectory = "",
        int MemoryBudgetMb = 0, int Partitions = 1, NonQuantitativeSummary? NonQuantitative = null)
    {
        /// <summary>The merged data, ready to scan whole or one partition at a time.</summary>
        public MergedDataset Dataset() => MergedDataset.Open(OutputPath);
    }

    /// <summary>
    /// Floor for the DuckDB budget. Below this the reader buffers alone do not fit and the merge
    /// fails outright instead of spilling, so a busy machine gets a small budget, never a broken one.
    /// </summary>
    internal const int MinMemoryBudgetMb = 2048;

    /// <summary>
    /// Ceiling for the AUTOMATIC budget (an explicit <c>processing.merge_memory_mb</c> is honoured
    /// above it). Since the merge stopped sorting, nothing here scales with the size of the cohort:
    /// the buffer pool holds per-thread reader buffers and the parquet writer's in-flight row groups,
    /// which a few GB covers on any machine. Handing DuckDB a fraction of a large machine's RAM would
    /// just let it cache the whole scan for no benefit - and at real cost, because that memory is
    /// taken from the Skyline instance PRISM was launched from, which is sitting right there holding
    /// the documents being processed.
    /// </summary>
    internal const int MaxAutoMemoryBudgetMb = 8192;

    /// <summary>
    /// Override for DuckDB's spill directory. Set it when the automatic choice picks badly - the
    /// merge writes gigabytes of spill here on a large cohort, so it wants a fast local disk with
    /// room, not a quota'd or synced one.
    /// </summary>
    public const string TempDirEnvVar = "PRISM_TEMP_DIR";

    /// <summary>
    /// Where DuckDB spills the sort. Beside the output when that is a local disk (same volume, so
    /// nothing crosses a filesystem and cleanup is obvious), but NOT when the output is on a network
    /// share: PRISM output routinely lives on a mapped drive, and spilling a multi-gigabyte sort over
    /// SMB is slow enough to look like a hang - and fails outright on some servers. In that case fall
    /// back to the machine's own temp directory.
    /// </summary>
    internal static string ResolveTempDirectory(string outputPath)
    {
        var overridden = Environment.GetEnvironmentVariable(TempDirEnvVar);
        if (!string.IsNullOrWhiteSpace(overridden))
            return Path.Combine(overridden, "prism-duckdb");

        var beside = Path.Combine(
            Path.GetDirectoryName(Path.GetFullPath(outputPath))!, ".duckdb_temp");
        return IsNetworkPath(beside)
            ? Path.Combine(Path.GetTempPath(), "prism-duckdb")
            : beside;
    }

    /// <summary>
    /// How much memory to let DuckDB use, when the caller has not said.
    /// <para>
    /// Three bounds, whichever is smallest: <b>25% of total RAM</b>, <b>50% of free RAM</b>, and the
    /// flat <see cref="MaxAutoMemoryBudgetMb"/> ceiling - floored at <see cref="MinMemoryBudgetMb"/>
    /// so a busy machine gets a small budget, never a broken one. The free-RAM bound is what keeps a
    /// half-full machine honest: DuckDB's buffer pool is native memory outside the GC's view, so a
    /// budget written against total RAM alone does not spill on a loaded machine, it pages.
    /// </para>
    /// <para>
    /// These fractions used to be 75% of total / 80% of free, from when this stage sorted the whole
    /// cohort and a bigger buffer pool meant less spilling. It no longer sorts (see the type
    /// remarks), so there is nothing here for a large budget to buy - and the old one actively hurt:
    /// on a 62 GB workstation with Skyline holding two 13 GB documents, it let the merge take ~35 GB,
    /// which Windows found by paging Skyline out. The whole system swapped for 40 minutes.
    /// </para>
    /// <para>
    /// All three are ceilings on the buffer pool, not reservations - work beyond the budget spills to
    /// <see cref="ResolveTempDirectory"/>. So a small budget is slower, never wrong, which is why
    /// they can be applied without knowing how big the cohort is.
    /// </para>
    /// </summary>
    internal static int AutoMemoryBudgetMb()
    {
        const long mb = 1024L * 1024L;
        var budgetMb = SystemMemory.TotalPhysicalBytes / mb / 4;

        var available = SystemMemory.AvailablePhysicalBytes();
        if (available is > 0)
            budgetMb = Math.Min(budgetMb, available.Value / mb / 2);

        budgetMb = Math.Min(budgetMb, MaxAutoMemoryBudgetMb);
        return (int)Math.Max(MinMemoryBudgetMb, budgetMb);
    }

    /// <summary>UNC path, or a drive the OS reports as a network mount.</summary>
    private static bool IsNetworkPath(string path)
    {
        try
        {
            var full = Path.GetFullPath(path);
            if (full.StartsWith(@"\\", StringComparison.Ordinal))
                return true;
            var root = Path.GetPathRoot(full);
            return !string.IsNullOrEmpty(root)
                   && new DriveInfo(root).DriveType == DriveType.Network;
        }
        catch (Exception)
        {
            // Unknown/unreachable volume: keep the old behavior rather than refuse to merge.
            return false;
        }
    }

    /// <param name="partitionsOverride">
    /// Force the bucket count instead of deriving it from the cohort size and budget. For tests: the
    /// mini fixtures are a few thousand rows, so the real sizing gives them one partition, and the
    /// invariants that matter most - a peptide never split across partitions, blocks still whole across
    /// a partition boundary - are vacuous unless several can be forced. 0 = derive normally.
    /// </param>
    /// <param name="columnOverrides">
    /// The <c>data.*</c> column names, so a flagged transition is identified by the same columns the
    /// rollup reads. See <see cref="NonQuantitativeTransitions"/>.
    /// </param>
    public static MergeResult Merge(
        IReadOnlyList<string> reportPaths,
        string outputPath,
        string? peptideColumn = null,
        IReadOnlyList<string>? batchNames = null,
        int memoryBudgetMb = 0,
        string? replicateColumn = null,
        CancellationToken cancellationToken = default,
        int partitionsOverride = 0,
        ColumnOverrides? columnOverrides = null)
    {
        if (reportPaths.Count == 0)
            throw new ArgumentException("No report paths provided.", nameof(reportPaths));

        batchNames ??= reportPaths.Select(p => Path.GetFileNameWithoutExtension(p)).ToList();
        if (batchNames.Count != reportPaths.Count)
            throw new ArgumentException("batchNames must have same length as reportPaths.");

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputPath))!);

        // Read per-file headers.
        var fileHeaders = reportPaths.Select(ReadHeader).ToList();
        var firstHeader = fileHeaders[0];

        // Auto-detect the peptide column. Nothing here sorts by it, but a transition report without
        // one cannot be rolled up, and failing now beats failing after a full merge.
        peptideColumn ??= PeptideColumnNames.FirstOrDefault(firstHeader.Contains)
            ?? throw new InvalidOperationException(
                "Could not find a peptide column. Looked for: "
                + string.Join(", ", PeptideColumnNames));

        // Validate data columns match across files (synth metadata cols allowed to differ, and so is the
        // Quantitative flag: a report exported before PRISM asked for it still merges with one after).
        var flagColumns = fileHeaders.Select(NonQuantitativeTransitions.FlagColumn).ToList();
        var anyFlag = flagColumns.Any(c => c is not null);
        var firstDataCols = firstHeader
            .Where(c => !SynthMetadataCols.Contains(c) && c != flagColumns[0]).ToHashSet();
        for (var i = 1; i < reportPaths.Count; i++)
        {
            var hdrData = fileHeaders[i].Where(c => !SynthMetadataCols.Contains(c)).ToHashSet();
            var missing = firstDataCols.Except(hdrData).OrderBy(c => c).ToList();
            if (missing.Count > 0)
                throw new InvalidOperationException(
                    $"{Path.GetFileName(reportPaths[i])} is missing columns present in "
                    + $"{Path.GetFileName(reportPaths[0])}: {string.Join(", ", missing.Take(10))}");
        }

        var tempDir = ResolveTempDirectory(outputPath);
        Directory.CreateDirectory(tempDir);

        var fullOutput = Path.GetFullPath(outputPath);
        // Built in a staging directory beside the target and renamed into place on success - never
        // written over the top of the previous one. See Publish for why the obvious version of this
        // (delete the target, then write to the same path) fails on a network share.
        // UNIQUE per merge, and never deleted-then-reused. A fixed ".building" path would have moved
        // the very race this change removes rather than removing it: clearing it and immediately
        // COPYing to the same path is the same delete-then-recreate sequence, just one directory over.
        // A path that cannot pre-exist needs no clearing at all - and two PRISM windows pointed at one
        // output directory no longer write into each other.
        var staging = fullOutput + StagingSuffix + Guid.NewGuid().ToString("N")[..8];
        SweepLeftovers(fullOutput);
        var outputEsc = SqlEscape(staging);

        // Until the new files are in place: a pane that got its turn when the connection below closes would
        // have the old ones open, and Windows does not rename a directory with open files.
        using var turn = DuckDbGate.Hold();
        if (memoryBudgetMb <= 0)
            memoryBudgetMb = AutoMemoryBudgetMb(); // after the wait, for the memory free now

        long totalRows;
        int partitions;
        NonQuantitativeSummary? nonQuantitative = null;
        // Set only once the COPY and its row count have both succeeded, so the cleanup below can tell
        // a finished merge from a half-written one. Publish runs AFTER the try, not inside it: the
        // DuckDB connection is disposed on the way out, and renaming a directory whose parquet files
        // are still open would fail with a sharing violation on Windows.
        var merged = false;
        try
        {
            using var conn = DuckDbTuning.Open(memoryBudgetMb, tempDir);

            partitions = partitionsOverride > 0
                ? partitionsOverride
                : MergedDataset.PartitionCountFor(
                    EstimateTotalRows(conn, reportPaths, fileHeaders), memoryBudgetMb);
            DuckDbTuning.ApplyPartitionedWrite(conn, partitions);

            var flagged = anyFlag
                ? FindNonQuantitative(conn, cancellationToken, reportPaths, fileHeaders, columnOverrides)
                : default;

            // Build the per-file SELECTs and UNION ALL.
            var unionQuery = string.Join(" UNION ALL ", reportPaths.Select((path, i) => BuildFileSelect(
                path, batchNames[i], fileHeaders[i], replicateColumn,
                withFlag: anyFlag, dropFlagged: flagged.Transitions > 0, columnOverrides)));

            // Hash on the peptide column so all of a peptide's rows share a bucket - that is what lets
            // the rollup process one partition at a time. COALESCE because a NULL peptide would
            // otherwise land in DuckDB's default-partition directory rather than a numbered bucket.
            var bucket = $"(hash(COALESCE(CAST(\"{peptideColumn}\" AS VARCHAR), '')) % {partitions})"
                       + $" AS \"{MergedDataset.BucketColumn}\"";

            // One streaming pass: readers -> partitioned parquet writer, no pipeline breaker between
            // them, so peak memory is the reader buffers plus the writer's in-flight row groups no
            // matter how big the cohort is. DuckDB bounds the partition writers itself (it keeps a
            // fixed number open and rotates the rest), so a high partition count costs files, not RAM.
            Exec(conn, cancellationToken, $@"
                COPY (
                    SELECT *, {bucket} FROM ({unionQuery})
                ) TO '{outputEsc}' (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD,
                    ROW_GROUP_SIZE {RowGroupSize},
                    PARTITION_BY ({MergedDataset.BucketColumn})
                )");

            if (flagged.Transitions > 0 && !MergedDataset.Exists(staging))
                throw new InvalidOperationException(
                    "Every transition in the input is marked non-quantitative in Skyline, so there is "
                    + "nothing to quantify. Check the Quantitative column in Skyline's Document Grid.");

            // Cheap: parquet row counts come from the file footers, so this reads metadata rather
            // than scanning the data back.
            using var cmd = conn.CreateCommand();
            cmd.CommandText =
                $"SELECT COUNT(*) FROM read_parquet('{SqlEscape(MergedDataset.Open(staging).ScanTarget)}', "
                + "hive_partitioning=false)";
            totalRows = Convert.ToInt64(cmd.ExecuteScalar());

            if (anyFlag)
                nonQuantitative = flagged.Transitions == 0
                    ? new NonQuantitativeSummary(0, 0)
                    : new NonQuantitativeSummary(
                        flagged.Transitions,
                        Count(conn,
                            $"SELECT COUNT(DISTINCT pep) FROM {NonQuantitativeTransitions.Found} WHERE pep NOT IN ("
                            + "SELECT COALESCE(CAST(\""
                            + NonQuantitativeTransitions.PeptideColumn(firstHeader, columnOverrides)
                            + "\" AS VARCHAR), '') FROM read_parquet('"
                            + SqlEscape(MergedDataset.Open(staging).ScanTarget) + "', hive_partitioning=false))"),
                        flagged.InSomeOnly,
                        (double)flagged.Rows / (flagged.Rows + totalRows));
            merged = true;
        }
        finally
        {
            // In a finally because the spill directory may live outside the output directory, where a
            // failed run would otherwise leave gigabytes behind with nothing pointing at it.
            //
            // Catching broadly is deliberate: this runs on the failure path, so anything thrown here
            // would REPLACE the merge's own exception with a cleanup error - hiding the thing the user
            // needs to see. Delete can throw UnauthorizedAccessException (a file still mapped, or
            // read-only) or DirectoryNotFoundException (a concurrent run already cleaned up) as
            // readily as IOException. Leftover scratch is a nuisance; a swallowed root cause is not.
            try { Directory.Delete(tempDir, recursive: true); } catch (Exception) { }

            // Staging goes too, and for a stronger reason than scratch: a merge that threw part way
            // leaves a directory holding SOME of the buckets, and MergedDataset.Exists is true for any
            // directory with one _pep_bucket=* in it while Open globs whatever it finds. Left at the
            // target path that is a truncated dataset that reads as a whole one - which is what a
            // failed merge used to leave behind, so the Spectrum density pane would happily plot a
            // fraction of the cohort with nothing to say it was incomplete. Staged, the failure leaves
            // the PREVIOUS merge untouched instead.
            if (!merged && Directory.Exists(staging))
                try { Directory.Delete(staging, recursive: true); } catch (Exception) { }
        }

        // The manifest goes in BEFORE the rename, so it arrives with the partitions it describes and
        // the published directory is never without one. Every reader checks the directory against it
        // (MergedDataset.Open), which is what catches a stray partition an outside copy left behind.
        try
        {
            var manifest = MergedDataset.WriteManifest(staging);
            if (manifest.TotalRows != totalRows)
                throw new InvalidOperationException(
                    $"The merge counted {totalRows:N0} rows but its files' footers hold {manifest.TotalRows:N0}; "
                    + "the merged data was not published.");
        }
        catch
        {
            try { Directory.Delete(staging, recursive: true); } catch (Exception) { }
            throw;
        }

        Publish(staging, fullOutput);

        return new MergeResult(
            fullOutput, peptideColumn, totalRows, tempDir, memoryBudgetMb, partitions, nonQuantitative);
    }

    /// <summary>
    /// Which reports carry Skyline's <c>Quantitative</c> flag and which do not, from their headers. A
    /// flagged transition in one that does not cannot be recognized.
    /// </summary>
    /// <remarks>
    /// A report that cannot be read is in neither list. This runs on every pipeline run, including one that
    /// reuses the merge and never opens the reports, so it must not be what stops it; when the merge does
    /// need the report, the merge fails on it with its own message.
    /// </remarks>
    public static (IReadOnlyList<string> With, IReadOnlyList<string> Without) QuantitativeFlagIn(
        IReadOnlyList<string> reportPaths)
    {
        var with = new List<string>();
        var without = new List<string>();
        foreach (var path in reportPaths)
        {
            List<string> header;
            try { header = ReadHeader(path); }
            catch (Exception ex) when (ex is DuckDBException or IOException or UnauthorizedAccessException)
            {
                continue;
            }
            (NonQuantitativeTransitions.FlagColumn(header) is null ? without : with).Add(path);
        }
        return (with, without);
    }

    /// <summary>
    /// Collect the transitions any report marks non-quantitative into the two tables of
    /// <see cref="NonQuantitativeTransitions"/>. One extra pass over the reports that have the flag, before
    /// the merge's own: whether a row is kept depends on every OTHER document too. On parquet it reads the
    /// key columns only; a text report is parsed twice.
    /// </summary>
    private static (long Transitions, long Rows, long InSomeOnly) FindNonQuantitative(
        DuckDBConnection conn, CancellationToken cancellationToken, IReadOnlyList<string> reportPaths,
        IReadOnlyList<List<string>> headers, ColumnOverrides? columnOverrides)
    {
        var flagged = Enumerable.Range(0, headers.Count)
            .Where(i => NonQuantitativeTransitions.FlagColumn(headers[i]) is not null).ToList();
        // TEMP, because every ":memory:" connection in the process is one database: a plain table would be
        // visible to, and collide with, a merge running beside this one.
        Exec(conn, cancellationToken, $"CREATE TEMP TABLE {NonQuantitativeTransitions.Found} AS "
            + string.Join(" UNION ALL ", flagged.Select(i => NonQuantitativeTransitions.FoundSelect(
                i, SourceSql(reportPaths[i]), headers[i], columnOverrides))));

        using (var bad = conn.CreateCommand())
        {
            bad.CommandText = $"SELECT raw FROM {NonQuantitativeTransitions.Found} "
                            + "WHERE TRY_CAST(raw AS BOOLEAN) IS NULL LIMIT 1";
            if (bad.ExecuteScalar() is string value)
                throw new InvalidOperationException(
                    $"The Quantitative column holds '{value}', which is neither True nor False, so PRISM "
                    + "cannot tell whether that transition should be used. Export the report with invariant "
                    + "formatting.");
        }

        Exec(conn, cancellationToken, $"CREATE TEMP TABLE {NonQuantitativeTransitions.Drop} AS "
            + NonQuantitativeTransitions.DropSelect());
        var transitions = Count(conn, $"SELECT COUNT(*) FROM {NonQuantitativeTransitions.Drop}");
        if (transitions == 0)
            return (0, 0, 0);

        for (var i = 0; i < headers.Count; i++)
            NonQuantitativeTransitions.RequireKeyColumns(reportPaths[i], headers[i], columnOverrides);
        return (transitions,
            Count(conn, $"SELECT CAST(SUM(n) AS BIGINT) FROM {NonQuantitativeTransitions.Found}"),
            Count(conn, $"SELECT COUNT(*) FROM (SELECT key FROM {NonQuantitativeTransitions.Found} "
                + $"GROUP BY key HAVING COUNT(DISTINCT report) < {flagged.Count})"));
    }

    private static long Count(DuckDBConnection conn, string sql)
    {
        using var cmd = conn.CreateCommand();
        cmd.CommandText = sql;
        return Convert.ToInt64(cmd.ExecuteScalar());
    }

    /// <summary>Suffix of the directory a merge is built in before it is renamed into place.</summary>
    internal const string StagingSuffix = ".building-";

    /// <summary>Prefix of a previous merge that has been renamed out of the way, pending deletion.</summary>
    internal const string AsideSuffix = ".stale-";

    /// <summary>
    /// Move the finished merge onto the target path, retiring whatever was there.
    /// </summary>
    /// <remarks>
    /// <para>The old tree is renamed ASIDE and then deleted, rather than deleted in place. A rename is
    /// a single metadata operation, so the target path is free the instant it returns; <see
    /// cref="Directory.Delete(string, bool)"/> only STARTS the removal - on Windows a directory
    /// survives until its last handle closes, and over SMB neither the server-side removal nor the
    /// client's directory cache is synchronous with the return.</para>
    ///
    /// <para>Deleting in place and immediately rewriting the same path is what this replaces, and it
    /// failed on a lab network share with <c>Cannot open file "...\merged_data\_pep_bucket=1\
    /// data_0.parquet": The system cannot find the path specified</c> - ERROR_PATH_NOT_FOUND, i.e. a
    /// missing DIRECTORY in the path, raised only after <c>_pep_bucket=0</c> had already been written.
    /// The first bucket landed in the moments before the deletion caught up with it.</para>
    ///
    /// <para>Deleting the renamed copy is best-effort on purpose: by then the merge has succeeded and
    /// the target is already correct, so a share too slow to finish the delete must not fail the run.
    /// What it leaves behind is swept by the next merge.</para>
    ///
    /// <para>That delete is NOT the hazard described above, and the difference is worth stating
    /// because the two look alike. The hazard is deleting a path and then immediately WRITING to it
    /// again. <c>aside</c> carries a fresh id, is never reused and is never written to, so however
    /// long the share takes to finish removing it, nothing is waiting on that path. The same holds
    /// for everything <see cref="SweepLeftovers"/> removes.</para>
    /// </remarks>
    internal static void Publish(string staging, string target)
    {
        if (File.Exists(target) || Directory.Exists(target))
        {
            var aside = target + AsideSuffix + Guid.NewGuid().ToString("N")[..8];
            if (File.Exists(target))
                File.Move(target, aside);       // the legacy single-file merged_data.parquet layout
            else
                Directory.Move(target, aside);
            try { MergedDataset.Delete(aside); } catch (Exception) { }
        }

        Directory.Move(staging, target);
    }

    /// <summary>
    /// How long an abandoned staging directory has to sit before the sweep will remove it. Only a
    /// process that died without running its <c>finally</c> - killed, out of memory, power lost -
    /// leaves one, and the alternative to a bound like this is deleting a directory that a
    /// CONCURRENTLY RUNNING merge is writing into. Far longer than any merge takes: the largest
    /// cohort measured here merges in about 40 minutes.
    /// </summary>
    private static readonly TimeSpan OrphanStagingAge = TimeSpan.FromHours(24);

    /// <summary>
    /// Delete this target's leftovers, best-effort: previous merges renamed aside by
    /// <see cref="Publish"/>, and staging directories abandoned by a killed process. Only ever
    /// removes siblings this class named itself.
    /// </summary>
    /// <remarks>
    /// The two are treated differently on purpose. An aside is dead the moment it is named - it is
    /// the OLD data, already replaced - so it goes unconditionally. A staging directory might belong
    /// to a merge running right now in another window pointed at the same output directory, so it
    /// only goes once it is far too old to be live. Deleting those on sight would turn one harmless
    /// leftover into a second run failing mid-write.
    /// </remarks>
    internal static void SweepLeftovers(string target)
    {
        var parent = Path.GetDirectoryName(target);
        if (string.IsNullOrEmpty(parent) || !Directory.Exists(parent))
            return;
        var stem = Path.GetFileName(target);
        try
        {
            foreach (var dir in Directory.GetDirectories(parent, stem + AsideSuffix + "*"))
                try { Directory.Delete(dir, recursive: true); } catch (Exception) { }

            var cutoff = DateTime.UtcNow - OrphanStagingAge;
            foreach (var dir in Directory.GetDirectories(parent, stem + StagingSuffix + "*"))
                try
                {
                    if (Directory.GetLastWriteTimeUtc(dir) < cutoff)
                        Directory.Delete(dir, recursive: true);
                }
                catch (Exception) { }
        }
        catch (Exception)
        {
            // Enumerating the parent is itself IO on a share that may be unwell. Sweeping is tidying,
            // never a precondition for the merge that follows.
        }
    }

    /// <summary>
    /// Roughly how many rows the merge is about to write, to choose a partition count. Parquet inputs
    /// answer exactly from their footers; text inputs are estimated from file size over the mean length
    /// of a sample of lines. Only the order of magnitude matters - the partition count is clamped, and
    /// being one bucket out changes the rollup's footprint by a few percent, so an estimate that costs
    /// nothing beats an exact count that costs a full scan.
    /// </summary>
    private static long EstimateTotalRows(
        DuckDBConnection conn, IReadOnlyList<string> reportPaths, IReadOnlyList<List<string>> headers)
    {
        long total = 0;
        for (var i = 0; i < reportPaths.Count; i++)
        {
            var path = reportPaths[i];
            try
            {
                if (Path.GetExtension(path).Equals(".parquet", StringComparison.OrdinalIgnoreCase))
                {
                    using var cmd = conn.CreateCommand();
                    cmd.CommandText =
                        $"SELECT COUNT(*) FROM read_parquet('{SqlEscape(Path.GetFullPath(path))}')";
                    total += Convert.ToInt64(cmd.ExecuteScalar());
                }
                else
                {
                    total += EstimateTextRows(path);
                }
            }
            catch (Exception)
            {
                // An unreadable input fails properly in the COPY below, with a better message than
                // anything an estimator could raise. Here it just means one fewer input counted.
            }
        }
        return total;
    }

    private static long EstimateTextRows(string path)
    {
        var info = new FileInfo(path);
        if (!info.Exists || info.Length == 0)
            return 0;

        using var sr = SharedFile.OpenText(path);
        long sampled = 0;
        var lines = 0;
        for (; lines < 200; lines++)
        {
            var line = sr.ReadLine();
            if (line is null)
                break;
            sampled += line.Length + 1; // + the newline the reader stripped
        }
        if (lines == 0 || sampled == 0)
            return 0;
        return info.Length / Math.Max(1, sampled / lines);
    }

    /// <summary>
    /// Rows per parquet row group. DuckDB buffers a whole row group per writing thread before it
    /// flushes, so this is multiplied by the thread count in peak memory: at the previous 1,000,000
    /// it was ~26 columns x 1M rows in flight per thread, which on a many-core box is gigabytes of
    /// write buffer on its own. DuckDB's default is a deliberate balance for exactly this reason, and
    /// smaller groups also give the downstream per-sample scans (the density map) finer row-group
    /// skipping, so nothing downstream wants the larger value either.
    /// </summary>
    private const int RowGroupSize = 122880;

    private static string BuildFileSelect(
        string filePath, string batchName, List<string> header, string? replicateColumn,
        bool withFlag, bool dropFlagged, ColumnOverrides? columnOverrides)
    {
        var stem = Path.GetFileNameWithoutExtension(filePath);
        var batchEsc = batchName.Replace("'", "''");
        var stemEsc = stem.Replace("'", "''");

        // Prefer the configured replicate column (data.sample_column), matched case/space/underscore-
        // insensitively, then the standard names. This is the INPUT column used to synthesize the
        // batch-disambiguated "Sample ID"; the output sample column is always that synthesized Sample ID.
        var fileReplicateCol =
            (replicateColumn is not null ? SkylineColumns.FindColumn(header, replicateColumn) : null)
            ?? ReplicateColumnNames.FirstOrDefault(header.Contains)
            ?? throw new InvalidOperationException(
                $"Could not find replicate column in {Path.GetFileName(filePath)}.");

        var addCols = new List<string>();
        if (!header.Contains("Batch"))
            addCols.Add($"'{batchEsc}' AS \"Batch\"");
        if (!header.Contains("Source Document"))
            addCols.Add($"'{stemEsc}' AS \"Source Document\"");
        if (!header.Contains("Sample ID"))
            addCols.Add($"\"{fileReplicateCol}\" || '__@__' || '{batchEsc}' AS \"Sample ID\"");

        // Last, and rebuilt rather than passed through, so that UNION ALL - which matches columns by
        // position - lines up a report that has the flag with one that does not. Null means "not said".
        var flag = NonQuantitativeTransitions.FlagColumn(header);
        if (withFlag)
            addCols.Add((flag is null ? "CAST(NULL AS BOOLEAN)" : $"TRY_CAST(CAST(\"{flag}\" AS VARCHAR) AS BOOLEAN)")
                + " AS \"Quantitative\"");

        var star = flag is null ? "*" : $"* EXCLUDE (\"{flag}\")";
        return $"SELECT {string.Join(", ", addCols.Prepend("report." + star))} FROM {SourceSql(filePath)} AS report"
             + (dropFlagged ? NonQuantitativeTransitions.DropClause(header, columnOverrides) : "");
    }

    /// <summary>The table function that reads one report, by its extension.</summary>
    private static string SourceSql(string filePath)
    {
        var suffix = Path.GetExtension(filePath).ToLowerInvariant();
        var pathStr = SqlEscape(Path.GetFullPath(filePath));
        if (suffix == ".parquet")
            return $"read_parquet('{pathStr}')";

        var sqlDelim = suffix is ".tsv" or ".txt" ? "\\t" : ",";
        return $"read_csv('{pathStr}', "
             + $"header=true, delim='{sqlDelim}', ignore_errors=true, all_varchar=false)";
    }

    private static List<string> ReadHeader(string filePath)
    {
        var suffix = Path.GetExtension(filePath).ToLowerInvariant();
        if (suffix == ".parquet")
        {
            // DESCRIBE gives column names without materializing rows.
            using var conn = DuckDbGate.Open();
            using var cmd = conn.CreateCommand();
            cmd.CommandText =
                $"SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{SqlEscape(Path.GetFullPath(filePath))}'))";
            using var reader = cmd.ExecuteReader();
            var cols = new List<string>();
            while (reader.Read())
                cols.Add(reader.GetString(0));
            return cols;
        }

        var delimiter = suffix is ".tsv" or ".txt" ? '\t' : ',';
        using var sr = SharedFile.OpenText(filePath);
        var line = sr.ReadLine() ?? string.Empty;
        return line.Split(delimiter).Select(s => s.Trim()).ToList();
    }

    /// <summary>
    /// Run one statement, interruptible. The merge's two COPY statements are the longest single
    /// operations in the pipeline - many minutes on a large cohort - so a Stop that only took effect
    /// between them would not feel like a stop at all. DuckDB's own interrupt is what makes the
    /// in-flight query abandon its work.
    /// </summary>
    private static void Exec(DuckDBConnection conn, string sql) => Exec(conn, default, sql);

    /// <inheritdoc cref="Exec(DuckDBConnection, string)"/>
    private static void Exec(DuckDBConnection conn, CancellationToken cancellationToken, string sql)
    {
        cancellationToken.ThrowIfCancellationRequested();
        using var cmd = conn.CreateCommand();
        cmd.CommandText = sql;
        using var registration = cancellationToken.Register(() =>
        {
            try { cmd.Cancel(); }
            catch (Exception) { /* already finished, or a backend without interrupt support */ }
        });
        try
        {
            cmd.ExecuteNonQuery();
        }
        catch (Exception) when (cancellationToken.IsCancellationRequested)
        {
            // The interrupt surfaces as an ordinary query error; report it as the cancellation it is.
            cancellationToken.ThrowIfCancellationRequested();
            throw;
        }
    }

    private static string SqlEscape(string path) => path.Replace("'", "''");
}
