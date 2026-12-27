using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using DuckDB.NET.Data;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Core.Rollup;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.IO;

/// <summary>
/// Skyline leaves a transition marked non-quantitative out of its peptide areas. PRISM used to add it in: on a real plasma document 26 such transitions of
/// 376,122 were enough to turn a protein's 20-fold increase into a slight decrease.
/// </summary>
public sealed class NonQuantitativeTransitionTests : IDisposable
{
    private readonly string _dir =
        Directory.CreateTempSubdirectory("prism_nonquant_").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private const string Header =
        "Protein,Protein Accession,Protein Gene,Peptide Modified Sequence Unimod Ids,Fragment Ion,"
        + "Precursor Charge,Precursor Mz,Product Charge,Product Mz,Area,Retention Time,Replicate Name";

    /// <summary>One row; <paramref name="flag"/> null writes a report without the column.</summary>
    private static string Row(
        string peptide, string ion, double area, string? flag, string replicate = "S1",
        string mz = "400.25", string protein = "P1") =>
        FormattableString.Invariant(
            $"sp|{protein}|{protein}_HUMAN,{protein},G,{peptide},{ion},2,{mz},1,500.1,{area},10.5,{replicate}")
        + (flag is null ? "" : "," + flag);

    private string Report(string name, bool withFlag, params string[] rows)
    {
        var path = Path.Combine(_dir, name + ".csv");
        File.WriteAllText(path, Header + (withFlag ? ",Quantitative" : "") + "\n" + string.Join("\n", rows) + "\n");
        return path;
    }

    private DuckDbMerge.MergeResult Merge(params string[] reports) =>
        DuckDbMerge.Merge(reports, Path.Combine(_dir, "merged_" + Guid.NewGuid().ToString("N")));

    /// <summary>"batch:peptide:ion" of every merged row, sorted.</summary>
    private static string[] Rows(DuckDbMerge.MergeResult merge) => Query(
        $"SELECT \"Batch\" || ':' || \"Peptide Modified Sequence Unimod Ids\" || ':' || \"Fragment Ion\" "
        + $"FROM {MergedParquetReader.Scan(merge.Dataset().ScanTarget)} ORDER BY 1");

    private static string[] Query(string sql)
    {
        using var conn = new DuckDBConnection("Data Source=:memory:");
        conn.Open();
        using var cmd = conn.CreateCommand();
        cmd.CommandText = sql;
        using var reader = cmd.ExecuteReader();
        var values = new List<string>();
        while (reader.Read())
            values.Add(Convert.ToString(reader.GetValue(0))!);
        return values.ToArray();
    }

    [Fact]
    public void PeptideAbundance_LeavesOutTheFlaggedTransition()
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1000, "True"),
            Row("PEPTIDER", "y4", 3000, "True"),
            Row("PEPTIDER", "y5", 900000, "False")));

        var dataset = merge.Dataset();
        var cols = SkylineColumns.Detect(ParquetTable.ReadColumnNames(dataset.RepresentativeFile()).ToHashSet());
        var outPath = Path.Combine(_dir, "peptides.parquet");
        TransitionRollup.Run(dataset, cols, new TransitionRollupConfig
        {
            Method = TransitionRollupMethod.Sum, MinTransitions = 1, UseMs1 = false,
        }, outPath);

        var table = ParquetTable.Load(outPath);
        Assert.Equal(Math.Log2(4000), table.GetDouble("S1__@__doc")[0]!.Value, 10);
        Assert.Equal(2, table.GetLong("n_transitions")[0]);
        Assert.Equal(new NonQuantitativeSummary(1, 0, 0, 1.0 / 3), merge.NonQuantitative);
    }

    [Theory]
    [InlineData("False")]
    [InlineData("false")]
    [InlineData("FALSE")]
    public void FlagIsReadInAnyCase(string flag)
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, flag)));
        Assert.Equal(new[] { "doc:PEPTIDER:y3" }, Rows(merge));
    }

    /// <summary>
    /// Dropping it from plate 1 alone would leave y4 present on plate 2 and imputed on plate 1: a plate
    /// difference made by the flag.
    /// </summary>
    [Fact]
    public void FlaggedInOneDocument_LeavesEveryDocument()
    {
        var merge = Merge(
            Report("plate1", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "False")),
            Report("plate2", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "True")));
        Assert.Equal(new[] { "plate1:PEPTIDER:y3", "plate2:PEPTIDER:y3" }, Rows(merge));
        Assert.Equal(new NonQuantitativeSummary(1, 0, 1, 1.0 / 3), merge.NonQuantitative);
        Assert.Contains("1 of them marked in only some of the documents", merge.NonQuantitative!.Describe());
    }

    /// <summary>One precursor, written as 750.49998 and as 750.5: they round to different whole numbers.</summary>
    [Fact]
    public void PrecursorMzWrittenWithOtherDecimals_IsStillTheSameTransition()
    {
        var merge = Merge(
            Report("plate1", true,
                Row("PEPTIDER", "y3", 1, "True", mz: "750.49998"), Row("PEPTIDER", "y4", 1, "False", mz: "750.49998")),
            Report("plate2", true,
                Row("PEPTIDER", "y3", 1, "True", mz: "750.5"), Row("PEPTIDER", "y4", 1, "True", mz: "750.5")));
        Assert.Equal(new[] { "plate1:PEPTIDER:y3", "plate2:PEPTIDER:y3" }, Rows(merge));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReportWithoutTheColumn_MergesWithOneThatHasIt(bool flaggedFirst)
    {
        var flagged = Report("new", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "False"));
        var old = Report("old", false, Row("PEPTIDER", "y3", 1, null), Row("PEPTIDER", "y4", 1, null));
        var inputs = flaggedFirst ? new[] { flagged, old } : new[] { old, flagged };

        var merge = Merge(inputs);

        Assert.Equal(new[] { "new:PEPTIDER:y3", "old:PEPTIDER:y3" }, Rows(merge));
        var (with, without) = DuckDbMerge.QuantitativeFlagIn(inputs);
        Assert.Equal(new[] { flagged }, with);
        Assert.Equal(new[] { old }, without);
    }

    /// <summary>A run that reuses its merge never opens the reports, so an unreadable one must not stop it.</summary>
    [Fact]
    public void UnreadableReport_IsInNeitherList()
    {
        var empty = Path.Combine(_dir, "empty.parquet");
        File.WriteAllText(empty, "");
        var (with, without) = DuckDbMerge.QuantitativeFlagIn(new[] { empty, Path.Combine(_dir, "gone.csv") });
        Assert.Empty(with);
        Assert.Empty(without);
    }

    [Fact]
    public void ParquetAndCsvReports_AgreeOnWhichTransitionIsFlagged()
    {
        var csv = Report("plate1", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "False"));
        var other = Report("plate2", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "True"));
        // Charges as doubles and an m/z with float noise: how the columns are stored must not matter.
        var parquet = Path.Combine(_dir, "plate2.parquet");
        Query($"COPY (SELECT * REPLACE (\"Precursor Charge\"::DOUBLE AS \"Precursor Charge\", "
            + $"\"Precursor Mz\"::FLOAT AS \"Precursor Mz\") FROM read_csv('{other.Replace('\\', '/')}')) "
            + $"TO '{parquet.Replace('\\', '/')}' (FORMAT PARQUET)");

        Assert.Equal(new[] { "plate1:PEPTIDER:y3", "plate2:PEPTIDER:y3" }, Rows(Merge(csv, parquet)));
    }

    /// <summary>
    /// The rollup's transition id is the same for both forms, so a heavy row left behind would fill the
    /// light one's cell and the spiked standard would be reported as the peptide.
    /// </summary>
    [Fact]
    public void FlaggingTheLightForm_DropsTheHeavyToo()
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1, "True", mz: "400.25"), Row("PEPTIDER", "y3", 1, "True", mz: "405.254"),
            Row("PEPTIDER", "y4", 1, "False", mz: "400.25"), Row("PEPTIDER", "y4", 1, "True", mz: "405.254")));
        Assert.Equal(new[] { "doc:PEPTIDER:y3", "doc:PEPTIDER:y3" }, Rows(merge));
    }

    /// <summary>Their modified sequence reads the same, so only the precursor m/z tells them apart.</summary>
    [Fact]
    public void FlaggingTheHeavyForm_KeepsTheLight()
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1, "True", mz: "400.25"),
            Row("PEPTIDER", "y3", 1, "False", mz: "405.254")));
        Assert.Equal(1, merge.TotalRows);
        Assert.Equal(new[] { "400.25" }, Query(
            $"SELECT CAST(\"Precursor Mz\" AS VARCHAR) FROM {MergedParquetReader.Scan(merge.Dataset().ScanTarget)}"));
    }

    [Fact]
    public void PeptideListedUnderTwoProteins_IsFlaggedByEitherCopy()
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "False"),
            Row("PEPTIDER", "y3", 1, "True", protein: "P2"), Row("PEPTIDER", "y4", 1, "True", protein: "P2")));
        Assert.Equal(new[] { "doc:PEPTIDER:y3", "doc:PEPTIDER:y3" }, Rows(merge));
    }

    [Fact]
    public void PeptideWithNoTransitionLeft_IsGoneAndCounted()
    {
        var merge = Merge(Report("doc", true,
            Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "False"),
            Row("ELVISK", "y3", 1, "False"), Row("ELVISK", "y4", 1, "False")));
        Assert.Equal(new[] { "doc:PEPTIDER:y3" }, Rows(merge));
        Assert.Equal(new NonQuantitativeSummary(3, 1, 0, 0.75), merge.NonQuantitative);
        Assert.Contains("left out 3 transition(s)", merge.NonQuantitative!.Describe());
        Assert.Contains("1 peptide(s) had no other transition", merge.NonQuantitative.Describe());
    }

    [Fact]
    public void NothingFlagged_KeepsEveryRowAndSaysSo()
    {
        var merge = Merge(Report("doc", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "")));
        Assert.Equal(2, merge.TotalRows);
        Assert.Contains("no transition is marked", merge.NonQuantitative!.Describe());
    }

    [Fact]
    public void ReportWithoutTheColumn_MergesToTheSameSchemaAsBefore()
    {
        var merge = Merge(Report("doc", false, Row("PEPTIDER", "y3", 1, null)));
        Assert.Null(merge.NonQuantitative);
        Assert.DoesNotContain("Quantitative", ParquetTable.ReadColumnNames(merge.Dataset().RepresentativeFile()));
    }

    [Fact]
    public void EverythingFlagged_StopsWithAReason()
    {
        var report = Report("doc", true, Row("PEPTIDER", "y3", 1, "False"));
        var ex = Assert.Throws<InvalidOperationException>(() => Merge(report));
        Assert.Contains("Every transition", ex.Message);
    }

    /// <summary>A value PRISM cannot read may be somebody's "no", so it must not pass for a "yes".</summary>
    [Fact]
    public void UnreadableFlag_IsRefusedByName()
    {
        var report = Report("doc", true, Row("PEPTIDER", "y3", 1, "True"), Row("PEPTIDER", "y4", 1, "Falsch"));
        var ex = Assert.Throws<InvalidOperationException>(() => Merge(report));
        Assert.Contains("'Falsch'", ex.Message);
    }

    [Fact]
    public void FlaggedReportWithoutAFragmentIonColumn_IsRefused()
    {
        var path = Path.Combine(_dir, "doc.csv");
        File.WriteAllText(path,
            "Peptide Modified Sequence Unimod Ids,Precursor Charge,Product Charge,Area,Replicate Name,Quantitative\n"
            + "PEPTIDER,2,1,5,S1,False\n");
        var ex = Assert.Throws<InvalidOperationException>(() => Merge(path));
        Assert.Contains("Fragment Ion", ex.Message);
    }

    /// <summary>
    /// Without a charge, y7 at 1+ and at 2+ look like one transition, and flagging one would drop both.
    /// </summary>
    [Theory]
    [InlineData("Precursor Charge")]
    [InlineData("Product Charge")]
    public void FlaggedReportWithoutAChargeColumn_IsRefused(string missing)
    {
        var present = missing == "Precursor Charge" ? "Product Charge" : "Precursor Charge";
        var path = Path.Combine(_dir, "doc.csv");
        File.WriteAllText(path,
            $"Peptide Modified Sequence Unimod Ids,Fragment Ion,{present},Area,Replicate Name,Quantitative\n"
            + "PEPTIDER,y7,1,5,S1,False\nPEPTIDER,y7,2,6,S1,True\n");
        var ex = Assert.Throws<InvalidOperationException>(() => Merge(path));
        Assert.Contains("no column " + missing, ex.Message);
    }

    /// <summary>The charge columns are optional to a merge, and nothing here is switched off.</summary>
    [Fact]
    public void NothingFlagged_NeedsNoKeyColumns()
    {
        var path = Path.Combine(_dir, "doc.csv");
        File.WriteAllText(path,
            "Peptide Modified Sequence Unimod Ids,Area,Replicate Name,Quantitative\nPEPTIDER,5,S1,True\n");
        Assert.Equal(1, Merge(path).TotalRows);
    }

    [Theory]
    [InlineData(0.09, false)]
    [InlineData(0.10, true)]
    public void WarnsOnlyWhenALargeShareIsFlagged(double fraction, bool warns) =>
        Assert.Equal(warns, new NonQuantitativeSummary(5, 0, 0, fraction).Warning() is not null);

    private const string QuickConfig =
        "transition_rollup: {method: sum, min_transitions: 1}\nglobal_normalization: {method: none}\n"
        + "protein_normalization: {method: none}\nbatch_correction: {enabled: false}\nqc_report: {enabled: false}\n";

    private List<string> RunPipeline(string outputDir, params string[] inputs)
    {
        var log = new List<string>();
        PrismPipeline.Run(inputs, outputDir, PrismConfig.Parse(QuickConfig), log: log.Add);
        return log;
    }

    private static string[] CohortRows(string flagOfY5) => (
        from pep in new[] { "PEPTIDER", "ELVISK", "SAMPLEK" }
        from sample in new[] { "S1", "S2", "S3" }
        from ion in new[] { "y3", "y4", "y5" }
        select Row(pep, ion, 1000 + pep.Length * 10 + sample[1], ion == "y5" ? flagOfY5 : "True", sample)).ToArray();

    [Fact]
    public void Pipeline_SaysWhatWasLeftOut_AlsoWhenItReusesTheMerge()
    {
        var report = Report("doc", true, CohortRows("False"));
        var outputDir = Path.Combine(_dir, "out");

        Assert.Contains(RunPipeline(outputDir, report), l => l.Contains("left out 3 transition(s)"));

        var again = RunPipeline(outputDir, report);
        Assert.Contains(again, l => l.Contains("Reusing cached merge"));
        Assert.Contains(again, l => l.Contains("left out 3 transition(s)"));
        Assert.DoesNotContain(again, l => l.Contains("no Quantitative column"));
    }

    /// <summary>
    /// The pre-run check predicts what the pipeline will reuse, so it must stamp the merge the same way:
    /// otherwise every re-run warns that the inputs changed.
    /// </summary>
    [Fact]
    public void UnchangedRerun_IsNotAnnouncedAsChangedInputs()
    {
        var report = Report("doc", true, CohortRows("False"));
        var outputDir = Path.Combine(_dir, "out");
        RunPipeline(outputDir, report);

        var existing = ExistingResults.Inspect(outputDir, PrismConfig.Parse(QuickConfig), new[] { report });
        Assert.True(existing.Any);
        Assert.False(existing.WouldReplace);
        Assert.Null(existing.Warning());
    }

    /// <summary>The merge is reusable, so a report another program holds open must not cause a new one.</summary>
    [Fact]
    public void LockedReport_StillReusesTheMerge()
    {
        var report = Report("doc", true, CohortRows("False"));
        var outputDir = Path.Combine(_dir, "out");
        RunPipeline(outputDir, report);
        var recorded = SourceFingerprint.TryRead(Path.Combine(outputDir, "merged_data.cache.json"))!.Fingerprint;

        using (new FileStream(report, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            Assert.Equal(recorded, MergeStamp.For(
                recorded, new[] { report }, outputDir, PrismConfig.Parse(QuickConfig)).Fingerprint);
    }

    /// <summary>
    /// An output directory written before PRISM read the flag: same report, a merge that kept every row.
    /// Reusing it would go on quantifying the flagged transitions with nothing to say so.
    /// </summary>
    [Fact]
    public void Pipeline_RebuildsAMergeMadeBeforeTheFlagWasRead()
    {
        var report = Report("doc", true, CohortRows("False"));
        var outputDir = Path.Combine(_dir, "out");
        RunPipeline(outputDir, report);
        var cachePath = Path.Combine(outputDir, "merged_data.cache.json");
        var entry = SourceFingerprint.TryRead(cachePath)!;
        Assert.EndsWith("|quantitative-flag", entry.Fingerprint);
        SourceFingerprint.Write(cachePath, entry with
        {
            Fingerprint = entry.Fingerprint.Replace("|quantitative-flag", ""), NonQuantitative = null,
        });

        Assert.DoesNotContain(RunPipeline(outputDir, report), l => l.Contains("Reusing cached merge"));
    }

    [Fact]
    public void Pipeline_WarnsWhenAReportCannotSayWhatIsFlagged()
    {
        var rows = CohortRows("True").Select(r => r[..r.LastIndexOf(',')]).ToArray();
        var log = RunPipeline(Path.Combine(_dir, "out"), Report("doc", false, rows));
        Assert.Contains(log, l => l.Contains("WARNING: no Quantitative column in doc.csv"));
        Assert.DoesNotContain("quantitative-flag",
            SourceFingerprint.TryRead(Path.Combine(_dir, "out", "merged_data.cache.json"))!.Fingerprint);
    }
}
