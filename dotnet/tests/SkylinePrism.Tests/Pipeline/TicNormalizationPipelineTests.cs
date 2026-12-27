using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Pipeline;
using Xunit;

namespace SkylinePrism.Tests.Pipeline;

/// <summary>
/// <c>global_normalization.method: tic</c> through the whole pipeline, on the case it was added for: two
/// matrices of the same subjects, one Skyline document each, whose signal differs several-fold.
/// </summary>
public class TicNormalizationPipelineTests : IDisposable
{
    private const double PlasmaTic = 8e8;
    private const double EvTic = 1e8;
    private const int Replicates = 5;
    private const int Proteins = 3;
    private const int Peptides = 4;

    private readonly string _dir = Path.Combine(
        Path.GetTempPath(), "prism_tic_" + Guid.NewGuid().ToString("N"));

    public TicNormalizationPipelineTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); }
        catch (IOException) { /* best effort */ }
    }

    /// <summary>
    /// A report whose areas are exactly proportional to each run's TIC, except protein 0, which is
    /// <paramref name="enrichment"/>-fold higher per unit of signal in this matrix.
    /// </summary>
    private string WriteReport(
        string label, double tic, double enrichment = 1, Func<int, int, string>? ticCell = null, bool ticColumn = true)
    {
        var sb = new StringBuilder(
            "Protein,Protein Accession,Protein Gene,Peptide,Peptide Modified Sequence Unimod Ids,"
            + "Precursor Charge,Precursor Mz,Fragment Ion,Product Charge,Product Mz,Area,Retention Time,"
            + "Replicate Name,File Name" + (ticColumn ? ",Total Ion Current Area" : "") + "\n");
        for (var r = 0; r < Replicates; r++)
        {
            var runTic = RunTic(tic, r);
            for (var p = 0; p < Proteins; p++)
                for (var pep = 0; pep < Peptides; pep++)
                    for (var t = 0; t < 3; t++)
                    {
                        var area = runTic * 1e-3 * (p + 1) * (pep + 1) * (1 + 0.1 * t) * (p == 0 ? enrichment : 1);
                        sb.Append(CultureInfo.InvariantCulture,
                            $"sp|P0000{p}|PROT{p}_HUMAN,P0000{p},GENE{p},PEPTIDE{p}{pep}K,PEPTIDE{p}{pep}K,2,");
                        sb.Append(CultureInfo.InvariantCulture,
                            $"{500 + p}.5,y{t + 3},1,{600 + t}.5,{area:R},{10 + p * 2 + pep * 0.5:F2},S{r},{label}_S{r}.raw");
                        if (ticColumn)
                            sb.Append(',').Append(
                                ticCell?.Invoke(r, t) ?? runTic.ToString("R", CultureInfo.InvariantCulture));
                        sb.Append('\n');
                    }
        }
        var path = Path.Combine(_dir, label + ".csv");
        File.WriteAllText(path, sb.ToString());
        return path;
    }

    private static double RunTic(double tic, int replicate) => tic * (1 + 0.05 * replicate);

    private static PrismConfig Config(bool combat = false, string peptides = "tic", string proteins = "tic")
    {
        var c = new PrismConfig();
        c.TransitionRollup.MinTransitions = 3;
        c.GlobalNormalization.Method = peptides;
        c.ProteinNormalization.Method = proteins;
        c.BatchCorrection.Enabled = combat;
        c.QcReport.Enabled = false;
        c.QcReport.SavePlots = false;
        return c;
    }

    private (string OutDir, List<string> Log) Run(
        PrismConfig config, string[] inputs, string[]? metadata = null, string outName = "out")
    {
        var outDir = Path.Combine(_dir, outName);
        var log = new List<string>();
        PrismPipeline.Run(inputs, outDir, config, metadata, log.Add);
        return (outDir, log);
    }

    /// <summary>Per-protein (EV / plasma) ratio of mean LINEAR abundance.</summary>
    private static double[] EvOverPlasma(string outDir, string file)
    {
        var table = ParquetTable.Load(Path.Combine(outDir, file));
        double Mean(string label, int row) => table.ColumnNames
            .Where(c => c.EndsWith("__@__" + label, StringComparison.Ordinal))
            .Average(c => table.GetDouble(c)[row]!.Value);
        return Enumerable.Range(0, table.RowCount).Select(i => Mean("EV", i) / Mean("Plasma", i))
            .OrderBy(v => v).ToArray();
    }

    /// <summary>
    /// The point of the method: per unit of MS1 signal, protein 0 is 4-fold higher in the vesicles and
    /// the others are equal - in the peptides AND in the proteins, which are scaled by TIC once, not twice.
    /// </summary>
    [Fact]
    public void AcrossMatrices_KeepsTheDifferenceThatIsNotLoading()
    {
        var (outDir, log) = Run(
            Config(), new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic, enrichment: 4) });

        var peptides = EvOverPlasma(outDir, "corrected_peptides.parquet");
        Assert.All(peptides.Take(8), r => Assert.Equal(1.0, r, 1e-9));
        Assert.All(peptides.Skip(8), r => Assert.Equal(4.0, r, 1e-9));
        var proteins = EvOverPlasma(outDir, "corrected_proteins.parquet");
        Assert.Equal(1.0, proteins[0], 1e-6);
        Assert.Equal(1.0, proteins[1], 1e-6);
        Assert.Equal(4.0, proteins[2], 1e-6);

        Assert.Contains(log, l => l.Contains("Stage 4b: Protein normalization (tic)", StringComparison.Ordinal));
        Assert.Contains(log, l => l.Contains("it is not applied twice", StringComparison.Ordinal));
        Assert.DoesNotContain(log, l => l.Contains("WARNING: the peptides are scaled", StringComparison.Ordinal));
        Assert.Contains(log, l => l.Contains("MS1 TIC areas of 10 samples", StringComparison.Ordinal));
        Assert.DoesNotContain(log, l => l.Contains("ComBat removes", StringComparison.Ordinal)); // it does not run
    }

    /// <summary>
    /// The proteins end on the MS1 TIC scale whatever the peptides used: identical to normalizing the
    /// peptides by TIC in the first place, for the peptide methods that move a sample as a whole.
    /// </summary>
    [Theory]
    [InlineData("none", "sum")]
    [InlineData("median", "sum")]
    [InlineData("median", "median_polish")]
    public void ProteinTic_GivesTheSameProteins_WhateverThePeptidesUsed(string peptides, string rollup)
    {
        var inputs = new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic, enrichment: 4) };
        var reference = Config();
        reference.ProteinRollup.Method = rollup;
        var config = Config(peptides: peptides);
        config.ProteinRollup.Method = rollup;

        var expected = EvOverPlasma(Run(reference, inputs, outName: "ref").OutDir, "corrected_proteins.parquet");
        var (outDir, log) = Run(config, inputs, outName: "other");
        var actual = EvOverPlasma(outDir, "corrected_proteins.parquet");

        Assert.Equal(4.0, expected[2], 1e-6);
        for (var i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 1e-6);
        Assert.Contains(log, l => l.Contains($"what peptide normalization ({peptides})", StringComparison.Ordinal));

        // The two levels' parts add up to the whole, sample by sample.
        foreach (var line in File.ReadAllLines(Path.Combine(outDir, "tic_normalization.csv")).Skip(1))
        {
            var v = line.Split(',').Skip(1).Select(x => double.Parse(x, CultureInfo.InvariantCulture)).ToArray();
            Assert.Equal(v[1], v[3] + v[4], 1e-9);
        }
    }

    /// <summary>
    /// rt_lowess moves each peptide by its own amount, so there is no exact answer to match; the overall
    /// TIC difference must still be handled once, not left in and not applied twice (either is 8-fold).
    /// </summary>
    [Fact]
    public void ProteinTic_AfterRtLowessPeptides_ScalesOnce()
    {
        var (outDir, _) = Run(Config(peptides: "rt_lowess"),
            new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic) });
        Assert.All(EvOverPlasma(outDir, "corrected_proteins.parquet"), r => Assert.Equal(1.0, r, 0.02));
    }

    [Fact]
    public void ProteinNone_KeepsThePeptideScaling()
    {
        var (outDir, log) = Run(Config(proteins: "none"),
            new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic, enrichment: 4) });
        Assert.Equal(4.0, EvOverPlasma(outDir, "corrected_proteins.parquet")[2], 1e-6);
        Assert.DoesNotContain(log, l => l.Contains("WARNING: the peptides are scaled", StringComparison.Ordinal));
        Assert.Equal("", File.ReadAllLines(Path.Combine(outDir, "tic_normalization.csv"))[1].Split(',')[5]);
    }

    /// <summary>Honored as set, but said: it takes back out what the peptide setting kept.</summary>
    [Fact]
    public void ProteinMedian_OnTicPeptides_RunsWithAWarning()
    {
        var (_, log) = Run(Config(proteins: "median"),
            new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic) });
        Assert.Contains(log, l => l.Contains("Protein normalization (median)", StringComparison.Ordinal));
        Assert.Contains(log, l => l.Contains("WARNING: the peptides are scaled by MS1 TIC", StringComparison.Ordinal));
    }

    [Fact]
    public void WritesTheFactors_AndTakesThemAwayWhenAnotherMethodRuns()
    {
        var inputs = new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic) };
        var (outDir, _) = Run(Config(), inputs);

        var path = Path.Combine(outDir, "tic_normalization.csv");
        var lines = File.ReadAllLines(path);
        Assert.Equal(
            "sample_id,tic_area,log2_offset,scale_factor,peptide_log2_applied,protein_log2_applied,"
            + "no_signal_fraction", lines[0]);
        Assert.Equal(1 + 2 * Replicates, lines.Length);
        var row = lines.Single(l => l.StartsWith("S2__@__EV,", StringComparison.Ordinal)).Split(',')
            .Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
        // Even count: the median of the log2 areas is the geometric mean of the middle two.
        var median = Math.Sqrt(RunTic(EvTic, 4) * RunTic(PlasmaTic, 0));
        Assert.Equal(RunTic(EvTic, 2), row[0]);
        Assert.Equal(Math.Log2(RunTic(EvTic, 2) / median), row[1], 1e-12);
        Assert.Equal(median / RunTic(EvTic, 2), row[2], 1e-9);
        Assert.Equal(row[1], row[3]); // all of it on the peptides,
        Assert.Equal(0, row[4]);      // so none is left for the proteins

        using (var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "parameters.json"))))
        {
            var recorded = json.RootElement.GetProperty("tic_normalization");
            Assert.Equal(1.0, recorded.GetProperty("median_tic_area").GetDouble() / median, 1e-12);
            Assert.Equal(2 * Replicates, recorded.GetProperty("sample_tic_areas").EnumerateObject().Count());
        }

        Run(Config(peptides: "median", proteins: "median"), inputs); // same directory
        Assert.False(File.Exists(path));
    }

    /// <summary>
    /// The factor goes on after the rollup, so peptides_rollup.parquet stays raw and a filled value moves
    /// by the same factor as a measured one - and the low-TIC samples where that matters are named.
    /// </summary>
    [Fact]
    public void FilledTransitions_ScaleWithTheirSample_AndTheSampleIsNamed()
    {
        // Three of the EV runs have no signal at all for the third transition of every peptide.
        var ev = WriteReport("EV", EvTic);
        File.WriteAllLines(ev, File.ReadAllLines(ev).Select(line =>
        {
            var f = line.Split(',');
            if (f[7] == "y5" && (f[12] is "S0" or "S1" or "S2"))
                f[10] = "0";
            return string.Join(',', f);
        }).ToArray());
        var inputs = new[] { WriteReport("Plasma", PlasmaTic), ev };
        var (outDir, log) = Run(Config(), inputs);
        var (rawDir, _) = Run(Config(peptides: "none", proteins: "none"), inputs, outName: "raw");

        var raw = ParquetTable.Load(Path.Combine(outDir, "peptides_rollup.parquet"));
        var unnormalized = ParquetTable.Load(Path.Combine(rawDir, "peptides_rollup.parquet"));
        var normalized = ParquetTable.Load(Path.Combine(outDir, "peptides_log2_internal.parquet"));
        foreach (var row in File.ReadAllLines(Path.Combine(outDir, "tic_normalization.csv")).Skip(1))
        {
            var f = row.Split(',');
            var offset = double.Parse(f[2], CultureInfo.InvariantCulture);
            var before = raw.GetDouble(f[0]);
            Assert.Equal(unnormalized.GetDouble(f[0]), before);
            var after = normalized.GetDouble(f[0]);
            for (var i = 0; i < before.Length; i++)
                Assert.Equal(before[i]!.Value - offset, after[i]!.Value, 1e-12);
            var filled = f[0] is "S0__@__EV" or "S1__@__EV" or "S2__@__EV";
            Assert.Equal(filled ? 1.0 / 3 : 0, double.Parse(f[6], CultureInfo.InvariantCulture), 1e-12);
        }

        var warning = Assert.Single(log, l => l.Contains("can look present", StringComparison.Ordinal));
        Assert.Contains("3 low-TIC sample(s)", warning);
        Assert.Contains("S0__@__EV", warning);
        Assert.DoesNotContain("Plasma", warning);
    }

    [Fact]
    public void WithoutTheColumn_StopsBeforeTheRollup()
    {
        var input = WriteReport("Plasma", PlasmaTic, ticColumn: false);
        var ex = Assert.Throws<InvalidOperationException>(() => Run(Config(), new[] { input }));
        Assert.Contains("Total Ion Current Area", ex.Message);
        Assert.False(File.Exists(Path.Combine(_dir, "out", "peptides_rollup.parquet")));
    }

    [Theory]
    [InlineData("#N/A")]
    [InlineData("")]
    [InlineData("0")]
    public void SampleWithoutATic_StopsBeforeTheRollup(string cell)
    {
        var input = WriteReport("Plasma", PlasmaTic,
            ticCell: (r, _) => r == 3 ? cell : RunTic(PlasmaTic, r).ToString("R", CultureInfo.InvariantCulture));
        var ex = Assert.Throws<InvalidOperationException>(() => Run(Config(), new[] { input }));
        Assert.Contains("1 of 5", ex.Message);
        Assert.Contains("S3", ex.Message);
        Assert.False(File.Exists(Path.Combine(_dir, "out", "peptides_rollup.parquet")));
    }

    /// <summary>A transition with no result in a run has no file columns; its neighbours still do.</summary>
    [Fact]
    public void ABlankOnSomeRowsOfASample_IsNotAMissingTic()
    {
        var input = WriteReport("Plasma", PlasmaTic,
            ticCell: (r, t) => t == 1 ? "#N/A" : RunTic(PlasmaTic, r).ToString("R", CultureInfo.InvariantCulture));
        var (outDir, _) = Run(Config(), new[] { input });
        Assert.True(File.Exists(Path.Combine(outDir, "tic_normalization.csv")));
    }

    /// <summary>A failed injection has no usable TIC, and Stage 2a drops it: that must not stop the run.</summary>
    [Fact]
    public void ASampleStage2aExcludes_NeedsNoTic()
    {
        var input = WriteReport("Plasma", PlasmaTic);
        // Give S0 almost no signal and no TIC.
        var lines = File.ReadAllLines(input).Select((line, i) =>
        {
            var f = line.Split(',');
            if (i == 0 || f[12] != "S0")
                return line;
            f[10] = "1";
            f[14] = "0";
            return string.Join(',', f);
        }).ToArray();
        File.WriteAllLines(input, lines);
        var config = Config();
        config.SampleOutlierDetection.Enabled = true;
        config.SampleOutlierDetection.Action = "exclude";

        var (outDir, log) = Run(config, new[] { input });

        Assert.Contains(log, l => l.Contains("1 of 5 sample(s) have no MS1 TIC area: S0", StringComparison.Ordinal));
        var factors = File.ReadAllLines(Path.Combine(outDir, "tic_normalization.csv"));
        Assert.Equal(Replicates, factors.Length); // header + the 4 kept
        Assert.DoesNotContain(factors, l => l.StartsWith("S0", StringComparison.Ordinal));
    }

    /// <summary>Exclusion is not going to cure these, so they still stop the run before the rollup.</summary>
    [Theory]
    [InlineData(true)]  // no run has a TIC area
    [InlineData(false)] // every replicate has two
    public void WithExclusionOn_ACohortWideTicProblem_StillStopsBeforeTheRollup(bool none)
    {
        var input = WriteReport("Plasma", PlasmaTic, ticCell: (_, t) => none ? "0" : t == 0 ? "1000" : "2000");
        var config = Config();
        config.SampleOutlierDetection.Enabled = true;
        config.SampleOutlierDetection.Action = "exclude";
        Assert.Throws<InvalidOperationException>(() => Run(config, new[] { input }));
        Assert.False(File.Exists(Path.Combine(_dir, "out", "peptides_rollup.parquet")));
    }

    /// <summary>parameters.json holds the method that ran, however the config spelled it.</summary>
    [Fact]
    public void TheRunRecordsTheMethodThatRan()
    {
        var (outDir, _) = Run(Config(peptides: " TIC ", proteins: ""), new[] { WriteReport("Plasma", PlasmaTic) });
        var recorded = Provenance.LoadConfig(Path.Combine(outDir, "parameters.json"));
        Assert.Equal("tic", recorded.GlobalNormalization.Method);
        Assert.Equal("median", recorded.ProteinNormalization.Method);
    }

    /// <summary>The tool never calls Validate, so the pipeline has to refuse this itself.</summary>
    [Fact]
    public void ARemovedMethod_IsRefusedByThePipeline() =>
        Assert.Throws<NotSupportedException>(
            () => Run(Config(peptides: "vsn"), new[] { WriteReport("Plasma", PlasmaTic) }));

    [Fact]
    public void ComBat_WarnsWhenTheDocumentsLookLikeTheMatrices_AndStillRuns()
    {
        var (_, log) = Run(Config(combat: true),
            new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", EvTic) },
            new[] { WriteMetadata("Plasma", "total plasma"), WriteMetadata("EV", "Mag-Net") });

        var warning = Assert.Single(log, l => l.Contains("the batches look like the groups", StringComparison.Ordinal));
        Assert.Contains("every sample of Plasma has a higher MS1 TIC area", warning);
        Assert.Contains("'Matrix'", warning);
        Assert.DoesNotContain("'SampleType'", warning);
        Assert.Contains(log, l => l.Contains("ComBat batch correction", StringComparison.Ordinal));
    }

    [Fact]
    public void ComBat_OnMatchedDocuments_OnlyNotes()
    {
        var (_, log) = Run(Config(combat: true),
            new[] { WriteReport("Plasma", PlasmaTic), WriteReport("EV", PlasmaTic) });
        Assert.DoesNotContain(log, l => l.Contains("the batches look like the groups", StringComparison.Ordinal));
        Assert.Contains(log, l => l.Contains("NOTE: ComBat removes every consistent difference", StringComparison.Ordinal));
    }

    /// <summary>
    /// A batch with no reference sample is not anchored, which is what the setting was chosen for, so the
    /// log has to name it: one reference in the first document, none in the second.
    /// </summary>
    [Fact]
    public void ReferenceAnchoredComBat_NamesTheBatchThatIsNotAnchored()
    {
        // S0's type is stated in both: one left Unknown takes the type of the same name elsewhere.
        string WithFirstReplicate(string label, string type)
        {
            var path = Path.Combine(_dir, label + ".metadata.csv");
            File.WriteAllLines(path, new[] { "Replicate,SampleType" }
                .Concat(Enumerable.Range(0, Replicates)
                    .Select(r => $"S{r},{(r == 0 ? type : "Unknown")}")));
            return path;
        }

        var config = Config(combat: true, peptides: "median", proteins: "median");
        config.BatchCorrection.ReferenceAnchored = true;
        var (_, log) = Run(config,
            new[] { WriteReport("Plate1", PlasmaTic), WriteReport("Plate2", PlasmaTic) },
            new[] { WithFirstReplicate("Plate1", "Standard"), WithFirstReplicate("Plate2", "Quality Control") });

        var none = Assert.Single(log, l => l.Contains("NOT anchored", StringComparison.Ordinal));
        Assert.Contains("'Plate2'", none);
        Assert.DoesNotContain("'Plate1'", none);
        Assert.Contains("'Plate1'", Assert.Single(log, l => l.Contains("only one 'reference'", StringComparison.Ordinal)));
    }

    private string WriteMetadata(string label, string matrix)
    {
        var path = Path.Combine(_dir, label + ".metadata.csv");
        File.WriteAllLines(path, new[] { "Replicate,SampleType,Matrix" }
            .Concat(Enumerable.Range(0, Replicates).Select(r => $"S{r},Unknown,{matrix}")));
        return path;
    }
}
