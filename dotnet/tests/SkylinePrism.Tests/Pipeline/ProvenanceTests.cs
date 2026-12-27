using System.Collections.Generic;
using System.IO;
using System.Text.Json.Nodes;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.Pipeline;
using Xunit;

namespace SkylinePrism.Tests.Pipeline;

/// <summary>parameters.json provenance round-trips the full config so a run can be reproduced.</summary>
public class ProvenanceTests
{
    [Fact]
    public void WriteThenLoad_RestoresConfigSettings()
    {
        var config = new PrismConfig();
        config.TransitionRollup.Method = "library_assist";
        config.TransitionRollup.LibraryPath = @"C:\libs\doc.blib";
        config.TransitionRollup.MinTransitions = 4;
        config.GlobalNormalization.Method = "quantile";
        config.BatchCorrection.Enabled = true;
        config.BatchCorrection.PeptideLevel = false;
        config.BatchCorrection.ProteinLevel = true;
        config.Parsimony.Enabled = false;
        config.ProteinRollup.Method = "sum";
        config.ProteinNormalization.Method = "none";
        config.SampleOutlierDetection.Action = "exclude";

        var path = Path.Combine(Path.GetTempPath(), "prism_prov_" + System.Guid.NewGuid().ToString("N") + ".json");
        try
        {
            Provenance.Write(path, config, new[] { "a.csv", "b.csv" },
                new Provenance.Stats(4, 100, 20, 18), "2026-01-01T00:00:00.0000000Z");
            var loaded = Provenance.LoadConfig(path);

            Assert.Equal("library_assist", loaded.TransitionRollup.Method);
            Assert.Equal(@"C:\libs\doc.blib", loaded.TransitionRollup.LibraryPath);
            Assert.Equal(4, loaded.TransitionRollup.MinTransitions);
            Assert.Equal("quantile", loaded.GlobalNormalization.Method);
            Assert.True(loaded.BatchCorrection.Enabled);
            Assert.False(loaded.BatchCorrection.PeptideLevel);
            Assert.True(loaded.BatchCorrection.ProteinLevel);
            Assert.False(loaded.Parsimony.Enabled);
            Assert.Equal("sum", loaded.ProteinRollup.Method);
            Assert.Equal("none", loaded.ProteinNormalization.Method);
            Assert.Equal("exclude", loaded.SampleOutlierDetection.Action);

            var sources = Provenance.SourceFiles(path);
            Assert.Equal(new[] { "a.csv", "b.csv" }, sources);
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    /// <summary>
    /// Releases up to dotnet-v26.36.0 matched a normalization name exactly and ran median for anything
    /// else, so that is what their record means - to the QC report, and to a re-run of it. A record
    /// that says <c>tic</c> also has the TIC areas in it if tic is what ran.
    /// </summary>
    [Theory]
    [InlineData("26.36.0", "rt_lowess", "median", false, "rt_lowess", "median")]
    [InlineData("26.36.0", "none", "vsn", false, "none", "vsn")]
    [InlineData("26.36.0", "tic", "tic", true, "tic", "tic")]
    [InlineData("26.36.0", "", "", false, "median", "median")]
    [InlineData("26.24.2.0", "RT_LOWESS", "Quantile", false, "median", "median")]
    [InlineData("26.4.4", "None", " none", false, "median", "median")]
    [InlineData("26.36.0", "tmm", "rt_lowess", false, "median", "median")]
    [InlineData("26.36.0", "tic", "tic", false, "median", "median")]
    [InlineData(null, "None", "median", false, "median", "median")]
    // A later release records the method that ran, so another name is an edit, for Validate to judge.
    [InlineData("26.37.0", "tic", "TIC", false, "tic", "TIC")]
    [InlineData("27.1.0", "tmm", "rt_lowess", false, "tmm", "rt_lowess")]
    public void RecordedNormalization_IsReadAsTheMethodThatRan(
        string? version, string peptides, string proteins, bool ticAreas, string ranOnPeptides, string ranOnProteins)
    {
        var config = new PrismConfig();
        config.GlobalNormalization.Method = peptides;
        config.ProteinNormalization.Method = proteins;
        var path = Path.Combine(Path.GetTempPath(), "prism_prov_" + System.Guid.NewGuid().ToString("N") + ".json");
        try
        {
            Provenance.Write(path, config, new[] { "a.csv" }, new Provenance.Stats(4, 100, 20, 18),
                "2026-01-01T00:00:00.0000000Z", ticNormalization: ticAreas ? new { cohort_median = 1.0 } : null);
            var doc = JsonNode.Parse(File.ReadAllText(path))!;
            doc["pipeline_version"] = version;
            File.WriteAllText(path, doc.ToJsonString());

            var notes = new List<string>();
            var loaded = Provenance.LoadConfig(path, out _, notes.Add);
            Assert.Equal(ranOnPeptides, loaded.GlobalNormalization.Method);
            Assert.Equal(ranOnProteins, loaded.ProteinNormalization.Method);
            // A name read as another is never swapped without a word.
            Assert.Equal((peptides == ranOnPeptides ? 0 : 1) + (proteins == ranOnProteins ? 0 : 1), notes.Count);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>A section written as null is read like the rest of a damaged record: without throwing.</summary>
    [Fact]
    public void NullNormalizationSections_DoNotThrow()
    {
        var config = Provenance.ConfigFromJson(
            """{"processing_parameters": {"global_normalization": null, "protein_normalization": null}}""", "x.json");
        Assert.Equal("rt_lowess", config.EffectiveGlobalNormalization());
        Assert.Equal("median", config.EffectiveProteinNormalization());
    }
}
