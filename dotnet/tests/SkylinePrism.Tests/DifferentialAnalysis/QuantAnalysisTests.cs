using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.Json;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.DifferentialAnalysis.Detection;
using SkylinePrism.Core.DifferentialAnalysis.Enrichment;
using SkylinePrism.Core.Qc;
using Xunit;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// Tests for <see cref="QuantAnalysis"/>, the orchestration behind both the pane's Quant report button
/// and <c>prism differential --report</c>: that each design gets the detection test it calls for, that
/// every view that cannot run is named rather than failing the report, and that the recorded
/// parameters are the words the CLI accepts.
/// </summary>
public class QuantAnalysisTests
{
    /// <summary>A poster with no network behind it.</summary>
    private sealed class OfflinePoster : IJsonPoster
    {
        public JsonElement Post(string url, IReadOnlyDictionary<string, object?> payload) =>
            throw new HttpRequestException("No such host is known.");
    }

    private static string TempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"prism-quantrun-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static QuantRequest TwoArm(string dir, DifferentialOptions options, IJsonPoster? poster = null,
        IReadOnlyList<ProteinList>? panels = null, string? markerGroupBy = null, bool cache = true,
        bool detection = true)
    {
        var (ds, det, a, b) = DetectionAnalysisTests.Setup();
        return new QuantRequest
        {
            OutputDir = dir,
            Dataset = ds,
            Options = options,
            Rule = SignificanceRule.Default,
            GroupBy = "sample_type",
            GroupA = a,
            GroupB = b,
            ALevels = new[] { "even" },
            BLevels = new[] { "odd" },
            CachedDetection = cache ? det : null,
            RunDetection = detection,
            EnrichmentPoster = poster,
            MarkerPanels = panels ?? Array.Empty<ProteinList>(),
            MarkerGroupBy = markerGroupBy,
        };
    }

    [Fact]
    public void TwoArm_WritesTheReport_NamesSkippedViews_AndRecordsCliWords()
    {
        var dir = TempDir();
        try
        {
            var request = TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global });
            var r = QuantAnalysis.Run(request);

            Assert.True(File.Exists(r.HtmlPath));
            Assert.Equal(DetectionMethod.FisherExact, r.Detection!.Method);
            // The cached matrix is reused, not re-read from merged_data.
            Assert.Same(request.CachedDetection, r.DetectionMatrix);
            Assert.Contains("Enrichment skipped: not requested.", r.Notes);
            Assert.Contains("Markers omitted: no marker panels were selected.", r.Notes);

            // The recorded parameters are prism differential's own flag values.
            var yaml = File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml"));
            Assert.Contains("level: protein", yaml);
            Assert.Contains("design: unpaired", yaml);
            Assert.Contains("test: moderated", yaml);
            Assert.Contains("correction: bh", yaml);
            Assert.Contains("group_a: [even]", yaml);
            // Requested prior as a --prior value; what ran recorded beside it.
            Assert.Contains("prior: global\n", yaml);
            Assert.Contains("prior_used: global", yaml);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The samples in the matrix are written beside the report with every metadata column, joined ones
    /// included: a contrast adjusted for a column from an additional metadata CSV used to name a column
    /// nothing in the output directory defined, since quant_parameters records only the joined file's
    /// path. Every joined column is written, used or not, so the metadata is the same wherever the
    /// analysis is read.
    /// </summary>
    [Fact]
    public void Report_WritesEveryJoinedColumn_SoAJoinedGroupingCanBeReadBack()
    {
        var dir = TempDir();
        var extra = Path.Combine(dir, "annotations.csv");
        try
        {
            var (ds, det, a, b) = DetectionAnalysisTests.Setup();
            var names = ds.MetadataValues("sample");
            var runColumns = ds.MetadataColumns.ToArray();
            using (var w = new StreamWriter(extra))
            {
                w.WriteLine("Replicate,Age,Group_Stage,MRN");
                // A value with a comma in it, which the file has to quote.
                for (var i = 0; i < names.Length; i++)
                    w.WriteLine($"{names[i]},{20 + 3 * i},\"Stage {i % 3}, group {i % 2}\",MRN-{1000 + i}");
            }
            Assert.NotNull(ds.AttachClinical(extra).KeyColumn);

            QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir,
                Dataset = ds,
                Options = new DifferentialOptions
                {
                    Prior = VariancePrior.Global,
                    Covariates = new[] { Covariate.FromMetadata("Age", ds.MetadataValues("Age")) },
                },
                Rule = SignificanceRule.Default,
                GroupBy = "sample_type",
                GroupA = a,
                GroupB = b,
                ALevels = new[] { "even" },
                BLevels = new[] { "odd" },
                CachedDetection = det,
                RunDetection = true,
            });

            var path = Path.Combine(dir, "quant", QuantReport.SampleMetadataFileName);
            var lines = File.ReadAllLines(path);
            var header = SkylinePrism.Core.IO.CsvLine.Split(lines[0]);
            // sample_id, then every run column in the dataset's order, then every joined one - used
            // (Age, a covariate) or not (Group_Stage, MRN).
            var joined = new[] { "Age", "Group_Stage", "MRN" };
            Assert.Equal(new[] { "sample_id" }.Concat(runColumns).Concat(joined).ToArray(), header);
            Assert.Equal(ds.SampleIds.Length, lines.Length - 1);

            for (var j = 0; j < ds.SampleIds.Length; j++)
            {
                var row = SkylinePrism.Core.IO.CsvLine.Split(lines[j + 1]);
                Assert.Equal(header.Length, row.Length);
                Assert.Equal(ds.SampleIds[j], row[0]);
                for (var k = 0; k < joined.Length; k++)
                    Assert.Equal(ds.MetadataValues(joined[k])[j] ?? string.Empty, row[header.Length - joined.Length + k]);
            }
            // The value with a comma in it survived as one field.
            Assert.Contains(lines.Skip(1), l => l.Contains("\"Stage 0, group 0\"", StringComparison.Ordinal));

            // The report says where the joined columns went.
            Assert.Contains($"quant/{QuantReport.SampleMetadataFileName}",
                File.ReadAllText(Path.Combine(dir, "quant", "quant_report.html")), StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A file the report rewrites that is open in Excel stops the report before anything is written,
    /// and names the file. Found by the write, the report failed part-way through with a bare sharing
    /// violation, leaving some files new and some from the previous report.
    /// </summary>
    [Fact]
    public void Report_WithAFileOpenElsewhere_RefusesBeforeWritingAnything()
    {
        if (!OperatingSystem.IsWindows())
            return; // sharing is advisory elsewhere: nothing is ever held

        var dir = TempDir();
        try
        {
            QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global }));
            var quantDir = Path.Combine(dir, "quant");
            var parameters = Path.Combine(quantDir, "quant_parameters.yaml");
            var before = File.GetLastWriteTimeUtc(parameters);

            // What Excel does to a CSV it shows: open it, sharing read only.
            using (new FileStream(Path.Combine(quantDir, QuantReport.SampleMetadataFileName),
                       FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                var ex = Assert.Throws<IOException>(
                    () => QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global })));
                Assert.Contains(QuantReport.SampleMetadataFileName, ex.Message, StringComparison.Ordinal);
                Assert.Contains("Nothing was written", ex.Message, StringComparison.Ordinal);
            }
            Assert.Equal(before, File.GetLastWriteTimeUtc(parameters));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void AComputedResult_IsReused_NotRecomputed()
    {
        var dir = TempDir();
        try
        {
            var options = new DifferentialOptions { Prior = VariancePrior.Global };
            var request = TwoArm(dir, options);
            var ds = request.Dataset;
            var computed = Differential.Run(ds.ExprLog2, ds.FeatureIds, request.GroupA, request.GroupB, options);

            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir, Dataset = ds, Options = options, Rule = request.Rule,
                GroupBy = request.GroupBy, GroupA = request.GroupA, GroupB = request.GroupB,
                ALevels = request.ALevels, BLevels = request.BLevels, CachedDetection = request.CachedDetection,
                Differential = computed,
            });

            Assert.Same(computed, r.Differential);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Arm labels are derived from the levels, never defaulted: an invented "A"/"B" would reach
    /// differential.csv's provenance header as a level that does not exist.
    /// </summary>
    [Fact]
    public void TwoArm_WithoutLevels_IsRefused()
    {
        var dir = TempDir();
        try
        {
            var request = TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global });
            Assert.Throws<ArgumentException>(() => QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir, Dataset = request.Dataset, Options = request.Options, Rule = request.Rule,
                GroupBy = request.GroupBy, GroupA = request.GroupA, GroupB = request.GroupB,
            }));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Paired_RunsMcNemar_AndExportsOnlyTheMatchedSubjects()
    {
        var dir = TempDir();
        try
        {
            var (ds, _, a, b) = DetectionAnalysisTests.Setup();
            var options = new DifferentialOptions
            {
                Design = DifferentialDesign.Paired,
                SubjectLabels = DetectionAnalysisTests.Subjects(ds, a, b),
                Prior = VariancePrior.Global,
            };
            var r = QuantAnalysis.Run(TwoArm(dir, options));

            Assert.Equal(DetectionMethod.McNemarPaired, r.Detection!.Method);
            var header = File.ReadLines(Path.Combine(dir, "quant", "differential_values.csv")).First().Split(',');
            Assert.Equal(2 + 20 + 20, header.Length); // feature_id, label, then the 20 matched pairs
            var yaml = File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml"));
            Assert.Contains("design: paired", yaml);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Covariates_RunTheFirthGlm()
    {
        var dir = TempDir();
        try
        {
            var (ds, _, _, _) = DetectionAnalysisTests.Setup();
            var options = new DifferentialOptions
            {
                Covariates = new[] { Covariate.FromMetadata("batch", ds.MetadataValues("batch")) },
                Prior = VariancePrior.Global,
            };
            var r = QuantAnalysis.Run(TwoArm(dir, options));

            Assert.Equal(DetectionMethod.FirthGlm, r.Detection!.Method);
            Assert.Contains("batch", DetectionAnalysis.Describe(r.Detection));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Trend_SkipsDetectionAndRawValues_AndSaysSo()
    {
        var dir = TempDir();
        var clinical = Path.Combine(dir, "clinical.csv");
        try
        {
            var (ds, _, _, _) = DetectionAnalysisTests.Setup();
            var names = ds.MetadataValues("sample");
            using (var w = new StreamWriter(clinical))
            {
                w.WriteLine("PatientName,week");
                for (var i = 0; i < names.Length; i++)
                    w.WriteLine($"{names[i]},{i % 5}");
            }

            ds.AttachClinical(clinical);
            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir,
                Dataset = ds,
                Options = new DifferentialOptions
                {
                    Design = DifferentialDesign.LinearTrend,
                    TrendColumn = "week",
                    Prior = VariancePrior.Global,
                },
                Rule = SignificanceRule.Default,
            });

            Assert.Null(r.Detection);
            Assert.Contains(r.Notes, n => n.StartsWith("Detection skipped", StringComparison.Ordinal));
            Assert.Contains(r.Notes, n => n.StartsWith("No differential_values.csv", StringComparison.Ordinal));
            Assert.False(File.Exists(Path.Combine(dir, "quant", "differential_values.csv")));
            Assert.StartsWith("# trend: week from 0 to 4",
                File.ReadLines(Path.Combine(dir, "quant", "differential.csv")).First());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// An interaction records its arms AND its axis (and the optional subject) everywhere a contrast is
    /// recorded, exports the samples it fitted, and says in the report that detection does not apply.
    /// </summary>
    [Fact]
    public void Interaction_RecordsArmsAxisAndSubject_AndSaysDetectionDoesNotApply()
    {
        var dir = TempDir();
        var clinical = Path.Combine(dir, "clinical.csv");
        try
        {
            var (ds, det, a, b) = DetectionAnalysisTests.Setup();
            var names = ds.MetadataValues("sample");
            using (var w = new StreamWriter(clinical))
            {
                w.WriteLine("PatientName,week,subj");
                for (var i = 0; i < names.Length; i++)
                    // Sample a[0] has no week, so it is not fitted and not exported.
                    w.WriteLine($"{names[i]},{(i == a[0] ? "" : (i % 5).ToString())},S{i / 3}");
            }

            ds.AttachClinical(clinical);
            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir,
                Dataset = ds,
                Options = new DifferentialOptions
                {
                    Design = DifferentialDesign.Interaction,
                    TrendColumn = "week",
                    Prior = VariancePrior.Global,
                    SubjectLabels = ds.MetadataValues("subj"),
                },
                Rule = SignificanceRule.Default,
                GroupBy = "sample_type",
                GroupA = a,
                GroupB = b,
                ALevels = new[] { "even" },
                BLevels = new[] { "odd" },
                SubjectColumn = "subj",
                CachedDetection = det,
            });

            Assert.True(r.Differential.IsInteraction);
            Assert.Null(r.Detection);
            Assert.Contains(r.Notes, n => n.StartsWith("Detection skipped: it does not apply to the interaction design",
                StringComparison.Ordinal));
            var quant = Path.Combine(dir, "quant");
            Assert.StartsWith("# interaction: sample_type = odd vs even along week from 0 to 4 (span 4)",
                File.ReadLines(Path.Combine(quant, "differential.csv")).First());
            var exported = File.ReadLines(Path.Combine(quant, "differential_values.csv")).First().Split(',');
            Assert.DoesNotContain(ds.SampleIds[a[0]], exported);
            Assert.Contains(ds.SampleIds[a[1]], exported);

            var yaml = File.ReadAllText(Path.Combine(quant, "quant_parameters.yaml")).Replace("\r\n", "\n");
            Assert.Contains("  group_by: sample_type\n  group_a: [even]\n  group_b: [odd]\n  trend_over: week\n", yaml);
            Assert.Contains("design: interaction\nsubject: subj\nblock_correlation: ", yaml);

            var args = r.CommandArguments!.ToList();
            Assert.Equal("interaction", args[args.IndexOf("--design") + 1]);
            Assert.Equal("week", args[args.IndexOf("--trend-over") + 1]);
            Assert.Equal("sample_type", args[args.IndexOf("--group-by") + 1]);
            Assert.Equal("subj", args[args.IndexOf("--subject") + 1]);

            var html = File.ReadAllText(r.HtmlPath);
            Assert.Contains("positive = odd rises faster than even along week", html);
            Assert.Contains("<p class=\"note\">Detection skipped: it does not apply to the interaction design", html);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Detection is opt-in: not asked for, it does not run, and the console, the report and
    /// quant_parameters all say so - and the recorded command does not ask for it either.
    /// </summary>
    [Fact]
    public void Detection_IsOffUnlessAskedFor_AndEveryRecordSaysItWasNotRun()
    {
        var dir = TempDir();
        try
        {
            var r = QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global },
                detection: false));

            Assert.Null(r.Detection);
            Assert.False(File.Exists(Path.Combine(dir, "quant", "detection.csv")));
            Assert.Contains(QuantAnalysis.DetectionNotRequested, r.Notes);
            Assert.Contains(QuantAnalysis.DetectionNotRequested, File.ReadAllText(r.HtmlPath));
            var yaml = File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml")).Replace("\r\n", "\n");
            Assert.Contains("detection:\n  enabled: false\n  not_run: ", yaml);
            Assert.Contains("\"detection_not_run\": \"Detection not run: it is off unless asked for",
                File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.json")));
            Assert.DoesNotContain("--detection", r.CommandArguments!);

            var asked = QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global }));
            Assert.NotNull(asked.Detection);
            Assert.Contains("--detection", asked.CommandArguments!);
            Assert.DoesNotContain("Detection not run", File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Offline_And_NoMergedData_BecomeNotes_NotFailures()
    {
        var dir = TempDir();
        try
        {
            // A rule every feature passes, so there ARE genes to submit and the poster is actually used.
            var request = TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global },
                poster: new OfflinePoster(), cache: false);
            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = request.OutputDir, Dataset = request.Dataset, Options = request.Options,
                GroupBy = request.GroupBy, GroupA = request.GroupA, GroupB = request.GroupB,
                ALevels = request.ALevels, BLevels = request.BLevels, EnrichmentPoster = request.EnrichmentPoster,
                Rule = new SignificanceRule { PThreshold = 1.1, Log2FcThreshold = 0 }, RunDetection = true,
            });

            Assert.True(File.Exists(r.HtmlPath));
            Assert.Contains(r.Notes, n => n.StartsWith("Enrichment skipped (needs internet", StringComparison.Ordinal));
            // The temp dir has no merged_data.
            Assert.Contains(r.Notes, n => n.StartsWith("Detection skipped (needs merged_data", StringComparison.Ordinal));
            Assert.Null(r.Detection);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Markers_GroupByTheContrastColumnUnlessToldOtherwise()
    {
        var dir = TempDir();
        try
        {
            var (ds, _, _, _) = DetectionAnalysisTests.Setup();
            var panel = new ProteinList { Name = "Panel one" };
            panel.Members.Add(ds.FeatureGenes.First(g => !string.IsNullOrEmpty(g)));

            var r = QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global },
                panels: new[] { panel }));
            Assert.DoesNotContain(r.Notes, n => n.StartsWith("Markers omitted", StringComparison.Ordinal));
            Assert.True(File.Exists(Path.Combine(dir, "quant", "markers_Panel_one_zscores.csv")));

            var bad = QuantAnalysis.Run(TwoArm(dir, new DifferentialOptions { Prior = VariancePrior.Global },
                panels: new[] { panel }, markerGroupBy: "no_such_column"));
            Assert.Contains("Markers omitted: no metadata column 'no_such_column' to group the panels by.", bad.Notes);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
