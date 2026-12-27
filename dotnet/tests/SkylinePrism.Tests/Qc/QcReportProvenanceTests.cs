using System;
using System.IO;
using System.Text.Json.Nodes;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Core.Qc;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.Qc;

/// <summary>
/// The QC report's "Analysis Information" block describes the RUN, not the invocation that rendered
/// it. These cover the three ways that can go wrong: no provenance at all, an unreadable one, and a
/// `prism qc -c` whose config is not the config the run used.
/// </summary>
public class QcReportProvenanceTests : IDisposable
{
    private readonly string _dir;

    public QcReportProvenanceTests()
    {
        // One real run, reused by every case (the pipeline is the expensive part).
        _dir = Path.Combine(Path.GetTempPath(), "prism_qcprov_" + Guid.NewGuid().ToString("N"));
        var mergeDir = Fixtures.Path2("mini", "merge");
        var inputs = new[]
        {
            Path.Combine(mergeDir, "mini_plate1.csv"),
            Path.Combine(mergeDir, "mini_plate2.csv"),
        };
        var config = PrismConfig.Load(Path.Combine(Fixtures.Path2("mini", "e2e-sum"), "config.yaml"));
        config.QcReport.Enabled = false; // generated explicitly per case
        PrismPipeline.Run(inputs, _dir, config);
    }

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private string ProvenancePath => Path.Combine(_dir, "parameters.json");

    private string Generate(PrismConfig config) =>
        File.ReadAllText(QcReport.Generate(_dir, config, savePlots: false));

    [Fact]
    public void ReportsTheRunsSettings_NotTheOnesPassedIn()
    {
        // The run used method: sum. A caller passing something else - `prism qc -c qc_only.yaml`, whose
        // omitted sections default to median_polish - must not have that printed as what happened.
        var runMethod = Provenance.LoadConfig(ProvenancePath).TransitionRollup.Method;
        Assert.Equal("sum", runMethod);

        var other = new PrismConfig();
        other.TransitionRollup.Method = "median_polish";
        var html = Generate(other);

        Assert.Contains("method=sum", html);
        Assert.DoesNotContain("method=median_polish, min_transitions", html);
    }

    [Fact]
    public void WithoutProvenance_StillRendersAndSaysTheVersionIsUnrecorded()
    {
        var saved = File.ReadAllText(ProvenancePath);
        File.Delete(ProvenancePath);
        try
        {
            var html = Generate(new PrismConfig());

            Assert.Contains("PRISM QC Report", html);
            Assert.Contains("unrecorded", html);
            // No run facts are invented for a directory that records none.
            Assert.DoesNotContain("Processing date", html);
            Assert.DoesNotContain("Computer", html);
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    /// <summary>
    /// Releases up to dotnet-v26.36.0 ran median for a name they did not match exactly. The report of
    /// such a run has to say median, in the table and in the YAML it offers for re-running.
    /// </summary>
    [Theory]
    [InlineData("")]
    [InlineData("None")]
    [InlineData("RT_LOWESS")]
    public void AnEarlierRunsUnmatchedMethod_IsReportedAsTheMedianThatRan(string recorded)
    {
        var saved = File.ReadAllText(ProvenancePath);
        var doc = JsonNode.Parse(saved)!;
        var section = doc["processing_parameters"]!["global_normalization"]!;
        section["method"] = recorded;
        section["rt_lowess"]!["frac"] = 0.2;
        doc["pipeline_version"] = "26.36.0";
        File.WriteAllText(ProvenancePath, doc.ToJsonString());
        try
        {
            var html = Generate(new PrismConfig());

            Assert.Contains("global_normalization:\n  method: median\n", html.ReplaceLineEndings("\n"));
            Assert.DoesNotContain("rt_lowess.frac", html);
            Assert.DoesNotContain("RT-Lowess Curves", html);
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    /// <summary>A run made with the removed vsn keeps its name in the report, and its reader is warned.</summary>
    [Fact]
    public void AnEarlierVsnRun_IsReportedWithAWarning()
    {
        Assert.DoesNotContain("normalized its peptides with vsn", Generate(new PrismConfig()));

        var saved = File.ReadAllText(ProvenancePath);
        var doc = JsonNode.Parse(saved)!;
        doc["processing_parameters"]!["global_normalization"]!["method"] = "vsn";
        doc["pipeline_version"] = "26.36.0";
        File.WriteAllText(ProvenancePath, doc.ToJsonString());
        try
        {
            var html = Generate(new PrismConfig());
            Assert.Contains("normalized its peptides with vsn", html);
            Assert.Contains("method=vsn", html);
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    /// <summary>
    /// With no record of the run, the caller's config describes it, and that is a config as someone
    /// wrote it: read ignoring case, like everywhere else.
    /// </summary>
    [Fact]
    public void WithoutProvenance_TheCallersMethodIsReadIgnoringCase()
    {
        var saved = File.ReadAllText(ProvenancePath);
        File.Delete(ProvenancePath);
        try
        {
            var config = new PrismConfig();
            config.GlobalNormalization.Method = "RT_LOWESS";
            Assert.Contains("RT-Lowess Curves", Generate(config));
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    [Fact]
    public void WithAMalformedProvenance_StillRendersRatherThanThrowing()
    {
        var saved = File.ReadAllText(ProvenancePath);
        File.WriteAllText(ProvenancePath, "{ this is not json");
        try
        {
            var html = Generate(new PrismConfig());
            Assert.Contains("PRISM QC Report", html);
            Assert.Contains("unrecorded", html);
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    [Fact]
    public void RecordsTheRunningMachine_SoARegeneratedReportDoesNotClaimTheRendererHost()
    {
        var info = Provenance.ReadRunInfo(ProvenancePath);
        Assert.NotNull(info);
        Assert.Equal(Environment.MachineName, info!.Host);
        Assert.Contains(Environment.MachineName, Generate(new PrismConfig()));
    }

    /// <summary>
    /// The acquisition's window layout reaches the page that gets kept. Once the instrument files are
    /// deleted - the normal end of an analysis - the report and the provenance file beside it are the
    /// only things left that can say what the data was acquired with.
    /// </summary>
    [Fact]
    public void NamesTheAcquisitionWhenTheRunRecordedOne()
    {
        var saved = File.ReadAllText(ProvenancePath);
        try
        {
            var catalog = new IsolationSchemeCatalog();
            catalog.AddMeasuredScheme(
                new IsolationScheme("Imported from run01", new[]
                {
                    new IsolationWindow(400.0, 403.0014),
                    new IsolationWindow(403.0014, 406.0028),
                }),
                @"R:\cohort\run01.raw");
            Assert.True(Provenance.RecordIsolationSchemes(_dir, catalog));

            var html = Generate(new PrismConfig());

            Assert.Contains("Isolation scheme", html);
            Assert.Contains("2 windows", html);
            // Where the windows came from is the basis for trusting them, so it is on the page too.
            Assert.Contains("measured from the data", html);
        }
        finally
        {
            File.WriteAllText(ProvenancePath, saved);
        }
    }

    /// <summary>
    /// A run whose data files were never reachable records no scheme, and the report must not grow an
    /// empty row implying one was found.
    /// </summary>
    [Fact]
    public void SaysNothingAboutTheAcquisitionWhenNoneWasRecorded()
    {
        Assert.Empty(Provenance.IsolationSchemeSummaries(ProvenancePath));
        Assert.DoesNotContain("Isolation scheme", Generate(new PrismConfig()));
    }
}
