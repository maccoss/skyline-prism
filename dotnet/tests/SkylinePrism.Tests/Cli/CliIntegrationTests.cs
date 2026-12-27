using SkylinePrism.Core.IO;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using SkylinePrism.Cli;
using SkylinePrism.Core.DifferentialAnalysis;
using Xunit;

namespace SkylinePrism.Tests.Cli;

/// <summary>
/// End-to-end CLI coverage: drives Program.Main in-process against the mini fixture and asserts exit
/// codes + output files. Covers Program.cs (arg parsing + dispatch), the run/merge/qc/compare/
/// config-template commands, and RollupComparison - none of which the unit suite otherwise touches.
/// </summary>
[Collection("cli")]
public class CliIntegrationTests
{
    private static readonly object ConsoleLock = new();

    private static (int Code, string Output) Invoke(params string[] args)
    {
        lock (ConsoleLock)
        {
            var origOut = Console.Out;
            var origErr = Console.Error;
            using var sw = new StringWriter();
            Console.SetOut(sw);
            Console.SetError(sw);
            try
            {
                return (Program.Main(args), sw.ToString());
            }
            finally
            {
                Console.SetOut(origOut);
                Console.SetError(origErr);
            }
        }
    }

    private static string Fixture(params string[] parts)
        => Path.Combine(new[] { AppContext.BaseDirectory, "fixtures" }.Concat(parts).ToArray());

    private static readonly string Input1 = Fixture("mini", "merge", "mini_plate1.csv");
    private static readonly string Input2 = Fixture("mini", "merge", "mini_plate2.csv");
    private static readonly string Config = Fixture("mini", "e2e-sum", "config.yaml");

    private static string TempDir()
    {
        var d = Path.Combine(Path.GetTempPath(), "prism_cli_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(d);
        return d;
    }

    private static void Cleanup(string dir)
    {
        try { Directory.Delete(dir, recursive: true); }
        catch (IOException) { /* best-effort */ }
    }

    private static int Run(string outDir)
        => Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", Config).Code;

    /// <summary>The prism_run_*.log a run wrote into <paramref name="outDir"/>.</summary>
    private static string RunLog(string outDir)
        => File.ReadAllText(Assert.Single(Directory.GetFiles(outDir, "prism_run_*.log")));

    [Fact]
    public void Run_ProducesExpectedOutputs()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            // qc_report.html is gated by qc_report.enabled (off in this config); the qc command
            // test covers report generation.
            foreach (var f in new[]
            {
                "corrected_peptides.parquet", "corrected_proteins.parquet",
                "peptides_log2_internal.parquet", "proteins_raw.parquet",
                "protein_groups.csv", "parameters.json", "sample_metadata.csv",
            })
                Assert.True(File.Exists(Path.Combine(outDir, f)), $"missing output: {f}");
            Assert.Contains(Directory.GetFiles(outDir), p => Path.GetFileName(p).StartsWith("prism_run_"));
        }
        finally { Cleanup(outDir); }
    }

    [Fact]
    public void Merge_ProducesParquet()
    {
        var outDir = TempDir();
        // A ".parquet" -o is still accepted (it was the contract before the merge partitioned), but the
        // data lands in a directory of that name without the extension.
        var requested = Path.Combine(outDir, "merged.parquet");
        var actual = Path.Combine(outDir, "merged");
        try
        {
            var (code, output) = Invoke("merge", Input1, Input2, "-o", requested);
            Assert.Equal(0, code);
            Assert.False(File.Exists(requested));
            Assert.True(MergedDataset.Exists(actual), "merge produced no dataset");
            Assert.NotEmpty(MergedDataset.Open(actual).Partitions);
            Assert.Contains("rows", output);
        }
        finally { Cleanup(outDir); }
    }

    [Fact]
    public void Compare_ProducesReport()
    {
        var a = TempDir();
        var b = TempDir();
        var report = Path.Combine(b, "compare.html");
        try
        {
            Assert.Equal(0, Run(a));
            Assert.Equal(0, Run(b));
            var (code, _) = Invoke("compare", "-1", a, "-2", b, "-o", report, "-s", "all", "-n", "5");
            Assert.Equal(0, code);
            Assert.True(File.Exists(report));
            Assert.Contains("Rollup Comparison", File.ReadAllText(report));
        }
        finally { Cleanup(a); Cleanup(b); }
    }

    [Fact]
    public void Qc_RegeneratesReport()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var html = Path.Combine(outDir, "qc_report.html");
            File.Delete(html);
            Assert.Equal(0, Invoke("qc", "-d", outDir).Code);
            Assert.True(File.Exists(html));
        }
        finally { Cleanup(outDir); }
    }

    /// <summary>The YAML that made an earlier vsn run still regenerates its report; a misspelling does not.</summary>
    [Fact]
    public void Qc_AcceptsTheConfigOfAnEarlierVsnRun()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var yaml = Path.Combine(outDir, "old.yaml");
            File.WriteAllText(yaml, "global_normalization:\n  method: vsn\n");
            Assert.Equal(0, Invoke("qc", "-d", outDir, "-c", yaml).Code);
            File.WriteAllText(yaml, "global_normalization:\n  method: vns\n");
            Assert.NotEqual(0, Invoke("qc", "-d", outDir, "-c", yaml).Code);
        }
        finally { Cleanup(outDir); }
    }

    /// <summary>
    /// <c>prism publish --dry-run</c> says what it would do - and needs no network or sign-in to do it -
    /// and the real QC report a run writes is one Panorama would accept, both as a wiki body and,
    /// rewritten, as an uploaded file. That last part is checked against the report the pipeline
    /// actually generates rather than a hand-made one, because a new element or style in the report
    /// is exactly what would start failing a publish.
    /// </summary>
    [Fact]
    public void Publish_DryRun_SaysThePlan_AndTheRealReportPassesPanoramasRules()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            Assert.Equal(0, Invoke("qc", "-d", outDir).Code);

            var (code, output) = Invoke("publish", "-d", outDir, "--qc-wiki",
                "https://panoramaweb.org/MacCoss/maccoss/Some-Project/project-begin.view",
                "--beside-raw", "/MacCoss/maccoss/Some-Project/@files/RawFiles", "--dry-run");
            Assert.Equal(0, code);
            Assert.Contains("Publish the QC report as the wiki page PRISM-QC-", output, StringComparison.Ordinal);
            Assert.Contains("in /MacCoss/maccoss/Some-Project", output, StringComparison.Ordinal);
            Assert.Contains($"to /MacCoss/maccoss/Some-Project/@files/{new DirectoryInfo(outDir).Name}", output, StringComparison.Ordinal);
            Assert.Contains("(dry run: nothing was sent)", output, StringComparison.Ordinal);
            Assert.False(File.Exists(Path.Combine(outDir, "panorama.json"))); // a dry run remembers nothing

            var report = File.ReadAllText(Path.Combine(outDir, "qc_report.html"));
            // The peak-quality section's table and notes are in what is checked below, not skipped.
            Assert.Contains("Peak Quality by Acquisition Order", report, StringComparison.Ordinal);
            var wiki = SkylinePrism.Core.Panorama.WikiReport.FromReport(report, "qc");
            Assert.Empty(SkylinePrism.Core.Panorama.WikiReport.Refusals(wiki.BodyTemplate));
            Assert.NotEmpty(wiki.Images);
            Assert.True(SkylinePrism.Core.Panorama.WikiReport.RefusedAsFile(report)); // why the rewrite exists
            Assert.False(SkylinePrism.Core.Panorama.WikiReport.RefusedAsFile(
                SkylinePrism.Core.Panorama.WikiReport.ToPanoramaFile(report)));
        }
        finally { Cleanup(outDir); }
    }

    [Fact]
    public void Publish_WithNothingToPublish_IsRefused_WithWhatToPass()
    {
        var outDir = TempDir();
        try
        {
            File.WriteAllText(Path.Combine(outDir, "qc_report.html"), "<html></html>");
            var (code, output) = Invoke("publish", "-d", outDir);
            Assert.Equal(2, code);
            Assert.Contains("Nothing to publish", output, StringComparison.Ordinal);

            (code, output) = Invoke("publish", "-d", outDir, "--quant-wiki", "/P");
            Assert.Equal(2, code);
            Assert.Contains("no quant report", output, StringComparison.Ordinal);
        }
        finally { Cleanup(outDir); }
    }

    [Fact]
    public void ConfigTemplate_FullAndMinimal_WriteFiles()
    {
        var outDir = TempDir();
        try
        {
            var full = Path.Combine(outDir, "full.yaml");
            var min = Path.Combine(outDir, "min.yaml");
            Assert.Equal(0, Invoke("config-template", "-o", full).Code);
            Assert.Equal(0, Invoke("config-template", "--minimal", "-o", min).Code);
            Assert.Contains("transition_rollup", File.ReadAllText(full));
            // Minimal is a strict subset of the full template.
            Assert.True(new FileInfo(min).Length < new FileInfo(full).Length);
        }
        finally { Cleanup(outDir); }
    }

    [Fact]
    public void Version_PrintsVersion()
    {
        var (code, output) = Invoke("--version");
        Assert.Equal(0, code);
        Assert.Contains("prism", output);
    }

    [Theory]
    [InlineData(new[] { "bogus" }, 2)]                       // unknown command
    [InlineData(new[] { "run", "-o", "x" }, 2)]              // run without -i
    [InlineData(new[] { "merge", "-o", "x.parquet" }, 2)]    // merge without inputs
    [InlineData(new[] { "qc" }, 2)]                          // qc without -d
    [InlineData(new[] { "compare", "-1", "a" }, 2)]          // compare without -2
    public void InvalidInvocations_ReturnUsageCode(string[] args, int expected)
        => Assert.Equal(expected, Invoke(args).Code);

    [Fact]
    public void NoArgs_PrintsUsage()
    {
        var (code, output) = Invoke();
        Assert.Equal(0, code);
        Assert.Contains("Usage", output);
    }

    [Theory]
    [InlineData("run")]
    [InlineData("merge")]
    [InlineData("qc")]
    [InlineData("compare")]
    [InlineData("config-template")]
    public void CommandHelp_ReturnsZeroWithCommandUsage(string cmd)
    {
        var (code, output) = Invoke(cmd, "--help");
        Assert.Equal(0, code);
        Assert.Contains($"Usage: prism {cmd}", output);
    }

    /// <summary>
    /// An input edited in place is caught, even though not one setting moved.
    /// </summary>
    /// <remarks>
    /// This is the direction a config comparison cannot see at all, and it is the one that matters
    /// most: the YAML is identical, so comparing it says "nothing will change" while the merge and
    /// everything below it is about to be recomputed from different data. The merge is checked the
    /// way the pipeline checks it - against its own sidecar beside <c>merged_data</c>, which stamps
    /// each input's path, size and write time.
    /// </remarks>
    [Fact]
    public void Run_WarnsWhenAnInputChangedUnderUnchangedSettings()
    {
        var outDir = TempDir();
        var inputDir = TempDir();
        try
        {
            var a = Path.Combine(inputDir, "plate1.csv");
            var b = Path.Combine(inputDir, "plate2.csv");
            File.Copy(Input1, a);
            File.Copy(Input2, b);

            Assert.Equal(0, Invoke("run", "-i", a, b, "-o", outDir, "-c", Config).Code);

            // Same settings, same inputs: silent.
            var repeat = Invoke("run", "-i", a, b, "-o", outDir, "-c", Config);
            Assert.Equal(0, repeat.Code);
            Assert.DoesNotContain("already holds results", repeat.Output, StringComparison.Ordinal);

            // The same bytes, written again - which is what an export re-run looks like. Nothing in
            // the config has moved; only the file's stamp has.
            File.WriteAllBytes(a, File.ReadAllBytes(a));
            File.SetLastWriteTimeUtc(a, DateTime.UtcNow.AddSeconds(5));

            var changed = Invoke("run", "-i", a, b, "-o", outDir, "-c", Config);
            Assert.Equal(0, changed.Code);
            Assert.Contains("already holds results", changed.Output, StringComparison.Ordinal);

            // Named as what it is. Not one setting moved, so reporting this as "different settings"
            // would send the reader to a config diff that shows nothing at all.
            Assert.Contains("input files that have changed", changed.Output, StringComparison.Ordinal);
            Assert.DoesNotContain("different settings", changed.Output, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
            Cleanup(inputDir);
        }
    }

    /// <summary>
    /// `prism differential` end to end: run the pipeline, then ask a contrast of its output.
    /// </summary>
    /// <remarks>
    /// One pipeline run serves every assertion below - it is about a second on the mini fixture, but
    /// a contrast is microseconds, so paying for it once per fact would be most of the test time.
    /// </remarks>
    [Fact]
    public void Differential_TestsAContrastAgainstAFinishedRun()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));

            var csv = Path.Combine(outDir, "differential.csv");
            var (code, output) = Invoke(
                "differential", "-d", outDir, "--group-by", "sample_type", "-a", "qc", "-b", "experimental");

            Assert.Equal(0, code);
            Assert.True(File.Exists(csv), "the default results path is inside the output directory");

            // The status line names the method that produced the numbers - with a menu this size it
            // is the only thing that makes a saved console log interpretable. The default prior is
            // limma-trend, whose curve is fitted to the contrast's own residuals, so it has no source
            // to name - the mini fixture's QC and reference replicates do not enter it.
            Assert.Contains("moderated t (limma-trend prior), unpaired", output, StringComparison.Ordinal);
            Assert.Contains("sample_type = experimental vs qc", output, StringComparison.Ordinal);
            Assert.Contains("Benjamini-Hochberg", output, StringComparison.Ordinal);

            var lines = File.ReadAllLines(csv);

            // The header outlives the shell it was produced in, so it carries the contrast direction.
            Assert.StartsWith("# contrast: sample_type = experimental vs qc", lines[0], StringComparison.Ordinal);
            Assert.Contains("positive log2FC is higher in experimental", lines[0], StringComparison.Ordinal);
            Assert.StartsWith("# method:", lines[1], StringComparison.Ordinal);
            // The rule is recorded, and recorded as NOT having filtered the rows - every tested
            // feature is in the file, so a reader must not take the header as a description of
            // which rows survived.
            Assert.Contains(lines, l => l.StartsWith("# hit rule", StringComparison.Ordinal)
                                        && l.Contains("NOT filtered", StringComparison.Ordinal));

            // Found by its content rather than its index, so adding another comment line is not a
            // test failure - the index is what broke when the hit rule was added.
            var headerIndex = Array.FindIndex(lines, l => l.StartsWith("feature_id,", StringComparison.Ordinal));
            Assert.Equal(
                "feature_id,label,gene,protein,accession,log2fc,fc,ave_expr,statistic,"
                + "p_value,adj_p_value,mean_a,mean_b",
                lines[headerIndex]);

            var rows = lines.Skip(headerIndex + 1).Where(l => l.Length > 0).ToList();
            Assert.NotEmpty(rows);

            // Rows come out most significant first, and the p-values are real numbers in invariant
            // culture - a decimal comma would silently shift every column one to the right.
            var pValues = rows
                .Select(r => double.Parse(r.Split(',')[9], CultureInfo.InvariantCulture))
                .ToList();
            Assert.Equal(pValues.OrderBy(v => v), pValues);
            Assert.All(pValues, v => Assert.InRange(v, 0.0, 1.0));
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// Each arm is the UNION of its levels, so a level added to an arm can only grow it.
    /// </summary>
    [Fact]
    public void Differential_PoolsSeveralLevelsIntoOneArm()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));

            var (oneCode, one) = Invoke(
                "differential", "-d", outDir, "-g", "sample_type", "-a", "qc", "-b", "experimental",
                "-o", Path.Combine(outDir, "one.csv"));
            var (bothCode, both) = Invoke(
                "differential", "-d", outDir, "-g", "sample_type", "-a", "qc,reference",
                "-b", "experimental", "-o", Path.Combine(outDir, "both.csv"));

            Assert.Equal(0, oneCode);
            Assert.Equal(0, bothCode);
            Assert.Contains("= experimental vs qc", one, StringComparison.Ordinal);
            Assert.Contains("= experimental vs qc + reference", both, StringComparison.Ordinal);

            // Same arm B, larger arm A: the A count must rise and B must not move.
            var (aOne, bOne) = ArmCounts(one);
            var (aBoth, bBoth) = ArmCounts(both);
            Assert.True(aBoth > aOne, $"pooling should grow arm A ({aOne} -> {aBoth})");
            Assert.Equal(bOne, bBoth);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// The arm sizes the status line reports, as (A, B).
    /// </summary>
    /// <remarks>
    /// The line is "n = &lt;B label&gt; &lt;nB&gt; vs &lt;A label&gt; &lt;nA&gt;" - B first, matching
    /// the contrast line above it, with each count next to the arm it belongs to. It used to be a
    /// bare "n = nA vs nB" under a line reading "B vs A", which invited reading the first number as
    /// the arm named first.
    /// </remarks>
    private static (int A, int B) ArmCounts(string output)
    {
        // The labels can contain spaces ("qc + reference"), so they are matched lazily and the
        // pattern is anchored on the semicolon that ends the counts.
        var m = Regex.Match(output, @"n = .+? (\d+) vs .+? (\d+);");
        Assert.True(m.Success, $"the status line should report both arm sizes; got: {output}");
        // Group 1 is B (printed first), group 2 is A.
        return (int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture),
                int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture));
    }

    /// <summary>
    /// The refusals. Each one is a thing a user can type that would otherwise produce a plausible
    /// answer to a different question than the one asked.
    /// </summary>
    [Theory]
    // A level on both sides puts the same samples on both sides of the contrast.
    [InlineData("both arms", "-g", "sample_type", "-a", "qc,experimental", "-b", "experimental")]
    // A typo in a level name, named by the arm it emptied.
    [InlineData("Arm B matched no samples", "-g", "sample_type", "-a", "qc", "-b", "nosuchlevel")]
    // A column that is not in the metadata at all.
    [InlineData("No metadata column", "-g", "nosuchcolumn", "-a", "qc", "-b", "experimental")]
    // Paired without the column that says which samples are a pair.
    [InlineData("needs --subject", "-g", "sample_type", "-a", "qc", "-b", "experimental", "--design", "paired")]
    // ... and the reverse, which would otherwise report an unpaired result for a paired-looking command.
    [InlineData("--subject needs --design paired", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--subject", "batch")]
    // --pair-by is kept as an alias, so it must reach the same refusal rather than being ignored.
    [InlineData("--subject needs --design paired", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--pair-by", "batch")]
    // A trend needs its numeric column...
    [InlineData("needs --trend-over", "--design", "trend")]
    // ...and a within-subject trend needs a subject column as well.
    [InlineData("needs --subject", "--design", "trend-within-subject", "--trend-over", "batch")]
    // A trend column without a trend design would otherwise be silently ignored.
    [InlineData("--trend-over needs --design trend", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--trend-over", "batch")]
    // A covariate handed to a test with no design matrix to put it in.
    [InlineData("--adjust-for needs --test moderated", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--test", "welch", "--adjust-for", "batch")]
    // Adjusting for the contrast itself leaves nothing to test.
    [InlineData("is the term being tested", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--adjust-for", "sample_type")]
    // The same rule on a trend, where the tested term is the trend column rather than the group-by.
    // Unguarded this built [1, x, x] and died on a rank check naming neither flag.
    [InlineData("is the term being tested", "--design", "trend", "--trend-over", "batch",
        "--adjust-for", "batch")]
    // A test the design cannot run is refused rather than silently swapped for the moderated t.
    [InlineData("does not apply to --design trend", "--design", "trend", "--trend-over", "batch",
        "--test", "mann-whitney")]
    [InlineData("does not apply to --design paired", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--design", "paired", "--subject", "batch", "--test", "welch")]
    [InlineData("Unknown --test", "-g", "sample_type", "-a", "qc", "-b", "experimental", "--test", "ttest")]
    [InlineData("Unknown --correction", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--correction", "fdr")]
    [InlineData("--level must be", "-g", "sample_type", "-a", "qc", "-b", "experimental", "--level", "gene")]
    // Report-only flags without --report would read as if the command wrote a section it never did.
    [InlineData("--markers needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--markers", "EV markers (core)")]
    [InlineData("--markers-group-by needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--markers-group-by", "batch")]
    [InlineData("--no-enrichment needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--no-enrichment")]
    [InlineData("--enrichment-direction needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--enrichment-direction", "pooled")]
    [InlineData("--organism needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--organism", "mmusculus")]
    [InlineData("--detection needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--detection")]
    [InlineData("--enrichment-orthologs needs --report", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--enrichment-orthologs", "hsapiens")]
    // A detection test on a design with no two groups to compare would read as if the report held one.
    [InlineData("--detection compares two groups", "--design", "trend", "--trend-over", "batch",
        "--report", "--detection")]
    [InlineData("--detection compares two groups", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--trend-over", "batch", "--report", "--detection")]
    // Bad values are refused before differential.csv is written, not when the report is.
    [InlineData("--enrichment-direction must be separate or pooled", "-g", "sample_type", "-a", "qc",
        "-b", "experimental", "--report", "--enrichment-direction", "up")]
    [InlineData("--organism wants a g:Profiler organism id", "-g", "sample_type", "-a", "qc",
        "-b", "experimental", "--report", "--organism", "Mus musculus")]
    // A bare --organism reaches the parser as "true", which would pass the shape check.
    [InlineData("--organism needs a g:Profiler organism id", "-g", "sample_type", "-a", "qc",
        "-b", "experimental", "--report", "--organism")]
    [InlineData("--enrichment-orthologs wants a g:Profiler organism id", "-g", "sample_type", "-a", "qc",
        "-b", "experimental", "--report", "--enrichment-orthologs", "Homo sapiens")]
    [InlineData("--enrichment-orthologs needs a g:Profiler organism id, such as hsapiens", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--report", "--enrichment-orthologs")]
    // A mistyped panel is refused before anything is written, not after differential.csv exists.
    [InlineData("No marker panel 'nosuchpanel'", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--report", "--markers", "nosuchpanel")]
    [InlineData("to group the marker panels by", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--report", "--markers-group-by", "nosuchcolumn")]
    // A trend has no contrast column for the panels to fall back to.
    [InlineData("needs --markers-group-by", "--design", "trend", "--trend-over", "batch",
        "--report", "--markers", "EV markers (core)")]
    // An interaction needs its axis, fits the moderated t only, and tests both its group and its axis.
    [InlineData("An interaction design needs --trend-over", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental")]
    [InlineData("does not apply to --design interaction", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--trend-over", "batch", "--test", "welch")]
    [InlineData("is the term being tested", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--trend-over", "batch", "--adjust-for", "batch")]
    [InlineData("is the term being tested", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--trend-over", "batch", "--adjust-for", "sample_type")]
    [InlineData("--restrict-to needs --design trend", "--design", "interaction", "-g", "sample_type",
        "-a", "qc", "-b", "experimental", "--trend-over", "batch", "--restrict-to", "batch=1")]
    // A fractional minimum used to be truncated to an integer with nothing said.
    [InlineData("--min-per-group must be a whole number", "-g", "sample_type", "-a", "qc", "-b", "experimental",
        "--min-per-group", "2.7")]
    public void Differential_RefusesAndSaysWhy(string expected, params string[] args)
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));

            var (code, output) = Invoke(new[] { "differential", "-d", outDir }.Concat(args).ToArray());

            Assert.NotEqual(0, code);
            Assert.Contains(expected, output, StringComparison.Ordinal);
            Assert.False(File.Exists(Path.Combine(outDir, "differential.csv")),
                "a refused contrast must not leave a results file behind");
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// <c>--report</c> writes the quant report the pane's button writes, from the same contrast - and its
    /// differential.csv is the very file the command just wrote, byte for byte, wherever -o put it.
    /// </summary>
    [Fact]
    public void Differential_Report_WritesTheQuantReport_WithTheSameDifferentialCsv()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var custom = Path.Combine(outDir, "elsewhere", "my_contrast.csv");

            var (code, output) = Invoke("differential", "-d", outDir, "-g", "sample_type", "-a", "qc",
                "-b", "experimental", "-o", custom, "--report", "--no-enrichment", "--detection",
                "--markers", "EV markers (core)");

            Assert.Equal(0, code);
            var quant = Path.Combine(outDir, "quant");
            Assert.True(File.Exists(Path.Combine(quant, "quant_report.html")));
            Assert.Contains("Quant report written to:", output, StringComparison.Ordinal);
            Assert.Contains("Enrichment skipped: not requested.", output, StringComparison.Ordinal);

            // One writer, one file: the report's copy IS the command's results table.
            Assert.Equal(File.ReadAllBytes(custom), File.ReadAllBytes(Path.Combine(quant, "differential.csv")));

            // Detection ran from the run's own merged_data, and names its test.
            var detection = File.ReadAllLines(Path.Combine(quant, "detection.csv"));
            Assert.StartsWith("# test: Fisher exact", detection[0], StringComparison.Ordinal);

            // The recorded parameters are this command's own flag values.
            var yaml = File.ReadAllText(Path.Combine(quant, "quant_parameters.yaml"));
            Assert.Contains("design: unpaired", yaml, StringComparison.Ordinal);
            Assert.Contains("test: moderated", yaml, StringComparison.Ordinal);
            Assert.Contains("correction: bh", yaml, StringComparison.Ordinal);

            var html = File.ReadAllText(Path.Combine(quant, "quant_report.html"));
            Assert.Contains("EV markers (core)", html, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// <c>--additional-metadata</c> joins an external table the way the tool's Additional metadata
    /// input does, so a contrast on a joined column - the usual disease-vs-control case - runs
    /// headless, and the report records which file it needed.
    /// </summary>
    [Fact]
    public void Differential_AdditionalMetadata_ContrastsOnAJoinedColumn_AndTheReportRecordsTheFile()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var names = DifferentialDataset.Load(outDir, FeatureLevel.Protein).MetadataValues("sample");
            var clinical = Path.Combine(outDir, "clinical.csv");
            File.WriteAllLines(clinical, new[] { "PatientName,Diagnosis" }
                .Concat(names.Select((n, i) => $"{n},{(i % 2 == 0 ? "AD" : "Control")}")));

            var (code, output) = Invoke("differential", "-d", outDir, "--additional-metadata", clinical,
                "-g", "Diagnosis", "-a", "Control", "-b", "AD", "--report", "--no-enrichment");

            Assert.Equal(0, code);
            // Named per file, since --additional-metadata is repeatable.
            Assert.Contains("Additional metadata: joined clinical.csv on 'PatientName'", output, StringComparison.Ordinal);
            Assert.DoesNotContain("deprecated", output, StringComparison.Ordinal);
            Assert.StartsWith("# contrast: Diagnosis = AD vs Control",
                File.ReadLines(Path.Combine(outDir, "differential.csv")).First(), StringComparison.Ordinal);
            var yaml = File.ReadAllText(Path.Combine(outDir, "quant", "quant_parameters.yaml"));
            Assert.Contains("additional_metadata_csv:", yaml, StringComparison.Ordinal);
            Assert.Contains("clinical.csv", yaml, StringComparison.Ordinal);
            Assert.Contains("--additional-metadata", yaml, StringComparison.Ordinal); // the recorded command
            var json = File.ReadAllText(Path.Combine(outDir, "quant", "quant_parameters.json"));
            Assert.Contains("\"additional_metadata_csvs\"", json, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// <c>--clinical</c>, the flag's name up to dotnet-v26.30.0, is what every earlier quant report
    /// recorded as its command - so it still joins, says it is deprecated, and adds to rather than
    /// replaces any file given under the new name.
    /// </summary>
    [Fact]
    public void Differential_DeprecatedClinicalFlag_StillJoins_AndCombinesWithTheNewName()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var names = DifferentialDataset.Load(outDir, FeatureLevel.Protein).MetadataValues("sample");
            var dx = WriteLines(outDir, "dx.csv", "PatientName,Diagnosis",
                names.Select((n, i) => $"{n},{(i % 2 == 0 ? "AD" : "Control")}"));
            var age = WriteLines(outDir, "age.csv", "PatientName,Age",
                names.Select((n, i) => $"{n},{60 + i}"));

            var (code, output) = Invoke("differential", "-d", outDir,
                "--additional-metadata", dx, "--clinical", age,
                "-g", "Diagnosis", "-a", "Control", "-b", "AD", "--adjust-for", "Age");

            Assert.Equal(0, code);
            Assert.Contains("--clinical is deprecated", output, StringComparison.Ordinal);
            Assert.Contains("joined dx.csv", output, StringComparison.Ordinal);
            Assert.Contains("joined age.csv", output, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// GUI-to-CLI parity, end to end. A report is built the way the pane's Quant report button builds
    /// it - a <see cref="QuantRequest"/> straight into <see cref="QuantAnalysis"/> - and then the
    /// command that report records is run through the real CLI. Every file the two write must be
    /// byte-identical (the HTML apart from its generated-at time), so a report clicked and the command
    /// it names cannot drift apart without this failing.
    /// </summary>
    /// <remarks>
    /// <para>The one part of the pane this cannot execute is reading its WPF controls into the options;
    /// that mapping is DiffOptions / DiffRule / TryGetGroups, which build the same objects this test
    /// does - including the pane's quirks, which is what the scenarios are for:</para>
    /// <list type="bullet">
    /// <item><c>adjusted</c>: a clinical covariate under the moderated t (Firth GLM detection).</item>
    /// <item><c>paired</c>: a subject column, Holm correction (McNemar detection).</item>
    /// <item><c>welch-stale-covariate</c>: the pane greys Adjust-for out under Welch but keeps the tick,
    /// so the request still carries it. The report must run - and record - the unadjusted analysis,
    /// since the CLI refuses --adjust-for without the moderated t.</item>
    /// <item><c>two-clinical</c>: a second clinical CSV attached on top of the first; the recorded
    /// command must carry both.</item>
    /// <item><c>default-prior</c>: no prior named. On this fixture's three proteins the protein-level
    /// default cannot fit peptide count and runs limma-trend instead, so the command must record
    /// limma-trend - naming the default's first choice would refuse on replay.</item>
    /// </list>
    /// <para>Enrichment is off on both sides: g:Profiler answers from its current database, so its
    /// output is not something a byte comparison could hold still.</para>
    /// </remarks>
    [Theory]
    [InlineData("adjusted")]
    [InlineData("paired")]
    [InlineData("welch-stale-covariate")]
    [InlineData("two-clinical")]
    [InlineData("default-prior")]
    public void Differential_Report_FromTheButtonsRequest_IsReproducedByItsRecordedCommand(string scenario)
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var paired = scenario == "paired";

            // Clinical tables carrying the diagnosis, a numeric covariate and a subject key - in one file,
            // or split across two for the two-clinical scenario.
            var names = DifferentialDataset.Load(outDir, FeatureLevel.Protein).MetadataValues("sample");
            string Diagnosis(int i) => i % 2 == 0 ? "AD" : "Control";
            var files = new List<string>();
            if (scenario == "two-clinical")
            {
                files.Add(WriteLines(outDir, "clinical_dx.csv", "PatientName,Diagnosis,Subject",
                    names.Select((n, i) => $"{n},{Diagnosis(i)},S{i / 2}")));
                files.Add(WriteLines(outDir, "clinical_age.csv", "PatientName,Age",
                    names.Select((n, i) => $"{n},{30 + i % 40}")));
            }
            else
            {
                files.Add(WriteLines(outDir, "clinical.csv", "PatientName,Diagnosis,Age,Subject",
                    names.Select((n, i) => $"{n},{Diagnosis(i)},{30 + i % 40},S{i / 2}")));
            }

            // --- the button's path ---
            var ds = DifferentialDataset.Load(outDir, FeatureLevel.Protein);
            foreach (var f in files)
                ds.AttachClinical(f);
            var arms = ContrastArms.Resolve(ds.MetadataValues("Diagnosis"), new[] { "Control" }, new[] { "AD" });
            Assert.True(arms.Ok);
            var age = new[] { Covariate.FromMetadata("Age", ds.MetadataValues("Age")) };
            var byDefault = scenario == "default-prior";
            var options = new DifferentialOptions
            {
                Design = paired ? DifferentialDesign.Paired : DifferentialDesign.Unpaired,
                Test = scenario == "welch-stale-covariate" ? DifferentialTest.WelchT : DifferentialTest.ModeratedT,
                Prior = byDefault ? null : VariancePrior.IntensityTrend,
                Correction = paired ? MultipleTesting.Holm : MultipleTesting.BenjaminiHochberg,
                SubjectLabels = paired ? ds.MetadataValues("Subject") : null,
                Covariates = paired ? null : age,
                PeptideCounts = ds.PeptideCounts,
                PriorGroupColumns = byDefault ? null : ControlSampleTypes.PriorGroups(ds.MetadataValues("sample_type")),
                MinPerGroup = 2,
            };
            var panel = SkylinePrism.Core.Qc.ProteinListSet.Load().WithBuiltIns()
                .First(l => l.Name == SkylinePrism.Core.Qc.ProteinList.EvMarkersName);
            var request = new QuantRequest
            {
                OutputDir = outDir,
                Dataset = ds,
                Options = options,
                // Non-default on purpose, so the command has to carry every part of the rule.
                Rule = new SignificanceRule { PThreshold = 0.1, UseAdjusted = false, Log2FcThreshold = 0.5 },
                SubjectColumn = paired ? "Subject" : null,
                GroupBy = "Diagnosis",
                GroupA = arms.A,
                GroupB = arms.B,
                ALevels = new[] { "Control" },
                BLevels = new[] { "AD" },
                MarkerPanels = new[] { panel },
                MarkerGroupBy = "sample_type",
                RunDetection = true,
            };
            var guiReport = QuantAnalysis.Run(request);
            var guiDir = Path.Combine(outDir, "quant_gui");
            Directory.Move(Path.Combine(outDir, "quant"), guiDir);

            // --- exactly the command that report recorded, through the real CLI ---
            Assert.NotNull(guiReport.CommandArguments);
            var recorded = guiReport.CommandArguments!.ToArray();
            if (scenario == "welch-stale-covariate")
            {
                Assert.DoesNotContain("--adjust-for", recorded);
                Assert.Contains(guiReport.Notes, n => n.StartsWith("Not adjusted for Age", StringComparison.Ordinal));
            }
            if (scenario == "two-clinical")
                Assert.Equal(2, recorded.Count(a => a == "--additional-metadata"));
            if (byDefault)
            {
                Assert.Equal("limma-trend", guiReport.Differential.VariancePrior);
                Assert.Contains(guiReport.Differential.Messages,
                    m => m.Contains("so the default used limma-trend", StringComparison.Ordinal));
                Assert.Equal("limma-trend", recorded[Array.IndexOf(recorded, "--prior") + 1]);
            }

            var (code, output) = Invoke(recorded);
            Assert.True(code == 0, output);
            var cliDir = Path.Combine(outDir, "quant");

            var guiFiles = Directory.GetFiles(guiDir).Select(Path.GetFileName).OrderBy(f => f).ToList();
            var cliFiles = Directory.GetFiles(cliDir).Select(Path.GetFileName).OrderBy(f => f).ToList();
            Assert.Equal(guiFiles, cliFiles);
            Assert.Contains("detection.csv", guiFiles);

            static string Untimed(string html) =>
                Regex.Replace(html, @"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "<time>");
            // The one difference allowed: the button's report says why its default ran limma-trend,
            // and the replay, which names limma-trend, has nothing to explain. Nothing else may differ.
            string WithoutFallbackNote(string html)
            {
                if (!byDefault)
                    return html;
                var note = "<li>" + guiReport.Differential.Messages.Single(m =>
                    m.Contains("so the default used limma-trend", StringComparison.Ordinal)) + "</li>";
                Assert.Contains(note, html, StringComparison.Ordinal);
                return html.Replace(note, string.Empty, StringComparison.Ordinal)
                    .Replace("<div class=\"notes\"><strong>Notes</strong><ul></ul></div>", string.Empty,
                        StringComparison.Ordinal);
            }

            foreach (var file in guiFiles)
            {
                var gui = Path.Combine(guiDir, file!);
                var cli = Path.Combine(cliDir, file!);
                if (file!.EndsWith(".html", StringComparison.Ordinal))
                    Assert.True(Untimed(WithoutFallbackNote(File.ReadAllText(gui))) == Untimed(File.ReadAllText(cli)),
                        $"{file} differs between the button's report and its recorded command's");
                // quant_parameters.json / .yaml stamp analyzed_at to the minute, like the report's
                // header. Byte-comparing them failed whenever the button's run and the replay fell on
                // either side of a minute boundary (it did on main at b67e968 and on PR 178).
                else if (file.EndsWith(".json", StringComparison.Ordinal)
                    || file.EndsWith(".yaml", StringComparison.Ordinal))
                    Assert.True(Untimed(File.ReadAllText(gui)) == Untimed(File.ReadAllText(cli)),
                        $"{file} differs between the button's report and its recorded command's");
                else
                    Assert.True(File.ReadAllBytes(gui).AsSpan().SequenceEqual(File.ReadAllBytes(cli)),
                        $"{file} differs between the button's report and its recorded command's");
            }

            // And the detection that ran is the one the (effective) design calls for.
            var expectedTest = scenario switch
            {
                "paired" => "# test: McNemar",
                "welch-stale-covariate" => "# test: Fisher",
                _ => "# test: Firth",
            };
            Assert.StartsWith(expectedTest, File.ReadLines(Path.Combine(cliDir, "detection.csv")).First(),
                StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    private static string WriteLines(string dir, string name, string header, IEnumerable<string> rows)
    {
        var path = Path.Combine(dir, name);
        File.WriteAllLines(path, new[] { header }.Concat(rows));
        return path;
    }

    /// <summary>
    /// A level the command line cannot carry - here one containing a comma, which <c>-a</c>/<c>-b</c>
    /// split on - gets NO command rather than a wrong one: the report says why, and nothing is recorded
    /// that would regenerate a different contrast.
    /// </summary>
    [Fact]
    public void Differential_Report_WithALevelNoCommandCanCarry_SaysSoInsteadOfRecordingOne()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var names = DifferentialDataset.Load(outDir, FeatureLevel.Protein).MetadataValues("sample");
            var clinical = WriteLines(outDir, "clinical.csv", "PatientName,Diagnosis",
                names.Select((n, i) => $"{n},{(i % 2 == 0 ? "\"AD, early\"" : "Control")}"));

            var ds = DifferentialDataset.Load(outDir, FeatureLevel.Protein);
            ds.AttachClinical(clinical);
            var arms = ContrastArms.Resolve(ds.MetadataValues("Diagnosis"), new[] { "Control" }, new[] { "AD, early" });
            Assert.True(arms.Ok);

            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = outDir,
                Dataset = ds,
                Options = new DifferentialOptions { Prior = VariancePrior.Global },
                Rule = SignificanceRule.Default,
                GroupBy = "Diagnosis",
                GroupA = arms.A,
                GroupB = arms.B,
                ALevels = new[] { "Control" },
                BLevels = new[] { "AD, early" },
            });

            Assert.Null(r.CommandArguments);
            Assert.Contains(r.Notes, n => n.StartsWith("No command-line equivalent", StringComparison.Ordinal)
                                          && n.Contains("contains a comma", StringComparison.Ordinal));
            var yaml = File.ReadAllText(Path.Combine(outDir, "quant", "quant_parameters.yaml"));
            Assert.Contains("command_unavailable:", yaml, StringComparison.Ordinal);
            Assert.DoesNotContain("command: |-", yaml, StringComparison.Ordinal);
            Assert.Contains("No command line can regenerate this report",
                File.ReadAllText(r.HtmlPath), StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    [Fact]
    public void Differential_Clinical_ThatMatchesNothing_IsRefusedBeforeAnythingIsWritten()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var clinical = Path.Combine(outDir, "unrelated.csv");
            File.WriteAllText(clinical, "Id,Diagnosis\nZZZ-1,AD\nZZZ-2,Control\n");

            var (code, output) = Invoke("differential", "-d", outDir, "--additional-metadata", clinical,
                "-g", "Diagnosis", "-a", "Control", "-b", "AD");

            Assert.NotEqual(0, code);
            Assert.Contains("--additional-metadata unrelated.csv: no column identifies the samples", output,
                StringComparison.Ordinal);
            Assert.False(File.Exists(Path.Combine(outDir, "differential.csv")));
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// Every word quant_parameters.yaml can record is one this command accepts, so a saved report's
    /// parameters always read as a runnable command. The table itself is pinned in DifferentialTokensTests.
    /// </summary>
    [Fact]
    public void Differential_AcceptsEveryRecordedToken()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            // A subject key and a numeric column, so the paired and trend designs have what they need.
            var names = DifferentialDataset.Load(outDir, FeatureLevel.Protein).MetadataValues("sample");
            var clinical = WriteLines(outDir, "clinical.csv", "PatientName,Diagnosis,Week,Subject",
                names.Select((n, i) => $"{n},{(i % 2 == 0 ? "AD" : "Control")},{i % 4},S{i / 2}"));
            string[] With(string[] contrast, params string[] extra) =>
                new[] { "differential", "-d", outDir, "--additional-metadata", clinical }.Concat(contrast).Concat(extra).ToArray();
            var twoArm = new[] { "-g", "Diagnosis", "-a", "Control", "-b", "AD" };
            void Accepted(string[] args)
            {
                var (code, output) = Invoke(args);
                Assert.True(code == 0, $"refused: {string.Join(" ", args)}\n{output}");
            }

            foreach (var c in Enum.GetValues<MultipleTesting>())
                Accepted(With(twoArm, "--correction", DifferentialTokens.Correction(c)));
            foreach (var p in Enum.GetValues<VariancePrior>())
            {
                var args = With(twoArm, "--prior", DifferentialTokens.Prior(p));
                if (!DifferentialTokens.UsesPeptideCounts(p))
                {
                    Accepted(args);
                    continue;
                }

                // The count priors need more proteins than this 3-protein fixture has, and refuse rather
                // than substitute another prior. What this test owns is that the WORD is understood.
                var (code, output) = Invoke(args);
                Assert.DoesNotContain("Unknown --prior", output);
                Assert.True(code == 0 || output.Contains("oo few", StringComparison.Ordinal),
                    $"refused for another reason: {string.Join(" ", args)}\n{output}");
            }
            foreach (var l in Enum.GetValues<FeatureLevel>())
                Accepted(With(twoArm, "--level", DifferentialTokens.Level(l)));

            // Every design, each with the tests it runs - between them, every test word.
            foreach (var t in new[] { DifferentialTest.ModeratedT, DifferentialTest.WelchT,
                         DifferentialTest.StudentT, DifferentialTest.MannWhitney })
                Accepted(With(twoArm, "--design", DifferentialTokens.Design(DifferentialDesign.Unpaired),
                    "--test", DifferentialTokens.Test(t)));
            foreach (var t in new[] { DifferentialTest.ModeratedT, DifferentialTest.PairedT, DifferentialTest.Wilcoxon })
                Accepted(With(twoArm, "--design", DifferentialTokens.Design(DifferentialDesign.Paired),
                    "--subject", "Subject", "--test", DifferentialTokens.Test(t)));
            Accepted(With(twoArm, "--design", DifferentialTokens.Design(DifferentialDesign.BlockedBySubject),
                "--subject", "Subject"));
            Accepted(With(Array.Empty<string>(), "--design", DifferentialTokens.Design(DifferentialDesign.LinearTrend),
                "--trend-over", "Week"));
            // Each covariate type word, as QuantCommand records it for every covariate.
            foreach (var k in Enum.GetValues<CovariateKind>())
                Accepted(With(twoArm, "--adjust-for", "Week", "--covariate-type", "Week=" + CovariateTyping.Token(k)));
            // A type for a column that is not adjusted for, or a word that is not a type, is refused.
            Assert.NotEqual(0, Invoke(With(twoArm, "--adjust-for", "Week", "--covariate-type", "Subject=numeric")).Item1);
            Assert.NotEqual(0, Invoke(With(twoArm, "--adjust-for", "Week", "--covariate-type", "Week=ordinal")).Item1);
            Accepted(With(Array.Empty<string>(), "--design",
                DifferentialTokens.Design(DifferentialDesign.LinearTrendWithinSubject),
                "--trend-over", "Week", "--subject", "Subject"));
            Accepted(With(twoArm, "--design", DifferentialTokens.Design(DifferentialDesign.Interaction),
                "--trend-over", "Week"));

            // Every enum value was exercised above.
            Assert.Equal(6, Enum.GetValues<DifferentialTest>().Length);
            Assert.Equal(6, Enum.GetValues<DifferentialDesign>().Length);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// A text timepoint offering two readings: the bare column name is refused with both named, and
    /// adjusting for the column a reading comes from is refused as the tested term.
    /// </summary>
    [Fact]
    public void Differential_ATextTimepoint_IsNotGuessed_AndItsColumnIsTheTestedTerm()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var metaPath = Path.Combine(outDir, "sample_metadata.csv");
            var meta = File.ReadAllLines(metaPath);
            File.WriteAllLines(metaPath, meta.Select((line, i) =>
                i == 0 ? line + ",visit" : line.Length == 0 ? line : $"{line},V{(i - 1) % 4}_Week {2 * ((i - 1) % 4)}"));

            var (bare, bareOut) = Invoke("differential", "-d", outDir, "--design", "trend", "--trend-over", "visit");
            Assert.NotEqual(0, bare);
            Assert.Contains("'visit' can be read as more than one axis: 'visit (", bareOut, StringComparison.Ordinal);

            // "visit (Week)" names a READING; the column is still visit, whose categories encode the
            // very timepoints tested. Compared with the label, this used to get through.
            var (adjusted, adjustedOut) = Invoke("differential", "-d", outDir, "--design", "trend",
                "--trend-over", "visit (Week)", "--test", "moderated", "--adjust-for", "visit");
            Assert.NotEqual(0, adjusted);
            Assert.Contains("'visit' is the term being tested", adjustedOut, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// A trend report: no arms, so no detection and no raw-value table - both said on the console -
    /// and the panels grouped by the column named for them.
    /// </summary>
    [Fact]
    public void Differential_Report_OnATrend_SaysWhatItLeftOut()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));

            // Give the run a numeric column to fit against: append one to its sample metadata.
            var metaPath = Path.Combine(outDir, "sample_metadata.csv");
            var meta = File.ReadAllLines(metaPath);
            File.WriteAllLines(metaPath, meta.Select((line, i) =>
                i == 0 ? line + ",week" : line.Length == 0 ? line : $"{line},{(i - 1) % 4}"));

            var (code, output) = Invoke("differential", "-d", outDir, "--design", "trend",
                "--trend-over", "week", "--report", "--no-enrichment",
                "--markers", "EV markers (core)", "--markers-group-by", "sample_type");

            Assert.Equal(0, code);
            Assert.Contains("Detection skipped: it compares two groups", output, StringComparison.Ordinal);
            Assert.Contains("No differential_values.csv", output, StringComparison.Ordinal);
            var quant = Path.Combine(outDir, "quant");
            Assert.False(File.Exists(Path.Combine(quant, "differential_values.csv")));
            Assert.StartsWith("# trend: week from 0 to 3",
                File.ReadLines(Path.Combine(quant, "differential.csv")).First(), StringComparison.Ordinal);
            Assert.Contains("trend_over: week",
                File.ReadAllText(Path.Combine(quant, "quant_parameters.yaml")), StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// <c>--design interaction</c> end to end: the results header states the span and the sign, the
    /// report says detection does not apply, and the command the report records - run again through the
    /// real CLI - writes the same files.
    /// </summary>
    [Fact]
    public void Differential_Interaction_ReportsTheSlopeDifference_AndItsRecordedCommandReproducesIt()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            var metaPath = Path.Combine(outDir, "sample_metadata.csv");
            var meta = File.ReadAllLines(metaPath);
            File.WriteAllLines(metaPath, meta.Select((line, i) =>
                i == 0 ? line + ",week,subject" : line.Length == 0 ? line : $"{line},{(i - 1) % 4},S{(i - 1) / 4}"));

            var (code, output) = Invoke("differential", "-d", outDir, "--design", "interaction",
                "-g", "sample_type", "-a", "qc", "-b", "experimental", "--trend-over", "week",
                "--subject", "subject", "--prior", "global", "--report", "--no-enrichment");

            Assert.True(code == 0, output);
            Assert.Contains("group by trend interaction over week, blocked by subject", output, StringComparison.Ordinal);
            Assert.Contains("positive = experimental rises faster than qc along week", output, StringComparison.Ordinal);
            Assert.Contains("Detection skipped: it does not apply to the interaction design", output, StringComparison.Ordinal);
            Assert.StartsWith("# interaction: sample_type = experimental vs qc along week from 0 to 3 (span 3)",
                File.ReadLines(Path.Combine(outDir, "differential.csv")).First(), StringComparison.Ordinal);

            var quant = Path.Combine(outDir, "quant");
            var recorded = File.ReadAllText(Path.Combine(quant, "quant_parameters.yaml")).Replace("\r\n", "\n")
                .Split('\n').SkipWhile(l => l != "command: |-").Skip(1).First().Trim();
            Assert.Contains("--design interaction --trend-over week --group-by sample_type -a qc -b experimental "
                + "--subject subject", recorded, StringComparison.Ordinal);
            var first = Path.Combine(outDir, "quant_first");
            Directory.Move(quant, first);

            // The recorded line, split the way a shell splits it: on spaces outside double quotes.
            var replay = Regex.Matches(recorded, @"""([^""]*)""|(\S+)")
                .Select(m => m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value).Skip(1).ToArray();
            (code, output) = Invoke(replay);
            Assert.True(code == 0, output);
            foreach (var file in Directory.GetFiles(first).Select(Path.GetFileName))
            {
                var a = File.ReadAllText(Path.Combine(first, file!));
                var b = File.ReadAllText(Path.Combine(quant, file!));
                if (file!.EndsWith(".html", StringComparison.Ordinal))
                    (a, b) = (Regex.Replace(a, @"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "<time>"),
                        Regex.Replace(b, @"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "<time>"));
                Assert.True(a == b, $"{file} differs between the run and its recorded command's");
            }
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// The default prior is chosen by level: at protein level, limma-trend with peptide count - but this
    /// fixture has three proteins, too few to fit both covariates, so the default uses limma-trend and
    /// says so rather than refusing or substituting in silence. The deprecated intensity trend is still
    /// there to reproduce earlier results: with <c>--prior intensity-trend</c> it takes its shape from
    /// the control replicates by default, says so, and says it is deprecated - and --prior-from-groups
    /// takes the shape from the contrast groups instead.
    /// </summary>
    /// <remarks>
    /// The source sets the trend's shape and its level is fitted to the residuals either way, so the
    /// two give different numbers and must be distinguishable from the output alone. A source flag
    /// beside a prior with no shape source is accepted - a command recorded before limma-trend became
    /// the default can carry one - but noted, not silently ignored.
    /// </remarks>
    [Fact]
    public void Differential_DefaultIsChosenByLevel_AndTheIntensityTrendStillNamesItsSource()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));
            string[] Args(params string[] extra) => new[]
            {
                "differential", "-d", outDir, "-g", "sample_type", "-a", "qc", "-b", "experimental",
                "-o", Path.Combine(outDir, "d.csv"),
            }.Concat(extra).ToArray();

            var byDefault = Invoke(Args()).Output;
            Assert.Contains("moderated t (limma-trend prior)", byDefault, StringComparison.Ordinal);
            Assert.Contains("too few to fit the default limma-trend-intensity-n-peptides prior", byDefault,
                StringComparison.Ordinal);
            Assert.DoesNotContain("deprecated", byDefault, StringComparison.Ordinal);
            // Named, the same prior refuses the three proteins rather than run something else.
            var named = Invoke(Args("--prior", "limma-trend-intensity-n-peptides"));
            Assert.NotEqual(0, named.Item1);
            Assert.Contains("too few to fit a prior on intensity and peptide count", named.Output,
                StringComparison.Ordinal);
            // At peptide level there are no peptide counts: the default is limma-trend, with no note.
            var peptides = Invoke(Args("--level", "peptide")).Output;
            Assert.Contains("moderated t (limma-trend prior)", peptides, StringComparison.Ordinal);
            Assert.DoesNotContain("too few", peptides, StringComparison.Ordinal);
            Assert.NotEqual(0, Invoke(Args("--level", "peptide", "--prior", "limma-trend-intensity-n-peptides")).Item1);

            var stale = Invoke(Args("--prior-from-groups")).Output;
            Assert.Contains("--prior-from-groups applies only to --prior intensity-trend", stale, StringComparison.Ordinal);
            Assert.Contains("moderated t (limma-trend prior)", stale, StringComparison.Ordinal);

            var byGroups = Invoke(Args("--prior", "intensity-trend", "--prior-from-groups")).Output;
            var byControls = Invoke(Args("--prior", "intensity-trend")).Output;
            var header = File.ReadLines(Path.Combine(outDir, "d.csv")).TakeWhile(l => l.StartsWith('#')).ToList();
            var explicitControls = Invoke(Args("--prior", "intensity-trend", "--prior-from-controls")).Output;

            Assert.Contains("intensity-trend prior from controls", byControls, StringComparison.Ordinal);
            Assert.Contains("intensity-trend prior from controls", explicitControls, StringComparison.Ordinal);
            Assert.Contains("intensity-trend prior from design groups", byGroups, StringComparison.Ordinal);
            Assert.Contains("intensity-trend prior is deprecated", byControls, StringComparison.Ordinal);

            // How far the trend was scaled is part of the answer: printed, and kept in the file.
            Assert.Contains("prior: intensity trend from the controls, scaled x", byControls, StringComparison.Ordinal);
            Assert.Contains("prior: intensity trend from the design groups, scaled x", byGroups, StringComparison.Ordinal);
            Assert.Contains(header, l => l.StartsWith("# prior: intensity trend from the controls, scaled x", StringComparison.Ordinal));

            // Asking for both at once is a contradiction, not a precedence puzzle.
            var both = Invoke(Args("--prior-from-controls", "--prior-from-groups"));
            Assert.NotEqual(0, both.Code);
            Assert.Contains("opposite things", both.Output, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    [Fact]
    public void Differential_WithoutTheRequiredFlags_PrintsUsage()
    {
        var (code, output) = Invoke("differential", "-d", "nowhere");

        Assert.Equal(2, code);
        Assert.Contains("Usage: prism differential", output, StringComparison.Ordinal);
    }

    [Fact]
    public void Differential_IsListedAndDocumented()
    {
        var usage = Invoke("--help").Output;
        Assert.Contains("differential", usage, StringComparison.Ordinal);

        var help = Invoke("differential", "--help").Output;
        Assert.Contains("--group-by", help, StringComparison.Ordinal);
        Assert.Contains("--prior-from-controls", help, StringComparison.Ordinal);
        Assert.Contains("--correction", help, StringComparison.Ordinal);
    }

    /// <summary>
    /// Running onto a directory that already holds results says so - and only when the results would
    /// actually differ, which is what keeps the warning worth reading.
    /// </summary>
    /// <remarks>
    /// The decision itself is covered by <c>ExistingResultsTests</c>; this drives the real command
    /// three times so the wiring is proven end to end rather than by inspection. A run is about a
    /// second on the mini fixture.
    /// </remarks>
    [Fact]
    public void Run_WarnsOnlyWhenItWouldReplaceDifferentResults()
    {
        var outDir = TempDir();
        try
        {
            Assert.Equal(0, Run(outDir));

            var (repeatCode, repeatOutput) = Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", Config);
            Assert.Equal(0, repeatCode);
            Assert.DoesNotContain("already holds results", repeatOutput, StringComparison.Ordinal);

            // One setting changed, which moves the transition rollup and everything downstream of it.
            var changed = Path.Combine(outDir, "changed-config.yaml");
            File.WriteAllText(
                changed, File.ReadAllText(Config).Replace("min_transitions: 1", "min_transitions: 2"));

            var (changedCode, changedOutput) =
                Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", changed);
            Assert.Equal(0, changedCode);
            Assert.Contains("WARNING:", changedOutput, StringComparison.Ordinal);
            Assert.Contains("already holds results", changedOutput, StringComparison.Ordinal);
            Assert.Contains("corrected_peptides.parquet", changedOutput, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// How a normalization method is spelled is not a setting. The run records the name of the method
    /// that ran, so the config has to be compared by that name too, or every re-run warns that results
    /// it goes on to reuse will be replaced.
    /// </summary>
    [Fact]
    public void Run_RepeatedWithAMethodSpelledDifferently_IsSilent()
    {
        var outDir = TempDir();
        try
        {
            var spelled = Path.Combine(outDir, "spelled.yaml");
            File.WriteAllText(spelled, File.ReadAllText(Config)
                .Replace("method: \"median\"", "method: \" Median \"", StringComparison.Ordinal));
            for (var run = 0; run < 2; run++)
            {
                var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", spelled);
                Assert.Equal(0, code);
                Assert.DoesNotContain("already holds results", output, StringComparison.Ordinal);
            }
        }
        finally
        {
            Cleanup(outDir);
        }
    }

    /// <summary>
    /// <c>--from-provenance</c> with <c>-c</c> changes the settings the YAML names and keeps every
    /// other one from the earlier run.
    /// </summary>
    /// <remarks>
    /// Up to dotnet-v26.29.0 the <c>-c</c> was dropped without a word whenever a provenance file was
    /// given, so the command line CLAUDE.md documents for "override specific settings" re-ran the old
    /// settings unchanged. The kept settings are asserted as well as the changed one: a fix that read
    /// the YAML INSTEAD of the provenance would pass on the override alone, and would silently put
    /// every key the YAML does not mention back to its built-in default.
    /// </remarks>
    [Fact]
    public void Run_FromProvenance_AppliesTheConfigOnTopOfIt()
    {
        var first = TempDir();
        var second = TempDir();
        try
        {
            Assert.Equal(0, Run(first));
            var provenance = Path.Combine(first, "parameters.json");

            var overrides = Path.Combine(second, "overrides.yaml");
            File.WriteAllText(overrides, """
                transition_rollup:
                  min_transitions: 2
                  min_transition: 5
                """);

            var (code, output) = Invoke(
                "run", "-i", Input1, Input2, "-o", second, "--from-provenance", provenance, "-c", overrides);
            Assert.Equal(0, code);

            var ran = SkylinePrism.Core.Pipeline.Provenance.LoadConfig(Path.Combine(second, "parameters.json"));
            Assert.Equal(2, ran.TransitionRollup.MinTransitions); // overridden: the fixture says 1

            // Kept from the provenance, where the fixture differs from the built-in default.
            Assert.Equal("median", ran.GlobalNormalization.Method);
            Assert.Equal(new[] { "-Pool_" }, ran.SampleAnnotations.ReferencePattern);
            Assert.Equal(2, ran.ProteinRollup.MinPeptides);
            Assert.False(ran.QcReport.Enabled);

            // Said, not inferred: the log names the file and what it changed, and a key the YAML
            // misspelled is warned about exactly as a plain -c run warns about it.
            Assert.Contains($"{overrides} overrides transition_rollup.min_transitions", output, StringComparison.Ordinal);
            Assert.Contains(
                "config key 'transition_rollup.min_transition' is not recognized", output, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(first);
            Cleanup(second);
        }
    }

    /// <summary>
    /// A database the provenance had to substitute is still reported, unless the <c>-c</c> named a
    /// database of its own - then nothing was substituted, and saying so would be wrong.
    /// </summary>
    [Fact]
    public void Run_FromProvenance_ReportsASubstitutedDatabase_OnlyWhenTheConfigKeptIt()
    {
        var root = TempDir();
        try
        {
            // A provenance whose run used a FASTA that has since been moved away, leaving the copy
            // archived beside it - as FastaArchiveTests builds one.
            var dbDir = Path.Combine(root, "databases");
            Directory.CreateDirectory(dbDir);
            var fasta = Path.Combine(dbDir, "search.fasta");
            File.WriteAllText(fasta, ">sp|P1|A_HUMAN\nPEPTIDEK\n");
            var provDir = Path.Combine(root, "prov");
            Directory.CreateDirectory(provDir);
            var config = SkylinePrism.Core.Config.PrismConfig.LoadValidated(Config);
            config.Parsimony.FastaPath = fasta;
            var entries = SkylinePrism.Core.Pipeline.FastaArchive.Archive(config, provDir);
            var provenance = Path.Combine(provDir, "parameters.json");
            SkylinePrism.Core.Pipeline.Provenance.Write(
                provenance, config, new[] { Input1, Input2 },
                new SkylinePrism.Core.Pipeline.Provenance.Stats(1, 1, 1, 1), DateTime.UtcNow.ToString("o"), entries);
            Directory.Delete(dbDir, recursive: true);
            const string note = "NOTE: parsimony.fasta_path no longer exists";

            // The database is replaced: no substitution happened, so none is reported.
            var replaced = Path.Combine(root, "replaced.yaml");
            File.WriteAllText(replaced, "parsimony:\n  fasta_path: null\n");
            var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", Path.Combine(root, "out1"),
                "--from-provenance", provenance, "-c", replaced);
            Assert.Equal(0, code);
            Assert.DoesNotContain(note, output, StringComparison.Ordinal);
            Assert.Null(SkylinePrism.Core.Pipeline.Provenance.LoadConfig(
                Path.Combine(root, "out1", "parameters.json")).Parsimony.FastaPath);

            // Another key is overridden: the archived copy is still what runs, and the run says so.
            // The stand-in database maps none of the fixture's peptides, so how this run ends is not
            // what is being tested - only that the substitution was announced before it started.
            var other = Path.Combine(root, "other.yaml");
            File.WriteAllText(other, "transition_rollup:\n  min_transitions: 2\n");
            (_, output) = Invoke("run", "-i", Input1, Input2, "-o", Path.Combine(root, "out2"),
                "--from-provenance", provenance, "-c", other);
            Assert.Contains(note, output, StringComparison.Ordinal);
            // ... and the run log keeps it, which is the record once the console has scrolled away.
            Assert.Contains(note, RunLog(Path.Combine(root, "out2")), StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(root);
        }
    }

    /// <summary>
    /// A config key PRISM ignores is recorded in the run log as well as on stderr, with a plain
    /// <c>-c</c> and with one applied over a provenance.
    /// </summary>
    /// <remarks>
    /// The warning is said while the config is read, before the log exists, and up to
    /// dotnet-v26.29.0 it went to stderr only. A scripted run that discards stderr then left a log
    /// that read as though every setting had been honored.
    /// </remarks>
    [Fact]
    public void Run_RecordsConfigWarningsInTheRunLog()
    {
        var root = TempDir();
        try
        {
            const string warning = "config key 'transition_rolup' is not recognized";
            var config = Path.Combine(root, "config.yaml");
            File.WriteAllText(config, File.ReadAllText(Config) + "\ntransition_rolup:\n  min_transitions: 2\n");
            var first = Path.Combine(root, "first");

            var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", first, "-c", config);
            Assert.Equal(0, code);
            Assert.Contains(warning, output, StringComparison.Ordinal);
            Assert.Contains(warning, RunLog(first), StringComparison.Ordinal);

            var overrides = Path.Combine(root, "overrides.yaml");
            File.WriteAllText(overrides, "transition_rolup:\n  min_transitions: 2\n");
            var second = Path.Combine(root, "second");
            (code, _) = Invoke("run", "-i", Input1, Input2, "-o", second,
                "--from-provenance", Path.Combine(first, "parameters.json"), "-c", overrides);
            Assert.Equal(0, code);
            Assert.Contains(warning, RunLog(second), StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(root);
        }
    }

    /// <summary>
    /// A run that fails records why in its log, and says where that log is.
    /// </summary>
    /// <remarks>
    /// The error is printed by Main's catch, to stderr. Without this a failed run's log simply
    /// stopped mid-stage, and a run whose stderr was discarded left no record of what went wrong.
    /// </remarks>
    [Fact]
    public void Run_ThatFails_RecordsTheErrorInTheRunLog()
    {
        var root = TempDir();
        try
        {
            var notAReport = Path.Combine(root, "not-a-report.csv");
            File.WriteAllText(notAReport, "a,b\n1,2\n");
            var outDir = Path.Combine(root, "out");

            var (code, output) = Invoke("run", "-i", notAReport, "-o", outDir, "-c", Config);

            Assert.Equal(1, code);
            var error = Assert.Single(output.Split('\n'), l => l.StartsWith("Error: ", StringComparison.Ordinal));
            Assert.Contains(error.TrimEnd('\r'), RunLog(outDir), StringComparison.Ordinal);
            Assert.Contains("Run log: ", output, StringComparison.Ordinal);
        }
        finally
        {
            Cleanup(root);
        }
    }

    /// <summary>
    /// A <c>-c</c> that sets nothing PRISM reads says so, rather than appearing to have been applied.
    /// </summary>
    [Fact]
    public void Run_FromProvenance_WithAConfigThatSetsNothing_SaysSo()
    {
        var first = TempDir();
        var second = TempDir();
        try
        {
            Assert.Equal(0, Run(first));
            var overrides = Path.Combine(second, "overrides.yaml");
            File.WriteAllText(overrides, "transition_rolup:\n  min_transitions: 2\n");

            var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", second,
                "--from-provenance", Path.Combine(first, "parameters.json"), "-c", overrides);
            Assert.Equal(0, code);
            Assert.Contains("changes no setting", output, StringComparison.Ordinal);
            Assert.Equal(1, SkylinePrism.Core.Pipeline.Provenance.LoadConfig(
                Path.Combine(second, "parameters.json")).TransitionRollup.MinTransitions);
        }
        finally
        {
            Cleanup(first);
            Cleanup(second);
        }
    }

    /// <summary>
    /// <c>-m</c> given the Skyline documents: every replicate annotation reaches sample_metadata.csv,
    /// and the documents' sample types drive the run, with no Replicates report exported first.
    /// </summary>
    [Fact]
    public void Run_WithSkylineDocumentsAsMetadata_CarriesEveryAnnotation()
    {
        var outDir = TempDir();
        var docs = TempDir();
        try
        {
            // One document per input, named like it, as a pipeline building one per batch would have.
            var skyPaths = new[] { Input1, Input2 }.Select(input =>
            {
                var lines = File.ReadAllLines(input);
                var col = CsvLine.IndexOf(CsvLine.Split(lines[0]), "Replicate Name");
                var replicates = lines.Skip(1).Where(l => l.Length > 0)
                    .Select(l => CsvLine.Split(l)[col]).Distinct().ToList();
                var sb = new System.Text.StringBuilder();
                sb.Append("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<srm_settings format_version=\"25.1\">")
                  .Append("<settings_summary name=\"Default\"><data_settings>")
                  .Append("<annotation name=\"Group_Stage\" targets=\"replicate\" type=\"text\" />")
                  .Append("<annotation name=\"Notes\" targets=\"replicate\" type=\"text\" />")
                  .Append("</data_settings><measured_results>");
                foreach (var r in replicates)
                {
                    var type = r.Contains("Pool", StringComparison.Ordinal) ? " sample_type=\"standard\""
                        : r.Contains("Carl", StringComparison.Ordinal) ? " sample_type=\"qc\"" : "";
                    sb.Append($"<replicate name=\"{r}\"{type}>")
                      .Append($"<annotation name=\"Group_Stage\">G{r[^1]}</annotation>")
                      // A multi-line value, which the document keeps intact: it must not split the row.
                      .Append("<annotation name=\"Notes\">line one\nline two, again</annotation></replicate>");
                }
                sb.Append("</measured_results></settings_summary></srm_settings>");
                var path = Path.Combine(docs, Path.GetFileNameWithoutExtension(input) + ".sky");
                File.WriteAllText(path, sb.ToString());
                return path;
            }).ToArray();

            var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", Config,
                "-m", skyPaths[0], skyPaths[1]);
            Assert.Equal(0, code);
            Assert.Contains("Replicates read from Skyline document mini_plate1.sky", output, StringComparison.Ordinal);

            var meta = File.ReadAllLines(Path.Combine(outDir, "sample_metadata.csv"));
            var header = CsvLine.Split(meta[0]);
            var annIdx = CsvLine.IndexOf(header, "Group_Stage");
            var typeIdx = CsvLine.IndexOf(header, "sample_type");
            var nameIdx = CsvLine.IndexOf(header, "sample");
            var notesIdx = CsvLine.IndexOf(header, "Notes");
            Assert.True(annIdx >= 0, "Group_Stage missing from sample_metadata.csv: " + meta[0]);
            foreach (var row in meta.Skip(1).Where(l => l.Length > 0).Select(CsvLine.Split))
            {
                Assert.Equal(header.Length, row.Length);
                Assert.Equal("line one line two, again", row[notesIdx]);
                Assert.Equal("G" + row[nameIdx][^1], row[annIdx]);
                if (row[nameIdx].Contains("Pool", StringComparison.Ordinal))
                    Assert.Equal("reference", row[typeIdx]);
                else if (row[nameIdx].Contains("Carl", StringComparison.Ordinal))
                    Assert.Equal("qc", row[typeIdx]);
            }
        }
        finally
        {
            Cleanup(outDir);
            Cleanup(docs);
        }
    }

    /// <summary>
    /// A <c>-m</c> file that is not there stops the run before the merge, not minutes later and not
    /// silently: skipped, its document's samples were typed by name with nothing said.
    /// </summary>
    [Fact]
    public void Run_WithAMissingMetadataFile_StopsBeforeTheMerge()
    {
        var outDir = TempDir();
        try
        {
            var missing = Path.Combine(outDir, "no_such_plate.sky");
            var (code, output) = Invoke("run", "-i", Input1, Input2, "-o", outDir, "-c", Config,
                "-m", missing, missing);
            Assert.NotEqual(0, code);
            Assert.Contains("Replicate metadata file not found", output, StringComparison.Ordinal);
            Assert.False(Directory.Exists(Path.Combine(outDir, "merged_data")), "the merge ran before the metadata was checked");
        }
        finally
        {
            Cleanup(outDir);
        }
    }
}
