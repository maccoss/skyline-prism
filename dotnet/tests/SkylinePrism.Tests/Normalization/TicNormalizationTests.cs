using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using SkylinePrism.Core.BatchCorrection;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Normalization;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.Normalization;

public class TicNormalizationTests
{
    /// <summary>
    /// Relative. The arithmetic is closed-form, but PRISM does it as a log2 subtraction and Skyline as a
    /// linear division, so a value goes through log2 and back: a few ulp of an exponent near 30.
    /// </summary>
    private const double Tolerance = 1e-13;

    /// <summary>
    /// PRISM's TIC-normalized areas are Skyline's. The golden is Skyline's own export
    /// (tests/fixtures/tic_normalization), at the TIC areas it measured and at ones spanning 16-fold.
    /// </summary>
    [Theory]
    [InlineData("measured")]
    [InlineData("wide")]
    public void MatchesSkylinesTotalIonCurrentNormalization(string caseName)
    {
        using var doc = JsonDocument.Parse(
            File.ReadAllText(Fixtures.Path2("tic_normalization", "skyline_tic.json")));
        var raw = Matrix(doc.RootElement.GetProperty("raw_area"));
        var golden = doc.RootElement.GetProperty("cases").EnumerateArray()
            .Single(c => c.GetProperty("name").GetString() == caseName);
        var tic = golden.GetProperty("tic_area").EnumerateArray().Select(Number).ToArray();
        var expected = Matrix(golden.GetProperty("normalized_area"));

        var samples = tic.Select((_, i) => $"s{i}").ToArray();
        var normalization = TicNormalization.Compute(samples, Areas(samples, tic));
        var log2 = new double[raw.GetLength(0), raw.GetLength(1)];
        for (var i = 0; i < raw.GetLength(0); i++)
            for (var j = 0; j < raw.GetLength(1); j++)
                log2[i, j] = Math.Log2(raw[i, j]);
        var actual = Normalizer.TicNormalize(log2, normalization.Log2Offsets);

        Assert.True(expected.Length > 500, "the golden is smaller than expected");
        for (var i = 0; i < expected.GetLength(0); i++)
            for (var j = 0; j < expected.GetLength(1); j++)
                Assert.InRange(Math.Pow(2, actual[i, j]) / expected[i, j], 1 - Tolerance, 1 + Tolerance);
    }

    /// <summary>
    /// The protein step, against a golden built without PRISM (tests/fixtures/tic_normalization/
    /// generate_protein.py): what peptide normalization applied to each sample, what is left for the
    /// proteins, and the proteins themselves.
    /// </summary>
    [Fact]
    public void ProteinStep_MatchesTheFirstPrinciplesGolden()
    {
        using var doc = JsonDocument.Parse(
            File.ReadAllText(Fixtures.Path2("tic_normalization", "protein_tic.json")));
        var tic = doc.RootElement.GetProperty("tic_area").EnumerateArray().Select(Number).ToArray();
        var rolledUp = Matrix(doc.RootElement.GetProperty("rolled_up_log2"));
        var samples = tic.Select((_, i) => $"s{i}").ToArray();
        var normalization = TicNormalization.Compute(samples, Areas(samples, tic));
        var dir = Path.Combine(Path.GetTempPath(), "prism_tic_golden_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            var before = WriteWide(Path.Combine(dir, "before.parquet"), rolledUp, samples, reversed: false);
            var names = new List<string>();
            foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
            {
                names.Add(c.GetProperty("name").GetString()!);
                // Written in the opposite row order: the two files are matched by peptide, not by position.
                var after = WriteWide(Path.Combine(dir, names[^1] + ".parquet"),
                    Matrix(c.GetProperty("normalized_log2")), samples, reversed: true);

                var applied = TicNormalization.AppliedToPeptides(before, after, "peptide", samples);
                var remaining = normalization.Remaining(applied);
                var proteins = Normalizer.TicNormalize(Matrix(c.GetProperty("protein_log2")), remaining);

                var expectedApplied = c.GetProperty("peptide_applied_log2").EnumerateArray().Select(Number).ToArray();
                var expectedRemaining = c.GetProperty("protein_applied_log2").EnumerateArray().Select(Number).ToArray();
                var expected = Matrix(c.GetProperty("normalized_protein_log2"));
                // Absolute, on LOG2 values near 25: sums and differences of a few of them, so a few ulp each.
                for (var j = 0; j < samples.Length; j++)
                {
                    Assert.Equal(expectedApplied[j], applied[j], 1e-13);
                    Assert.Equal(expectedRemaining[j], remaining[j], 1e-13);
                    for (var i = 0; i < expected.GetLength(0); i++)
                        Assert.Equal(expected[i, j], proteins[i, j], 1e-13);
                }
            }
            Assert.Equal(new[] { "none", "median", "per_peptide" }, names);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static string WriteWide(string path, double[,] m, string[] samples, bool reversed)
    {
        var n = m.GetLength(0);
        int Row(int i) => reversed ? n - 1 - i : i;
        ParquetWideWriter.Write(
            path,
            new[] { ParquetWideWriter.Strings("peptide", Enumerable.Range(0, n).Select(i => $"PEP{Row(i)}").ToArray()) },
            samples,
            samples.Select((_, j) => Enumerable.Range(0, n).Select(i => m[Row(i), j]).ToArray()).ToArray(), n);
        return path;
    }

    /// <summary>
    /// With an even count Skyline's linear median and PRISM's log2 one differ. The difference must be one
    /// constant for every sample, since the docs say no comparison between samples can see it.
    /// </summary>
    [Fact]
    public void EvenCount_DiffersFromTheLinearMedianByOneConstant()
    {
        var samples = new[] { "a", "b", "c", "d" };
        var tic = new[] { 1e8, 2e8, 8e8, 16e8 };
        var normalization = TicNormalization.Compute(samples, Areas(samples, tic));
        const double linearMedian = 5e8;

        Assert.InRange(normalization.MedianTicArea / 4e8, 1 - Tolerance, 1 + Tolerance); // sqrt(2e8 * 8e8)
        for (var i = 0; i < tic.Length; i++)
        {
            var ratio = Math.Pow(2, normalization.Log2Offsets[i]) / (tic[i] / linearMedian);
            Assert.InRange(ratio / (linearMedian / 4e8), 1 - Tolerance, 1 + Tolerance);
        }
    }

    [Fact]
    public void MissingTic_StopsAndNamesTheSamples()
    {
        var ex = Assert.Throws<InvalidOperationException>(() => TicNormalization.Compute(
            new[] { "a", "b", "c" }, Areas(new[] { "b" }, new[] { 1e8 })));
        Assert.Contains("2 of 3", ex.Message);
        Assert.Contains("a, c", ex.Message);
    }

    [Fact]
    public void SeveralTicAreasForOneSample_StopsRatherThanChoosing()
    {
        var areas = Areas(new[] { "a", "b" }, new[] { 1e8, 2e8 });
        areas["b"] = new[] { 2e8, 3e8 };
        var ex = Assert.Throws<InvalidOperationException>(
            () => TicNormalization.Compute(new[] { "a", "b" }, areas));
        Assert.Contains("b (2.00E+8 and 3.00E+8)", ex.Message);
    }

    // ---- BatchConfounding: what is worth a warning before ComBat runs

    private static readonly string[] TwoBatches = { "P", "P", "P", "E", "E", "E" };
    private static readonly (string, IReadOnlyList<string?>)[] NoAnnotations = { };

    [Fact]
    public void Confounding_SeparatedTicRanges_AreASign()
    {
        var signs = BatchConfounding.Signs(
            TwoBatches, new[] { 9e8, 10e8, 11e8, 2e8, 3e8, 2.5e8 }, NoAnnotations);
        Assert.Contains("every sample of P has a higher MS1 TIC area than any sample of E", Assert.Single(signs));
    }

    [Theory]
    [InlineData(1.0, 1.1, 1.2, 1.25, 1.3, 1.35)] // separated, but only as far as two plates can be
    [InlineData(1.0, 2.0, 9.0, 3.0, 8.0, 10.0)]  // far apart at the median, but overlapping
    public void Confounding_OrdinaryPlates_AreNotASign(params double[] tic) =>
        Assert.Empty(BatchConfounding.Signs(TwoBatches, tic, NoAnnotations));

    [Fact]
    public void Confounding_AnAnnotationThatFollowsTheBatches_IsASign()
    {
        var tic = new[] { 1.0, 1.1, 0.9, 1.0, 1.1, 0.9 }; // loads matched: TIC alone shows nothing
        var signs = BatchConfounding.Signs(TwoBatches, tic, new (string, IReadOnlyList<string?>)[]
        {
            ("Matrix", new[] { "plasma", "plasma", null, "EV", "EV", "EV" }),
            ("Sex", new[] { "F", "M", "F", "F", "M", "F" }),
            ("Study", new[] { "X", "X", "X", "X", "X", "X" }),
            ("Note", new[] { "", "", "", "late", "late", "late" }),
        });
        var sign = Assert.Single(signs);
        Assert.Contains("'Matrix'", sign);
        Assert.Contains("P: plasma, E: EV", sign);
    }

    /// <summary>A two-sample pilot batch must not switch the warning off for two large ones.</summary>
    [Fact]
    public void Confounding_ASmallBatch_IsLeftOut_NotAVeto()
    {
        var signs = BatchConfounding.Signs(
            new[] { "P", "P", "P", "E", "E", "E", "pilot", "pilot" },
            new[] { 9e8, 10e8, 11e8, 2e8, 3e8, 2.5e8, 5e8, 12e8 }, NoAnnotations);
        Assert.DoesNotContain("pilot", Assert.Single(signs));
    }

    [Fact]
    public void Confounding_NeedsEnoughSamplesPerBatch() =>
        Assert.Empty(BatchConfounding.Signs(
            new[] { "P", "P", "P", "E", "E" }, new[] { 9.0, 9, 9, 1, 1 }, NoAnnotations));

    private static Dictionary<string, IReadOnlyList<double>> Areas(string[] samples, double[] tic) =>
        samples.Zip(tic).ToDictionary(p => p.First, p => (IReadOnlyList<double>)new[] { p.Second });

    private static double Number(JsonElement e) =>
        double.Parse(e.GetString()!, CultureInfo.InvariantCulture);

    private static double[,] Matrix(JsonElement rows)
    {
        var parsed = rows.EnumerateArray().Select(r => r.EnumerateArray().Select(Number).ToArray()).ToArray();
        var m = new double[parsed.Length, parsed[0].Length];
        for (var i = 0; i < parsed.Length; i++)
            for (var j = 0; j < parsed[i].Length; j++)
                m[i, j] = parsed[i][j];
        return m;
    }
}
