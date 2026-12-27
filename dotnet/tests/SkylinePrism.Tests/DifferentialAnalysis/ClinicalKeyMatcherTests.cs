using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using SkylinePrism.Core.DifferentialAnalysis;
using Xunit;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// Which row of an additional-metadata table a sample belongs to. The failure guarded against throughout
/// is a sample that is given another subject's values, which nothing downstream would show.
/// </summary>
public class ClinicalKeyMatcherTests
{
    private static IEnumerable<int> Range(int first, int last) => Enumerable.Range(first, last - first + 1);

    /// <summary>Joins, and returns the key cell of the row each sample got, or null.</summary>
    private static (ClinicalKeyMatch Match, Dictionary<string, string?> KeyOf) Join(
        string[] header, IEnumerable<string[]> rows, IEnumerable<string> samples,
        Func<string, bool>? isControl = null)
    {
        var (r, s) = (rows.ToArray(), samples.ToArray());
        var match = ClinicalKeyMatcher.Infer(header, r, s, isControl: isControl is null ? null : s.Select(isControl).ToArray());
        return (match, s.Select((name, i) => (name, i)).ToDictionary(
            x => x.name, x => match.Map.TryGetValue(x.i, out var row) ? r[row][match.KeyIndex] : null));
    }

    private static string[] Ambiguous(ClinicalKeyMatch match, string[] samples) =>
        match.Ambiguous.Select(i => samples[i]).ToArray();

    /// <summary>
    /// Names shaped like the cohort the original failure was found on (project renamed): every name shares
    /// "2026" and "StudyX" with every key, and the listed pool shares "POOL" with the unlisted one.
    /// </summary>
    [Fact]
    public void SharedPiecesOfNames_DoNotMatchUnlistedSamples()
    {
        var samples = new[]
        {
            "2026-07-StudyX-PAC-A1-HC_POOL-G_A5-059", "2026-07-StudyX-PAC-A2-ALS-G_A1-055",
            "2026-07-StudyX-PAC-A6-HC-G_B3-031", "2026-07-StudyX-PAC-A5-PD-B_C2-017",
            "2026-07-StudyX-PAC-A7-Blank-G_H12-090", "2026-07-StudyX-PAC-A8-POOL-G_H1-091",
        };
        var (match, keyOf) = Join(new[] { "Replicate", "condition" },
            new[] { new[] { samples[0], "Pool" }, new[] { samples[1], "ALS" }, new[] { samples[2], "HC" } }, samples);

        Assert.Equal(0, match.KeyIndex);
        Assert.True(match.Accepted);
        Assert.All(samples.Take(3), s => Assert.Equal(s, keyOf[s]));
        Assert.All(samples.Skip(3), s => Assert.Null(keyOf[s]));
        Assert.Equal((0.5, 1.0), (match.Rate, match.RowCoverage));
    }

    /// <summary>With one listed sample from Plate3, "Plate3" is in one row only, and still names no sample.</summary>
    [Fact]
    public void APieceInOneRowOnly_IsNotAnId()
    {
        var samples = new[]
        {
            "StudyX-Plate1-S001-ALS", "StudyX-Plate1-S002-HC", "StudyX-Plate3-S005-ALS",
            "StudyX-Plate3-S006-PD", "StudyX-Plate3-Pool-01", "StudyX-Plate3-Blank-02",
        };
        var (match, _) = Join(new[] { "Replicate", "condition" },
            samples.Take(3).Select(s => new[] { s, s.Split('-')[^1] }), samples);

        Assert.True(match.Accepted);
        Assert.Equal(new[] { 0, 1, 2 }, match.Map.Keys.OrderBy(i => i));
    }

    [Fact]
    public void AnId_IsNotFoundInsideALongerOne()
    {
        var (match, keyOf) = Join(new[] { "Subject", "dx" },
            new[] { new[] { "ALS-1", "ALS" }, new[] { "CTL-7", "HC" } },
            new[] { "2026-StudyX-ALS-1-rep1", "2026-StudyX-ALS-12-rep1", "2026-StudyX-CTL-7-rep1" });

        Assert.True(match.Accepted);
        Assert.Equal("ALS-1", keyOf["2026-StudyX-ALS-1-rep1"]);
        Assert.Null(keyOf["2026-StudyX-ALS-12-rep1"]);
        Assert.Equal("CTL-7", keyOf["2026-StudyX-CTL-7-rep1"]);
    }

    [Fact]
    public void IdsThatAreTheStartOfOthers_AllMatch()
    {
        var (_, keyOf) = Join(new[] { "Subject", "dx" }, Range(1, 18).Select(i => new[] { $"ALS-{i}", "ALS" }),
            Range(1, 18).Select(i => $"2026-StudyX-ALS-{i}-rep1"));

        Assert.All(Range(1, 18), i => Assert.Equal($"ALS-{i}", keyOf[$"2026-StudyX-ALS-{i}-rep1"]));
    }

    [Theory]
    [InlineData(".raw")]
    [InlineData(".mzML")]
    [InlineData(".d")]
    public void DataFileNames_MatchTheReplicatesNamedAfterThem(string extension)
    {
        var (match, keyOf) = Join(new[] { "File", "dx" },
            Range(1, 20).Select(i => new[] { $"S_{i}{extension}", "x" }), Range(1, 20).Select(i => $"S_{i}"));

        Assert.Equal(1.0, match.Rate);
        Assert.All(Range(1, 20), i => Assert.Equal($"S_{i}{extension}", keyOf[$"S_{i}"]));
    }

    [Fact]
    public void APathToADataFile_MatchesByTheFileName()
    {
        var (_, keyOf) = Join(new[] { "Path", "dx" },
            Range(1, 12).Select(i => new[] { $@"D:\runs\S_{i}.raw", "x" }), Range(1, 12).Select(i => $"S_{i}"));

        Assert.All(Range(1, 12), i => Assert.Equal($@"D:\runs\S_{i}.raw", keyOf[$"S_{i}"]));
    }

    /// <summary>An unlisted sample is not the longer ID that its name is the start of.</summary>
    [Fact]
    public void ANameInsideALongerId_IsNotThatId()
    {
        var (_, keyOf) = Join(new[] { "Subject", "dx" }, new[] { new[] { "ALS-1-B", "PD" } },
            new[] { "ALS-1", "2026_ALS-1-B_r1" });

        Assert.Null(keyOf["ALS-1"]);
        Assert.Equal("ALS-1-B", keyOf["2026_ALS-1-B_r1"]);
    }

    /// <summary>A replicate name listed twice with different values has no one answer.</summary>
    [Fact]
    public void ANameOnDifferingRows_IsAmbiguous()
    {
        var samples = new[] { "S001", "S002", "S003" };
        var (match, keyOf) = Join(new[] { "Replicate", "dx" },
            new[] { new[] { "S001", "ALS" }, new[] { "S001", "HC" }, new[] { "S002", "HC" }, new[] { "S003", "PD" } },
            samples);

        Assert.Null(keyOf["S001"]);
        Assert.Equal(new[] { "S001" }, Ambiguous(match, samples));
        Assert.Equal(("S002", "S003"), (keyOf["S002"], keyOf["S003"]));
    }

    /// <summary>Run-order numbers never repeat, so no number is claimed twice; the text before them differs.</summary>
    [Fact]
    public void ARunningNumber_IsNotASubject()
    {
        var (match, _) = Join(new[] { "Subject", "dx" }, Range(1, 5).Select(i => new[] { $"{i}", "ALS" }),
            new[] { "Plasma_1", "Plasma_2", "Pool_3", "Plasma_4", "Blank_5" });

        Assert.Empty(match.Map);
        Assert.Equal(5, match.Ambiguous.Count);
    }

    /// <summary>The 12 of a December date is in every name, so it is not subject 12.</summary>
    [Fact]
    public void ADateInEveryName_IsNotASubject()
    {
        var samples = Range(1, 75).Select(i => $"2026-12-05-Plasma-{i}").ToArray();
        var (match, keyOf) = Join(new[] { "Subject", "dx" },
            Range(1, 40).Where(i => i != 12).Append(12).Select(i => new[] { $"{i}", "ALS" }), samples);

        Assert.All(Range(41, 75), i => Assert.Null(keyOf[$"2026-12-05-Plasma-{i}"]));
        Assert.All(match.Map, m => Assert.EndsWith($"-{(m.Value < 11 ? m.Value + 1 : m.Value == 39 ? 12 : m.Value + 2)}",
            samples[m.Key], StringComparison.Ordinal));
        Assert.Equal(39, match.Map.Count); // subject 12's own sample holds only the date's 12 twice over
    }

    /// <summary>
    /// A well reaches as many rows as the replicate names do, by also taking the samples at the same wells
    /// of the other plates - and one mistyped replicate name must not hand it the join.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReplicateNames_BeatWells(bool mistyped)
    {
        var samples = Range(1, 3).SelectMany(p => Range(1, 25).Select(w => $"P{p}_A{w}_K{p * 100 + w}")).ToArray();
        var (match, _) = Join(new[] { "Well", "Replicate", "dx" },
            Range(1, 25).Select(w => new[] { $"A{w}", samples[w - 1] + (mistyped && w == 9 ? "x" : ""), "ALS" }), samples);

        Assert.Equal(1, match.KeyIndex);
        Assert.Equal(mistyped ? 24 : 25, match.Map.Count);
        Assert.All(match.Map.Keys, i => Assert.StartsWith("P1_", samples[i], StringComparison.Ordinal));
    }

    /// <summary>A row number matches the run order in the names; the subject's ID must win over it.</summary>
    [Fact]
    public void AnId_BeatsARowNumber()
    {
        var samples = Range(1, 15).Select(i => $"Plasma_{i}_K{500 + (i * 7 % 15) + 1}").ToArray();
        var (match, keyOf) = Join(new[] { "No", "SubjectID", "dx" },
            Range(1, 15).Select(i => new[] { $"{i}", $"K{500 + i}", "x" }), samples);

        Assert.Equal(1, match.KeyIndex);
        Assert.All(samples, s => Assert.EndsWith("_" + keyOf[s], s, StringComparison.Ordinal));
    }

    [Fact]
    public void ALeadingRunNumber_IsNotASubject_WhenControlsHaveOne()
    {
        var (match, _) = Join(new[] { "Subject", "dx" }, Range(1, 5).Select(i => new[] { $"{i}", "ALS" }),
            new[] { "1_Plasma", "2_Pool", "3_Blank", "4_Plasma", "5_Plasma" }, s => !s.EndsWith("Plasma", StringComparison.Ordinal));

        Assert.Empty(match.Map);
    }

    /// <summary>A control matched by a word is not a numbered control.</summary>
    [Fact]
    public void ANamedPool_DoesNotSpoilNumberedSubjects()
    {
        var samples = Range(1, 20).Select(i => $"Plasma_{i}").Append("Pool_A").ToArray();
        var (match, keyOf) = Join(new[] { "Subject", "dx" },
            Range(1, 20).Select(i => new[] { $"{i}", "ALS" }).Append(new[] { "Pool", "none" }), samples,
            s => s.StartsWith("Pool", StringComparison.Ordinal));

        Assert.Equal(21, match.Map.Count);
        Assert.Equal(("7", "Pool"), (keyOf["Plasma_7"], keyOf["Pool_A"]));
    }

    /// <summary>Two subjects a day and one of them listed: the day must not carry the diagnosis over.</summary>
    [Fact]
    public void ARunDate_DoesNotBeatTheSubject()
    {
        var samples = Range(1, 20).Select(i => $"202612{(i + 1) / 2:00}_Plasma_{i}").ToArray();
        var (match, _) = Join(new[] { "RunDate", "Subject", "dx" },
            Range(1, 10).Select(d => new[] { $"202612{d:00}", $"{2 * d}", "ALS" }), samples);

        Assert.Equal(1, match.KeyIndex);
        Assert.Equal(Range(1, 10).Select(d => 2 * d - 1), match.Map.Keys.OrderBy(i => i));
    }

    [Fact]
    public void ASampleId_IsSpecific_WhateverTheReplicateIsCalled()
    {
        var names = Range(1, 30).Select(i => $"{i}").ToArray();
        var ids = names.Select(n => $"{n}__@__P1").ToArray();
        var match = ClinicalKeyMatcher.Infer(new[] { "sample_id", "dx" },
            ids.Take(5).Select(id => new[] { id, "ALS" }).ToArray(), names, ids);

        Assert.True(match.Accepted);
        Assert.Equal((5, 1.0), (match.Map.Count, match.RowCoverage));
    }

    /// <summary>A QC injection named after a listed replicate is not that replicate.</summary>
    [Fact]
    public void AControlNamedAfterAListedSample_IsLeftOut()
    {
        var samples = Range(1, 20).Select(i => $"S{i:000}").Append("S007_QC").ToArray();
        var (match, keyOf) = Join(new[] { "Replicate", "dx" }, samples.Take(20).Select(s => new[] { s, "ALS" }),
            samples, s => s.EndsWith("QC", StringComparison.Ordinal));

        Assert.Equal("S007", keyOf["S007"]);
        Assert.Null(keyOf["S007_QC"]);
        Assert.Equal(new[] { "S007_QC" }, Ambiguous(match, samples));
    }

    /// <summary>Only the sample_id separates two plates that use one name for different subjects.</summary>
    [Fact]
    public void ASampleId_SeparatesNamesUsedOnTwoPlates()
    {
        var names = new[] { "S1", "S2", "S1", "S2" };
        var ids = new[] { "S1__@__P1", "S2__@__P1", "S1__@__P2", "S2__@__P2" };
        var rows = ids.Select((id, i) => new[] { id, names[i], $"dx{i}" }).ToArray();

        var match = ClinicalKeyMatcher.Infer(new[] { "sample_id", "sample", "dx" }, rows, names, ids);

        Assert.Equal(0, match.KeyIndex);
        Assert.Equal(new[] { 0, 1, 2, 3 }, Range(0, 3).Select(i => match.Map[i]));
    }

    [Theory]
    [InlineData("101-{0:000}")]
    [InlineData("88{0:0000}")]
    public void NumbersWrittenAsIds_IdentifyAPartialTable(string format)
    {
        string Id(int i) => string.Format(System.Globalization.CultureInfo.InvariantCulture, format, i);
        var (match, keyOf) = Join(new[] { "Subject", "dx" }, Range(1, 25).Select(i => new[] { Id(i), "ALS" }),
            Range(1, 75).Select(i => $"CSF_{Id(i)}_V1"));

        Assert.True(match.Accepted);
        Assert.Equal((25, 1.0), (match.Map.Count, match.RowCoverage));
        Assert.Equal(Id(9), keyOf[$"CSF_{Id(9)}_V1"]);
    }

    [Fact]
    public void RepeatedRows_CountOnce()
    {
        var (match, _) = Join(new[] { "Subject", "dx" },
            Range(1, 18).SelectMany(i => Enumerable.Repeat(new[] { $"S{i:000}", "ALS" }, 3)),
            Range(1, 75).Select(i => $"CSF_S{i:000}"));

        Assert.True(match.Accepted);
        Assert.Equal((18, 1.0), (match.RowCount, match.RowCoverage));
    }

    /// <summary>With no subject in the names, a plate must not stand in for one: the controls are on it too.</summary>
    [Fact]
    public void AnIdControlsShareWithStudySamples_IsRefused()
    {
        var header = new[] { "SubjectID", "Plate", "dx" };
        var rows = new[] { new[] { "P001", "Plate1", "ALS" }, new[] { "P002", "Plate2", "HC" } };
        var samples = Range(1, 2).SelectMany(p => new[] { "W01", "W02", "Pool" }.Select(w => $"Run_Plate{p}_{w}")).ToArray();

        var (match, _) = Join(header, rows, samples, s => s.EndsWith("Pool", StringComparison.Ordinal));

        Assert.False(match.Accepted);
        Assert.Empty(match.Map);
        Assert.Equal(6, match.Ambiguous.Count);
    }

    [Fact]
    public void TheLongestIdIsMeant_AndTwoDifferentOnesAreAmbiguous()
    {
        var samples = new[] { "P1_ALS-1_r1", "P1_ALS-1-B_r1", "P1_ALS-1_CTL-7" };
        var (match, keyOf) = Join(new[] { "Subject", "dx" },
            new[] { new[] { "ALS-1", "ALS" }, new[] { "ALS-1-B", "PD" }, new[] { "CTL-7", "HC" } }, samples);

        Assert.Equal("ALS-1", keyOf[samples[0]]);
        Assert.Equal("ALS-1-B", keyOf[samples[1]]);
        Assert.Null(keyOf[samples[2]]);
        Assert.Equal(new[] { samples[2] }, Ambiguous(match, samples));
    }

    /// <summary>An ID that rows disagree about names neither; exact repeats of a row are harmless.</summary>
    [Fact]
    public void AnIdOnDifferingRows_IsAmbiguous()
    {
        var samples = new[] { "P1_S001_a", "P1_S002_a", "P1_S003_a" };
        var (match, keyOf) = Join(new[] { "Subject", "dx" },
            new[]
            {
                new[] { "S001", "ALS" }, new[] { "S001", "HC" }, new[] { "S002", "HC" }, new[] { "S002", "HC" },
                new[] { "S003", "PD" },
            }, samples);

        Assert.Null(keyOf[samples[0]]);
        Assert.Equal(new[] { samples[0] }, Ambiguous(match, samples));
        Assert.Equal(("S002", "S003"), (keyOf[samples[1]], keyOf[samples[2]]));
    }

    /// <summary>Visits and replicates of a subject are several samples of its one row.</summary>
    [Fact]
    public void SeveralSamplesOfOneSubject_ShareItsRow()
    {
        var samples = Range(1, 6).SelectMany(i => new[] { $"CSF_S{i:000}_V1", $"CSF_S{i:000}_V2" }).ToArray();
        var (match, keyOf) = Join(new[] { "Subject", "Sex" }, Range(1, 6).Select(i => new[] { $"S{i:000}", "F" }), samples);

        Assert.Equal((1.0, 1.0), (match.Rate, match.RowCoverage));
        Assert.Equal(("S004", "S004"), (keyOf["CSF_S004_V1"], keyOf["CSF_S004_V2"]));
    }

    /// <summary>A bare number is a subject only when the names number one thing.</summary>
    [Fact]
    public void NumberedSubjects_MatchOnlyWhenNothingElseIsNumberedLikeThem()
    {
        var header = new[] { "Subject", "dx" };
        var rows = Range(1, 25).Select(i => new[] { $"{i}", "ALS" }).ToArray();
        var plasma = Range(1, 25).Select(i => $"Plasma_{i}").ToArray();

        var (alone, keyOf) = Join(header, rows, plasma);
        Assert.True(alone.Accepted);
        Assert.Equal("7", keyOf["Plasma_7"]);

        var (mixed, _) = Join(header, rows,
            plasma.Concat(Range(1, 10).Select(i => $"Pool_{i}")).Concat(Range(1, 10).Select(i => $"Blank_{i}")));
        Assert.False(mixed.Accepted);
        Assert.Empty(mixed.Map);
        Assert.Equal(45, mixed.Ambiguous.Count);
    }

    /// <summary>Ages that happen to equal injection numbers must not become the key.</summary>
    [Fact]
    public void ACoincidenceOfNumbers_IsRefused()
    {
        var (match, _) = Join(new[] { "SubjectID", "Age" },
            Range(1, 25).Select(i => new[] { $"Q{i:000}", $"{49 + i}" }), Range(1, 75).Select(i => $"Plasma_{i}"));

        Assert.False(match.Accepted);
        Assert.Equal(0.0, match.RowCoverage);
    }

    /// <summary>Coverage is of the table's rows, so one filled cell cannot carry a column.</summary>
    [Fact]
    public void AMostlyBlankColumn_IsRefused()
    {
        var (match, _) = Join(new[] { "SubjectID", "dx", "Comment" },
            Range(1, 25).Select(i => new[] { $"Q{i:000}", "ALS", i == 3 ? "Plate2" : "" }),
            Range(1, 30).Select(i => $"Run_Plate{(i - 1) / 10 + 1}_W{i + 200}"));

        Assert.False(match.Accepted);
        Assert.Equal(1 / 25.0, match.RowCoverage, 12);
    }

    /// <summary>
    /// A diagnosis in the names is not a sample's ID, even in a table small enough to have one row of each.
    /// </summary>
    [Fact]
    public void AGroupInTheNames_IsNotAKey()
    {
        var samples = new[] { "X-A2-ALS-055", "X-A3-ALS-005", "X-A6-HC-031", "X-A7-HC-032", "X-A1-POOL-059" };
        var (match, _) = Join(new[] { "SubjectID", "condition", "Age" },
            new[] { new[] { "P001", "ALS", "61" }, new[] { "P002", "HC", "62" } }, samples);

        Assert.False(match.Accepted);
        Assert.Empty(match.Map);
    }

    /// <summary>A column that can be joined on is chosen over one that matches more samples but cannot.</summary>
    [Fact]
    public void AnAcceptableColumn_IsPreferred()
    {
        var samples = Range(1, 30).Select(i => $"Plasma_{i}_K{i + 500}").ToArray();
        var (match, _) = Join(new[] { "Age", "ID" },
            Range(1, 12).Select(i => new[] { $"{i}", i <= 8 ? $"K{i + 500}" : $"Z{i}" }), samples);

        Assert.Equal(1, match.KeyIndex);
        Assert.True(match.Accepted);
        Assert.Equal(8, match.Map.Count);
    }

    [Fact]
    public void Describe_TellsAmbiguousFromMissing()
    {
        var result = new ClinicalAttachResult("Subject", 0.5, 1, new[] { "dx" })
        {
            SampleCount = 4,
            MatchedSamples = 2,
            UnmatchedSamples = new[] { "Pool_1", "S1_S2" },
            AmbiguousSamples = new[] { "S1_S2" },
            ClinicalRowCount = 2,
            ClinicalRowsMatched = 2,
        };

        Assert.Equal("matched 2 of 4 samples (2 of 2 rows of the table); 1 sample(s) have no row in the table "
                     + "and get no value, so a contrast on one of its columns leaves them out (Pool_1); 1 sample(s) "
                     + "could not be matched to a single row and get no value either (S1_S2)", result.Describe());
    }

    /// <summary>A refused table says what would work, and adds nothing.</summary>
    [Fact]
    public void AttachClinical_Refused_SaysWhy()
    {
        var d = DifferentialDataset.Load(DifferentialDatasetTests.MiniOutput, FeatureLevel.Protein);
        var before = d.MetadataColumns.Count;
        var path = Path.Combine(Path.GetTempPath(), $"prism-clin-{Guid.NewGuid():N}.csv");
        try
        {
            File.WriteAllLines(path, new[] { "Subject,dx", "zz1,ALS", "zz2,HC" });
            var result = d.AttachClinical(path);

            Assert.Null(result.KeyColumn);
            Assert.Equal(before, d.MetadataColumns.Count);
            Assert.StartsWith("no column identifies the samples (the best matches 0% of them)",
                result.DescribeRefusal(), StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
