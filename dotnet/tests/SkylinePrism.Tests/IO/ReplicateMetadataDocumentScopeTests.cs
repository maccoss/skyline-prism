using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using SkylinePrism.Core.IO;
using Xunit;

namespace SkylinePrism.Tests.IO;

/// <summary>
/// Document-scoped metadata: when several Skyline documents (one per batch/plate) are merged, the SAME
/// replicate name usually appears in every one of them - reference and QC injections are named identically
/// per plate. Keyed by bare replicate name the last file would win, collapsing two documents into one batch
/// and overwriting sample types. Each file's rows are therefore also stored under
/// "&lt;replicate&gt;__@__&lt;document&gt;" - exactly the sample ID DuckDbMerge synthesizes - and those win.
/// </summary>
public class ReplicateMetadataDocumentScopeTests
{
    private static string WriteCsv(string name, string content)
    {
        var dir = Path.Combine(Path.GetTempPath(), "prism_md_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, name);
        File.WriteAllText(path, content);
        return path;
    }

    // Two plates, each with a reference "Pool_A" and a QC "Carl_A", plus a plate-specific study sample.
    private static (string PlateA, string PlateB) TwoPlates()
    {
        var a = WriteCsv("plate_a.metadata.csv",
            "Replicate,Sample Type,Plate\nPool_A,Standard,P1\nCarl_A,Quality Control,P1\nStudy_01,Unknown,P1\n");
        var b = WriteCsv("plate_b.metadata.csv",
            "Replicate,Sample Type,Plate\nPool_A,Standard,P2\nCarl_A,Quality Control,P2\nStudy_02,Unknown,P2\n");
        return (a, b);
    }

    [Fact]
    public void SharedReplicateNames_KeepTheirOwnDocumentsBatch()
    {
        var (a, b) = TwoPlates();

        var md = ReplicateMetadata.TryLoad(
            new[] { a, b }, batchColumn: "Plate",
            documentLabels: new[] { "plate_a", "plate_b" });

        Assert.NotNull(md);
        // The decisive assertion: the same replicate name resolves to a DIFFERENT batch per document.
        Assert.Equal("P1", md!.BatchFor("Pool_A__@__plate_a", "Pool_A"));
        Assert.Equal("P2", md.BatchFor("Pool_A__@__plate_b", "Pool_A"));
        Assert.Equal("P1", md.BatchFor("Carl_A__@__plate_a", "Carl_A"));
        Assert.Equal("P2", md.BatchFor("Carl_A__@__plate_b", "Carl_A"));
    }

    [Fact]
    public void SharedReplicateNames_KeepTheirOwnDocumentsSampleType()
    {
        var a = WriteCsv("plate_a.metadata.csv", "Replicate,Sample Type\nShared,Standard\n");
        var b = WriteCsv("plate_b.metadata.csv", "Replicate,Sample Type\nShared,Quality Control\n");

        var md = ReplicateMetadata.TryLoad(new[] { a, b }, documentLabels: new[] { "plate_a", "plate_b" });

        Assert.Equal("reference", md!.TypeFor("Shared__@__plate_a", "Shared"));
        Assert.Equal("qc", md.TypeFor("Shared__@__plate_b", "Shared"));
    }

    [Fact]
    public void UnqualifiedLookupStillWorks_ForTheSingleDocumentCase()
    {
        var (a, _) = TwoPlates();

        var md = ReplicateMetadata.TryLoad(new[] { a }, batchColumn: "Plate");

        // No document labels supplied: bare replicate keys, and a sample ID with an unknown suffix still
        // resolves through the fallback.
        Assert.Equal("P1", md!.BatchFor("Pool_A__@__whatever", "Pool_A"));
        Assert.Equal("reference", md.TypeFor("Pool_A__@__whatever", "Pool_A"));
        Assert.Equal("P1", md.BatchByReplicate["Pool_A"]);
    }

    [Fact]
    public void QualifiedEntryWins_OverTheBareFallback()
    {
        var (a, b) = TwoPlates();

        var md = ReplicateMetadata.TryLoad(
            new[] { a, b }, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" });

        // The bare map still holds the last file's value (back-compat), but the qualified entry overrides it.
        Assert.Equal("P2", md!.BatchByReplicate["Pool_A"]);
        Assert.Equal("P1", md.BatchFor("Pool_A__@__plate_a", "Pool_A"));
    }

    [Fact]
    public void HasBatchFor_SeesQualifiedEntries()
    {
        var (a, b) = TwoPlates();

        var md = ReplicateMetadata.TryLoad(
            new[] { a, b }, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" });

        Assert.True(md!.HasBatchFor("Study_01__@__plate_a", "Study_01"));
        Assert.False(md.HasBatchFor("Never_Seen__@__plate_a", "Never_Seen"));
    }

    // Plate A never set the type or the batch of the pool; plate B did. In both file orders, because the
    // bare map keeps the last file's value.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ValueUnsetInItsOwnDocument_IsNotTakenFromAnother(bool unsetFirst)
    {
        var a = WriteCsv("plate_a.metadata.csv", "Replicate,Sample Type,Plate\nPool_A,Unknown,\nStudy_01,Unknown,P1\n");
        var b = WriteCsv("plate_b.metadata.csv", "Replicate,Sample Type,Plate\nPool_A,Standard,P2\nStudy_02,Unknown,P2\n");
        var log = new List<string>();

        var md = unsetFirst
            ? ReplicateMetadata.TryLoad(new[] { a, b }, log.Add, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" })
            : ReplicateMetadata.TryLoad(new[] { b, a }, log.Add, batchColumn: "Plate", documentLabels: new[] { "plate_b", "plate_a" });

        Assert.Null(md!.TypeFor("Pool_A__@__plate_a", "Pool_A"));
        // Not plate B's P2, and not nothing: the rest of plate A is P1.
        Assert.Equal("P1", md.BatchFor("Pool_A__@__plate_a", "Pool_A"));
        Assert.Equal("reference", md.TypeFor("Pool_A__@__plate_b", "Pool_A"));
        Assert.Equal("P2", md.BatchFor("Pool_A__@__plate_b", "Pool_A"));

        // Named once for each, and only the pool: Study_01 has no type in any document.
        var warnings = log.Where(l => l.Contains("WARNING", StringComparison.Ordinal)).ToList();
        Assert.Equal(2, warnings.Count);
        Assert.Contains("1 replicate(s) have no sample type", warnings[0], StringComparison.Ordinal);
        Assert.Contains("1 replicate(s) have no batch", warnings[1], StringComparison.Ordinal);
        Assert.All(warnings, w => Assert.Contains("Pool_A__@__plate_a", w, StringComparison.Ordinal));
    }

    [Fact]
    public void BatchUnsetInADocumentOfSeveralBatches_IsLeftUnset()
    {
        var a = WriteCsv("plate_a.metadata.csv", "Replicate,Plate\nPool_A,\nStudy_01,P1\nStudy_03,P3\n");
        var b = WriteCsv("plate_b.metadata.csv", "Replicate,Plate\nPool_A,P2\nStudy_02,P2\n");
        var log = new List<string>();

        var md = ReplicateMetadata.TryLoad(
            new[] { a, b }, log.Add, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" });

        Assert.Null(md!.BatchFor("Pool_A__@__plate_a", "Pool_A"));
        Assert.False(md.HasBatchFor("Pool_A__@__plate_a", "Pool_A"));
        Assert.Contains(log, l => l.Contains("Pool_A__@__plate_a", StringComparison.Ordinal)
            && l.Contains("holds only one sample", StringComparison.Ordinal));
    }

    // One of plate A's 3 other replicates has a batch. The pool goes with the two that have none, not with
    // the one that does.
    [Fact]
    public void BatchUnsetInAMostlyUnannotatedDocument_IsLeftUnset()
    {
        var a = WriteCsv("plate_a.metadata.csv", "Replicate,Plate\nPool_A,\nStudy_01,P1\nStudy_02,\nStudy_03,\n");
        var b = WriteCsv("plate_b.metadata.csv", "Replicate,Plate\nPool_A,P2\nStudy_04,P2\n");

        var md = ReplicateMetadata.TryLoad(
            new[] { a, b }, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" });

        Assert.Null(md!.BatchFor("Pool_A__@__plate_a", "Pool_A"));
        Assert.Null(md.BatchFor("Study_02__@__plate_a", "Study_02"));
        Assert.Equal("P1", md.BatchFor("Study_01__@__plate_a", "Study_01"));
    }

    // The name patterns have none for a blank, so without this it would count as a study sample.
    [Fact]
    public void BlankTypedInOneDocument_IsABlankInTheOther()
    {
        var a = WriteCsv("plate_a.metadata.csv", "Replicate,Sample Type\nBlank_01,Unknown\nStudy_01,Unknown\nRef_01,Standard\n");
        var b = WriteCsv("plate_b.metadata.csv", "Replicate,Sample Type\nBlank_01,Solvent\nStudy_02,Unknown\n");
        var log = new List<string>();

        var md = ReplicateMetadata.TryLoad(new[] { a, b }, log.Add, documentLabels: new[] { "plate_a", "plate_b" });

        Assert.Equal("blank", md!.TypeFor("Blank_01__@__plate_a", "Blank_01"));
        Assert.Contains(log, l => l.Contains("taken as blanks", StringComparison.Ordinal)
            && l.Contains("Blank_01__@__plate_a", StringComparison.Ordinal));
        Assert.DoesNotContain(log, l => l.Contains("name patterns", StringComparison.Ordinal));
    }

    // The batches file is a Skyline Replicates report, which has a Sample Type column even with no type set.
    [Fact]
    public void CohortWideFiles_AnEmptyTypeColumnDoesNotHideTheOtherFilesTypes()
    {
        var batches = WriteCsv("replicates.csv", "Replicate,Sample Type,Batch\nPool_1,Unknown,P1\nPool_2,Unknown,P2\n");
        var types = WriteCsv("types.csv", "Replicate,Sample Type\nPool_1,Standard\nPool_2,Quality Control\n");

        var md = ReplicateMetadata.TryLoad(new[] { batches, types }, documentLabels: new[] { "a", "b" });

        Assert.Equal("reference", md!.TypeFor("Pool_1__@__a", "Pool_1"));
        Assert.Equal("P1", md.BatchFor("Pool_1__@__a", "Pool_1"));
        Assert.Equal("qc", md.TypeFor("Pool_2__@__b", "Pool_2"));
        Assert.Equal("P2", md.BatchFor("Pool_2__@__b", "Pool_2"));
    }

    // -i a.csv b.csv -m types.csv batches.csv: as many metadata files as reports, but each covers both
    // documents and holds one of the two columns.
    [Fact]
    public void FilesSplitByColumn_StillCombine()
    {
        var types = WriteCsv("types.csv", "Replicate,Sample Type\nPool_1,Standard\nPool_2,Standard\n");
        var log = new List<string>();
        var batches = WriteCsv("batches.csv", "Replicate,Batch\nPool_1,P1\nPool_2,P2\n");
        var md = ReplicateMetadata.TryLoad(
            new[] { types, batches }, log.Add, documentLabels: new[] { "a", "b" });

        foreach (var (id, rep, batch) in new[] { ("Pool_1__@__a", "Pool_1", "P1"), ("Pool_2__@__b", "Pool_2", "P2") })
        {
            Assert.Equal("reference", md!.TypeFor(id, rep));
            Assert.Equal(batch, md.BatchFor(id, rep));
        }
        Assert.DoesNotContain(log, l => l.Contains("WARNING", StringComparison.Ordinal));
    }

    [Fact]
    public void ReplicateMissingFromItsOwnFile_StillFallsBackToTheBareName()
    {
        var (a, b) = TwoPlates();
        var log = new List<string>();

        // The two files the wrong way round: no study sample is in its own document's file.
        var md = ReplicateMetadata.TryLoad(
            new[] { b, a }, log.Add, batchColumn: "Plate", documentLabels: new[] { "plate_a", "plate_b" });

        Assert.Equal("P1", md!.BatchFor("Study_01__@__plate_a", "Study_01"));
        Assert.Equal("P2", md.BatchFor("Study_02__@__plate_b", "Study_02"));
        Assert.DoesNotContain(log, l => l.Contains("WARNING", StringComparison.Ordinal));
    }

    [Fact]
    public void MismatchedLabelCount_IsRejected()
    {
        var (a, b) = TwoPlates();

        Assert.Throws<ArgumentException>(() =>
            ReplicateMetadata.TryLoad(new[] { a, b }, documentLabels: new[] { "only_one" }));
    }

    [Fact]
    public void QualifiedKey_MatchesTheMergedSampleIdFormat()
        => Assert.Equal("Pool_A__@__plate_a", ReplicateMetadata.QualifiedKey("Pool_A", "plate_a"));
}
