using System;
using System.IO;
using System.Linq;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.DifferentialAnalysis.Enrichment;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// Which organism enrichment queries when the protein names do not say: the species the run's FASTA
/// headers name, the list of organisms PRISM knows by name, and reading what someone typed into the
/// Differential pane's Organism box.
/// </summary>
public class EnrichmentOrganismTests
{
    private static string MiniOutput => Fixtures.Path2("mini", "e2e-sum", "output");

    // A mink database as UniProt writes it, with the yeast enolase spike-in the mink study carried.
    private static readonly string[] MinkHeaders =
    {
        ">tr|A0A8C6ZX03|A0A8C6ZX03_NEOVI Alpha-synuclein OS=Neogale vison OX=452646 GN=SNCA PE=3 SV=1",
        ">tr|A0A8C6ZYH0|A0A8C6ZYH0_NEOVI Xaa-Pro aminopeptidase 3 OS=Neogale vison OX=452646 GN=XPNPEP3 PE=3 SV=1",
        // An older release's name for the same taxonomy id: one species, not two.
        ">tr|A0A8C7AZH5|A0A8C7AZH5_NEOVI Uncharacterized protein OS=Neovison vison OX=452646 PE=4 SV=1",
        ">sp|P00924|ENO1_YEAST Enolase 1 OS=Saccharomyces cerevisiae (strain ATCC 204508 / S288c) OX=559292 GN=ENO1 PE=1 SV=3",
    };

    [Fact]
    public void FastaSpecies_TakesTheMajorityTaxonomy_NotTheSpikeIn()
    {
        var species = FastaSpecies.FromHeaders(MinkHeaders);

        Assert.NotNull(species);
        Assert.Equal(452646, species!.TaxonomyId);
        Assert.Equal(4, species.Headers);
        Assert.Equal(3, species.Agreeing);
        Assert.Equal("nvison", species.Organism?.Id);
        Assert.Equal("Neogale vison, taxonomy 452646", species.Describe());
    }

    [Fact]
    public void FastaSpecies_ReadsNcbiBracketedSpecies_ByScientificName()
    {
        var species = FastaSpecies.FromHeaders(new[]
        {
            ">XP_004750001.1 serum albumin [Mustela putorius furo]",
            ">XP_004750002.2 transferrin isoform X1 [Mustela putorius furo]",
        });

        Assert.Null(species!.TaxonomyId);
        Assert.Equal("Mustela putorius furo", species.ScientificName);
        Assert.Equal("mpfuro", species.Organism?.Id);
    }

    [Fact]
    public void FastaSpecies_NoSpeciesOrNoMajority_IsNull()
    {
        Assert.Null(FastaSpecies.FromHeaders(new[] { ">PG1 my protein", ">PG2 another" }));
        Assert.Null(FastaSpecies.FromHeaders(new[]
        {
            ">sp|P1|A_HUMAN a OS=Homo sapiens OX=9606", ">sp|P2|B_MOUSE b OS=Mus musculus OX=10090",
        }));
        Assert.Null(FastaSpecies.Read(null));
        Assert.Null(FastaSpecies.Read(Path.Combine(Path.GetTempPath(), $"absent-{Guid.NewGuid():N}.fasta")));
    }

    [Fact]
    public void ResolveOrganism_FallsBackToTheFastaHeaders_WhenNamesCarryNoSpeciesCode()
    {
        var fasta = WriteFasta(MinkHeaders);
        try
        {
            // Accessions only, as from a document that named proteins by accession.
            var names = new[] { "A0A8C6ZX03", "A0A8C6ZYH0" };
            Assert.Equal("nvison", Enrichment.ResolveOrganism(null, names, fasta, out var source));
            Assert.Equal("inferred from the FASTA headers (Neogale vison, taxonomy 452646)", source);

            // The entry names are what was measured, so they still come first.
            Assert.Equal("mmusculus", Enrichment.ResolveOrganism(null, new[] { "A_MOUSE" }, fasta, out var s2));
            Assert.Equal("inferred from the UniProt entry names (_MOUSE)", s2);

            // And a choice beats both.
            Assert.Equal("hsapiens", Enrichment.ResolveOrganism("hsapiens", names, fasta, out var s3));
            Assert.Equal("as requested", s3);
        }
        finally
        {
            File.Delete(fasta);
        }
    }

    [Fact]
    public void ResolveOrganism_AFastaSpeciesWithNoOrganism_IsSkippedAndNamed()
    {
        var fasta = WriteFasta(new[]
        {
            ">tr|X1|X1_XENLA a OS=Xenopus laevis OX=8355", ">tr|X2|X2_XENLA b OS=Xenopus laevis OX=8355",
        });
        try
        {
            Assert.Null(Enrichment.ResolveOrganism(null, new[] { "X1", "X2" }, fasta, out var source));
            Assert.Contains("Xenopus laevis, taxonomy 8355", source);
            Assert.Contains("Organism box", source);
            Assert.Contains("--organism", source);
        }
        finally
        {
            File.Delete(fasta);
        }
    }

    /// <summary>The warning is on the dataset, so the pane and the CLI both show it.</summary>
    [Fact]
    public void DatasetLoad_WarnsOfARunNormalizedWithVsn()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"prism-vsn-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var f in new[] { "corrected_proteins.parquet", "sample_metadata.csv" })
                File.Copy(Path.Combine(MiniOutput, f), Path.Combine(dir, f));
            Assert.Null(DifferentialDataset.Load(dir, FeatureLevel.Protein).RunWarning);

            var config = new PrismConfig();
            config.ProteinNormalization.Method = "vsn";
            Provenance.Write(Path.Combine(dir, "parameters.json"), config, Array.Empty<string>(),
                new Provenance.Stats(0, 0, 0, 0), "2026-12-03T00:00:00Z");
            Assert.Contains("vsn", DifferentialDataset.Load(dir, FeatureLevel.Protein).RunWarning);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The dataset finds the FASTA the run recorded in parameters.json, so the pane, the quant report
    /// and the CLI all fall back to the same headers.
    /// </summary>
    [Fact]
    public void DatasetLoad_FindsTheRunsFasta_FromParametersJson()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"prism-organism-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var f in new[] { "corrected_proteins.parquet", "sample_metadata.csv" })
                File.Copy(Path.Combine(MiniOutput, f), Path.Combine(dir, f));
            Assert.Null(DifferentialDataset.Load(dir, FeatureLevel.Protein).FastaPath);

            var fasta = Path.Combine(dir, "search.fasta");
            File.WriteAllLines(fasta, MinkHeaders);
            var config = new PrismConfig();
            config.Parsimony.FastaPath = fasta;
            Provenance.Write(Path.Combine(dir, "parameters.json"), config, Array.Empty<string>(),
                new Provenance.Stats(0, 0, 0, 0), "2026-12-03T00:00:00Z");

            Assert.Equal(fasta, DifferentialDataset.Load(dir, FeatureLevel.Protein).FastaPath);

            // A recorded path that has gone is no FASTA, not an error.
            File.Delete(fasta);
            Assert.Null(DifferentialDataset.Load(dir, FeatureLevel.Protein).FastaPath);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void TheOrganismList_CoversEverySpeciesCode_OnceEach()
    {
        foreach (var id in Enrichment.OrganismBySpeciesCode.Values)
            Assert.NotNull(GProfilerOrganisms.Find(id));
        Assert.Equal(GProfilerOrganisms.All.Count, GProfilerOrganisms.All.Select(o => o.Id).Distinct().Count());
        Assert.Equal("hsapiens", GProfilerOrganisms.All[0].Id);
        Assert.Equal("American mink (nvison)", GProfilerOrganisms.Describe("nvison"));
        Assert.Equal("zzunlisted", GProfilerOrganisms.Describe("zzunlisted"));
    }

    [Theory]
    [InlineData("", true, null)]
    [InlineData("   ", true, null)]
    [InlineData("American mink (nvison)", true, "nvison")]
    [InlineData("american mink", true, "nvison")]
    [InlineData("Neogale vison", true, "nvison")]
    [InlineData("Polar bear", true, "umaritimus")]
    [InlineData("mmusculus", true, "mmusculus")]
    [InlineData("Some species (zzunlisted)", true, "zzunlisted")]
    [InlineData("zzunlisted", true, "zzunlisted")]
    [InlineData("Not an id!", false, null)]
    [InlineData("MMUSCULUS", true, "mmusculus")]
    [InlineData("mink", true, "nvison")]
    [InlineData("rat", false, null)]
    public void TryParseChoice_ReadsNamesIdsAndDisplays(string text, bool ok, string? id)
    {
        Assert.Equal(ok, GProfilerOrganisms.TryParseChoice(text, out var parsed));
        Assert.Equal(id, parsed);
    }

    /// <summary>A part of a name several organisms share is refused, and the reason names them.</summary>
    [Fact]
    public void TryParseChoice_AnAmbiguousPartOfAName_SaysWhichItMatches()
    {
        Assert.False(GProfilerOrganisms.TryParseChoice("rat", out _, out var problem));
        Assert.Contains("matches", problem);
        Assert.Contains("Norway rat", problem);
    }

    /// <summary>
    /// Names that carry an unmapped species code still say which species was measured, so the
    /// FASTA's majority - here human, the larger half of a combined database - must not replace it.
    /// </summary>
    [Fact]
    public void ResolveOrganism_AnUnmappedCode_IsNotReplacedByTheFastasMajority()
    {
        var fasta = WriteFasta(Enumerable.Range(0, 3)
            .Select(i => $">sp|P{i}|H{i}_HUMAN h OS=Homo sapiens OX=9606")
            .Append(">tr|E1|E1_ENHLU s OS=Enhydra lutris kenyoni OX=391180").ToArray());
        try
        {
            Assert.Null(Enrichment.ResolveOrganism(null, new[] { "E1_ENHLU", "E2_ENHLU" }, fasta, out var source));
            Assert.Contains("_ENHLU", source);
        }
        finally
        {
            File.Delete(fasta);
        }
    }

    /// <summary>
    /// UniProt and NCBI entries for one species are one species: name-only headers count toward the
    /// taxonomy id the other headers (or PRISM's list) tie their name to.
    /// </summary>
    [Fact]
    public void FastaSpecies_NameOnlyHeaders_CountTowardTheirTaxonomyId()
    {
        var species = FastaSpecies.FromHeaders(new[]
        {
            ">tr|A1|A1_NEOVI a OS=Neogale vison OX=452646",
            ">tr|A2|A2_NEOVI b OS=Neogale vison OX=452646",
            ">XP_1.1 c [Neogale vison]",
            ">XP_2.1 d [Neogale vison]",
            ">sp|P00924|ENO1_YEAST e OS=Saccharomyces cerevisiae OX=559292",
        });

        Assert.Equal(452646, species?.TaxonomyId);
        Assert.Equal(4, species!.Agreeing);
        Assert.Equal("nvison", species.Organism?.Id);
    }

    private static string WriteFasta(string[] headers)
    {
        var path = Path.Combine(Path.GetTempPath(), $"prism-species-{Guid.NewGuid():N}.fasta");
        File.WriteAllLines(path, headers.SelectMany(h => new[] { h, "MKVLAAGIVALLLA" }));
        return path;
    }
}
