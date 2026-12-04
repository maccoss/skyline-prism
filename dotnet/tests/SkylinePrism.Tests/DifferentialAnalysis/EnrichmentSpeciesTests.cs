using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.DifferentialAnalysis.Enrichment;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// Enrichment for species other than human and mouse: the species table, a protein with no gene
/// symbol submitted by its UniProt accession, an unknown species skipped rather than queried as human,
/// and the g:Orth ortholog mode. Every g:Profiler call goes to an offline <see cref="IJsonPoster"/>.
/// </summary>
public class EnrichmentSpeciesTests
{
    /// <summary>
    /// Answers g:Orth with <c>ENSG_</c> + the identifier for each one not listed in
    /// <see cref="NoOrtholog"/> (two orthologs for <see cref="TwoOrthologs"/>), and g:GOSt with one
    /// term containing every gene it was sent - with the metadata that names them.
    /// </summary>
    private sealed class GProfilerStub : IJsonPoster
    {
        public HashSet<string> NoOrtholog { get; } = new(StringComparer.Ordinal);
        public string? TwoOrthologs { get; init; }

        /// <summary>Identifiers whose ortholog is another identifier's (<c>ENSG_</c> + the value), not their own.</summary>
        public Dictionary<string, string> SharesOrthologWith { get; } = new(StringComparer.Ordinal);
        public List<(string Url, IReadOnlyDictionary<string, object?> Payload)> Calls { get; } = new();

        public JsonElement Post(string url, IReadOnlyDictionary<string, object?> payload)
        {
            Calls.Add((url, payload));
            var query = ((IEnumerable<string>)payload["query"]!).ToList();
            object response;
            if (url == Enrichment.GOrthUrl)
            {
                var rows = new List<object>();
                foreach (var id in query)
                {
                    if (NoOrtholog.Contains(id))
                    {
                        rows.Add(new Dictionary<string, object?> { ["incoming"] = id, ["ortholog_ensg"] = "N/A" });
                        continue;
                    }

                    if (SharesOrthologWith.TryGetValue(id, out var other))
                    {
                        rows.Add(new Dictionary<string, object?> { ["incoming"] = id, ["ortholog_ensg"] = "ENSG_" + other });
                        continue;
                    }

                    rows.Add(new Dictionary<string, object?> { ["incoming"] = id, ["ortholog_ensg"] = "ENSG_" + id });
                    // The same row twice, as g:Orth repeats one per source gene a namespace maps to.
                    rows.Add(new Dictionary<string, object?> { ["incoming"] = id, ["ortholog_ensg"] = "ENSG_" + id });
                    if (id == TwoOrthologs)
                        rows.Add(new Dictionary<string, object?> { ["incoming"] = id, ["ortholog_ensg"] = "ENSG_" + id + "_B" });
                }

                response = new Dictionary<string, object?> { ["result"] = rows };
            }
            else
            {
                response = new Dictionary<string, object?>
                {
                    ["result"] = new[]
                    {
                        new Dictionary<string, object?>
                        {
                            ["source"] = "GO:BP", ["native"] = "GO:0000001", ["name"] = "a term", ["p_value"] = 0.001,
                            ["term_size"] = 10, ["query_size"] = query.Count, ["intersection_size"] = query.Count,
                            ["effective_domain_size"] = 100,
                            ["intersections"] = query.Select(_ => new[] { "IEA" }).ToArray(),
                        },
                    },
                    ["meta"] = new Dictionary<string, object?>
                    {
                        ["genes_metadata"] = new Dictionary<string, object?>
                        {
                            ["query"] = new Dictionary<string, object?>
                            {
                                ["query_1"] = new Dictionary<string, object?>
                                {
                                    ["ensgs"] = query,
                                    ["mapping"] = query.ToDictionary(q => q, q => new[] { q }),
                                },
                            },
                        },
                    },
                };
            }

            return JsonDocument.Parse(JsonSerializer.Serialize(response)).RootElement.Clone();
        }

        public List<string> Sent(int call, string key) => ((IEnumerable<string>)Calls[call].Payload[key]!).ToList();
    }

    private static readonly SignificanceRule Rule = new() { PThreshold = 0.05, Log2FcThreshold = 1 };

    /// <summary>
    /// Six features over 4 + 4 samples: UP1/UP2/UP3 four-fold higher in B, the rest unchanged. UP1 has a
    /// symbol, UP2 and N2 only an accession, UP3 and N3 nothing at all.
    /// </summary>
    private static (DifferentialResult Result, EnrichmentIdentifiers Ids) Contrast()
    {
        string[] ids = { "UP1", "UP2", "UP3", "N1", "N2", "N3" };
        string[] genes = { "LCN2", "NA", "", "TJAP1", "", "" };
        string[] accessions = { "A0A8C7ATY9", "A0A8C7AZH5", "", "A0A8C7AA13", "A0A0A7ALK5", "NA" };
        double[] effect = { 2, 2, 2, 0, 0, 0 };
        double[] noise = { 0.05, -0.04, 0.03, -0.06, 0.02, -0.01 };
        var expr = new double[ids.Length, 8];
        for (var i = 0; i < ids.Length; i++)
            for (var j = 0; j < 8; j++)
                expr[i, j] = 20 + i * 0.3 + (j >= 4 ? effect[i] : 0) + noise[(i + j) % noise.Length];
        var res = Differential.Run(expr, ids, new[] { 0, 1, 2, 3 }, new[] { 4, 5, 6, 7 },
            new DifferentialOptions { Prior = VariancePrior.Global });
        return (res, EnrichmentIdentifiers.Of(ids, genes, accessions));
    }

    [Fact]
    public void TheSpeciesTable_MapsTheMinkAndThePolarBear_ToGProfilerShapedIds()
    {
        Assert.Equal("nvison", Enrichment.OrganismBySpeciesCode["NEOVI"]);
        Assert.Equal("umaritimus", Enrichment.OrganismBySpeciesCode["URSMA"]);
        Assert.Equal("mpfuro", Enrichment.OrganismBySpeciesCode["MUSPF"]);
        Assert.Equal("hsapiens", Enrichment.OrganismBySpeciesCode["HUMAN"]);
        Assert.True(Enrichment.OrganismBySpeciesCode.Count > 100);
        // Every key has the shape the inference counts as a species code, and every value the shape
        // --organism accepts - so a table entry is always reachable and always sendable.
        Assert.All(Enrichment.OrganismBySpeciesCode, kv =>
        {
            Assert.Matches("^[A-Z0-9]{3,5}$", kv.Key);
            Assert.Matches("^[a-z0-9_]+$", kv.Value);
        });
        // One g:Profiler organism per species: two codes on one id would be a typo.
        Assert.Equal(Enrichment.OrganismBySpeciesCode.Count,
            Enrichment.OrganismBySpeciesCode.Values.Distinct(StringComparer.Ordinal).Count());
    }

    [Fact]
    public void AMinkRun_IsInferredAsMink_AndSaysFromWhichCode()
    {
        var names = new[] { "A0A8C7ATY9_NEOVI", "LCN2_NEOVI;LCN2_MUSPF", "K1C10_HUMAN", "TRYP_PIG", "A0A0A7ALK5_NEOVI" };

        Assert.Equal("nvison", Enrichment.ResolveOrganism(null, names, out var source));
        Assert.Equal("inferred from the UniProt entry names (_NEOVI)", source);
    }

    [Fact]
    public void Identifiers_AreTheSymbol_ElseTheAccession_AndSayWhichWentByAccession()
    {
        var (_, ids) = Contrast();

        Assert.Equal("LCN2", ids.Get("UP1"));
        Assert.Equal("A0A8C7AZH5", ids.Get("UP2")); // "NA" is no symbol
        Assert.Null(ids.Get("UP3"));
        Assert.Null(ids.Get("N3")); // "NA" is no accession either
        Assert.Null(ids.Get("not a feature"));
        Assert.True(ids.IsAccession("A0A8C7AZH5"));
        Assert.False(ids.IsAccession("LCN2"));
        // A symbol-only caller never reports an accession.
        Assert.False(EnrichmentIdentifiers.FromGenes(id => id).IsAccession("UP1"));

        var shared = EnrichmentIdentifiers.Of(new[] { "P" }, new[] { "NA;NA" }, new[] { "Q1;Q2" });
        Assert.Equal("Q1;Q2", shared.Get("P"));
        Assert.True(shared.IsAccession("Q1") && shared.IsAccession("Q2"));
    }

    /// <summary>
    /// A protein with no symbol reaches g:Profiler by its accession, in the same list as the symbols -
    /// hits and background alike - and the run counts how many went that way.
    /// </summary>
    [Fact]
    public void Native_SubmitsAccessionsBesideSymbols_AndCountsThem()
    {
        var (res, ids) = Contrast();
        var poster = new GProfilerStub();

        var run = Enrichment.RunByDirection(res, ids, Rule, pooled: false, "nvison", "test", poster);

        Assert.Single(poster.Calls); // nothing is lower in B
        Assert.Equal(Enrichment.GProfilerUrl, poster.Calls[0].Url);
        Assert.Equal("nvison", poster.Calls[0].Payload["organism"]);
        Assert.Equal(new[] { "A0A8C7AZH5", "LCN2" }, poster.Sent(0, "query").OrderBy(g => g, StringComparer.Ordinal));
        // N1 has a symbol, so its accession is not sent.
        Assert.Equal(new[] { "A0A0A7ALK5", "A0A8C7AZH5", "LCN2", "TJAP1" },
            poster.Sent(0, "background").OrderBy(g => g, StringComparer.Ordinal));
        Assert.Null(run.OrthologTarget);
        Assert.Equal("nvison", run.QueriedOrganism);
        Assert.Equal((4, 4, 2), (run.Background, run.Identifiers, run.ByAccession));
        Assert.Null(run.Queries[0].OrthologsMapped);
        Assert.Equal(new[] { "A0A8C7AZH5", "LCN2" }, run.Terms.Single().IntersectingGenes.OrderBy(g => g, StringComparer.Ordinal));
        Assert.Equal("Mode: native - nvison's own g:Profiler annotations; proteins named by gene symbol, "
            + "or by UniProt accession where they have none (2 of 4).", run.DescribeMode());
    }

    /// <summary>
    /// The ortholog mode: one g:Orth request for the whole background, then g:GOSt in the target with
    /// the hits' and the background's orthologs - an identifier without one leaves both - and a term
    /// that names the identifiers submitted, not the target's gene ids.
    /// </summary>
    [Fact]
    public void Orthologs_MapHitsAndBackgroundThroughOneGOrthCall_AndCountWhatMapped()
    {
        var (res, ids) = Contrast();
        var poster = new GProfilerStub { TwoOrthologs = "LCN2" };
        poster.NoOrtholog.Add("A0A8C7AZH5");
        poster.NoOrtholog.Add("TJAP1");

        var run = Enrichment.RunByDirection(res, ids, Rule, pooled: false, "nvison", "test", poster,
            orthologTarget: "hsapiens");

        Assert.Equal(2, poster.Calls.Count);
        Assert.Equal(Enrichment.GOrthUrl, poster.Calls[0].Url);
        Assert.Equal("nvison", poster.Calls[0].Payload["organism"]);
        Assert.Equal("hsapiens", poster.Calls[0].Payload["target"]);
        Assert.Equal(4, poster.Sent(0, "query").Count);

        Assert.Equal(Enrichment.GProfilerUrl, poster.Calls[1].Url);
        Assert.Equal("hsapiens", poster.Calls[1].Payload["organism"]);
        Assert.Equal(new[] { "ENSG_LCN2", "ENSG_LCN2_B" }, poster.Sent(1, "query"));
        Assert.Equal(new[] { "ENSG_A0A0A7ALK5", "ENSG_LCN2", "ENSG_LCN2_B" },
            poster.Sent(1, "background").OrderBy(g => g, StringComparer.Ordinal));

        Assert.Equal("hsapiens", run.OrthologTarget);
        Assert.Equal("hsapiens", run.QueriedOrganism);
        Assert.Equal((3, 4, 2), (run.Background, run.Identifiers, run.OrthologsMapped));
        Assert.Equal(2, run.Queries.Single(q => q.Direction == EnrichmentDirection.Up).SignificantGenes);
        Assert.Equal(1, run.Queries.Single(q => q.Direction == EnrichmentDirection.Up).OrthologsMapped);
        // Both of LCN2's orthologs are in the term; it is named once, by what was measured.
        Assert.Equal(new[] { "LCN2" }, run.Terms.Single().IntersectingGenes);
        Assert.StartsWith("Mode: orthologs - 2 of 4 tested nvison identifiers have a hsapiens ortholog (g:Orth) "
            + "and were tested against hsapiens annotations; the rest are left out", run.DescribeMode());
    }

    /// <summary>
    /// A term names only the hits behind it: a background protein that shares a hit's ortholog is not
    /// one of the term's members, though the ortholog it maps to is.
    /// </summary>
    [Fact]
    public void Orthologs_ATermNamesOnlyTheHits_NotABackgroundProteinSharingTheirOrtholog()
    {
        var (res, ids) = Contrast();
        var poster = new GProfilerStub();
        poster.SharesOrthologWith["TJAP1"] = "LCN2"; // N1, unchanged, maps where the hit UP1 does

        var run = Enrichment.RunByDirection(res, ids, Rule, pooled: true, "nvison", "test", poster, "hsapiens");

        Assert.Contains("ENSG_LCN2", poster.Sent(1, "query"));
        Assert.Equal(new[] { "A0A8C7AZH5", "LCN2" }, run.Terms.Single().IntersectingGenes.OrderBy(g => g, StringComparer.Ordinal));
    }

    [Fact]
    public void Orthologs_NothingMapped_SendsNoEnrichmentQuery()
    {
        var (res, ids) = Contrast();
        var poster = new GProfilerStub();
        foreach (var id in new[] { "LCN2", "A0A8C7AZH5", "TJAP1", "A0A8C7AA13", "A0A0A7ALK5" })
            poster.NoOrtholog.Add(id);

        var run = Enrichment.RunByDirection(res, ids, Rule, pooled: true, "nvison", "test", poster, "hsapiens");

        Assert.Single(poster.Calls); // g:Orth only
        Assert.Equal(0, run.OrthologsMapped);
        Assert.Equal(0, run.Queries.Single().OrthologsMapped);
        Assert.Equal(2, run.SignificantGenes);
        Assert.Empty(run.Terms);
    }

    /// <summary>Orthologs into the organism itself are the native query, with no g:Orth round trip.</summary>
    [Fact]
    public void Orthologs_IntoTheSameOrganism_AreTheNativeQuery()
    {
        var (res, ids) = Contrast();
        var poster = new GProfilerStub();

        var run = Enrichment.RunByDirection(res, ids, Rule, pooled: true, "hsapiens", "test", poster, "hsapiens");

        Assert.Single(poster.Calls);
        Assert.Equal(Enrichment.GProfilerUrl, poster.Calls[0].Url);
        Assert.Null(run.OrthologTarget);
    }

    [Fact]
    public void Orthologs_AnUnreadableResponse_OrNoIdentifiers_MapNothing()
    {
        Assert.Empty(Enrichment.Orthologs(Array.Empty<string>(), "nvison", "hsapiens", new GProfilerStub()));
        Assert.Empty(Enrichment.Orthologs(new[] { "LCN2" }, "nvison", "hsapiens", new EmptyPoster()));
    }

    private sealed class EmptyPoster : IJsonPoster
    {
        public JsonElement Post(string url, IReadOnlyDictionary<string, object?> payload) =>
            JsonDocument.Parse("[]").RootElement.Clone();
    }

    [Theory]
    [InlineData("A0A8C7ATY9", "A0A8C7ATY9_whatever", "A0A8C7ATY9")]
    [InlineData("", "sp|P02768|ALBU_HUMAN", "P02768")]
    [InlineData("NA", "P02768", "P02768")]
    [InlineData("NA;Q12345", "tr|A0A0A7ALK5|A0A0A7ALK5_NEOVI;Q12345", "A0A0A7ALK5;Q12345")]
    [InlineData("P1;NA", "P1", "P1;")] // the second group's slot stays, empty
    [InlineData("", "", "")]
    public void DatasetAccessions_PreferTheUniProtId_ElseReadTheFastaId(string uniProtIds, string leading, string expected) =>
        Assert.Equal(expected, DifferentialDataset.UniProtAccessions(uniProtIds, leading));

    [Fact]
    public void ADatasetCarriesItsAccessions_AndEnrichesByThem()
    {
        var ds = DifferentialDataset.Load(Fixtures.Path2("mini", "e2e-sum", "output"), FeatureLevel.Protein);

        Assert.Equal(ds.FeatureIds.Length, ds.FeatureUniProtAccessions.Count);
        Assert.Contains("P13597", ds.FeatureUniProtAccessions); // ICAM1_MOUSE
        Assert.All(ds.FeatureUniProtAccessions, a => Assert.Matches(new Regex("^[A-Z0-9;]*$"), a));
        // Every fixture protein has a gene, so the gene is what goes.
        var ids = EnrichmentIdentifiers.Of(ds);
        var i = Array.IndexOf(ds.FeatureUniProtAccessions.ToArray(), "P13597");
        Assert.Equal(ds.FeatureGenes[i], ids.Get(ds.FeatureIds[i]));
    }

    /// <summary>
    /// The quant report in ortholog mode names the organism and the mode - in the report, its
    /// parameters and its console notes - and its command asks for the orthologs again.
    /// </summary>
    [Fact]
    public void QuantReport_InOrthologMode_NamesOrganismAndMode_Everywhere()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"prism-orth-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var (ds, _, a, b) = DetectionAnalysisTests.Setup();
            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir,
                Dataset = ds,
                Options = new DifferentialOptions { Prior = VariancePrior.Global },
                // Every tested protein a hit, so there is something to enrich in the small fixture.
                Rule = new SignificanceRule { PThreshold = 1.0, UseAdjusted = false, Log2FcThreshold = 0 },
                GroupBy = "sample_type",
                GroupA = a,
                GroupB = b,
                ALevels = new[] { "even" },
                BLevels = new[] { "odd" },
                EnrichmentPoster = new GProfilerStub(),
                EnrichmentPooled = true,
                EnrichmentOrthologs = "hsapiens",
            });

            var html = File.ReadAllText(r.HtmlPath);
            Assert.Contains("Organism <code>mmusculus</code> - inferred from the UniProt entry names (_MOUSE). Mode: orthologs - ", html);
            Assert.Contains("Mode: orthologs - ", html);
            Assert.Contains(r.Notes, n => n.StartsWith("Enrichment: organism mmusculus - inferred", StringComparison.Ordinal)
                && n.Contains("Mode: orthologs", StringComparison.Ordinal));
            var yaml = File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml")).Replace("\r\n", "\n");
            Assert.Contains("  organism: mmusculus\n  orthologs: hsapiens\n  mode: ", yaml);
            Assert.Contains("\"enrichment_orthologs\": \"hsapiens\"",
                File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.json")));
            var args = r.CommandArguments!.ToList();
            Assert.Equal("hsapiens", args[args.IndexOf("--enrichment-orthologs") + 1]);
            Assert.Equal("mmusculus", args[args.IndexOf("--organism") + 1]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>Enrichment not asked for is said in the report's own section and in quant_parameters.</summary>
    [Fact]
    public void QuantReport_WithoutEnrichment_SaysWhyInItsSection()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"prism-orth-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var (ds, _, a, b) = DetectionAnalysisTests.Setup();
            var r = QuantAnalysis.Run(new QuantRequest
            {
                OutputDir = dir, Dataset = ds, Options = new DifferentialOptions { Prior = VariancePrior.Global },
                Rule = SignificanceRule.Default, GroupBy = "sample_type", GroupA = a, GroupB = b,
                ALevels = new[] { "even" }, BLevels = new[] { "odd" },
            });

            var html = File.ReadAllText(r.HtmlPath);
            Assert.Contains("Functional enrichment (g:Profiler)</div><p class=\"note\">Enrichment skipped: not requested.</p>", html);
            Assert.Contains("  not_run: ", File.ReadAllText(Path.Combine(dir, "quant", "quant_parameters.yaml")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void QuantConfig_RecordsAnEnrichmentThatDidNotRun_AndWhy()
    {
        var yaml = new QuantConfig("protein", new QuantContrast("g", new[] { "A" }, new[] { "B" }, null), "unpaired",
            "moderated", "global", "global", "bh", Array.Empty<string>(), "adj.P < 0.05", false, 0.01, false,
            Enrichment.DefaultSources, "separate", Array.Empty<string>(),
            EnrichmentNotRun: "Enrichment skipped: most protein names are _ENHLU, a species with no g:Profiler organism mapped here")
            .ToYaml().Replace("\r\n", "\n");

        Assert.Contains("enrichment:\n  enabled: false\n", yaml);
        Assert.DoesNotContain("  organism:", yaml);
        Assert.Contains("  not_run: \"Enrichment skipped: most protein names are _ENHLU", yaml);
    }
}
