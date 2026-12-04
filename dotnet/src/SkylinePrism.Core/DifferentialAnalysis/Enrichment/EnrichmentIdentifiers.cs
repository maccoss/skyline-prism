using System;
using System.Collections.Generic;

namespace SkylinePrism.Core.DifferentialAnalysis.Enrichment;

/// <summary>
/// What enrichment calls each feature when it asks g:Profiler about it: its gene symbol when it has
/// one, else its UniProt accession - and which features went by accession, for the report to count.
/// </summary>
/// <remarks>
/// <para>Symbol first, accession only where there is no symbol, for every species. Measured against
/// g:Profiler (g:Convert to Ensembl genes, 2026-12) on two real runs:</para>
/// <list type="bullet">
/// <item>American mink, 5719 protein groups, 3575 with a symbol: symbols alone reach 3497 genes,
/// accessions alone 5131, symbol-else-accession 5586. Most mink proteins are unreviewed TrEMBL entries
/// without a gene name, and Ensembl knows them by accession.</item>
/// <item>Human plasma, 6660 groups, 6650 with a symbol: symbols reach 6620, accessions 6603, and an
/// accession maps to several Ensembl genes 482 times against 71 for a symbol (immunoglobulin and HLA
/// entries). Accessions everywhere would have cost a well-annotated species coverage and
/// precision.</item>
/// </list>
/// <para>So the symbol, where there is one, keeps a human or mouse query exactly what it was, and
/// the accession only adds the proteins a symbol could not have named. g:Profiler maps each
/// identifier in a query on its own, whatever its namespace, so one list can carry both.</para>
/// </remarks>
public sealed class EnrichmentIdentifiers
{
    private readonly Func<string, string?> _identifier;
    private readonly HashSet<string> _accessions;

    private EnrichmentIdentifiers(Func<string, string?> identifier, HashSet<string> accessions)
    {
        _identifier = identifier;
        _accessions = accessions;
    }

    /// <summary>Each feature by its gene symbol alone, for a caller that has nothing else.</summary>
    public static EnrichmentIdentifiers FromGenes(Func<string, string?> geneForFeature) =>
        new(geneForFeature, new HashSet<string>(StringComparer.Ordinal));

    /// <summary>
    /// Each of <paramref name="featureIds"/> by its gene in <paramref name="genes"/>, or where that names
    /// no symbol, by its accession in <paramref name="accessions"/> (all three index-aligned).
    /// </summary>
    public static EnrichmentIdentifiers Of(IReadOnlyList<string> featureIds, IReadOnlyList<string> genes,
        IReadOnlyList<string> accessions)
    {
        var byId = new Dictionary<string, string>(StringComparer.Ordinal);
        var fromAccession = new HashSet<string>(StringComparer.Ordinal);
        for (var i = 0; i < featureIds.Count; i++)
        {
            if (Enrichment.CleanSymbols(new[] { genes[i] }).Count > 0)
            {
                byId[featureIds[i]] = genes[i];
                continue;
            }

            var acc = i < accessions.Count ? accessions[i] : null;
            var members = Enrichment.CleanSymbols(new[] { acc });
            if (members.Count == 0)
                continue;
            byId[featureIds[i]] = acc!;
            fromAccession.UnionWith(members);
        }

        return new EnrichmentIdentifiers(id => byId.GetValueOrDefault(id), fromAccession);
    }

    /// <summary>
    /// The dataset's features: <see cref="DifferentialDataset.FeatureGenes"/>, else
    /// <see cref="DifferentialDataset.FeatureUniProtAccessions"/>.
    /// </summary>
    public static EnrichmentIdentifiers Of(DifferentialDataset ds) =>
        Of(ds.FeatureIds, ds.FeatureGenes, ds.FeatureUniProtAccessions);

    /// <summary>The identifier (possibly a <c>;</c>-list, for a shared peptide) for a feature, or null when it has none.</summary>
    public string? Get(string featureId) => _identifier(featureId);

    /// <summary>Whether one cleaned identifier is an accession submitted for a feature with no symbol.</summary>
    public bool IsAccession(string identifier) => _accessions.Contains(identifier);
}
