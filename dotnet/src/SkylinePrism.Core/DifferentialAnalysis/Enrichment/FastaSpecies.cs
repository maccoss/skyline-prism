using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;

namespace SkylinePrism.Core.DifferentialAnalysis.Enrichment;

/// <summary>
/// The species a FASTA's headers name: the one more than half of the headers that name a species
/// agree on, as a taxonomy id and/or a scientific name.
/// </summary>
/// <param name="TaxonomyId">The NCBI taxonomy id (UniProt <c>OX=</c>), or null when the headers give none.</param>
/// <param name="ScientificName">The species (UniProt <c>OS=</c>, or NCBI's trailing <c>[Genus species]</c>).</param>
/// <param name="Headers">How many headers named a species.</param>
/// <param name="Agreeing">How many of those named this one.</param>
public sealed record FastaSpecies(int? TaxonomyId, string? ScientificName, int Headers, int Agreeing)
{
    private static readonly Regex Ox = new(@"\bOX=(\d+)", RegexOptions.Compiled);

    // OS= runs to the next UniProt key (OX=, GN=, PE=, SV=) or the end of the line.
    private static readonly Regex Os = new(@"\bOS=(.+?)(?=\s+[A-Z]{2}=|$)", RegexOptions.Compiled);

    // NCBI RefSeq / GenPept: "... protein name [Homo sapiens]" - the last bracketed group on the line.
    private static readonly Regex NcbiSpecies = new(@"\[([^\[\]]+)\]\s*$", RegexOptions.Compiled);

    private static readonly ConcurrentDictionary<string, FastaSpecies?> Cache = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The g:Profiler organism this species is, by taxonomy id first and scientific name second, or
    /// null when <see cref="GProfilerOrganisms"/> does not list it.
    /// </summary>
    public GProfilerOrganism? Organism =>
        (TaxonomyId is { } tax ? GProfilerOrganisms.FindByTaxonomy(tax) : null)
        ?? GProfilerOrganisms.FindByScientificName(ScientificName);

    /// <summary>
    /// <c>Neogale vison, taxonomy 452646</c>: the species as the headers name it, for a report.
    /// </summary>
    public string Describe()
    {
        var parts = new List<string>();
        if (!string.IsNullOrEmpty(ScientificName))
            parts.Add(ScientificName);
        if (TaxonomyId is { } tax)
            parts.Add("taxonomy " + tax.ToString(CultureInfo.InvariantCulture));
        return string.Join(", ", parts);
    }

    /// <summary>
    /// The majority species of the FASTA at <paramref name="path"/>, or null when the file is missing
    /// or unreadable, no header names a species, or no species is named by more than half of them.
    /// </summary>
    /// <remarks>
    /// <para>A majority, as for the UniProt entry names (<see cref="Enrichment.InferOrganism"/>): a
    /// search database carries contaminants and spike-ins from other species, and one yeast enolase
    /// must not decide a mink run.</para>
    /// <para>Read once per file version (path, size, write time) and cached: the pane asks on every
    /// enrichment, and a FASTA can be hundreds of megabytes.</para>
    /// </remarks>
    public static FastaSpecies? Read(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return null;
        FileInfo info;
        try
        {
            info = new FileInfo(path);
            if (!info.Exists)
                return null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return null;
        }

        var key = string.Join("|", info.FullName, info.Length.ToString(CultureInfo.InvariantCulture),
            info.LastWriteTimeUtc.Ticks.ToString(CultureInfo.InvariantCulture));
        return Cache.GetOrAdd(key, _ =>
        {
            try
            {
                return FromHeaders(File.ReadLines(info.FullName).Where(l => l.StartsWith('>')));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        });
    }

    /// <summary>The majority species of these header lines (with or without the leading <c>&gt;</c>).</summary>
    public static FastaSpecies? FromHeaders(IEnumerable<string> headers)
    {
        // Keyed by taxonomy id when a header has one, else by the name: UniProt names a species two
        // ways ("Neovison vison" and "Neogale vison" are one taxonomy id), and the id is the one that
        // does not change.
        var counts = new Dictionary<string, (int? Tax, string? Name, int N)>(StringComparer.OrdinalIgnoreCase);
        var named = 0;
        foreach (var header in headers)
        {
            var (tax, name) = Parse(header);
            if (tax is null && name is null)
                continue;
            named++;
            var key = tax is { } t ? "tax:" + t.ToString(CultureInfo.InvariantCulture) : "name:" + name;
            counts[key] = counts.TryGetValue(key, out var c) ? (c.Tax, c.Name ?? name, c.N + 1) : (tax, name, 1);
        }

        if (named == 0)
            return null;

        // A name-only header (NCBI, or a UniProt line without OX=) counts toward the taxonomy id it
        // names, when another header or PRISM's organism list ties the two: otherwise a database mixing
        // UniProt and NCBI entries for one species splits its votes and loses its majority.
        foreach (var nameKey in counts.Keys.Where(k => k.StartsWith("name:", StringComparison.Ordinal)).ToList())
        {
            var (_, name, n) = counts[nameKey];
            var tax = counts.Values.FirstOrDefault(v => v.Tax is not null
                    && string.Equals(v.Name, name, StringComparison.OrdinalIgnoreCase)).Tax
                ?? GProfilerOrganisms.FindByScientificName(name)?.TaxonomyId;
            var taxKey = tax is { } t ? "tax:" + t.ToString(CultureInfo.InvariantCulture) : null;
            if (taxKey is null || !counts.TryGetValue(taxKey, out var into))
                continue;
            counts[taxKey] = (into.Tax, into.Name, into.N + n);
            counts.Remove(nameKey);
        }

        var top = counts.Values.OrderByDescending(v => v.N).First();
        return top.N * 2 > named ? new FastaSpecies(top.Tax, top.Name, named, top.N) : null;
    }

    private static (int? Tax, string? Name) Parse(string header)
    {
        int? tax = null;
        string? name = null;
        var ox = Ox.Match(header);
        if (ox.Success && int.TryParse(ox.Groups[1].Value, NumberStyles.None, CultureInfo.InvariantCulture, out var t))
            tax = t;
        var os = Os.Match(header);
        if (os.Success)
            name = os.Groups[1].Value.Trim();
        else if (NcbiSpecies.Match(header) is { Success: true } ncbi)
            name = ncbi.Groups[1].Value.Trim();
        return (tax, string.IsNullOrEmpty(name) ? null : name);
    }
}
