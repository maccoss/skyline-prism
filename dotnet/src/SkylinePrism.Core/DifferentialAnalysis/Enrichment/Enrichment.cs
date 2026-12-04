using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace SkylinePrism.Core.DifferentialAnalysis.Enrichment;

/// <summary>Transport for a JSON POST; injectable so callers/tests avoid the network.</summary>
public interface IJsonPoster
{
    /// <summary>POST <paramref name="payload"/> as JSON to <paramref name="url"/> and return the parsed response root.</summary>
    JsonElement Post(string url, IReadOnlyDictionary<string, object?> payload);
}

/// <summary>Which direction of change counts as a significant hit for enrichment.</summary>
public enum EnrichmentDirection
{
    Both,
    Up,
    Down,
}

/// <summary>One over-representation term from g:Profiler.</summary>
public sealed record EnrichmentTerm(
    string Source,
    string TermId,
    string TermName,
    double PValue,
    int TermSize,
    int QuerySize,
    int IntersectionSize,
    int DomainSize,
    double FoldEnrichment,
    IReadOnlyList<string> IntersectingGenes)
{
    /// <summary>
    /// Which hit list the term came from: features higher in B (<see cref="EnrichmentDirection.Up"/>),
    /// lower in B (<see cref="EnrichmentDirection.Down"/>), or both pooled.
    /// </summary>
    public EnrichmentDirection Direction { get; init; } = EnrichmentDirection.Both;
}

/// <summary>One g:Profiler query of an <see cref="EnrichmentRun"/>: its direction and how many genes it sent.</summary>
public sealed record EnrichmentQuery(EnrichmentDirection Direction, int SignificantGenes, int Terms)
{
    /// <summary>
    /// Under <see cref="EnrichmentRun.OrthologTarget"/>, how many of the
    /// <see cref="SignificantGenes"/> have an ortholog there and were submitted; null when the run
    /// queried the organism's own annotations.
    /// </summary>
    public int? OrthologsMapped { get; init; }
}

/// <summary>
/// What <see cref="Enrichment.RunByDirection(DifferentialResult, EnrichmentIdentifiers, SignificanceRule, bool, string, string, IJsonPoster, string?)"/>
/// did: the organism, how the proteins were named to g:Profiler, the background size, one entry per
/// query, and every term found, each tagged with its <see cref="EnrichmentTerm.Direction"/>.
/// </summary>
/// <param name="Organism">The g:Profiler organism the features come from (<c>nvison</c>).</param>
/// <param name="OrganismSource">Where <paramref name="Organism"/> came from, in words a report prints.</param>
/// <param name="Pooled">One query of every hit, rather than one per direction.</param>
/// <param name="Background">The genes of the statistical domain: every tested feature's identifier,
/// or under <see cref="OrthologTarget"/> their distinct orthologs.</param>
/// <param name="Queries">One per direction queried.</param>
/// <param name="Terms">Every term found.</param>
public sealed record EnrichmentRun(
    string Organism,
    string OrganismSource,
    bool Pooled,
    int Background,
    IReadOnlyList<EnrichmentQuery> Queries,
    IReadOnlyList<EnrichmentTerm> Terms)
{
    /// <summary>The genes submitted across every query.</summary>
    public int SignificantGenes => Queries.Sum(q => q.SignificantGenes);

    /// <summary>
    /// The organism whose annotations were queried through g:Orth orthologs (<c>hsapiens</c>), or
    /// null when <see cref="Organism"/>'s own annotations were.
    /// </summary>
    public string? OrthologTarget { get; init; }

    /// <summary>The tested features' distinct identifiers - what g:Orth was asked about under <see cref="OrthologTarget"/>.</summary>
    public int Identifiers { get; init; }

    /// <summary>Of <see cref="Identifiers"/>, those submitted as a UniProt accession because the feature has no gene symbol.</summary>
    public int ByAccession { get; init; }

    /// <summary>Under <see cref="OrthologTarget"/>, how many of <see cref="Identifiers"/> have an ortholog there.</summary>
    public int OrthologsMapped { get; init; }

    /// <summary>The organism g:GOSt was run in: <see cref="OrthologTarget"/> when set, else <see cref="Organism"/>.</summary>
    public string QueriedOrganism => OrthologTarget ?? Organism;

    /// <summary>
    /// The mode in a sentence a report and the status line print: which organism's annotations, and
    /// how the proteins reached them.
    /// </summary>
    public string DescribeMode()
    {
        var naming = ByAccession == 0
            ? "proteins named by gene symbol"
            : $"proteins named by gene symbol, or by UniProt accession where they have none ({ByAccession} of {Identifiers})";
        return OrthologTarget is null
            ? $"Mode: native - {Organism}'s own g:Profiler annotations; {naming}."
            : $"Mode: orthologs - {OrthologsMapped} of {Identifiers} tested {Organism} identifiers have a "
              + $"{OrthologTarget} ortholog (g:Orth) and were tested against {OrthologTarget} annotations; "
              + $"the rest are left out of both the hits and the background; {naming}.";
    }
}

/// <summary>One gene's novelty classification against Open Targets association scores.</summary>
public sealed record NoveltyRow(string Gene, double? AssocScore, string Status);

/// <summary>
/// Functional-enrichment and target-novelty helpers, ported from the PRISM Differential Explorer:
/// gene-symbol cleaning, g:Profiler over-representation analysis, Open Targets disease search and
/// associated-target scores, and novelty classification. HTTP is injected via
/// <see cref="IJsonPoster"/>. The enrichment universe is the tested proteome (not the genome), which
/// matters in proteomics where the detectable proteome is a biased slice.
/// </summary>
public static class Enrichment
{
    public const string GProfilerUrl = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/";
    public const string OpenTargetsUrl = "https://api.platform.opentargets.org/api/v4/graphql";

    /// <summary>
    /// The g:Profiler sources queried when none are named - public so a report records the set that
    /// was actually queried rather than a copy of it.
    /// </summary>
    public static IReadOnlyList<string> DefaultSources { get; } = new[] { "GO:BP", "GO:MF", "GO:CC", "REAC", "KEGG" };
    // Every list delimiter except "/", which is split last (see CleanSymbols).
    private static readonly Regex ListSplit = new(@"[;,|\s]+", RegexOptions.Compiled);

    /// <summary>
    /// De-duplicate and stringify gene symbols (order preserving), splitting delimited multi-gene
    /// fields on <c>; , / |</c> and whitespace and dropping empty values and every placeholder
    /// <see cref="IO.NamePlaceholder"/> knows - "NA", "nan", "none" and the rest. Real HGNC symbols
    /// contain none of those characters, so a delimited value must be split before use.
    /// </summary>
    public static List<string> CleanSymbols(IEnumerable<string?> genes)
    {
        var outList = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var g in genes)
        {
            if (string.IsNullOrWhiteSpace(g))
                continue;
            // Two passes, because "/" is both a list delimiter and part of placeholders: "N/A" split
            // on "/" is the two "symbols" N and A. So split on everything else first, drop the
            // placeholders among those members, and only then split what is left on "/". Cleaning
            // ";" members alone before one combined split missed a placeholder after any other
            // delimiter: "ALB,N/A" gave ALB, N and A.
            foreach (var member in ListSplit.Split(g.Trim()))
            {
                if (IO.NamePlaceholder.Is(member))
                    continue;
                // A placeholder can also be "/"-joined to a symbol ("ALB/N/A"), so two neighbouring
                // pieces that together make one ("N" + "A") are dropped as a pair.
                var pieces = member.Split('/');
                for (var k = 0; k < pieces.Length; k++)
                {
                    if (k + 1 < pieces.Length && IO.NamePlaceholder.Is(pieces[k] + "/" + pieces[k + 1]))
                    {
                        k++;
                        continue;
                    }
                    var s = pieces[k].Trim();
                    if (IO.NamePlaceholder.Is(s) || seen.Contains(s))
                        continue;
                    seen.Add(s);
                    outList.Add(s);
                }
            }
        }

        return outList;
    }

    /// <summary>
    /// Significant + background gene symbols from a differential result. Background is the genes of all
    /// tested features (the enrichment universe); significant is the genes of features passing the
    /// adjusted-p and log-fold-change cutoffs, filtered by <paramref name="direction"/>.
    /// <paramref name="geneForFeature"/> maps a feature id to its gene (null when unmapped).
    /// </summary>
    public static (List<string> Significant, List<string> Background) SigAndBackgroundGenes(
        DifferentialResult res, Func<string, string?> geneForFeature, double qCut, double lfcCut,
        EnrichmentDirection direction = EnrichmentDirection.Both)
        => SigAndBackgroundGenes(res, geneForFeature,
            new SignificanceRule { PThreshold = qCut, Log2FcThreshold = lfcCut }, direction);

    /// <summary>
    /// <see cref="SigAndBackgroundGenes(DifferentialResult, Func{string, string}, double, double, EnrichmentDirection)"/>
    /// under an explicit <see cref="SignificanceRule"/>, so the genes submitted are exactly the
    /// volcano's hits - for a separate up or down query, exactly its red or its blue points.
    /// </summary>
    public static (List<string> Significant, List<string> Background) SigAndBackgroundGenes(
        DifferentialResult res, Func<string, string?> geneForFeature, SignificanceRule rule,
        EnrichmentDirection direction = EnrichmentDirection.Both)
        => (SignificantGenes(res, geneForFeature, rule, direction), BackgroundGenes(res, geneForFeature));

    /// <summary>The enrichment universe: the genes of every tested feature.</summary>
    private static List<string> BackgroundGenes(DifferentialResult res, Func<string, string?> geneForFeature) =>
        CleanSymbols(res.Rows.Select(r => geneForFeature(r.FeatureId)));

    /// <summary>The genes of the features passing <paramref name="rule"/> and moving in <paramref name="direction"/>.</summary>
    private static List<string> SignificantGenes(DifferentialResult res, Func<string, string?> geneForFeature,
        SignificanceRule rule, EnrichmentDirection direction)
    {
        bool Passes(DifferentialRow r)
        {
            if (!rule.IsSignificant(r))
                return false;
            return direction switch
            {
                EnrichmentDirection.Up => r.LogFc > 0,
                EnrichmentDirection.Down => r.LogFc < 0,
                _ => true,
            };
        }

        return CleanSymbols(res.Rows.Where(Passes).Select(r => geneForFeature(r.FeatureId)));
    }

    /// <summary>g:Profiler's ortholog service (g:Orth): one organism's genes to another's.</summary>
    public const string GOrthUrl = "https://biit.cs.ut.ee/gprofiler/api/orth/orth/";

    /// <summary>
    /// UniProt species mnemonics (the part after the underscore in an entry name such as
    /// <c>ICAM1_MOUSE</c>) and the g:Profiler organism id each maps to.
    /// </summary>
    /// <remarks>
    /// Every id was checked against g:Profiler's own organism list
    /// (<c>/api/util/organisms_list/</c>) by scientific name, so a code here is never sent as an
    /// organism g:Profiler does not have. A species g:Profiler carries in several strains or breeds
    /// maps to the reference one (<c>sscrofa</c>, not a breed assembly). A code missing here is not
    /// queried as some other species: <see cref="ResolveOrganism"/> skips enrichment and says why,
    /// and <c>--organism</c> names any g:Profiler organism directly.
    /// </remarks>
    public static IReadOnlyDictionary<string, string> OrganismBySpeciesCode { get; } =
        new Dictionary<string, string>(StringComparer.Ordinal)
        {
            // Model organisms.
            ["HUMAN"] = "hsapiens",
            ["MOUSE"] = "mmusculus",
            ["RAT"] = "rnorvegicus",
            ["DANRE"] = "drerio",
            ["DROME"] = "dmelanogaster",
            ["CAEEL"] = "celegans",
            ["YEAST"] = "scerevisiae",
            ["SCHPO"] = "spombe",
            ["ARATH"] = "athaliana",
            ["XENTR"] = "xtropicalis",
            ["CHICK"] = "ggallus",
            // Primates.
            ["MACMU"] = "mmulatta",
            ["MACFA"] = "mfascicularis",
            ["PANTR"] = "ptroglodytes",
            ["PANPA"] = "ppaniscus",
            ["GORGO"] = "ggorilla",
            ["PONAB"] = "pabelii",
            ["NOMLE"] = "nleucogenys",
            ["PAPAN"] = "panubis",
            ["CHLSB"] = "csabaeus",
            ["RHIRO"] = "rroxellana",
            ["CALJA"] = "cjacchus",
            ["MICMU"] = "mmurinus",
            ["OTOGA"] = "ogarnettii",
            // Carnivores - the zoo and wildlife species among them.
            ["CANLF"] = "clfamiliaris",
            ["VULVU"] = "vvulpes",
            ["FELCA"] = "fcatus",
            ["NEOVI"] = "nvison",
            ["MUSPF"] = "mpfuro",
            ["URSMA"] = "umaritimus",
            ["AILME"] = "amelanoleuca",
            // Hoofed animals, whales and other mammals.
            ["BOVIN"] = "btaurus",
            ["BISBI"] = "bbbison",
            ["SHEEP"] = "oaries",
            ["CAPHI"] = "chircus",
            ["PIG"] = "sscrofa",
            ["HORSE"] = "ecaballus",
            ["EQUAS"] = "easinus",
            ["CAMDR"] = "cdromedarius",
            ["VICPA"] = "vpacos",
            ["TURTR"] = "ttruncatus",
            ["PHOSI"] = "psinus",
            ["BALMU"] = "bmusculus",
            ["DELLE"] = "dleucas",
            ["MONMO"] = "mmonoceros",
            ["PHYMC"] = "pcatodon",
            ["LOXAF"] = "lafricana",
            ["PROCA"] = "pcapensis",
            ["ECHTE"] = "etelfairi",
            ["DASNO"] = "dnovemcinctus",
            ["CHOHO"] = "choffmanni",
            ["ERIEU"] = "eeuropaeus",
            ["SORAR"] = "saraneus",
            ["MYOLU"] = "mlucifugus",
            ["PTEVA"] = "pvampyrus",
            ["TUPBE"] = "tbelangeri",
            // Rodents and rabbits.
            ["RABIT"] = "ocuniculus",
            ["OCHPR"] = "oprinceps",
            ["MUSPA"] = "mpahari",
            ["MUSCR"] = "mcaroli",
            ["PERMB"] = "pmbairdii",
            ["CRIGR"] = "cgchok1gshd",
            ["MESAU"] = "mauratus",
            ["CAVPO"] = "cporcellus",
            ["HETGA"] = "hgfemale",
            ["CHILA"] = "clanigera",
            ["OCTDE"] = "odegus",
            ["JACJA"] = "jjaculus",
            ["NANGA"] = "ngalili",
            ["DIPOR"] = "dordii",
            ["MARMM"] = "mmmarmota",
            // Marsupials and monotremes.
            ["MONDO"] = "mdomestica",
            ["SARHA"] = "sharrisii",
            ["ORNAN"] = "oanatinus",
            // Birds and reptiles.
            ["MELGA"] = "mgallopavo",
            ["ANAPL"] = "aplatyrhynchos",
            ["TAEGU"] = "tguttata",
            ["ANOCA"] = "acarolinensis",
            ["PELSI"] = "psinensis",
            // Fish and other chordates.
            ["ORYLA"] = "olatipes",
            ["TAKRU"] = "trubripes",
            ["TETNG"] = "tnigroviridis",
            ["GASAC"] = "gaculeatus",
            ["ONCMY"] = "omykiss",
            ["SALSA"] = "ssalar",
            ["ICTPU"] = "ipunctatus",
            ["GADMO"] = "gmorhua",
            ["ORENI"] = "oniloticus",
            ["POEFO"] = "pformosa",
            ["XIPMA"] = "xmaculatus",
            ["ASTMX"] = "amexicanus",
            ["NOTFU"] = "nfurzeri",
            ["LEPOC"] = "loculatus",
            ["LATCH"] = "lchalumnae",
            ["PETMA"] = "pmarinus",
            ["CIOIN"] = "cintestinalis",
            ["CIOSA"] = "csavignyi",
            // Insects.
            ["ANOGA"] = "agambiae",
            ["AEDAE"] = "aalvpagwg",
            ["APIME"] = "amellifera",
            ["BOMMO"] = "bmgca030269925v1rs",
            // Plants.
            ["ORYSJ"] = "osativa",
            ["MAIZE"] = "zmays",
            ["SOYBN"] = "gmax",
            ["SOLLC"] = "slycopersicum",
            ["VITVI"] = "vvinifera",
        };

    /// <summary>
    /// The g:Profiler organism the features come from, read off their UniProt entry names
    /// (<c>ICAM1_MOUSE</c> -> <c>mmusculus</c>): the species code most of them carry, or null when
    /// none carries a known code or no code is a clear majority.
    /// </summary>
    /// <remarks>
    /// <para>Up to now every query went to g:Profiler as <c>hsapiens</c>. g:Profiler matches symbols
    /// without regard to case, so mouse symbols mostly landed on their human namesakes and the result
    /// looked plausible - but annotations were the human ones, and mouse-only genes fell out of both
    /// the query and the background without a word.</para>
    /// <para>A majority rather than the first name, because a search database carries contaminants
    /// from other species (human keratins and trypsin in a mouse run, yeast enolase as a spike-in).
    /// Only the first entry of a <c>;</c>-separated group is read, for the same reason: a shared
    /// group's other members say nothing the leading one does not.</para>
    /// <para>The majority is taken over EVERY species code, mapped or not, and only the winner is
    /// mapped. Dropping the codes this table does not know first would let a contaminant decide: a
    /// <c>_XENLA</c> run with one mouse keratin would be queried as mouse and reported as inferred.
    /// An unmapped winner gives null, so the caller skips enrichment and says so.</para>
    /// </remarks>
    public static string? InferOrganism(IEnumerable<string?> entryNames) =>
        MajoritySpeciesCode(entryNames) is { } code ? OrganismBySpeciesCode.GetValueOrDefault(code) : null;

    /// <summary>
    /// The species code (<c>MOUSE</c>, <c>XENTR</c>) carried by more than half of the entry names that
    /// carry one, whether or not <see cref="OrganismBySpeciesCode"/> maps it; null when none does.
    /// </summary>
    private static string? MajoritySpeciesCode(IEnumerable<string?> entryNames)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        var withCode = 0;
        foreach (var raw in entryNames)
        {
            if (string.IsNullOrWhiteSpace(raw))
                continue;
            var name = raw.Split(';')[0].Trim();
            var underscore = name.LastIndexOf('_');
            if (underscore <= 0 || underscore == name.Length - 1)
                continue;
            var code = name[(underscore + 1)..].ToUpperInvariant();
            if (!IsSpeciesCode(code))
                continue;
            withCode++;
            counts[code] = counts.GetValueOrDefault(code) + 1;
        }

        if (withCode == 0)
            return null;
        var (top, n) = counts.OrderByDescending(kv => kv.Value).Select(kv => (kv.Key, kv.Value)).First();
        return n * 2 > withCode ? top : null;
    }

    /// <summary>
    /// Whether a token has the shape of a UniProt species mnemonic: 3 to 5 letters or digits, at least
    /// one a letter (<c>MOUSE</c>, <c>RAT</c>, <c>9ACTN</c>). Keeps an accession behind a contaminant
    /// prefix (<c>CON__P12345</c>) or a free-text suffix from being counted as a species.
    /// </summary>
    private static bool IsSpeciesCode(string code) =>
        code.Length is >= 3 and <= 5 && code.All(char.IsAsciiLetterOrDigit) && code.Any(char.IsAsciiLetter);

    /// <summary>
    /// The organism to query: <paramref name="requested"/> when given, else the one inferred from
    /// <paramref name="entryNames"/>, else null - enrichment is then skipped, and
    /// <paramref name="source"/> is the reason. Otherwise <paramref name="source"/> says where the
    /// organism came from, in words a report can print.
    /// </summary>
    /// <remarks>
    /// <para>Null rather than human. Querying an unknown species as <c>hsapiens</c> is what made
    /// mouse runs look plausible while reporting human annotations (see
    /// <see cref="InferOrganism"/>), and for a non-model species it is worse: g:Profiler matches
    /// the symbols it can by name, drops the rest, and the result reads as an enrichment of that
    /// species. A report that says enrichment was not run, and why, cannot be mistaken for one.</para>
    /// <para>The same for a run with no species code at all: nothing says which species it is, so
    /// nothing says human either. Name it with <c>--organism</c>; to reach human annotations
    /// deliberately, add <c>--enrichment-orthologs hsapiens</c> to that - g:Orth needs the source
    /// organism too, so orthologs alone do not stand in for it.</para>
    /// </remarks>
    public static string? ResolveOrganism(string? requested, IEnumerable<string?> entryNames, out string source) =>
        ResolveOrganism(requested, entryNames, fastaPath: null, out source);

    /// <summary>
    /// As <see cref="ResolveOrganism(string?, IEnumerable{string?}, out string)"/>, then, when no entry
    /// name carries a species code, the species the run's FASTA headers name (<see cref="FastaSpecies"/>):
    /// UniProt's <c>OX=</c> taxonomy id or <c>OS=</c>, or NCBI's trailing <c>[Genus species]</c>.
    /// </summary>
    /// <remarks>
    /// The entry names come first because they are what was measured: the FASTA is the whole search
    /// database, and its majority species is the run's only when the run was searched against one
    /// species. The headers are the fallback for a database whose names carry no UniProt species
    /// code - NCBI RefSeq, Ensembl, or a lab's own - and whose proteins otherwise say nothing about
    /// species.
    /// </remarks>
    public static string? ResolveOrganism(string? requested, IEnumerable<string?> entryNames, string? fastaPath,
        out string source)
    {
        if (!string.IsNullOrWhiteSpace(requested))
        {
            source = "as requested";
            return requested.Trim();
        }

        var code = MajoritySpeciesCode(entryNames);
        if (code is not null && OrganismBySpeciesCode.TryGetValue(code, out var inferred))
        {
            source = $"inferred from the UniProt entry names (_{code})";
            return inferred;
        }

        // Only when the names carry no species code at all. A code with no organism mapped still says
        // which species was measured, and the FASTA's majority can be another one - a combined
        // database's larger half, or its contaminants - which this must not substitute for it.
        var fasta = code is null ? FastaSpecies.Read(fastaPath) : null;
        if (fasta?.Organism is { } fromFasta)
        {
            source = $"inferred from the FASTA headers ({fasta.Describe()})";
            return fromFasta.Id;
        }

        // Read on the pane's status line as well as in a report and on the console, so it names
        // both ways out: the pane's Organism box and the command-line flag.
        const string nameIt = "choose it in the Differential pane's Organism box or name it with --organism";
        if (code is not null)
        {
            source = $"most protein names are _{code}, a species with no g:Profiler organism mapped here, so "
                     + "enrichment was not run rather than query another species' annotations; if g:Profiler "
                     + "carries it, " + nameIt;
        }
        else if (fasta is not null)
        {
            source = $"the FASTA headers name {fasta.Describe()}, which has no g:Profiler organism mapped "
                     + "here, so enrichment was not run rather than query another species' annotations; if "
                     + "g:Profiler carries it, " + nameIt;
        }
        else
        {
            source = "the organism is unknown - no protein name carries a UniProt species code (such as _MOUSE)"
                     + (string.IsNullOrWhiteSpace(fastaPath) ? "" : " and the FASTA headers name no one species")
                     + " - so enrichment was not run rather than assume human; " + nameIt;
        }
        return null;
    }

    /// <summary>The token for a direction choice, as <c>--enrichment-direction</c> takes it and a report records it.</summary>
    public static string DirectionToken(bool pooled) => pooled ? "pooled" : "separate";

    /// <summary>
    /// Parse <c>--enrichment-direction</c>: <c>separate</c> (the default - up and down as two
    /// queries) or <c>pooled</c> (one query of every hit). Returns whether it is pooled.
    /// </summary>
    public static bool ParseDirectionToken(string? token) => (token ?? "separate").Trim().ToLowerInvariant() switch
    {
        "separate" or "separately" => false,
        "pooled" or "both" => true,
        var other => throw new ArgumentException(
            $"--enrichment-direction must be separate or pooled, not '{other}'."),
    };

    /// <summary>
    /// The color for a direction - red for higher in B, blue for lower, green when pooled - shared by
    /// the enrichment bars and the volcano's hits, in the pane and the report, so a red bar and a red
    /// point mean the same thing everywhere.
    /// </summary>
    public static string DirectionColor(EnrichmentDirection direction) => direction switch
    {
        EnrichmentDirection.Up => "#d62728",
        EnrichmentDirection.Down => "#1f77b4",
        _ => "#2ca02c",
    };

    /// <summary>
    /// What one direction's hit list is, named after arm B: "higher in KO" - or, under an interaction,
    /// where the sign is a difference between slopes, "rising faster in KO".
    /// </summary>
    public static string DescribeDirection(EnrichmentDirection direction, string bLabel, bool interaction = false) =>
        direction switch
        {
            EnrichmentDirection.Up => interaction ? $"rising faster in {bLabel}" : $"higher in {bLabel}",
            EnrichmentDirection.Down => interaction ? $"rising slower in {bLabel}" : $"lower in {bLabel}",
            _ => "either direction (pooled)",
        };

    /// <summary>
    /// Run enrichment for a contrast's hits: by default as two queries - the features higher in B and
    /// those lower in B - or, with <paramref name="pooled"/>, as one query of every hit.
    /// </summary>
    /// <remarks>
    /// <para>Separate is the default because pooling hides the biology it is meant to find. A pathway
    /// whose members all go up shares a pooled list with an unrelated one whose members all go down,
    /// each diluting the other's over-representation; and a pooled term cannot say which way its
    /// genes moved, which is usually the first question about it.</para>
    /// <para>Both queries share one background - every tested feature - so their p-values are on the
    /// same footing. A direction with no hits is recorded with zero genes and no request is sent.</para>
    /// </remarks>
    public static EnrichmentRun RunByDirection(DifferentialResult res, Func<string, string?> geneForFeature,
        SignificanceRule rule, bool pooled, string organism, string organismSource, IJsonPoster poster) =>
        RunByDirection(res, EnrichmentIdentifiers.FromGenes(geneForFeature), rule, pooled, organism,
            organismSource, poster);

    /// <summary>
    /// <see cref="RunByDirection(DifferentialResult, Func{string, string}, SignificanceRule, bool, string, string, IJsonPoster)"/>
    /// over each feature's <see cref="EnrichmentIdentifiers"/> - its gene symbol, or its UniProt
    /// accession where it has none - and, with <paramref name="orthologTarget"/>, through g:Orth: every
    /// tested identifier is mapped to its orthologs in that organism, the hits and the background both
    /// become those orthologs, and g:GOSt runs there.
    /// </summary>
    /// <remarks>
    /// <para>Orthologs are one request for the whole background, because the hits are a subset of it:
    /// each direction's query is then read off the same map, so a hit and the background never
    /// disagree about a gene's ortholog. An identifier with no ortholog leaves both the hits and the
    /// background, which keeps the domain honest - a background the hits cannot reach would inflate
    /// every term - and the run counts how many did (<see cref="EnrichmentRun.OrthologsMapped"/>).</para>
    /// <para>The terms' <see cref="EnrichmentTerm.IntersectingGenes"/> are the identifiers this side
    /// submitted, not the target's gene ids, so a term still names the proteins that were measured.</para>
    /// </remarks>
    public static EnrichmentRun RunByDirection(DifferentialResult res, EnrichmentIdentifiers identifiers,
        SignificanceRule rule, bool pooled, string organism, string organismSource, IJsonPoster poster,
        string? orthologTarget = null)
    {
        if (string.Equals(orthologTarget, organism, StringComparison.Ordinal))
            orthologTarget = null;
        var directions = pooled
            ? new[] { EnrichmentDirection.Both }
            : new[] { EnrichmentDirection.Up, EnrichmentDirection.Down };
        var queries = new List<EnrichmentQuery>(directions.Length);
        var terms = new List<EnrichmentTerm>();
        // Built once and shared: it is every tested gene whichever direction is queried.
        var background = BackgroundGenes(res, identifiers.Get);
        var byAccession = background.Count(identifiers.IsAccession);

        // Under orthologs: source identifier -> its target genes.
        Dictionary<string, List<string>>? orthologs = null;
        List<string> domain = background;
        if (orthologTarget is not null)
        {
            orthologs = Orthologs(background, organism, orthologTarget, poster);
            domain = ToTargets(background, orthologs);
        }

        foreach (var direction in directions)
        {
            var sig = SignificantGenes(res, identifiers.Get, rule, direction);
            var submitted = orthologs is null ? sig : ToTargets(sig, orthologs);
            // Back from target genes to the identifiers they stand for, over THIS query's hits only: a
            // background identifier sharing an ortholog with a hit is not a member of the hit's term.
            var sourceOf = orthologs is null ? null : SourcesOf(sig, orthologs);
            var found = submitted.Count == 0
                ? new List<EnrichmentTerm>()
                : Gost(submitted, domain, poster, DefaultSources, orthologTarget ?? organism, 0.05, sourceOf)
                    .Select(t => t with { Direction = direction }).ToList();
            queries.Add(new EnrichmentQuery(direction, sig.Count, found.Count)
            {
                OrthologsMapped = orthologs is null ? null : sig.Count(orthologs.ContainsKey),
            });
            terms.AddRange(found);
        }

        return new EnrichmentRun(organism, organismSource, pooled, domain.Count, queries, terms)
        {
            OrthologTarget = orthologTarget,
            Identifiers = background.Count,
            ByAccession = byAccession,
            OrthologsMapped = orthologs?.Count ?? 0,
        };
    }

    /// <summary>Each target gene of <paramref name="identifiers"/> and the identifiers among them it is an ortholog of.</summary>
    private static Dictionary<string, List<string>> SourcesOf(IEnumerable<string> identifiers,
        Dictionary<string, List<string>> orthologs)
    {
        var sourceOf = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var id in identifiers)
            if (orthologs.TryGetValue(id, out var targets))
                foreach (var t in targets)
                {
                    if (!sourceOf.TryGetValue(t, out var list))
                        sourceOf[t] = list = new List<string>();
                    if (!list.Contains(id, StringComparer.Ordinal))
                        list.Add(id);
                }
        return sourceOf;
    }

    /// <summary>The distinct target genes of <paramref name="identifiers"/>, in order; identifiers without one drop out.</summary>
    private static List<string> ToTargets(IEnumerable<string> identifiers, Dictionary<string, List<string>> orthologs)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var targets = new List<string>();
        foreach (var id in identifiers)
            if (orthologs.TryGetValue(id, out var genes))
                foreach (var g in genes)
                    if (seen.Add(g))
                        targets.Add(g);
        return targets;
    }

    /// <summary>
    /// g:Orth: each of <paramref name="identifiers"/> (gene symbols or UniProt accessions of
    /// <paramref name="organism"/>) and the Ensembl gene ids of its orthologs in
    /// <paramref name="target"/>. An identifier with none - unknown to g:Profiler, or with no
    /// ortholog - is absent from the map.
    /// </summary>
    /// <remarks>
    /// Ensembl ids rather than the orthologs' names, because the ids are what g:GOSt maps without
    /// ambiguity: two source genes whose orthologs share a symbol stay two genes, and nothing
    /// depends on the target's naming of a gene.
    /// </remarks>
    public static Dictionary<string, List<string>> Orthologs(IReadOnlyList<string> identifiers, string organism,
        string target, IJsonPoster poster)
    {
        var map = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        if (identifiers.Count == 0)
            return map;

        var data = poster.Post(GOrthUrl, new Dictionary<string, object?>
        {
            ["organism"] = organism,
            ["target"] = target,
            ["query"] = identifiers.ToList(),
        });
        if (data.ValueKind != JsonValueKind.Object || !data.TryGetProperty("result", out var result)
            || result.ValueKind != JsonValueKind.Array)
            return map;

        foreach (var row in result.EnumerateArray())
        {
            var incoming = GetString(row, "incoming");
            var gene = GetString(row, "ortholog_ensg");
            // g:Orth reports "no ortholog" as a row whose id is N/A (or null), not as a missing row.
            if (incoming.Length == 0 || IO.NamePlaceholder.Is(gene))
                continue;
            if (!map.TryGetValue(incoming, out var genes))
                map[incoming] = genes = new List<string>();
            if (!genes.Contains(gene, StringComparer.Ordinal))
                genes.Add(gene);
        }

        return map;
    }

    /// <summary>
    /// g:Profiler g:GOSt over-representation analysis. Returns terms sorted by p-value, or empty when
    /// the query is empty or nothing is enriched. A non-empty <paramref name="background"/> is sent as a
    /// custom statistical domain (recommended for proteomics).
    /// </summary>
    /// <remarks>
    /// The genes may be gene symbols, UniProt accessions or a mix: g:Profiler maps each identifier on
    /// its own, whatever its namespace, so a protein with no symbol is still found by its accession.
    /// </remarks>
    public static List<EnrichmentTerm> GProfiler(IEnumerable<string?> genes,
        IEnumerable<string?>? background, IJsonPoster poster, string[]? sources = null,
        string organism = "hsapiens", double userThreshold = 0.05) =>
        Gost(CleanSymbols(genes), CleanSymbols(background ?? Enumerable.Empty<string?>()), poster,
            sources ?? DefaultSources, organism, userThreshold, null);

    /// <summary>
    /// <see cref="GProfiler"/> over identifiers already cleaned. <paramref name="sourceOf"/>, when given,
    /// renames each term's member genes - the target-organism ids an ortholog query submitted - back to
    /// the identifiers they came from.
    /// </summary>
    private static List<EnrichmentTerm> Gost(List<string> query, List<string> bg, IJsonPoster poster,
        IEnumerable<string> sources, string organism, double userThreshold,
        IReadOnlyDictionary<string, List<string>>? sourceOf)
    {
        if (query.Count == 0)
            return new List<EnrichmentTerm>();

        var payload = new Dictionary<string, object?>
        {
            ["organism"] = organism,
            ["query"] = query,
            ["sources"] = sources.ToList(),
            ["user_threshold"] = userThreshold,
            ["significance_threshold_method"] = "g_SCS",
            // Ask for the per-gene evidence so each term can report WHICH of the query's genes it
            // contains - that is what lets the UI show a term's member proteins. It makes the response
            // larger (one evidence-code list per query gene per term), which is why it was off before.
            ["no_evidences"] = false,
        };

        if (bg.Count > 0)
        {
            payload["background"] = bg;
            payload["domain_scope"] = "custom_annotated";
        }

        var data = poster.Post(GProfilerUrl, payload);
        if (data.ValueKind != JsonValueKind.Object || !data.TryGetProperty("result", out var result)
            || result.ValueKind != JsonValueKind.Array)
            return new List<EnrichmentTerm>();

        // Each term's `intersections` is a list aligned to the query's genes (in ensg order); a
        // non-empty evidence list at position j means query gene j is in that term. Recover the input
        // symbols from meta.genes_metadata.query.<the one query>: `ensgs` is that order, `mapping` is
        // {input symbol -> [ensg]}, inverted here to name each hit.
        var (ensgOrder, ensgToSymbol) = ReadQueryGeneMap(data);

        var terms = new List<EnrichmentTerm>();
        foreach (var t in result.EnumerateArray())
        {
            var termSize = GetInt(t, "term_size");
            var querySize = GetInt(t, "query_size");
            var intersection = GetInt(t, "intersection_size");
            var domainSize = GetInt(t, "effective_domain_size");
            var denom = domainSize != 0 ? (double)termSize / domainSize : 0.0;
            var fold = denom != 0.0 ? (double)intersection / querySize / denom : double.NaN;
            terms.Add(new EnrichmentTerm(
                GetString(t, "source"), GetString(t, "native"), GetString(t, "name"),
                GetDouble(t, "p_value"), termSize, querySize, intersection, domainSize, fold,
                Renamed(IntersectingGenesOf(t, ensgOrder, ensgToSymbol), sourceOf)));
        }

        return terms.OrderBy(x => x.PValue).ToList();
    }

    /// <summary>
    /// The query's gene order and an ensg-&gt;input-symbol map from
    /// <c>meta.genes_metadata.query</c>. Empty when the response carries no evidence (e.g.
    /// <c>no_evidences=true</c>, or a minimal test stub), in which case terms report no member genes.
    /// </summary>
    private static (string[] EnsgOrder, Dictionary<string, string> EnsgToSymbol) ReadQueryGeneMap(
        JsonElement data)
    {
        if (!TryNavigate(data, out var query, "meta", "genes_metadata", "query")
            || query.ValueKind != JsonValueKind.Object)
            return (Array.Empty<string>(), new Dictionary<string, string>(StringComparer.Ordinal));

        // One query was sent (an unnamed list becomes "query_1"); take the first regardless of name.
        foreach (var q in query.EnumerateObject())
        {
            var ensgs = q.Value.TryGetProperty("ensgs", out var e) && e.ValueKind == JsonValueKind.Array
                ? e.EnumerateArray().Select(x => x.GetString() ?? string.Empty).ToArray()
                : Array.Empty<string>();

            var ensgToSymbol = new Dictionary<string, string>(StringComparer.Ordinal);
            if (q.Value.TryGetProperty("mapping", out var mapping) && mapping.ValueKind == JsonValueKind.Object)
                foreach (var sym in mapping.EnumerateObject())
                    if (sym.Value.ValueKind == JsonValueKind.Array)
                        foreach (var g in sym.Value.EnumerateArray())
                            if (g.ValueKind == JsonValueKind.String)
                                ensgToSymbol[g.GetString()!] = sym.Name;

            return (ensgs, ensgToSymbol);
        }

        return (Array.Empty<string>(), new Dictionary<string, string>(StringComparer.Ordinal));
    }

    /// <summary>
    /// <paramref name="genes"/> with each one replaced by the identifiers it stands for in
    /// <paramref name="sourceOf"/> (order kept, duplicates dropped); unchanged without a map.
    /// </summary>
    private static IReadOnlyList<string> Renamed(List<string> genes, IReadOnlyDictionary<string, List<string>>? sourceOf)
    {
        if (sourceOf is null)
            return genes;
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var named = new List<string>();
        foreach (var g in genes)
            foreach (var s in sourceOf.TryGetValue(g, out var sources) ? sources : new List<string> { g })
                if (seen.Add(s))
                    named.Add(s);
        return named;
    }

    /// <summary>The input symbols one term contains, from its <c>intersections</c> evidence lists.</summary>
    private static List<string> IntersectingGenesOf(
        JsonElement term, string[] ensgOrder, Dictionary<string, string> ensgToSymbol)
    {
        var genes = new List<string>();
        if (ensgOrder.Length == 0
            || !term.TryGetProperty("intersections", out var inter) || inter.ValueKind != JsonValueKind.Array)
            return genes;

        var j = 0;
        foreach (var evidence in inter.EnumerateArray())
        {
            if (j < ensgOrder.Length && evidence.ValueKind == JsonValueKind.Array
                && evidence.GetArrayLength() > 0
                && ensgToSymbol.TryGetValue(ensgOrder[j], out var symbol))
                genes.Add(symbol);
            j++;
        }

        return genes;
    }

    /// <summary>Search Open Targets for a disease by name; returns (efoId, label) for disease hits.</summary>
    public static List<(string EfoId, string Label)> OpenTargetsSearchDisease(string name, IJsonPoster poster)
    {
        if (string.IsNullOrWhiteSpace(name))
            return new List<(string, string)>();

        const string q = "query($q:String!){search(queryString:$q,entityNames:[\"disease\"]," +
            "page:{index:0,size:10}){hits{id name entity}}}";
        var data = poster.Post(OpenTargetsUrl, new Dictionary<string, object?>
        {
            ["query"] = q,
            ["variables"] = new Dictionary<string, object?> { ["q"] = name },
        });

        var results = new List<(string, string)>();
        if (TryNavigate(data, out var hits, "data", "search", "hits") && hits.ValueKind == JsonValueKind.Array)
        {
            foreach (var h in hits.EnumerateArray())
            {
                if (GetString(h, "entity") != "disease")
                    continue;
                var id = GetString(h, "id");
                var label = h.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String
                    ? n.GetString()! : id;
                results.Add((id, label));
            }
        }

        return results;
    }

    /// <summary>Map approved gene symbol (upper-cased) to Open Targets association score for a disease.</summary>
    public static Dictionary<string, double> OpenTargetsDiseaseTargets(string efoId, IJsonPoster poster,
        int size = 3000)
    {
        const string q = "query($efo:String!,$size:Int!){disease(efoId:$efo){associatedTargets(" +
            "page:{index:0,size:$size}){rows{score target{approvedSymbol}}}}}";
        var data = poster.Post(OpenTargetsUrl, new Dictionary<string, object?>
        {
            ["query"] = q,
            ["variables"] = new Dictionary<string, object?> { ["efo"] = efoId, ["size"] = size },
        });

        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        if (TryNavigate(data, out var rows, "data", "disease", "associatedTargets", "rows")
            && rows.ValueKind == JsonValueKind.Array)
        {
            foreach (var r in rows.EnumerateArray())
            {
                var sym = string.Empty;
                if (r.TryGetProperty("target", out var target) && target.ValueKind == JsonValueKind.Object)
                    sym = GetString(target, "approvedSymbol").Trim().ToUpperInvariant();
                if (sym.Length == 0)
                    continue;
                scores[sym] = r.TryGetProperty("score", out var sc) && sc.ValueKind == JsonValueKind.Number
                    ? sc.GetDouble() : 0.0;
            }
        }

        return scores;
    }

    /// <summary>
    /// Classify significant genes as "known" (association score at or above
    /// <paramref name="knownThreshold"/>) or "candidate-novel" (below, or absent from Open Targets),
    /// sorted by status then descending score (unscored genes last). Absence reflects database
    /// coverage, not proven biological novelty.
    /// </summary>
    public static List<NoveltyRow> ClassifyNovelty(IEnumerable<string?> sigGenes,
        IReadOnlyDictionary<string, double> assocScores, double knownThreshold = 0.1)
    {
        var rows = new List<NoveltyRow>();
        foreach (var g in CleanSymbols(sigGenes))
        {
            double? score = assocScores.TryGetValue(g.ToUpperInvariant(), out var s) ? s : null;
            var known = score.HasValue && score.Value >= knownThreshold;
            rows.Add(new NoveltyRow(g, score, known ? "known" : "candidate-novel"));
        }

        return rows
            .OrderBy(r => r.Status, StringComparer.Ordinal)
            .ThenBy(r => r.AssocScore.HasValue ? 0 : 1) // NaN/None last
            .ThenByDescending(r => r.AssocScore ?? double.NegativeInfinity)
            .ToList();
    }

    private static bool TryNavigate(JsonElement root, out JsonElement value, params string[] path)
    {
        value = root;
        foreach (var key in path)
        {
            if (value.ValueKind != JsonValueKind.Object || !value.TryGetProperty(key, out value))
            {
                value = default;
                return false;
            }
        }

        return true;
    }

    private static string GetString(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : string.Empty;

    private static double GetDouble(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : double.NaN;

    private static int GetInt(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : 0;
}
