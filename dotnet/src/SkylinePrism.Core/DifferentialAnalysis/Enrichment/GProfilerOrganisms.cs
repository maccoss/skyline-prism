using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace SkylinePrism.Core.DifferentialAnalysis.Enrichment;

/// <summary>
/// A g:Profiler organism: its id (what a query names), the name g:Profiler shows for it, its
/// scientific name and its NCBI taxonomy id.
/// </summary>
public sealed record GProfilerOrganism(string Id, string Name, string ScientificName, int TaxonomyId)
{
    /// <summary>How a person picks it: <c>American mink (nvison)</c>.</summary>
    public string Display => $"{Name} ({Id})";
}

/// <summary>
/// The g:Profiler organisms PRISM knows by name: every one that
/// <see cref="Enrichment.OrganismBySpeciesCode"/> maps a UniProt species code to, so a run whose
/// proteins carry no species code can still be matched by the taxonomy id or species its FASTA
/// headers name, and so the Differential pane can offer them by common name.
/// </summary>
/// <remarks>
/// Copied from g:Profiler's <c>/api/util/organisms_list/</c> (2026-12). Names are g:Profiler's own,
/// strain and annotation suffixes included, so the pane shows what g:Profiler will query. Any other
/// g:Profiler organism can still be named by its id; this list is what PRISM can recognize, not what
/// g:Profiler carries.
/// </remarks>
public static class GProfilerOrganisms
{
    /// <summary>Every known organism, model organisms first, in the order the pane lists them.</summary>
    public static IReadOnlyList<GProfilerOrganism> All { get; } = new GProfilerOrganism[]
    {
        // Model organisms.
        new("hsapiens", "Human", "Homo sapiens", 9606),
        new("mmusculus", "Mouse", "Mus musculus", 10090),
        new("rnorvegicus", "Norway rat - BN/NHsdMcwi", "Rattus norvegicus", 10116),
        new("drerio", "Zebrafish", "Danio rerio", 7955),
        new("dmelanogaster", "Drosophila melanogaster (Fruit fly) - GCA_000001215.4 [FlyBase annotation]", "Drosophila melanogaster", 7227),
        new("celegans", "Caenorhabditis elegans (Nematode, N2)", "Caenorhabditis elegans", 6239),
        new("scerevisiae", "Saccharomyces cerevisiae", "Saccharomyces cerevisiae S288C", 559292),
        new("spombe", "Schizosaccharomyces pombe", "Schizosaccharomyces pombe 972h-", 284812),
        new("athaliana", "Arabidopsis thaliana", "Arabidopsis thaliana", 3702),
        new("xtropicalis", "Tropical clawed frog", "Xenopus tropicalis", 8364),
        new("ggallus", "Chicken", "Gallus gallus", 9031),
        // Primates.
        new("mmulatta", "Macaque", "Macaca mulatta", 9544),
        new("mfascicularis", "Crab-eating macaque", "Macaca fascicularis", 9541),
        new("ptroglodytes", "Chimpanzee", "Pan troglodytes", 9598),
        new("ppaniscus", "Bonobo", "Pan paniscus", 9597),
        new("ggorilla", "Gorilla", "Gorilla gorilla gorilla", 9595),
        new("pabelii", "Sumatran orangutan", "Pongo abelii", 9601),
        new("nleucogenys", "Gibbon", "Nomascus leucogenys", 61853),
        new("panubis", "Olive baboon", "Papio anubis", 9555),
        new("csabaeus", "Vervet-AGM", "Chlorocebus sabaeus", 60711),
        new("rroxellana", "Golden snub-nosed monkey", "Rhinopithecus roxellana", 61622),
        new("cjacchus", "White-tufted-ear marmoset", "Callithrix jacchus", 9483),
        new("mmurinus", "Mouse Lemur", "Microcebus murinus", 30608),
        new("ogarnettii", "Bushbaby", "Otolemur garnettii", 30611),
        // Carnivores - the zoo and wildlife species among them.
        new("clfamiliaris", "Dog", "Canis lupus familiaris", 9615),
        new("vvulpes", "Red fox", "Vulpes vulpes", 9627),
        new("fcatus", "Domestic cat", "Felis catus", 9685),
        new("nvison", "American mink", "Neogale vison", 452646),
        new("mpfuro", "Ferret", "Mustela putorius furo", 9669),
        new("umaritimus", "Polar bear", "Ursus maritimus", 29073),
        new("amelanoleuca", "Giant panda", "Ailuropoda melanoleuca", 9646),
        // Hoofed animals, whales and other mammals.
        new("btaurus", "Cattle", "Bos taurus", 9913),
        new("bbbison", "American bison", "Bison bison bison", 43346),
        new("oaries", "Sheep (texel)", "Ovis aries", 9940),
        new("chircus", "Goat", "Capra hircus", 9925),
        new("sscrofa", "Pig", "Sus scrofa", 9823),
        new("ecaballus", "Horse", "Equus caballus", 9796),
        new("easinus", "Donkey", "Equus asinus", 9793),
        new("cdromedarius", "Arabian camel", "Camelus dromedarius", 9838),
        new("vpacos", "Alpaca", "Vicugna pacos", 30538),
        new("ttruncatus", "Dolphin", "Tursiops truncatus", 9739),
        new("psinus", "Vaquita", "Phocoena sinus", 42100),
        new("bmusculus", "Blue whale", "Balaenoptera musculus", 9771),
        new("dleucas", "Beluga whale", "Delphinapterus leucas", 9749),
        new("mmonoceros", "Narwhal", "Monodon monoceros", 40151),
        new("pcatodon", "Sperm whale", "Physeter macrocephalus", 9755),
        new("lafricana", "Elephant", "Loxodonta africana", 9785),
        new("pcapensis", "Hyrax", "Procavia capensis", 9813),
        new("etelfairi", "Lesser hedgehog tenrec", "Echinops telfairi", 9371),
        new("dnovemcinctus", "Armadillo", "Dasypus novemcinctus", 9361),
        new("choffmanni", "Sloth", "Choloepus hoffmanni", 9358),
        new("eeuropaeus", "Hedgehog", "Erinaceus europaeus", 9365),
        new("saraneus", "Shrew", "Sorex araneus", 42254),
        new("mlucifugus", "Microbat", "Myotis lucifugus", 59463),
        new("pvampyrus", "Megabat", "Pteropus vampyrus", 132908),
        new("tbelangeri", "Tree Shrew", "Tupaia belangeri", 37347),
        // Rodents and rabbits.
        new("ocuniculus", "Rabbit", "Oryctolagus cuniculus", 9986),
        new("oprinceps", "Pika", "Ochotona princeps", 9978),
        new("mpahari", "Shrew mouse", "Mus pahari", 10093),
        new("mcaroli", "Ryukyu mouse", "Mus caroli", 10089),
        new("pmbairdii", "Northern American deer mouse", "Peromyscus maniculatus bairdii", 230844),
        new("cgchok1gshd", "Chinese hamster CHOK1GS", "Cricetulus griseus", 10029),
        new("mauratus", "Golden Hamster", "Mesocricetus auratus", 10036),
        new("cporcellus", "Guinea Pig", "Cavia porcellus", 10141),
        new("hgfemale", "Naked mole-rat female", "Heterocephalus glaber", 10181),
        new("clanigera", "Long-tailed chinchilla", "Chinchilla lanigera", 34839),
        new("odegus", "Degu", "Octodon degus", 10160),
        new("jjaculus", "Lesser Egyptian jerboa", "Jaculus jaculus", 51337),
        new("ngalili", "Upper Galilee mountains blind mole rat", "Nannospalax galili", 1026970),
        new("dordii", "Kangaroo rat", "Dipodomys ordii", 10020),
        new("mmmarmota", "Alpine marmot", "Marmota marmota marmota", 9994),
        // Marsupials and monotremes.
        new("mdomestica", "Opossum", "Monodelphis domestica", 13616),
        new("sharrisii", "Tasmanian devil", "Sarcophilus harrisii", 9305),
        new("oanatinus", "Platypus", "Ornithorhynchus anatinus", 9258),
        // Birds and reptiles.
        new("mgallopavo", "Turkey", "Meleagris gallopavo", 9103),
        new("aplatyrhynchos", "Mallard", "Anas platyrhynchos", 8839),
        new("tguttata", "Zebra finch", "Taeniopygia guttata", 59729),
        new("acarolinensis", "Green anole", "Anolis carolinensis", 28377),
        new("psinensis", "Chinese softshell turtle", "Pelodiscus sinensis", 13735),
        // Fish and other chordates.
        new("olatipes", "Japanese medaka HdrR", "Oryzias latipes", 8090),
        new("trubripes", "Fugu", "Takifugu rubripes", 31033),
        new("tnigroviridis", "Tetraodon", "Tetraodon nigroviridis", 99883),
        new("gaculeatus", "Stickleback", "Gasterosteus aculeatus aculeatus", 481459),
        new("omykiss", "Rainbow trout", "Oncorhynchus mykiss", 8022),
        new("ssalar", "Atlantic salmon", "Salmo salar", 8030),
        new("ipunctatus", "Channel catfish", "Ictalurus punctatus", 7998),
        new("gmorhua", "Atlantic cod", "Gadus morhua", 8049),
        new("oniloticus", "Nile tilapia", "Oreochromis niloticus", 8128),
        new("pformosa", "Amazon molly", "Poecilia formosa", 48698),
        new("xmaculatus", "Platyfish", "Xiphophorus maculatus", 8083),
        new("amexicanus", "Mexican tetra", "Astyanax mexicanus", 7994),
        new("nfurzeri", "Turquoise killifish", "Nothobranchius furzeri", 105023),
        new("loculatus", "Spotted gar", "Lepisosteus oculatus", 7918),
        new("lchalumnae", "Coelacanth", "Latimeria chalumnae", 7897),
        new("pmarinus", "Lamprey", "Petromyzon marinus", 7757),
        new("cintestinalis", "C.intestinalis", "Ciona intestinalis", 7719),
        new("csavignyi", "C.savignyi", "Ciona savignyi", 51511),
        // Insects.
        new("agambiae", "Anopheles gambiae (African malaria mosquito, PEST) - GCA_000005575.1", "Anopheles gambiae", 7165),
        new("aalvpagwg", "Aedes aegypti (Yellow fever mosquito, LVP_AGWG)", "Aedes aegypti", 7159),
        new("amellifera", "Apis mellifera (Honey bee, DH4)", "Apis mellifera", 7460),
        new("bmgca030269925v1rs", "Bombyx mori (Silk Moth) - GCF_030269925.1 [RefSeq annotation]", "Bombyx mori", 7091),
        // Plants.
        new("osativa", "Oryza sativa Japonica Group", "Oryza sativa Japonica Group", 39947),
        new("zmays", "Zea mays", "Zea mays", 4577),
        new("gmax", "Glycine max", "Glycine max", 3847),
        new("slycopersicum", "Solanum lycopersicum", "Solanum lycopersicum", 4081),
        new("vvinifera", "Vitis vinifera", "Vitis vinifera", 29760),
    };

    private static readonly Dictionary<string, GProfilerOrganism> ById =
        All.ToDictionary(o => o.Id, StringComparer.OrdinalIgnoreCase);

    private static readonly Dictionary<int, GProfilerOrganism> ByTaxonomy =
        All.GroupBy(o => o.TaxonomyId).ToDictionary(g => g.Key, g => g.First());

    private static readonly Dictionary<string, GProfilerOrganism> ByScientific =
        All.GroupBy(o => o.ScientificName, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.First(), StringComparer.OrdinalIgnoreCase);

    /// <summary>The organism with g:Profiler id <paramref name="id"/>, or null when PRISM does not list it.</summary>
    public static GProfilerOrganism? Find(string? id) =>
        string.IsNullOrWhiteSpace(id) ? null : ById.GetValueOrDefault(id.Trim());

    /// <summary>The organism with NCBI taxonomy id <paramref name="taxonomyId"/>, or null.</summary>
    public static GProfilerOrganism? FindByTaxonomy(int taxonomyId) => ByTaxonomy.GetValueOrDefault(taxonomyId);

    /// <summary>The organism whose scientific name is <paramref name="name"/> (any case), or null.</summary>
    public static GProfilerOrganism? FindByScientificName(string? name) =>
        string.IsNullOrWhiteSpace(name) ? null : ByScientific.GetValueOrDefault(name.Trim());

    /// <summary>
    /// <c>American mink (nvison)</c> for a listed id, the bare id for any other.
    /// </summary>
    public static string Describe(string id) => Find(id)?.Display ?? id;

    // A g:Profiler organism id: lower-case letters and digits, starting with a letter (hsapiens,
    // cgchok1gshd, bmgca030269925v1rs).
    private static readonly Regex IdShape = new(@"^[a-z][a-z0-9_]*$", RegexOptions.Compiled);

    // The id in parentheses at the end of a Display string: "American mink (nvison)".
    private static readonly Regex TrailingId = new(@"\(([a-z][a-z0-9_]*)\)\s*$", RegexOptions.Compiled);

    /// <summary>
    /// Read what someone typed or picked in an organism box. True with <paramref name="id"/> null for
    /// an empty box (use the guess); true with the id for a listed <see cref="GProfilerOrganism.Display"/>,
    /// a listed common or scientific name, or anything shaped like a g:Profiler id; false otherwise.
    /// </summary>
    /// <remarks>
    /// An unlisted but id-shaped value is accepted: g:Profiler carries over a thousand organisms and
    /// this list is only the ones PRISM can recognize from a run. If g:Profiler does not know it, the
    /// query itself says so.
    /// </remarks>
    public static bool TryParseChoice(string? text, out string? id) => TryParseChoice(text, out id, out _);

    /// <summary>
    /// As <see cref="TryParseChoice(string?, out string?)"/>, with what is wrong when it fails: not
    /// shaped like an id, or a part of a name that more than one listed organism shares.
    /// </summary>
    /// <remarks>
    /// Part of a name is tried before the bare-id fallback, so <c>mink</c> means American mink rather
    /// than a g:Profiler id "mink" that does not exist - typed into the pane, a word like that read as
    /// an id and the query then failed. A part several organisms share (<c>rat</c>) is refused rather
    /// than guessed.
    /// </remarks>
    public static bool TryParseChoice(string? text, out string? id, out string? problem)
    {
        id = null;
        problem = null;
        var t = text?.Trim() ?? string.Empty;
        if (t.Length == 0)
            return true;

        var byName = All.FirstOrDefault(o =>
            string.Equals(o.Display, t, StringComparison.OrdinalIgnoreCase)
            || string.Equals(o.Name, t, StringComparison.OrdinalIgnoreCase)
            || string.Equals(o.ScientificName, t, StringComparison.OrdinalIgnoreCase));
        if (byName is not null)
        {
            id = byName.Id;
            return true;
        }

        // Ids are lower case; a typed MMUSCULUS means mmusculus.
        var lower = t.ToLowerInvariant();
        if (Find(lower) is { } listed)
        {
            id = listed.Id;
            return true;
        }

        if (TrailingId.Match(lower) is { Success: true } m)
        {
            id = m.Groups[1].Value;
            return true;
        }

        var partial = All.Where(o => o.Name.Contains(t, StringComparison.OrdinalIgnoreCase)
                                     || o.ScientificName.Contains(t, StringComparison.OrdinalIgnoreCase)).ToList();
        if (partial.Count == 1)
        {
            id = partial[0].Id;
            return true;
        }

        if (partial.Count > 1)
        {
            problem = $"\"{t}\" matches {partial.Count} organisms ("
                      + string.Join(", ", partial.Take(3).Select(o => o.Display))
                      + (partial.Count > 3 ? ", ..." : "") + "); pick one from the list";
            return false;
        }

        if (IdShape.IsMatch(lower))
        {
            id = lower;
            return true;
        }

        problem = $"\"{t}\" is not a listed organism or a g:Profiler organism id "
                  + "(lower-case letters and digits, such as mmusculus)";
        return false;
    }
}
