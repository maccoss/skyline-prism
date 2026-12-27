using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using SkylinePrism.Core.IO;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace SkylinePrism.Core.Config;

/// <summary>
/// PRISM run configuration, deserialized from the YAML config (snake_case keys map to
/// PascalCase properties via the underscored naming convention). Defaults match the
/// Python pipeline defaults.
/// </summary>
public sealed class PrismConfig
{
    public DataSection Data { get; set; } = new();
    public TransitionRollupSection TransitionRollup { get; set; } = new();
    public GlobalNormalizationSection GlobalNormalization { get; set; } = new();
    public BatchCorrectionSection BatchCorrection { get; set; } = new();
    public ProteinRollupSection ProteinRollup { get; set; } = new();
    public ProteinNormalizationSection ProteinNormalization { get; set; } = new();
    public MarkerNormalizationSection MarkerNormalization { get; set; } = new();
    public SampleAnnotationsSection SampleAnnotations { get; set; } = new();
    public ParsimonySection Parsimony { get; set; } = new();
    public OutputSection Output { get; set; } = new();
    public QcReportSection QcReport { get; set; } = new();
    public SampleOutlierDetectionSection SampleOutlierDetection { get; set; } = new();
    public MetadataSection Metadata { get; set; } = new();
    public ProcessingSection Processing { get; set; } = new();
    public BatchEstimationSection BatchEstimation { get; set; } = new();

    public static PrismConfig Load(string path) => Parse(File.ReadAllText(path));

    public static PrismConfig Parse(string yaml)
    {
        var deserializer = new DeserializerBuilder()
            .WithNamingConvention(UnderscoredNamingConvention.Instance)
            .IgnoreUnmatchedProperties()
            .Build();
        var config = deserializer.Deserialize<PrismConfig>(yaml) ?? new PrismConfig();
        if (YamlTree(yaml) is { } root)
            KeepDefaultsForBlankKeys(root, config);
        config.TransitionRollup.ResolveLibraryAssist();
        return config;
    }

    /// <summary>
    /// A key written with no value - a section header or a list whose entries are all commented
    /// out, a flag or a number left blank - is the same as leaving the key out, so it keeps its
    /// default. YamlDotNet reads the blank as null and binds it anyway: a null section or list is
    /// dereferenced later, and a blank <c>enabled:</c> binds as false and a blank number as 0, which
    /// would switch a stage off or zero a threshold with nothing said.
    /// </summary>
    /// <remarks>
    /// Only where null is not the key's own default. Where it is (<c>parsimony.fasta_path</c>, the
    /// <c>data</c> column overrides), null is a value the key can hold and binds as written - the way
    /// to say "no database". An empty list is written <c>[]</c>, which is not a blank.
    /// </remarks>
    private static void KeepDefaultsForBlankKeys(IDictionary<object, object> node, object target)
    {
        var defaults = Activator.CreateInstance(target.GetType())!;
        foreach (var kv in node)
        {
            var property = YamlProperty(target.GetType(), kv.Key);
            if (property is null)
                continue;
            if (IsBlank(kv.Value, property, defaults))
                property.SetValue(target, property.GetValue(defaults));
            else if (IsSection(property.PropertyType)
                     && kv.Value is IDictionary<object, object> child
                     && property.GetValue(target) is { } section)
                KeepDefaultsForBlankKeys(child, section);
        }
    }

    /// <summary>A YAML value that stands for "not given": null where null is not the default.</summary>
    private static bool IsBlank(object? yamlValue, PropertyInfo property, object defaults) =>
        yamlValue is null && property.GetValue(defaults) is not null;

    private static IDictionary<object, object>? YamlTree(string yaml) =>
        new DeserializerBuilder().Build().Deserialize<object>(yaml) as IDictionary<object, object>;

    /// <summary>
    /// Load + resolve a config file, report any unrecognized keys via <paramref name="warn"/>
    /// (Python-only or typo keys that C# would otherwise silently ignore), and throw on unsupported
    /// method choices (adaptive rollup, least_squares library fit, non-combat batch correction).
    /// </summary>
    /// <param name="finishedRun">
    /// The config is for reading a finished run, not for making one, so a method PRISM has since removed is
    /// accepted: the YAML that made the run still names it.
    /// </param>
    public static PrismConfig LoadValidated(string path, Action<string>? warn = null, bool finishedRun = false)
    {
        var yaml = File.ReadAllText(path);
        var config = Parse(yaml);
        WarnUnknownKeys(yaml, warn);
        config.Validate(finishedRun);
        config.CanonicalizeNormalizationMethods();
        return config;
    }

    /// <summary>
    /// As <see cref="LoadValidated"/>, but the file's keys are applied on top of THIS config rather
    /// than on top of the defaults: each key the file sets replaces this config's value, and every
    /// key it does not mention keeps it. This is <c>prism run --from-provenance ... -c</c>, which
    /// changes a few settings of an earlier run and keeps the rest. Returns the dotted keys the file
    /// set (see <see cref="Overlay"/>), so the caller can say what changed.
    /// </summary>
    public IReadOnlyList<string> ApplyOverrides(string path, Action<string>? warn = null)
    {
        var yaml = File.ReadAllText(path);
        var applied = Overlay(yaml);
        WarnUnknownKeys(yaml, warn);
        Validate();
        CanonicalizeNormalizationMethods();
        return applied;
    }

    /// <summary>
    /// Apply the keys <paramref name="yaml"/> sets on top of this config and return their dotted
    /// paths. A key binds exactly as it would in <see cref="Parse"/> - the value copied is the one
    /// Parse produced for it - so an override means what the same YAML means passed alone. A
    /// subsection is merged key by key (<c>rt_lowess: {frac: 0.2}</c> keeps <c>n_grid_points</c>);
    /// anything else, a list included, is replaced whole. A key with no value is the same as leaving
    /// it out (see <see cref="KeepDefaultsForBlankKeys"/>), so here it keeps this config's value.
    /// Keys PRISM does not read are skipped here, as Parse skips them; <see cref="FindUnknownKeys"/>
    /// is what reports them.
    /// </summary>
    public IReadOnlyList<string> Overlay(string yaml)
    {
        var parsed = Parse(yaml);
        var applied = new List<string>();
        if (YamlTree(yaml) is not { } root)
            return applied;

        // The nested library_assist block was folded onto the flat library_* keys when this config was
        // parsed, and nothing reads it after that, so its effect is already in the flat keys. Kept, the
        // re-fold below would put its old values back over any flat key the YAML overrides. Put back
        // when the YAML set nothing in the section, so a file that changes nothing changes nothing.
        var nested = TransitionRollup.LibraryAssist;
        TransitionRollup.LibraryAssist = null;
        OverlaySection(root, parsed, this, "", applied);
        if (applied.Exists(k => k.StartsWith("transition_rollup.", StringComparison.Ordinal)))
            TransitionRollup.ResolveLibraryAssist();
        else
            TransitionRollup.LibraryAssist = nested;
        return applied;
    }

    private static void OverlaySection(
        IDictionary<object, object> node, object from, object to, string prefix, List<string> applied)
    {
        var defaults = Activator.CreateInstance(to.GetType())!;
        foreach (var kv in node)
        {
            var property = YamlProperty(to.GetType(), kv.Key);
            if (property is null || IsBlank(kv.Value, property, defaults))
                continue;
            var path = prefix.Length == 0 ? $"{kv.Key}" : $"{prefix}.{kv.Key}";

            if (IsSection(property.PropertyType))
            {
                // A section header with nothing under it sets nothing - including library_assist,
                // whose default is null and so is not caught as blank above.
                if (kv.Value is not IDictionary<object, object> child)
                    continue;
                var target = property.GetValue(to);
                if (target is null)
                {
                    target = Activator.CreateInstance(property.PropertyType)!;
                    property.SetValue(to, target);
                }
                OverlaySection(child, property.GetValue(from)!, target, path, applied);
            }
            else
            {
                property.SetValue(to, property.GetValue(from));
                applied.Add(path);
            }
        }
    }

    /// <summary>
    /// The property a YAML key binds to: matched by the naming convention Parse uses, and public with
    /// a public setter, as YamlDotNet requires. Going by <c>CanWrite</c> would admit a private setter,
    /// and the overlay would then copy Parse's default over a value the same key could never have set.
    /// </summary>
    private static PropertyInfo? YamlProperty(Type type, object? key)
    {
        var name = key?.ToString() ?? "";
        return Array.Find(
            type.GetProperties(BindingFlags.Public | BindingFlags.Instance),
            p => p.GetSetMethod() is not null && p.GetGetMethod() is not null
                 && UnderscoredNamingConvention.Instance.Apply(p.Name) == name);
    }

    /// <summary>
    /// Every config section is a class nested in PrismConfig. A nested enum or struct is a value, and
    /// must be overridden like one rather than skipped for having no keys under it.
    /// </summary>
    private static bool IsSection(Type type) => type.IsClass && type.DeclaringType == typeof(PrismConfig);

    private static void WarnUnknownKeys(string yaml, Action<string>? warn)
    {
        if (warn is null)
            return;
        foreach (var key in FindUnknownKeys(yaml))
            warn($"config key '{key}' is not recognized by PRISM and will be ignored "
                + "(a typo, or a key from the retired Python engine - see docs/parameters.md).");
    }

    /// <summary>
    /// Throw on method choices PRISM does not implement, naming each one. Several existed only in the
    /// retired Python engine, so a config carried over from it fails loudly here rather than silently
    /// running something else.
    /// </summary>
    public void Validate() => Validate(finishedRun: false);

    private void Validate(bool finishedRun)
    {
        var trm = TransitionRollup.Method?.ToLowerInvariant();
        if (trm == "adaptive")
            throw new NotSupportedException(
                "transition_rollup.method 'adaptive' is not implemented. "
                + "Use median_polish, sum, topn, consensus, or library_assist. "
                + "(Adaptive/QuantUMS rollup existed only in the retired Python engine - see "
                + "dotnet/PORTING_STATUS.md for why it was not carried over.)");
        var validTr = new[] { "sum", "median_polish", "topn", "consensus", "library_assist" };
        if (trm is not null && Array.IndexOf(validTr, trm) < 0)
            throw new NotSupportedException(
                $"transition_rollup.method '{TransitionRollup.Method}' is not recognized. "
                + $"Valid: {string.Join(", ", validTr)}.");

        var lfm = TransitionRollup.LibraryFittingMethod?.ToLowerInvariant();
        if (lfm == "least_squares")
            throw new NotSupportedException(
                "library_assist.fitting_method 'least_squares' is not implemented "
                + "(use noise_gated_ratio or median_polish). It existed only in the retired Python "
                + "engine - see dotnet/PORTING_STATUS.md.");
        if (lfm is not null && lfm is not ("noise_gated_ratio" or "median_polish"))
            throw new NotSupportedException(
                $"library_assist.fitting_method '{TransitionRollup.LibraryFittingMethod}' is not "
                + "recognized. Valid: noise_gated_ratio, median_polish.");
        if (!double.IsFinite(TransitionRollup.LibraryNoiseSigma) || TransitionRollup.LibraryNoiseSigma < 0)
            throw new NotSupportedException(
                $"transition_rollup.library_noise_sigma must be 0 or more (got "
                + $"{TransitionRollup.LibraryNoiseSigma.ToString(System.Globalization.CultureInfo.InvariantCulture)}); "
                + "0 turns the noise test off.");

        var mnm = MarkerNormalization.Method?.ToLowerInvariant();
        if (MarkerNormalization.Enabled && mnm is not null && mnm is not ("pc1" or "mean"))
            throw new NotSupportedException(
                $"marker_normalization.method '{MarkerNormalization.Method}' is not recognized. "
                + "Valid: pc1, mean.");
        if (MarkerNormalization.Enabled
            && string.IsNullOrWhiteSpace(MarkerNormalization.ProteinList)
            && string.IsNullOrWhiteSpace(MarkerNormalization.ProteinListFile))
            throw new NotSupportedException(
                "marker_normalization.enabled is true but no markers were given. Set "
                + "marker_normalization.protein_list (a saved or shipped list name) or "
                + "protein_list_file (a file of members).");

        ValidateNormalization(finishedRun);

        var bcm = BatchCorrection.Method?.ToLowerInvariant();
        if (bcm is not null && bcm != "combat")
            throw new NotSupportedException(
                $"batch_correction.method '{BatchCorrection.Method}' is not implemented (only combat).");
    }

    /// <summary>
    /// Replace the two normalization method names by the ones that run (<c>"" -> rt_lowess</c>,
    /// <c>" TIC " -> tic</c>). Done when a config file is read, so that comparing it with an earlier run
    /// compares methods and not spellings, and again by the pipeline, whose caller may have built the
    /// config itself: parameters.json and the stage-cache fingerprints hold the method that made the numbers.
    /// </summary>
    /// <remarks>
    /// Not for a config a finished run recorded: see <see cref="ResolveRecordedNormalizationMethods"/>.
    /// </remarks>
    public void CanonicalizeNormalizationMethods()
    {
        GlobalNormalization.Method = EffectiveGlobalNormalization();
        ProteinNormalization.Method = EffectiveProteinNormalization();
    }

    /// <summary>
    /// Replace the two method names a run up to dotnet-v26.36.0 RECORDED by the ones that ran. Those releases
    /// matched a name exactly and ran median for anything else, a blank or <c>RT_LOWESS</c> included, so
    /// reading their record by today's rules would report, and re-run, a normalization that never happened.
    /// </summary>
    /// <param name="version">
    /// The run's <c>pipeline_version</c>. A later release records the method that ran, so in its file any
    /// other name is somebody's edit, and is left for <see cref="Validate"/> to accept or refuse.
    /// </param>
    /// <param name="ticRecorded">
    /// Whether the run recorded its TIC areas, as every run that normalized by TIC does. Without them a
    /// recorded <c>tic</c> is from a release that did not have the method, and ran median.
    /// </param>
    /// <param name="note">Told of each name that is read as another.</param>
    internal void ResolveRecordedNormalizationMethods(string? version, bool ticRecorded, Action<string>? note)
    {
        // A section written as null binds as null, over the default.
        GlobalNormalization ??= new GlobalNormalizationSection();
        ProteinNormalization ??= new ProteinNormalizationSection();
        if (System.Version.TryParse(version, out var v) && (v.Major, v.Minor).CompareTo((26, 36)) > 0)
            return;

        GlobalNormalization.Method = Ran("global_normalization", GlobalNormalization.Method,
            GlobalNormalization.Method is "median" or "rt_lowess" or "quantile" or "vsn" or "none");
        // No rt_lowess: proteins have no retention time, so it ran median for them.
        ProteinNormalization.Method = Ran("protein_normalization", ProteinNormalization.Method,
            ProteinNormalization.Method is "median" or "quantile" or "vsn" or "none");

        string Ran(string section, string recorded, bool known)
        {
            if (known || (recorded == "tic" && ticRecorded))
                return recorded;
            note?.Invoke($"{section}.method '{recorded}' was recorded by PRISM {version ?? "(version not recorded)"}, "
                + "which ran median for it, so it is read as median.");
            return "median";
        }
    }

    /// <summary>
    /// The two normalization methods exist and can be combined. Part of <see cref="Validate"/>, and also
    /// called by the pipeline itself, because the tool builds its config from its controls and never
    /// passes through <see cref="Validate"/>.
    /// </summary>
    public void ValidateNormalization() => ValidateNormalization(finishedRun: false);

    private void ValidateNormalization(bool finishedRun)
    {
        foreach (var (section, method) in new[]
                 {
                     ("global_normalization", EffectiveGlobalNormalization()),
                     ("protein_normalization", EffectiveProteinNormalization()),
                 })
            if (method == RemovedVsn && !finishedRun)
                throw new NotSupportedException(
                    $"{section}.method 'vsn' has been removed: it compressed fold changes, because its arcsinh "
                    + "output was read as log2. Use median, which estimates loading the same way, or another "
                    + "method (see docs/methods.md).");
        var removed = finishedRun ? new[] { RemovedVsn } : Array.Empty<string>();
        // Checked because anything unrecognized used to run as median, which a misspelt "tic" must not:
        // the two differ most on exactly the cohorts tic is chosen for.
        var validGn = new[] { "rt_lowess", "median", "tic", "quantile", "none" };
        if (!validGn.Concat(removed).Contains(EffectiveGlobalNormalization()))
            throw new NotSupportedException(
                $"global_normalization.method '{GlobalNormalization.Method}' is not recognized. "
                + $"Valid: {string.Join(", ", validGn)}.");
        // No rt_lowess: a protein has no retention time, and asking for it ran median instead.
        var validPn = new[] { "median", "tic", "quantile", "none" };
        if (!validPn.Concat(removed).Contains(EffectiveProteinNormalization()))
            throw new NotSupportedException(
                $"protein_normalization.method '{ProteinNormalization.Method}' is not recognized. "
                + $"Valid: {string.Join(", ", validPn)}.");
    }

    /// <summary>The method removed after dotnet-v26.36; earlier runs still record it.</summary>
    private const string RemovedVsn = "vsn";

    /// <summary>
    /// For the tool, which fills its boxes from an earlier run and has no <c>-c</c> to override one with: put
    /// <c>median</c> where that run used <c>vsn</c>, so the rest of its settings can be loaded, and say so.
    /// </summary>
    /// <returns>What was replaced, for the user, or null when nothing was.</returns>
    public string? ReplaceRemovedMethods()
    {
        var replaced = new List<string>();
        if (EffectiveGlobalNormalization() == RemovedVsn)
        {
            GlobalNormalization.Method = "median";
            replaced.Add("peptide");
        }
        if (EffectiveProteinNormalization() == RemovedVsn)
        {
            ProteinNormalization.Method = "median";
            replaced.Add("protein");
        }
        return replaced.Count == 0 ? null
            : $"That run used vsn for its {string.Join(" and ", replaced)} normalization. vsn has been removed "
              + "because it compressed fold changes, so median is selected instead. Check that it is what you "
              + "want before you run; the other settings are as that run had them.";
    }

    /// <summary>
    /// What to tell a reader of a finished run whose abundances went through <c>vsn</c>, or null. Its output
    /// was <c>asinh(x / sample median)</c>, in natural-log units, and the linear outputs are 2 to that power,
    /// so a ratio r of strong signals reads as r^ln(2) and one of weak signals as still less.
    /// </summary>
    /// <param name="proteins">
    /// Whether the proteins are being read as well as the peptides: protein-level vsn left the peptides alone.
    /// </param>
    public string? VsnWarning(bool proteins = true)
    {
        var level = EffectiveGlobalNormalization() == RemovedVsn ? "peptides"
            : proteins && EffectiveProteinNormalization() == RemovedVsn ? "proteins" : null;
        return level is null ? null
            : $"This run normalized its {level} with vsn, which PRISM has since removed. Fold changes and CVs "
              + $"{(level == "peptides" ? "of its peptides and proteins" : "of its proteins")} are compressed: a "
              + "true 2-fold change reads as 1.6-fold at most, and less for weak signals. Run the data again with "
              + "another normalization method.";
    }

    /// <summary>
    /// The peptide normalization to run: <c>global_normalization.method</c> in lower case, or the
    /// section's default when it was left blank. (A method, not a property, so that neither a
    /// serializer nor the stage-dependency table takes it for a config key.)
    /// </summary>
    public string EffectiveGlobalNormalization() =>
        string.IsNullOrWhiteSpace(GlobalNormalization.Method)
            ? new GlobalNormalizationSection().Method
            : GlobalNormalization.Method.Trim().ToLowerInvariant();

    /// <summary>
    /// The protein normalization to run: <c>protein_normalization.method</c>, read the same way.
    /// </summary>
    public string EffectiveProteinNormalization() =>
        string.IsNullOrWhiteSpace(ProteinNormalization.Method)
            ? new ProteinNormalizationSection().Method
            : ProteinNormalization.Method.Trim().ToLowerInvariant();

    /// <summary>Whether either level is normalized by MS1 TIC, so the run needs the TIC areas.</summary>
    public bool UsesTicNormalization() =>
        EffectiveGlobalNormalization() == "tic" || EffectiveProteinNormalization() == "tic";

    // Nested schema of every config key the pipeline actually reads. Keys absent here are
    // reported by FindUnknownKeys. (null leaf = scalar key; nested dict = a subsection.)
    private static readonly IReadOnlyDictionary<string, object?> KnownKeys = BuildSchema();

    /// <summary>Dotted paths of keys in <paramref name="yaml"/> that the C# port does not read.</summary>
    public static List<string> FindUnknownKeys(string yaml)
    {
        var warnings = new List<string>();
        object? root;
        try
        {
            root = new DeserializerBuilder().Build().Deserialize<object>(yaml);
        }
        catch
        {
            return warnings; // malformed YAML surfaces elsewhere
        }
        if (root is IDictionary<object, object> map)
            WalkUnknown(map, KnownKeys, "", warnings);
        return warnings;
    }

    private static void WalkUnknown(
        IDictionary<object, object> node, IReadOnlyDictionary<string, object?> schema,
        string prefix, List<string> warnings)
    {
        foreach (var kv in node)
        {
            var key = kv.Key?.ToString() ?? "";
            var path = prefix.Length == 0 ? key : prefix + "." + key;
            if (!schema.TryGetValue(key, out var sub))
            {
                warnings.Add(path);
                continue;
            }
            if (sub is IReadOnlyDictionary<string, object?> subSchema
                && kv.Value is IDictionary<object, object> childMap)
                WalkUnknown(childMap, subSchema, path, warnings);
        }
    }

    private static Dictionary<string, object?> Leaves(params string[] keys)
    {
        var d = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach (var k in keys)
            d[k] = null;
        return d;
    }

    private static Dictionary<string, object?> BuildSchema()
    {
        var tr = Leaves("method", "min_transitions", "topn_count", "topn_selection", "topn_weighting",
            "consensus_regularization", "use_ms1", "library_path", "library_min_fragments",
            "library_mz_tolerance", "library_outlier_threshold", "library_remove_outliers",
            "library_fitting_method", "library_noise_sigma");
        tr["library_assist"] = Leaves("library_path", "min_matched_fragments", "mz_tolerance",
            "outlier_threshold", "remove_outliers", "fitting_method", "noise_sigma");

        var gn = Leaves("method");
        gn["rt_lowess"] = Leaves("frac", "n_grid_points");

        var pr = Leaves("method", "min_peptides");
        pr["topn"] = Leaves("n", "selection");
        pr["ibaq"] = Leaves("fasta_path", "enzyme", "missed_cleavages", "min_peptide_length", "max_peptide_length");

        return new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["data"] = Leaves("abundance_column", "rt_column", "peptide_column", "protein_column",
                "protein_name_column", "sample_column", "transition_column", "precursor_column",
                "fragment_column", "batch_column", "sample_type_column"),
            ["transition_rollup"] = tr,
            ["global_normalization"] = gn,
            ["batch_correction"] = Leaves("enabled", "peptide_level", "protein_level", "method",
                "reference_anchored", "reference_type", "auto_revert"),
            ["protein_rollup"] = pr,
            ["protein_normalization"] = Leaves("method"),
            ["marker_normalization"] = Leaves(
                "enabled", "protein_list", "protein_list_file", "method"),
            ["sample_annotations"] = Leaves("reference_pattern", "qc_pattern"),
            ["parsimony"] = Leaves(
                "enabled", "fasta_path", "shared_peptide_handling", "enzyme", "enzyme_specificity"),
            ["output"] = Leaves("format", "include_residuals"),
            ["qc_report"] = Leaves("enabled", "save_plots", "peak_quality"),
            ["sample_outlier_detection"] = Leaves("enabled", "action", "method", "iqr_multiplier", "fold_threshold"),
            ["metadata"] = Leaves("batch_column", "sample_type_column"),
            ["processing"] = Leaves("n_workers", "peptide_batch_size", "merge_memory_mb"),
            ["batch_estimation"] = Leaves("method", "n_batches", "gap_iqr_multiplier"),
        };
    }

    /// <summary>
    /// Explicit input-column-name overrides (Python's <c>data</c> section). Any set value wins over
    /// auto-detection when it resolves against the input columns (matched ignoring case / spaces /
    /// underscores, so English "Peptide Modified Sequence" and invariant "PeptideModifiedSequence" both
    /// work). Leave null to auto-detect. batch_column / sample_type_column here are also honored (they
    /// fall back to the metadata section).
    /// </summary>
    public sealed class DataSection
    {
        public string? AbundanceColumn { get; set; }
        public string? RtColumn { get; set; }
        public string? PeptideColumn { get; set; }
        public string? ProteinColumn { get; set; }
        public string? ProteinNameColumn { get; set; }
        public string? SampleColumn { get; set; }
        public string? TransitionColumn { get; set; }
        public string? PrecursorColumn { get; set; }
        public string? FragmentColumn { get; set; }
        public string? BatchColumn { get; set; }
        public string? SampleTypeColumn { get; set; }

        public ColumnOverrides ToOverrides() => new(
            Peptide: PeptideColumn,
            Protein: ProteinColumn,
            ProteinName: ProteinNameColumn,
            Abundance: AbundanceColumn,
            RetentionTime: RtColumn,
            Sample: SampleColumn,
            Transition: TransitionColumn,
            Batch: BatchColumn);
    }

    public sealed class TransitionRollupSection
    {
        // method: sum | median_polish | topn | consensus | library_assist
        public string Method { get; set; } = "sum";
        public int MinTransitions { get; set; } = 3;

        // Keys + defaults match the Python config (topn_count / topn_selection / topn_weighting):
        // default selection is correlation, default weighting is sqrt.
        public int TopnCount { get; set; } = 3;
        public string TopnSelection { get; set; } = "correlation"; // correlation | intensity
        public string TopnWeighting { get; set; } = "sqrt";        // sqrt | sum
        public double ConsensusRegularization { get; set; } = 0.1;
        public bool UseMs1 { get; set; }

        // Library-assisted rollup (method: library_assist). Flat keys (C# form) plus the nested
        // `library_assist:` block (Python's canonical form) are both accepted; ResolveLibraryAssist
        // folds the nested block onto these flat fields (nested wins).
        public string? LibraryPath { get; set; }
        public int LibraryMinFragments { get; set; } = 3;
        public double LibraryMzTolerance { get; set; } = 0.02;
        public double LibraryOutlierThreshold { get; set; } = 1.0;

        /// <summary>Iteratively remove high-residual (interference) fragments before the final scale.</summary>
        public bool LibraryRemoveOutliers { get; set; } = true;

        /// <summary>
        /// How a sample's scale is fitted to the library: <c>noise_gated_ratio</c> (the default) or
        /// <c>median_polish</c> (the original median of log ratios and the default before it, kept so
        /// earlier results reproduce). <c>least_squares</c> existed only in the retired Python engine and aborts.
        /// See <see cref="Library.LibraryRollup.NoiseGatedRatio"/>.
        /// </summary>
        public string LibraryFittingMethod { get; set; } = "noise_gated_ratio";

        /// <summary>
        /// noise_gated_ratio only: a fragment is removed as interference only when its excess over the
        /// library prediction is also more than this many SDs of the cohort's measured fragment noise
        /// at that predicted area. 0 turns the noise test off (the ratio test alone decides).
        /// </summary>
        public double LibraryNoiseSigma { get; set; } = 3.0;

        /// <summary>Nested Python-style library_assist block; resolved onto the flat fields above.</summary>
        public LibraryAssistSection? LibraryAssist { get; set; }

        /// <summary>Fold the nested <c>library_assist:</c> block onto the flat library_* fields (nested wins).</summary>
        public void ResolveLibraryAssist()
        {
            if (LibraryAssist is null)
                return;
            var la = LibraryAssist;
            if (la.LibraryPath is not null) LibraryPath = la.LibraryPath;
            if (la.MinMatchedFragments is not null) LibraryMinFragments = la.MinMatchedFragments.Value;
            if (la.MzTolerance is not null) LibraryMzTolerance = la.MzTolerance.Value;
            if (la.OutlierThreshold is not null) LibraryOutlierThreshold = la.OutlierThreshold.Value;
            if (la.RemoveOutliers is not null) LibraryRemoveOutliers = la.RemoveOutliers.Value;
            if (la.FittingMethod is not null) LibraryFittingMethod = la.FittingMethod;
            if (la.NoiseSigma is not null) LibraryNoiseSigma = la.NoiseSigma.Value;
        }
    }

    /// <summary>Python's nested <c>transition_rollup.library_assist:</c> block.</summary>
    public sealed class LibraryAssistSection
    {
        public string? LibraryPath { get; set; }
        public int? MinMatchedFragments { get; set; }
        public double? MzTolerance { get; set; }
        public double? OutlierThreshold { get; set; }
        public bool? RemoveOutliers { get; set; }
        public string? FittingMethod { get; set; }
        public double? NoiseSigma { get; set; }
    }

    public sealed class GlobalNormalizationSection
    {
        // RT-lowess is the recommended default: it removes RT-dependent systematic variation
        // (ion suppression, gradient drift) in addition to overall loading differences.
        public string Method { get; set; } = "rt_lowess";

        /// <summary>LOWESS tuning for method: rt_lowess (matches Python global_normalization.rt_lowess).</summary>
        public RtLowessSection RtLowess { get; set; } = new();
    }

    public sealed class RtLowessSection
    {
        /// <summary>Fraction of points in each local regression window (statsmodels frac).</summary>
        public double Frac { get; set; } = 0.3;

        /// <summary>Number of RT grid points the fitted curve is evaluated on before interpolation.</summary>
        public int NGridPoints { get; set; } = 100;
    }

    public sealed class BatchCorrectionSection
    {
        /// <summary>Master switch. When false, neither peptide nor protein ComBat runs.</summary>
        public bool Enabled { get; set; } = true;

        /// <summary>Apply ComBat at the peptide level (Stage 2c).</summary>
        public bool PeptideLevel { get; set; } = true;

        /// <summary>Apply ComBat at the protein level (Stage 4c).</summary>
        public bool ProteinLevel { get; set; } = true;

        public string Method { get; set; } = "combat";
        public bool ReferenceAnchored { get; set; }
        public string ReferenceType { get; set; } = "reference";

        /// <summary>
        /// Safety net (opt-in): after ComBat, if it worsened the control-sample CV (QC preferred, else
        /// reference) by more than 10%, revert to the uncorrected data. Off by default to match Python's
        /// production path (the revert exists only in Python's legacy normalize_pipeline).
        /// </summary>
        public bool AutoRevert { get; set; }
    }

    public sealed class ProteinRollupSection
    {
        // method: median_polish | sum | topn | maxlfq | ibaq
        public string Method { get; set; } = "median_polish";
        public int MinPeptides { get; set; } = 3;

        /// <summary>Nested topN parameters (matches Python protein_rollup.topn.{n,selection}).</summary>
        public ProteinTopnSection Topn { get; set; } = new();

        public IbaqSection Ibaq { get; set; } = new();
    }

    public sealed class ProteinTopnSection
    {
        /// <summary>Peptides to average for method: topn.</summary>
        public int N { get; set; } = 3;
        public string Selection { get; set; } = "median_abundance";
    }

    public sealed class IbaqSection
    {
        /// <summary>FASTA for theoretical peptide counts; falls back to parsimony.fasta_path.</summary>
        public string? FastaPath { get; set; }
        public string Enzyme { get; set; } = "trypsin";
        public int MissedCleavages { get; set; }

        /// <summary>Min/max tryptic peptide length counted toward the iBAQ denominator (fasta.py digest bounds).</summary>
        public int MinPeptideLength { get; set; } = 6;
        public int MaxPeptideLength { get; set; } = 30;
    }

    public sealed class ProteinNormalizationSection
    {
        public string Method { get; set; } = "median";
    }

    /// <summary>
    /// Normalization against a defined set of marker proteins, applied AFTER the ordinary
    /// normalization and to both the peptide and the protein output.
    /// <para>
    /// One per-sample score is estimated from how the markers move together (PC1 of the z-scored
    /// marker block), and the part of every feature that tracks it is removed. It answers "what
    /// changed per unit of the marked material" rather than "what changed in whatever was captured" -
    /// the question a capture-based experiment (EV enrichment, say) otherwise cannot separate, because
    /// loading normalization makes total signal equal by construction.
    /// </para>
    /// <para>
    /// The score is computed at the PROTEIN level and applied to both matrices: how much marked
    /// material a sample contributed is a property of the sample, not of the table being analyzed, and
    /// re-estimating it from peptides would mostly re-measure the same quantity with more noise.
    /// </para>
    /// </summary>
    public sealed class MarkerNormalizationSection
    {
        /// <summary>Off unless asked for: it changes every reported abundance.</summary>
        public bool Enabled { get; set; }


        /// <summary>
        /// Name of the protein list defining the markers - one of the user's saved lists or a shipped
        /// one ("EV markers"). Ignored when <see cref="ProteinListFile"/> is set.
        /// </summary>
        public string? ProteinList { get; set; }

        /// <summary>
        /// A file of members instead, one identifier per line (or the first column of a CSV). Wins over
        /// <see cref="ProteinList"/>, and is the reproducible form: a name depends on what is saved on
        /// the machine running it, a path does not.
        /// </summary>
        public string? ProteinListFile { get; set; }

        /// <summary>
        /// How the per-sample score is summarized: <c>pc1</c> (default) or <c>mean</c> of the z-scored
        /// markers. PC1 handles markers that do not share a sign, where a mean partially cancels.
        /// </summary>
        public string Method { get; set; } = "pc1";
    }

    public sealed class SampleAnnotationsSection
    {
        // Fallback only: sample type comes from the Replicates-grid "Sample Type" column first (Standard
        // -> reference, Quality Control -> qc). These substring patterns (case-sensitive, matched against
        // the replicate/sample name) are used ONLY when a replicate has no Sample Type annotation.
        public List<string> ReferencePattern { get; set; } = new()
            { "-Pool-", "-Pool_", "_Pool_", "CommercialPool", "Ref", "Reference" };
        public List<string> QcPattern { get; set; } = new()
            { "-QC-", "-QC_", "_QC_", "QC", "Control", "StudyPool", "Quality Control" };
    }

    public sealed class ParsimonySection
    {
        /// <summary>When false, each protein accession is its own group (no grouping/razor).</summary>
        public bool Enabled { get; set; } = true;
        public string? FastaPath { get; set; }
        public string SharedPeptideHandling { get; set; } = "all_groups";

        /// <summary>
        /// Digestion enzyme for the FASTA-mapping terminus check (ignored when FastaPath is null; the
        /// Skyline Protein Accession column is already enzyme-aware). Default "trypsin" (cleave after
        /// K/R, but NOT before P); use "trypsin/p" for K/R-P cleavage (e.g. DIA-NN). The Skyline
        /// external tool overrides this from the document's digestion settings.
        /// </summary>
        public string Enzyme { get; set; } = "trypsin";

        /// <summary>
        /// Terminus requirement for FASTA membership: "full" (both termini cleavage-consistent -
        /// removes phantom paralog assignments), "semi" (either terminus), or "none" (legacy pure
        /// substring). Skyline background-proteome digestion is full-specific, so "full" is the default.
        /// </summary>
        public string EnzymeSpecificity { get; set; } = "full";
    }

    public sealed class OutputSection
    {
        public string Format { get; set; } = "parquet";
        public bool IncludeResiduals { get; set; } = true;
    }

    public sealed class QcReportSection
    {
        public bool Enabled { get; set; } = true;
        public bool SavePlots { get; set; } = true;

        /// <summary>
        /// Draw the "Peak Quality by Acquisition Order" section: Skyline's peak-quality columns
        /// scored per precursor and summarized per run (<see cref="Qc.PeakQuality"/>). Read from
        /// merged_data/ each time the report is made, so it changes no cached output.
        /// </summary>
        public bool PeakQuality { get; set; } = true;
        // Note: plots are always base64-embedded (self-contained HTML). Linking to external PNGs
        // (Python's embed_plots: false) is a deliberate non-port - see PORTING_STATUS.md.
    }

    public sealed class MetadataSection
    {
        /// <summary>
        /// Explicit column name in the Replicates report to use as the batch label. The report's
        /// columns are annotation-dependent, so this may need to be set per document. Null =
        /// auto-detect a "Batch"-like column (and fall back to the Source Document otherwise).
        /// </summary>
        public string? BatchColumn { get; set; }

        /// <summary>Explicit Sample Type column name; null = auto-detect (usually "Sample Type").</summary>
        public string? SampleTypeColumn { get; set; }
    }

    public sealed class BatchEstimationSection
    {
        /// <summary>
        /// auto | gap | fixed | source | none. Used only when no explicit batch is available.
        /// <para>
        /// Defaults to <c>none</c>: INVENTING batches is worse than having none. Gap detection
        /// cannot tell a real plate boundary from an ordinary pause in a continuously acquired run,
        /// and when it guesses wrong ComBat "corrects" between batches that do not exist - which
        /// silently alters every abundance. Batches should come from a real annotation; this is an
        /// opt-in convenience for runs where one is genuinely unavailable.
        /// </para>
        /// </summary>
        public string Method { get; set; } = "none";
        public int? NBatches { get; set; }
        public double GapIqrMultiplier { get; set; } = 1.5;
    }

    public sealed class ProcessingSection
    {
        /// <summary>Rollup worker threads: 0 = all logical cores, 1 = serial, N = cap at N.</summary>
        public int NWorkers { get; set; }

        /// <summary>Peptides buffered per streamed parquet row group (flush granularity).</summary>
        public int PeptideBatchSize { get; set; } = 2000;

        /// <summary>
        /// Ceiling on DuckDB's buffer pool, in MB. 0 = size it from the machine (see
        /// <c>DuckDbMerge.AutoMemoryBudgetMb</c>). Work beyond the ceiling spills to the scratch
        /// directory, so this trades speed for footprint and cannot cause a wrong answer. Lower it
        /// to leave room for something else running alongside - typically the Skyline instance the
        /// tool was launched from.
        /// <para>
        /// Named for the merge, but it also bounds the transition rollup's reader, which is the
        /// other place a blocking DuckDB operator runs over the whole cohort.
        /// </para>
        /// </summary>
        public int MergeMemoryMb { get; set; }
    }

    public sealed class SampleOutlierDetectionSection
    {
        public bool Enabled { get; set; } = true;
        public string Action { get; set; } = "report";
        public string Method { get; set; } = "iqr";
        public double IqrMultiplier { get; set; } = 1.5;
        public double FoldThreshold { get; set; } = 0.1;
    }
}
