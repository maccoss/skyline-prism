using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace SkylinePrism.Core.IO;

/// <summary>
/// What the merge left out because Skyline's <c>Quantitative</c> flag was off.
/// </summary>
/// <param name="Transitions">
/// Distinct transitions left out, a transition being modified peptide, precursor charge, fragment ion and
/// product charge - what the rollup calls one.
/// </param>
/// <param name="PeptidesRemoved">
/// Modified peptides with no quantitative transition left, which therefore appear nowhere in the output.
/// </param>
/// <param name="InSomeReportsOnly">
/// How many of <paramref name="Transitions"/> were off in some of the reports that carry the flag but not
/// in all of them.
/// </param>
/// <param name="FlaggedRowFraction">Fraction (0-1) of the input rows whose own flag was off.</param>
public sealed record NonQuantitativeSummary(
    long Transitions, long PeptidesRemoved, long InSomeReportsOnly = 0, double FlaggedRowFraction = 0)
{
    /// <summary>
    /// Above this fraction of flagged rows the log warns. Switching off interfered transitions by hand
    /// touches a few in a thousand; a tenth of a document is a library or an import doing it.
    /// </summary>
    internal const double WarnFraction = 0.10;

    /// <summary>One line for the run log.</summary>
    public string Describe() => Transitions == 0
        ? "Quantitative flag: no transition is marked non-quantitative in Skyline."
        : string.Create(CultureInfo.InvariantCulture,
              $"Quantitative flag: left out {Transitions:N0} transition(s) marked non-quantitative in Skyline")
          + (InSomeReportsOnly > 0
              ? string.Create(CultureInfo.InvariantCulture,
                  $", {InSomeReportsOnly:N0} of them marked in only some of the documents and left out of all")
              : "")
          + (PeptidesRemoved > 0
              ? string.Create(CultureInfo.InvariantCulture,
                  $"; {PeptidesRemoved:N0} peptide(s) had no other transition and are not quantified.")
              : ".");

    /// <summary>A warning when so much is flagged that it was probably not done by hand; else null.</summary>
    public string? Warning() => FlaggedRowFraction < WarnFraction
        ? null
        : string.Create(CultureInfo.InvariantCulture,
            $"WARNING: {100 * FlaggedRowFraction:F0}% of the input is marked non-quantitative in Skyline. ")
          + "Skyline also marks transitions itself, for example fragments an EncyclopeDIA library does not "
          + "list as quantitative. If that was not intended, set Quantitative in Skyline's Document Grid "
          + "and export again.";
}

/// <summary>
/// The SQL behind honoring Skyline's <c>Quantitative</c> flag at the merge.
/// <para>
/// Skyline leaves a transition whose flag is off out of its own peptide areas, whoever switched it off:
/// the user, for an interfered transition, or Skyline, for a fragment an EncyclopeDIA library does not
/// list as quantitative (<c>EncylopeDiaLibrary</c>). It is applied at the MERGE rather than in the rollup
/// because the merged data has many readers - rollup, parsimony, peak quality, detection, ion accounting -
/// and each one with its own copy of the rule would be one more place to forget it.
/// </para>
/// <para>
/// <b>A transition flagged in any document is left out of every document.</b> Dropping only the flagged
/// rows would leave the transition in some samples and not in others, and the rollup fills a missing cell
/// with a low positive value: flagging a bright interfered transition on one plate would then create a
/// plate difference instead of removing an interference. The same rule settles a peptide listed under two
/// proteins with the flag off on only one copy.
/// </para>
/// <para>
/// <b>Light and heavy.</b> The rollup's transition id does not tell label forms apart, so with only the
/// light row dropped the heavy one would take its cell and the standard's area would be reported as the
/// peptide's. Flagging a form therefore drops it and every HEAVIER form of the same transition, by
/// precursor m/z; flagging the heavy form keeps the light.
/// </para>
/// </summary>
internal static class NonQuantitativeTransitions
{
    /// <summary>Connection-local table: the flagged transitions of each report, as found.</summary>
    internal const string Found = "prism_nonquantitative";

    /// <summary>Connection-local table: one row per transition to drop, with the lightest flagged m/z.</summary>
    internal const string Drop = "prism_nonquantitative_drop";

    /// <summary>
    /// How far apart two exports may write one precursor m/z, and still less than any label shift: exports
    /// differ in the decimals they keep, while 4 Da at charge 8 is 0.5.
    /// </summary>
    private const string MzTolerance = "0.25";

    internal static string? FlagColumn(ICollection<string> header) =>
        SkylineColumns.FindColumn(header, "Quantitative");

    /// <summary>The modified-peptide column the rollup will group by.</summary>
    internal static string PeptideColumn(ICollection<string> header, ColumnOverrides? overrides) =>
        SkylineColumns.Detect(header, overrides).Peptide;

    /// <summary>
    /// SELECT of one report's flagged transitions, with how many rows each has. A value that is present but
    /// not a boolean comes through too, so the caller can refuse it by name rather than quietly quantify a
    /// transition somebody may have switched off.
    /// </summary>
    internal static string FoundSelect(
        int report, string source, ICollection<string> header, ColumnOverrides? overrides)
    {
        var raw = Raw(FlagColumn(header)!);
        return $"SELECT {report} AS report, {KeySql(header, overrides)} AS key, "
             + $"{Text(header, PeptideColumn(header, overrides))} AS pep, {MzSql(header)} AS mz, "
             + $"{raw} AS raw, COUNT(*) AS n FROM {source} "
             + $"WHERE {raw} IS NOT NULL AND {raw} NOT IN ('', '#N/A') "
             + $"AND NOT COALESCE(TRY_CAST({raw} AS BOOLEAN), false) GROUP BY ALL";
    }

    /// <summary>SQL reducing <see cref="Found"/> to <see cref="Drop"/>.</summary>
    internal static string DropSelect() =>
        // No m/z reads as the lightest there is, so the transition is dropped in every form.
        $"SELECT key AS nonquantitative_key, MIN(COALESCE(mz, 0)) AS nonquantitative_mz FROM {Found} GROUP BY key";

    /// <summary>
    /// The join and filter that drop the flagged transitions from one report's rows. The drop table has one
    /// row per key, so the join never multiplies a row.
    /// </summary>
    internal static string DropClause(ICollection<string> header, ColumnOverrides? overrides) =>
        $" LEFT JOIN {Drop} ON nonquantitative_key = {KeySql(header, overrides)} "
        + $"WHERE nonquantitative_key IS NULL OR {MzSql(header)} < nonquantitative_mz - {MzTolerance}";

    /// <summary>
    /// Refuse a report that does not say which transition is flagged: without the peptide, the fragment
    /// ion and both charges, the key would match more than what was switched off (y7 at 1+ and at 2+).
    /// </summary>
    internal static void RequireKeyColumns(
        string filePath, ICollection<string> header, ColumnOverrides? overrides)
    {
        var cols = SkylineColumns.Detect(header, overrides);
        var missing = new[] { cols.Peptide, cols.Transition, cols.PrecursorCharge, cols.ProductCharge }
            .Where(c => !header.Contains(c)).ToList();
        if (missing.Count > 0)
            throw new InvalidOperationException(
                $"{Path.GetFileName(filePath)}: cannot tell which transitions are marked non-quantitative "
                + $"in Skyline, because the report has no column {string.Join(", ", missing)}.");
    }

    /// <summary>
    /// SQL for a transition's identity, comparable between reports whatever type each stored its columns
    /// as. A column the report lacks is left blank, which only a report with nothing flagged gets away
    /// with (<see cref="RequireKeyColumns"/>).
    /// </summary>
    private static string KeySql(ICollection<string> header, ColumnOverrides? overrides)
    {
        var cols = SkylineColumns.Detect(header, overrides);
        return "(" + string.Join(" || '|' || ", new[]
        {
            Text(header, cols.Peptide), Text(header, cols.Transition),
            Charge(header, cols.PrecursorCharge), Charge(header, cols.ProductCharge),
        }) + ")";
    }

    private static string Raw(string column) => $"CAST(\"{column}\" AS VARCHAR)";

    private static string Text(ICollection<string> header, string column) =>
        header.Contains(column) ? $"COALESCE({Raw(column)}, '')" : "''";

    private static string Charge(ICollection<string> header, string column) =>
        header.Contains(column)
            ? $"COALESCE(CAST(TRY_CAST(TRY_CAST({Raw(column)} AS DOUBLE) AS BIGINT) AS VARCHAR), '')"
            : "''";

    private static string MzSql(ICollection<string> header) =>
        SkylineColumns.FindColumn(header, "Precursor Mz") is { } mz
            ? $"TRY_CAST({Raw(mz)} AS DOUBLE)"
            : "CAST(NULL AS DOUBLE)";
}
