using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace SkylinePrism.Core.IO;

/// <summary>
/// What the merge left out because Skyline's <c>Quantitative</c> flag was switched off.
/// </summary>
/// <param name="Transitions">
/// Distinct transitions left out, a transition being peptide, precursor charge and m/z, fragment ion and
/// product charge.
/// </param>
/// <param name="PeptidesRemoved">
/// Modified peptides with no quantitative transition left, which therefore appear nowhere in the output.
/// </param>
public sealed record NonQuantitativeSummary(long Transitions, long PeptidesRemoved)
{
    /// <summary>One line for the run log.</summary>
    public string Describe() => Transitions == 0
        ? "Quantitative flag: no transition is marked non-quantitative in Skyline."
        : $"Quantitative flag: left out {Transitions:N0} transition(s) marked non-quantitative in Skyline"
          + (PeptidesRemoved > 0
              ? $"; {PeptidesRemoved:N0} peptide(s) had no other transition and are not quantified."
              : ".");
}

/// <summary>
/// The SQL behind honoring Skyline's <c>Quantitative</c> flag at the merge.
/// <para>
/// The flag is the user's own statement that a transition is bad (Skyline's Quantitative column is
/// <c>TransitionDocNode.ExplicitQuantitative</c>, never inferred from the acquisition), and Skyline leaves
/// such a transition out of its own peptide areas. It is applied at the MERGE rather than in the rollup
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
/// </summary>
internal static class NonQuantitativeTransitions
{
    /// <summary>Connection-local table of the flagged transitions' keys and peptides.</summary>
    internal const string Table = "prism_nonquantitative";

    internal static string? FlagColumn(ICollection<string> header) =>
        SkylineColumns.FindColumn(header, "Quantitative");

    /// <summary>
    /// SELECT of (key, pep, raw) for every row of one report whose flag is not plainly true. A value that
    /// is present but not a boolean comes through too, so the caller can refuse it by name rather than
    /// quietly quantify a transition somebody may have switched off.
    /// </summary>
    internal static string FlaggedSelect(
        string filePath, string source, ICollection<string> header, ColumnOverrides? overrides)
    {
        var raw = $"CAST(\"{FlagColumn(header)}\" AS VARCHAR)";
        var peptide = SkylineColumns.Detect(header, overrides).Peptide;
        return $"SELECT DISTINCT {KeySql(filePath, header, overrides)} AS key, "
             + $"COALESCE(CAST(\"{peptide}\" AS VARCHAR), '') AS pep, {raw} AS raw FROM {source} "
             + $"WHERE {raw} IS NOT NULL AND {raw} NOT IN ('', '#N/A') "
             + $"AND NOT COALESCE(TRY_CAST({raw} AS BOOLEAN), false)";
    }

    /// <summary>
    /// SQL for a transition's identity, comparable between reports whatever type each stored its columns
    /// as. The precursor m/z, to the nearest whole number, is what tells the heavy form of a peptide from
    /// the light one - their modified sequence reads the same - without depending on how many decimals an
    /// export wrote.
    /// </summary>
    internal static string KeySql(string filePath, ICollection<string> header, ColumnOverrides? overrides)
    {
        var cols = SkylineColumns.Detect(header, overrides);
        var missing = new[] { cols.Peptide, cols.Transition, cols.PrecursorCharge, cols.ProductCharge }
            .Where(c => !header.Contains(c)).ToList();
        if (missing.Count > 0)
            throw new InvalidOperationException(
                $"{Path.GetFileName(filePath)}: cannot tell which transitions are marked non-quantitative "
                + $"in Skyline, because the report has no column {string.Join(", ", missing)}.");

        static string Text(string column) => $"COALESCE(CAST(\"{column}\" AS VARCHAR), '')";
        static string Whole(string column) =>
            $"COALESCE(CAST(CAST(round(TRY_CAST(CAST(\"{column}\" AS VARCHAR) AS DOUBLE)) AS BIGINT) AS VARCHAR), '')";
        var mz = SkylineColumns.FindColumn(header, "Precursor Mz");
        return "(" + string.Join(" || '|' || ", new[]
        {
            Text(cols.Peptide), Text(cols.Transition), Whole(cols.PrecursorCharge),
            Whole(cols.ProductCharge), mz is null ? "''" : Whole(mz),
        }) + ")";
    }
}
