using System;
using System.Collections.Generic;
using System.Linq;
using SkylinePrism.Core.DifferentialAnalysis;

namespace SkylinePrism.App;

/// <summary>
/// An analysis in the Differential pane, by name: every choice that decides which samples are compared and
/// with what model. A part the design does not use is null or empty.
/// </summary>
/// <remarks>
/// The pane keeps the last one the user asked for. After a load - another metadata file, level or run - the
/// pickers are filled from what the new data has, and the analysis runs by itself only if that is still the
/// same one. Anything else is a different analysis, which the user is told about and starts.
/// </remarks>
internal sealed record DiffSetup(
    DifferentialDesign Design,
    string? GroupBy,
    IReadOnlyList<string> ArmA,
    IReadOnlyList<string> ArmB,
    string? Subject,
    string? Axis,
    IReadOnlyList<(string Name, CovariateKind Kind)> Covariates,
    QuantRestriction? Restriction)
{
    /// <summary>Whether everything the design needs has been picked.</summary>
    public bool IsComplete =>
        (Design.IsTrend() || (GroupBy is not null && ArmA.Count > 0 && ArmB.Count > 0))
        && (!Design.UsesSubjects() || Subject is not null)
        && (!Design.UsesAxis() || Axis is not null);

    /// <summary>
    /// How this setup, filled in from newly loaded data, differs from the one <paramref name="asked"/> for:
    /// one phrase each for the status line, and none if it is the same analysis.
    /// </summary>
    /// <param name="asked">The analysis the user last asked for.</param>
    /// <param name="groups">
    /// Every value the Group by column has now. Without it, an arm that went back to its default would have
    /// the other arm's value reported as gone too.
    /// </param>
    public IReadOnlyList<string> DifferencesFrom(DiffSetup asked, IReadOnlyCollection<string> groups)
    {
        // Without its design nothing else can be compared: the other choices belong to another question.
        if (Design != asked.Design)
            return new[] { asked.Design.UsesAxis() ? "no numeric column to fit a trend over" : "the design has changed" };

        var found = new List<string>();
        if (GroupBy != asked.GroupBy)
        {
            found.Add($"no column {asked.GroupBy} to group by");
        }
        else
        {
            var gone = asked.ArmA.Concat(asked.ArmB).Except(groups).ToList();
            if (gone.Count > 0)
                found.Add($"{GroupBy} has no {string.Join(" or ", gone)}");
            else if (!ArmA.ToHashSet().SetEquals(asked.ArmA) || !ArmB.ToHashSet().SetEquals(asked.ArmB))
                found.Add($"the groups are now {string.Join(" + ", ArmA)} and {string.Join(" + ", ArmB)}");
        }

        if (Subject != asked.Subject)
            found.Add(asked.Subject is null ? $"the Subject column is now {Subject}" : $"no Subject column {asked.Subject}");
        if (Axis != asked.Axis)
            found.Add($"no trend column {asked.Axis}");

        foreach (var (name, kind) in asked.Covariates)
        {
            var now = Covariates.Where(c => c.Name == name).ToList();
            if (now.Count == 0)
                found.Add($"no covariate {name}");
            else if (now[0].Kind != kind)
                found.Add($"the covariate {name} is now {now[0].Kind.ToString().ToLowerInvariant()}, "
                    + $"not {kind.ToString().ToLowerInvariant()}");
        }

        found.AddRange(Covariates.Where(c => asked.Covariates.All(a => a.Name != c.Name))
            .Select(c => $"the covariate {c.Name} is ticked again"));

        if (asked.Restriction is { } wanted)
        {
            var kept = Restriction?.Column == wanted.Column ? Restriction.Values : Array.Empty<string>();
            var gone = wanted.Values.Except(kept).ToList();
            if (gone.Count > 0)
                found.Add($"no {wanted.Column} = {string.Join(" or ", gone)} to restrict the trend to");
            else if (kept.Count != wanted.Values.Count)
                found.Add($"the trend is now restricted to {Restriction!.Describe()}");
        }
        else if (Restriction is { } added)
        {
            found.Add($"the trend is now restricted to {added.Describe()}");
        }

        return found;
    }
}
