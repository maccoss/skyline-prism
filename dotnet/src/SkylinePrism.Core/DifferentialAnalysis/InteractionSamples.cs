using System;
using System.Collections.Generic;
using System.Linq;

namespace SkylinePrism.Core.DifferentialAnalysis;

/// <summary>The samples a <see cref="DifferentialDesign.Interaction"/> contrast runs over.</summary>
/// <param name="A">Arm A's usable columns, in the order picked.</param>
/// <param name="B">Arm B's usable columns, in the order picked.</param>
/// <param name="X">The axis value of each usable sample, in the order [A..., B...].</param>
/// <param name="SubjectOf">Each usable sample's subject in the order [A..., B...], or null when the
/// contrast is not blocked by subject.</param>
/// <param name="Messages">What was left out and why.</param>
public sealed record InteractionSelection(
    IReadOnlyList<int> A,
    IReadOnlyList<int> B,
    IReadOnlyList<double> X,
    IReadOnlyList<string>? SubjectOf,
    IReadOnlyList<string> Messages);

/// <summary>
/// Which samples an interaction contrast uses - the one place that decides it, so the test, the raw
/// values beside it and the pane's plots cannot disagree about the samples.
/// </summary>
/// <remarks>
/// A sample with no value on the axis carries no information about a slope and is left out. With a
/// subject column, a sample with no subject is left out too, as the blocked design leaves it out
/// (<see cref="BlockedSamples"/>): a blank subject is far more often a missing annotation than an
/// unrelated sample, and a guess either way changes the correlation.
/// </remarks>
public static class InteractionSamples
{
    /// <summary>
    /// Select the usable samples. <paramref name="xValues"/> and <paramref name="subjectLabels"/> are
    /// indexed by MATRIX COLUMN, as a metadata column arrives.
    /// </summary>
    public static InteractionSelection Resolve(IReadOnlyList<int> groupA, IReadOnlyList<int> groupB,
        IReadOnlyList<double> xValues, IReadOnlyList<string?>? subjectLabels)
    {
        var messages = new List<string>();
        bool HasX(int c) => c >= 0 && c < xValues.Count && double.IsFinite(xValues[c]);

        var a = groupA.Where(HasX).ToList();
        var b = groupB.Where(HasX).ToList();
        var noValue = groupA.Count + groupB.Count - a.Count - b.Count;
        if (noValue > 0)
            messages.Add($"{noValue} sample(s) have no value on the trend axis and were left out.");

        List<string>? subjectOf = null;
        if (subjectLabels is not null)
        {
            var blocked = BlockedSamples.Resolve(subjectLabels, a, b);
            if (blocked.Dropped > 0)
                messages.Add($"{blocked.Dropped} sample(s) have no subject and were left out.");
            a = blocked.A.ToList();
            b = blocked.B.ToList();
            subjectOf = blocked.SubjectOf.ToList();
        }

        var x = a.Concat(b).Select(c => xValues[c]).ToList();
        return new InteractionSelection(a, b, x, subjectOf, messages);
    }
}
