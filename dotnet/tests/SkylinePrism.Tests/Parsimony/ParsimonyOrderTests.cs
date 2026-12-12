using System;
using System.Collections.Generic;
using System.Linq;
using SkylinePrism.Core.Parsimony;
using Xunit;

namespace SkylinePrism.Tests.Parsimony;

/// <summary>
/// A protein group's peptide lists must not depend on the order the peptide-protein records arrive in.
/// <para>
/// The records come from a DuckDB query over the merged data, and on a real-sized cohort that query
/// does not return rows in the same order from one run to the next. The lists used to be taken
/// straight from hash sets filled in arrival order, and their order is the row order of the protein
/// rollup's peptide matrix and of <c>proteins_raw_residuals.parquet</c> - so the residual files
/// differed byte-wise between identical runs (36,133 of 40,662 rows in a different position on a
/// 4-batch, 72-sample cohort) and any order-sensitive protein rollup was exposed to the same drift.
/// </para>
/// </summary>
public class ParsimonyOrderTests
{
    private static List<ParsimonyEngine.Record> Records()
    {
        // Two distinguishable proteins sharing a peptide, one indistinguishable pair, one subsumed.
        var protToPeps = new Dictionary<string, string[]>
        {
            ["P1"] = new[] { "PEPA", "PEPB", "PEPC", "SHARED", "PEPZ", "PEPM" },
            ["P2"] = new[] { "PEPD", "PEPE", "SHARED", "PEPY", "PEPK" },
            ["P3"] = new[] { "PEPF", "PEPG", "PEPH" },
            ["P4"] = new[] { "PEPF", "PEPG", "PEPH" },
            ["P5"] = new[] { "PEPA", "PEPB" },
        };
        var recs = new List<ParsimonyEngine.Record>();
        foreach (var (prot, peps) in protToPeps)
            foreach (var pep in peps)
                recs.Add(new ParsimonyEngine.Record(pep, prot, prot, "", prot));
        return recs;
    }

    private static List<ProteinGroup> Groups(IEnumerable<ParsimonyEngine.Record> records) =>
        ParsimonyEngine.ComputeProteinGroups(ParsimonyEngine.BuildMap(records));

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void PeptideLists_DoNotDependOnRecordOrder(int seed)
    {
        var records = Records();
        var rng = new Random(seed);
        var shuffled = records.OrderBy(_ => rng.Next()).ToList();

        var a = Groups(records);
        var b = Groups(shuffled);

        Assert.Equal(a.Select(g => g.GroupId), b.Select(g => g.GroupId));
        for (var i = 0; i < a.Count; i++)
        {
            Assert.Equal(a[i].LeadingProtein, b[i].LeadingProtein);
            Assert.Equal(a[i].Peptides, b[i].Peptides);
            Assert.Equal(a[i].UniquePeptides, b[i].UniquePeptides);
            Assert.Equal(a[i].RazorPeptides, b[i].RazorPeptides);
            Assert.Equal(a[i].AllMappedPeptides, b[i].AllMappedPeptides);
        }
    }

    [Fact]
    public void PeptideLists_AreInOrdinalOrder()
    {
        foreach (var g in Groups(Records().AsEnumerable().Reverse()))
        {
            Assert.Equal(g.Peptides.OrderBy(x => x, StringComparer.Ordinal), g.Peptides);
            Assert.Equal(g.AllMappedPeptides.OrderBy(x => x, StringComparer.Ordinal), g.AllMappedPeptides);
        }
    }
}
