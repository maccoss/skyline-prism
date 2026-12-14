using Parquet;
using Parquet.Schema;

namespace SkylinePrism.Core.Remote;

/// <summary>
/// One row of the PRISM transition report (<c>Skyline-PRISM.skyr</c>: row source Transition, sublist
/// <c>Results!*</c>): a transition paired with one of its results. The result fields are null for a
/// transition with no peak at all.
/// </summary>
public struct TransitionReportRow
{
    public string? Protein;
    public string? ProteinAccession;
    public string? ProteinGene;
    public string? Peptide;
    public string? PeptideModifiedSequenceUnimodIds;
    public int? PrecursorCharge;
    public double? PrecursorMz;
    public double? IsotopeDotProduct;
    public double? DetectionQValue;
    public string? FragmentIon;
    public int? ProductCharge;
    public double? ProductMz;
    public double? Area;
    public double? Background;
    public double? RetentionTime;
    public double? StartTime;
    public double? EndTime;
    public double? Fwhm;
    public double? ShapeCorrelation;
    public bool? Truncated;
    public string? ReplicateName;
    public string? FileName;
    public double? TicArea;
    public DateTime? AcquiredTime;
}

/// <summary>Reads a value from a row in place; the row is too big to copy once per column.</summary>
public delegate T TransitionRowGetter<out T>(in TransitionReportRow row);

/// <summary>
/// A column of the PRISM transition report: the property path <c>Skyline-PRISM.skyr</c> names it by,
/// the invariant name Skyline's Parquet export writes it under, and how to write it.
/// </summary>
public sealed class TransitionReportColumn
{
    public required string PropertyPath { get; init; }
    public required DataField Field { get; init; }
    public bool IsString { get; private init; }
    /// <summary>Writes the column of the first rows of a buffer to a row group.</summary>
    public required Func<ParquetRowGroupWriter, TransitionReportRow[], int, Task> WriteAsync { get; init; }

    public string Name => Field.Name;

    internal static TransitionReportColumn Str(string propertyPath, string name, TransitionRowGetter<string?> getter)
    {
        var field = new DataField(name, typeof(string), isNullable: true);
        return new TransitionReportColumn
        {
            PropertyPath = propertyPath,
            Field = field,
            IsString = true,
            WriteAsync = (rowGroup, rows, count) =>
            {
                var values = new string?[count];
                for (var i = 0; i < count; i++)
                    values[i] = getter(in rows[i]);
                return rowGroup.WriteAsync(field, values);
            },
        };
    }

    internal static TransitionReportColumn Of<T>(string propertyPath, string name, TransitionRowGetter<T?> getter,
        DataField? field = null) where T : struct
    {
        field ??= new DataField(name, typeof(T?));
        return new TransitionReportColumn
        {
            PropertyPath = propertyPath,
            Field = field,
            WriteAsync = (rowGroup, rows, count) =>
            {
                var values = new T?[count];
                for (var i = 0; i < count; i++)
                    values[i] = getter(in rows[i]);
                return rowGroup.WriteAsync<T>(field, new ReadOnlyMemory<T?>(values));
            },
        };
    }

    /// <summary>
    /// A time, written as Skyline's Parquet export writes every DateTime: the TIMESTAMP logical type
    /// adjusted to UTC, to the millisecond. A local time is converted to UTC; a time with no zone, as
    /// <c>acquired_time</c> is in a .sky, is written as though it were UTC, so the output is the same
    /// on every computer.
    /// </summary>
    internal static TransitionReportColumn Timestamp(string propertyPath, string name, TransitionRowGetter<DateTime?> getter) =>
        Of(propertyPath, name, (in TransitionReportRow row) => ToStoredTime(getter(in row)),
            new DateTimeDataField(name, DateTimeFormat.Timestamp, true, DateTimeTimeUnit.Millis, true));

    private static DateTime? ToStoredTime(DateTime? time) =>
        time is { Kind: DateTimeKind.Local } local ? local.ToUniversalTime() : time;
}

/// <summary>
/// The columns of <c>Skyline-PRISM.skyr</c>, in its order, under the invariant names Skyline's
/// Parquet export gives them.
/// </summary>
public static class TransitionReportColumns
{
    private const string Results = "Results!*.Value.";
    private const string ResultFile = Results + "PrecursorResult.PeptideResult.ResultFile.";

    public static readonly IReadOnlyList<TransitionReportColumn> Prism =
    [
        TransitionReportColumn.Str("Precursor.Peptide.Protein", "Protein", (in r) => r.Protein),
        TransitionReportColumn.Str("Precursor.Peptide.Protein.Accession", "ProteinAccession", (in r) => r.ProteinAccession),
        TransitionReportColumn.Str("Precursor.Peptide.Protein.Gene", "ProteinGene", (in r) => r.ProteinGene),
        TransitionReportColumn.Str("Precursor.Peptide", "Peptide", (in r) => r.Peptide),
        TransitionReportColumn.Str("Precursor.Peptide.ModifiedSequence.UnimodIds", "PeptideModifiedSequenceUnimodIds", (in r) => r.PeptideModifiedSequenceUnimodIds),
        TransitionReportColumn.Of("Precursor.Charge", "PrecursorCharge", (in r) => r.PrecursorCharge),
        TransitionReportColumn.Of("Precursor.Mz", "PrecursorMz", (in r) => r.PrecursorMz),
        TransitionReportColumn.Of(Results + "PrecursorResult.IsotopeDotProduct", "IsotopeDotProduct", (in r) => r.IsotopeDotProduct),
        TransitionReportColumn.Of(Results + "PrecursorResult.DetectionQValue", "DetectionQValue", (in r) => r.DetectionQValue),
        TransitionReportColumn.Str("FragmentIon", "FragmentIon", (in r) => r.FragmentIon),
        TransitionReportColumn.Of("ProductCharge", "ProductCharge", (in r) => r.ProductCharge),
        TransitionReportColumn.Of("ProductMz", "ProductMz", (in r) => r.ProductMz),
        TransitionReportColumn.Of(Results + "Area", "Area", (in r) => r.Area),
        TransitionReportColumn.Of(Results + "Background", "Background", (in r) => r.Background),
        TransitionReportColumn.Of(Results + "RetentionTime", "RetentionTime", (in r) => r.RetentionTime),
        TransitionReportColumn.Of(Results + "StartTime", "StartTime", (in r) => r.StartTime),
        TransitionReportColumn.Of(Results + "EndTime", "EndTime", (in r) => r.EndTime),
        TransitionReportColumn.Of(Results + "Fwhm", "Fwhm", (in r) => r.Fwhm),
        TransitionReportColumn.Of(Results + "ShapeCorrelation", "ShapeCorrelation", (in r) => r.ShapeCorrelation),
        TransitionReportColumn.Of(Results + "Truncated", "Truncated", (in r) => r.Truncated),
        TransitionReportColumn.Str(ResultFile + "Replicate.Name", "ReplicateName", (in r) => r.ReplicateName),
        TransitionReportColumn.Str(ResultFile + "FileName", "FileName", (in r) => r.FileName),
        TransitionReportColumn.Of(ResultFile + "TicArea", "TicArea", (in r) => r.TicArea),
        TransitionReportColumn.Timestamp(ResultFile + "AcquiredTime", "AcquiredTime", (in r) => r.AcquiredTime),
    ];
}
