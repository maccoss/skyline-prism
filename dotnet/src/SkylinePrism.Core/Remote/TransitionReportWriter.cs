using System.IO.Compression;
using Parquet;
using Parquet.Schema;

namespace SkylinePrism.Core.Remote;

/// <summary>
/// Writes <see cref="TransitionReportRow"/>s to Parquet in the shape Skyline's own report export
/// gives: invariant column names, every column optional, times as TIMESTAMP(MILLIS) adjusted to UTC,
/// Zstd. Only one row group is held, so memory does not grow with the document; a full row group is
/// encoded on a background task while the next one fills, which takes two buffers.
/// </summary>
public sealed class TransitionReportWriter : IAsyncDisposable
{
    /// <summary>
    /// Skyline makes row groups of about 2.16M rows for this report; fewer keeps the buffered rows
    /// (about 260 bytes each, two buffers) to a modest amount of memory.
    /// </summary>
    public const int DefaultRowsPerGroup = 500_000;

    private readonly IReadOnlyList<TransitionReportColumn> _columns;
    private readonly ParquetWriter _writer;
    private TransitionReportRow[] _buffer;
    // The buffer of the row group _pendingWrite is writing, which becomes the next one to fill
    private TransitionReportRow[] _spareBuffer;
    private Task _pendingWrite = Task.CompletedTask;
    private int _count;

    private TransitionReportWriter(IReadOnlyList<TransitionReportColumn> columns, ParquetWriter writer, int rowsPerGroup)
    {
        _columns = columns;
        _writer = writer;
        _buffer = new TransitionReportRow[rowsPerGroup];
        _spareBuffer = new TransitionReportRow[rowsPerGroup];
    }

    public long RowsWritten { get; private set; }

    public static async Task<TransitionReportWriter> CreateAsync(Stream output,
        IReadOnlyList<TransitionReportColumn> columns, int rowsPerGroup = DefaultRowsPerGroup)
    {
        var schema = new ParquetSchema(columns.Select(c => (Field)c.Field).ToArray());
        // Skyline's Parquet.Net 6 exporter's settings: Zstd, and dictionary encoding for the string
        // columns, which repeat heavily (protein, peptide, replicate, file).
        var options = new ParquetOptions
        {
            CompressionMethod = CompressionMethod.Zstd,
            CompressionLevel = CompressionLevel.Optimal,
            DictionaryEncodingSampleSize = 10000,
        };
        foreach (var column in columns.Where(c => c.IsString))
            options.ColumnEncodingHints[column.Field.Path.ToString()] = EncodingHint.Dictionary;

        var writer = await ParquetWriter.CreateAsync(schema, output, options);
        return new TransitionReportWriter(columns, writer, rowsPerGroup);
    }

    public async ValueTask AddAsync(TransitionReportRow row)
    {
        _buffer[_count++] = row;
        if (_count == _buffer.Length)
            await StartRowGroupAsync();
    }

    /// <summary>
    /// Waits for the previous row group, then starts writing the buffered rows on a background task
    /// and switches to the other buffer.
    /// </summary>
    private async Task StartRowGroupAsync()
    {
        await _pendingWrite;
        if (_count == 0)
            return;
        var rows = _buffer;
        var count = _count;
        _pendingWrite = Task.Run(() => WriteRowGroupAsync(rows, count));
        _buffer = _spareBuffer;
        _spareBuffer = rows;
        _count = 0;
    }

    private async Task WriteRowGroupAsync(TransitionReportRow[] rows, int count)
    {
        using (var rowGroup = _writer.CreateRowGroup())
        {
            foreach (var column in _columns)
                await column.WriteAsync(rowGroup, rows, count);
            rowGroup.CompleteValidate();
        }
        RowsWritten += count;
        // Let the strings go before the buffer is reused
        Array.Clear(rows, 0, count);
    }

    public async ValueTask DisposeAsync()
    {
        await StartRowGroupAsync();
        await _pendingWrite;
        await _writer.DisposeAsync();
    }
}
