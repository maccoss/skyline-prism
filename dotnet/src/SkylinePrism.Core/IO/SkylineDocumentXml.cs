using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Xml;

namespace SkylinePrism.Core.IO;

/// <summary>
/// Reading the header of a Skyline document (<c>.sky</c>, or the document inside a <c>.sky.zip</c>):
/// opening it, and the elements of <c>&lt;settings_summary&gt;</c> that describe replicates.
/// </summary>
/// <remarks>
/// <para>The one implementation of these, shared by the CLI's <see cref="SkylineReplicateTable"/> and the
/// tool's <c>SkyDocumentInfo</c> (in the Windows-only Skyline project, which the cross-platform CLI
/// cannot reference). They were two copies once; a fix to one would not have reached the other, and the
/// tool and the CLI would then have read one document two ways.</para>
/// <para>Everything here is the document's STORED form. What Skyline's reports show differs for some
/// annotation types (a true/false annotation is stored only when checked, and as its own name); that
/// conversion belongs to the reader that claims to reproduce a report - see
/// <see cref="SkylineReplicateTable"/>.</para>
/// </remarks>
public static class SkylineDocumentXml
{
    /// <summary>Skyline's shared-document archive extension (<c>SrmDocumentSharing.EXT_SKY_ZIP</c>).</summary>
    public const string ArchiveExtension = ".sky.zip";

    /// <summary>Whether this path names a shared archive, by extension.</summary>
    public static bool IsArchive(string? path) =>
        !string.IsNullOrWhiteSpace(path)
        && path!.EndsWith(ArchiveExtension, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Settings for every header read: no DTD processing and no resolver, so nothing in a user's file
    /// is fetched or expanded.
    /// </summary>
    public static XmlReaderSettings ReaderSettings() => new()
    {
        IgnoreComments = true,
        IgnoreWhitespace = true,
        DtdProcessing = DtdProcessing.Prohibit,
        XmlResolver = null,
    };

    /// <summary>
    /// The document's XML, whether <paramref name="path"/> names a <c>.sky</c> or a <c>.sky.zip</c> - in
    /// which case the archive's document entry is read in place, with nothing extracted. The returned
    /// stream owns the archive, so disposing it closes both.
    /// </summary>
    /// <exception cref="InvalidDataException">An archive holding no <c>.sky</c>, or more than one.</exception>
    public static Stream OpenDocument(string path) =>
        IsArchive(path) ? OpenDocumentEntry(path) : OpenShared(path);

    /// <summary>
    /// The archive's <c>.sky</c> entry, for reading. The returned stream owns the archive.
    /// </summary>
    /// <exception cref="InvalidDataException">The zip holds no <c>.sky</c>, or more than one.</exception>
    public static Stream OpenDocumentEntry(string archivePath)
    {
        var archive = OpenArchive(archivePath);
        try
        {
            return new OwnedEntryStream(archive, FindDocumentEntry(archive, archivePath).Open());
        }
        catch
        {
            archive.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Open a <c>.sky.zip</c> for reading without taking it hostage. <c>ZipFile.OpenRead</c> shares
    /// Read and nothing else, so while a header is being read nobody could replace or delete the
    /// archive - a re-download of the same plate, say.
    /// </summary>
    public static ZipArchive OpenArchive(string archivePath) =>
        new(OpenShared(archivePath), ZipArchiveMode.Read, leaveOpen: false);

    private static FileStream OpenShared(string path) =>
        new(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);

    /// <summary>
    /// The single <c>.sky</c> entry, by Skyline's own rule (<c>SrmDocumentSharing.FindSharedSkylineFile</c>):
    /// among the entries at or near the top level, exactly one must end in <c>.sky</c>. Deeper entries
    /// are ignored because a shared archive may carry vendor data folders. Anything else is ambiguous,
    /// and guessing would read another document's samples.
    /// </summary>
    /// <exception cref="InvalidDataException">No such entry, or more than one.</exception>
    public static ZipArchiveEntry FindDocumentEntry(ZipArchive archive, string archivePath)
    {
        var candidates = archive.Entries
            .Where(e => e.FullName.EndsWith(".sky", StringComparison.OrdinalIgnoreCase)
                        && e.FullName.Count(c => c is '/' or '\\') <= 2)
            .ToList();

        if (candidates.Count == 1)
            return candidates[0];

        var name = Path.GetFileName(archivePath);
        throw new InvalidDataException(
            candidates.Count == 0
                ? $"'{name}' contains no Skyline document (.sky), so it is not a shared document "
                  + "archive. If it came from Panorama, download the document rather than a folder of "
                  + "files."
                : $"'{name}' contains {candidates.Count} Skyline documents "
                  + $"({string.Join(", ", candidates.Take(4).Select(c => c.FullName))}), so PRISM "
                  + "cannot tell which one to use. Extract it and add the document you want.");
    }

    /// <summary>A replicate annotation as <c>&lt;data_settings&gt;</c> defines it.</summary>
    /// <param name="Name">The annotation's name - the column a report heads it with.</param>
    /// <param name="Type">Skyline's <c>AnnotationType</c> name: <c>text</c>, <c>number</c>,
    /// <c>true_false</c> or <c>value_list</c> (<c>text</c> when the attribute is missing, as Skyline
    /// reads it).</param>
    /// <param name="IsCalculated">Defined by an <c>&lt;expression&gt;</c>: Skyline computes its values
    /// and stores none, so the document alone cannot give them.</param>
    public sealed record AnnotationDefinition(string Name, string Type, bool IsCalculated)
    {
        /// <summary>Whether this is a true/false annotation.</summary>
        public bool IsTrueFalse => Type.Equals("true_false", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Read an <c>&lt;annotation&gt;</c> element in the main loop of a header read. A DEFINITION (in
    /// <c>&lt;data_settings&gt;</c>) carries <c>targets</c>; one that targets replicates is returned and
    /// its children (list values, an expression) are consumed, leaving the reader on its end element.
    /// Anything else returns null with the reader where it was.
    /// </summary>
    public static AnnotationDefinition? ReadReplicateAnnotationDefinition(XmlReader reader)
    {
        var name = reader.GetAttribute("name");
        var targets = reader.GetAttribute("targets");
        if (string.IsNullOrWhiteSpace(name) || targets is null || !TargetsReplicate(targets))
            return null;

        var type = reader.GetAttribute("type");
        var calculated = false;
        if (!reader.IsEmptyElement)
        {
            // ReadSubtree leaves the outer reader on </annotation> when disposed, so the caller's next
            // Read() lands on the following node, exactly as it would after an empty element.
            using var subtree = reader.ReadSubtree();
            while (subtree.Read())
                if (subtree.NodeType == XmlNodeType.Element && subtree.LocalName == "expression")
                    calculated = true;
        }
        return new AnnotationDefinition(name!, string.IsNullOrEmpty(type) ? "text" : type!, calculated);
    }

    /// <summary>
    /// <c>targets</c> is a comma-separated list, e.g. <c>"protein, peptide, replicate, precursor_result"</c>.
    /// Match the <c>replicate</c> entry exactly, or <c>precursor_result</c> and <c>transition_result</c>
    /// would count as replicate annotations.
    /// </summary>
    public static bool TargetsReplicate(string targets) => targets
        .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Any(t => t.Equals("replicate", StringComparison.OrdinalIgnoreCase));

    /// <summary>One <c>&lt;replicate&gt;</c> element, as stored.</summary>
    /// <param name="SampleTypeCode">The <c>sample_type</c> attribute (<c>SampleType.Name</c>: <c>qc</c>,
    /// <c>standard</c>...), or null when omitted - Skyline omits it for Unknown.</param>
    /// <param name="BatchName">The <c>batch_name</c> attribute, or null when omitted.</param>
    /// <param name="AnalyteConcentration">The <c>analyte_concentration</c> attribute, or null.</param>
    /// <param name="SampleDilutionFactor">The <c>sample_dilution_factor</c> attribute, or null when
    /// omitted - Skyline omits it at its default of 1.</param>
    /// <param name="Annotations">The replicate's own annotation values, by name, as stored: an
    /// annotation with no value is absent or empty.</param>
    /// <param name="SampleFiles">The <c>file_path</c> of every <c>&lt;sample_file&gt;</c>, in document
    /// order.</param>
    public sealed record ReplicateElement(
        string Name, string? SampleTypeCode, string? BatchName, string? AnalyteConcentration,
        string? SampleDilutionFactor, IReadOnlyDictionary<string, string> Annotations,
        IReadOnlyList<string> SampleFiles);

    /// <summary>
    /// Read one <c>&lt;replicate&gt;</c>. Positioned on the element; leaves the reader on
    /// <c>&lt;/replicate&gt;</c> (or on the element itself when it is empty), so the caller's next
    /// <c>Read()</c> lands on the following node.
    /// </summary>
    public static ReplicateElement ReadReplicate(XmlReader reader)
    {
        var name = reader.GetAttribute("name") ?? string.Empty;
        var sampleType = reader.GetAttribute("sample_type");
        var batch = reader.GetAttribute("batch_name");
        var concentration = reader.GetAttribute("analyte_concentration");
        var dilution = reader.GetAttribute("sample_dilution_factor");
        var annotations = new Dictionary<string, string>(StringComparer.Ordinal);
        var sampleFiles = new List<string>();

        if (!reader.IsEmptyElement)
        {
            var depth = reader.Depth;
            reader.Read(); // step into the element
            while (!reader.EOF)
            {
                if (reader.NodeType == XmlNodeType.EndElement && reader.Depth == depth
                    && reader.LocalName == "replicate")
                    break;

                if (reader.NodeType == XmlNodeType.Element && reader.LocalName == "sample_file")
                {
                    var filePath = reader.GetAttribute("file_path");
                    if (!string.IsNullOrWhiteSpace(filePath))
                        sampleFiles.Add(filePath!);
                    // Fall through to the plain Read() below: <sample_file> children (instrument info)
                    // are not needed, and letting the loop walk them keeps the position predictable.
                }

                // Only the replicate's OWN annotations, never one nested deeper (a sample file's).
                if (reader.NodeType == XmlNodeType.Element && reader.LocalName == "annotation"
                    && reader.Depth == depth + 1)
                {
                    var annName = reader.GetAttribute("name");
                    string value;
                    if (reader.IsEmptyElement)
                    {
                        value = string.Empty;
                        reader.Read();
                    }
                    else
                    {
                        // Consumes through </annotation> and lands on the next node: no further Read(),
                        // or an annotation that is the replicate's last child would swallow </replicate>.
                        value = reader.ReadElementContentAsString();
                    }
                    if (!string.IsNullOrWhiteSpace(annName))
                        annotations[annName!] = value;
                    continue;
                }

                reader.Read();
            }
        }

        return new ReplicateElement(name, sampleType, batch, concentration, dilution, annotations, sampleFiles);
    }

    /// <summary>A zip entry's stream that owns its archive, so one <c>using</c> closes both.</summary>
    private sealed class OwnedEntryStream : Stream
    {
        private readonly ZipArchive _archive;
        private readonly Stream _inner;

        public OwnedEntryStream(ZipArchive archive, Stream inner)
        {
            _archive = archive;
            _inner = inner;
        }

        public override bool CanRead => _inner.CanRead;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();

        public override long Position
        {
            get => _inner.Position;
            set => throw new NotSupportedException();
        }

        public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);
        public override int Read(Span<byte> buffer) => _inner.Read(buffer);
        public override void Flush() => _inner.Flush();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _inner.Dispose();
                _archive.Dispose();
            }
            base.Dispose(disposing);
        }
    }
}
