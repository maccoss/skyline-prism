namespace SkylinePrism.Core.Remote;

/// <summary>
/// A Skyline document pointer (<c>.skyp</c>), which Panorama offers in place of downloading a
/// <c>.sky.zip</c>: the WebDAV URL of the archive on the first line, then optional "key:value" lines
/// such as <c>FileSize:475831</c> and <c>DownloadingUser:someone@example.org</c>. Values that do not
/// parse are ignored, as Skyline's own SkypFile ignores them.
/// </summary>
public sealed class SkypFile
{
    public const string Extension = ".skyp";

    public required Uri SkyZipUri { get; init; }

    /// <summary>The archive's size when the pointer was made, if the server said.</summary>
    public long? FileSize { get; init; }

    /// <summary>The Panorama account the pointer was made for, if any.</summary>
    public string? DownloadingUser { get; init; }

    public static bool IsSkypPath(string? path) =>
        path is not null && path.EndsWith(Extension, StringComparison.OrdinalIgnoreCase);

    public static SkypFile Load(string path) => Parse(File.ReadLines(path), path);

    /// <param name="lines">The file's lines.</param>
    /// <param name="name">What to call the file in an error.</param>
    public static SkypFile Parse(IEnumerable<string> lines, string name)
    {
        Uri? uri = null;
        long? fileSize = null;
        string? downloadingUser = null;
        foreach (var line in lines.Where(l => !string.IsNullOrWhiteSpace(l)))
        {
            if (uri is null)
            {
                var url = line.Trim();
                if (!RemoteSkyDocument.TryParseUrl(url, out uri))
                    throw new InvalidDataException(
                        $"{name}: the first line should be the http(s) URL of a .sky.zip file, but is '{url}'.");
                continue;
            }
            var colon = line.IndexOf(':');
            if (colon <= 0)
                continue;
            var key = line[..colon].Trim();
            var value = line[(colon + 1)..].Trim();
            if (key == "FileSize" && long.TryParse(value, out var size) && size > 0)
                fileSize = size;
            else if (key == "DownloadingUser" && value.Length > 0)
                downloadingUser = value;
        }
        if (uri is null)
            throw new InvalidDataException($"{name} does not contain the URL of a .sky.zip file.");
        return new SkypFile { SkyZipUri = uri, FileSize = fileSize, DownloadingUser = downloadingUser };
    }
}
