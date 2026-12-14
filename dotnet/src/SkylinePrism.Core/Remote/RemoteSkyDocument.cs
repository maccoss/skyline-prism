using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using pwiz.SkylineAlgorithms.Formats.Zip;
using SkylinePrism.Core.Panorama;

namespace SkylinePrism.Core.Remote;

/// <summary>
/// A Skyline document on a web server - a <c>.sky.zip</c> on Panorama, named by its WebDAV URL or by
/// a <c>.skyp</c> pointer - read in place with HTTP Range requests. Only the zip's directory and the
/// <c>.sky</c> entry are downloaded; the <c>.skyd</c> chromatograms and any <c>.blib</c>, which are
/// most of an archive and which no report PRISM reads needs, are never fetched. Measured on a 35 GB
/// archive: 4.9 GB downloaded.
/// <para>
/// Access is anonymous first, as for a public folder. When the server refuses it, the Panorama
/// credentials this computer already has are tried in the order <see cref="PanoramaSignIn"/> gives
/// them - the same ones <c>prism publish</c> uses - and never over plain http.
/// </para>
/// </summary>
public sealed class RemoteSkyDocument : IDisposable
{
    private readonly HttpClient _client;
    private readonly HttpRangeStream _stream;
    private readonly Stopwatch _stopwatch = Stopwatch.StartNew();

    private RemoteSkyDocument(Uri uri, HttpClient client, HttpRangeStream stream, ZipEntry? skyEntry,
        PanoramaCredential? credential)
    {
        Uri = uri;
        _client = client;
        _stream = stream;
        SkyEntry = skyEntry;
        Credential = credential;
    }

    /// <summary>The archive (or plain <c>.sky</c>) on the server.</summary>
    public Uri Uri { get; }

    /// <summary>The file name at the end of <see cref="Uri"/>, unescaped: <c>Plate 1.sky.zip</c>.</summary>
    public string FileName => FileNameOf(Uri);

    /// <summary>The size of the file on the server.</summary>
    public long Length => _stream.Length;

    /// <summary>The document's entry in the archive, or null when <see cref="Uri"/> names a plain <c>.sky</c>.</summary>
    public ZipEntry? SkyEntry { get; }

    /// <summary>The credential the server accepted, or null for anonymous access.</summary>
    public PanoramaCredential? Credential { get; }

    /// <summary>
    /// Whether <paramref name="source"/> names a remote document: an http(s) URL, or a <c>.skyp</c>
    /// file that exists.
    /// </summary>
    public static bool IsRemote(string? source) =>
        source is not null && (TryParseUrl(source, out _) || SkypFile.IsSkypPath(source) && File.Exists(source));

    /// <summary>An absolute http or https URL.</summary>
    public static bool TryParseUrl(string text, out Uri uri)
    {
        if (Uri.TryCreate(text.Trim(), UriKind.Absolute, out var parsed)
            && (parsed.Scheme == Uri.UriSchemeHttp || parsed.Scheme == Uri.UriSchemeHttps))
        {
            uri = parsed;
            return true;
        }
        uri = null!;
        return false;
    }

    /// <summary>
    /// The batch label a remote document gets by default: its file name without <c>.sky.zip</c>,
    /// <c>.sky</c> or <c>.skyp</c>, as a local archive's label drops both of its extensions.
    /// </summary>
    public static string StemOf(string source)
    {
        var name = TryParseUrl(source, out var uri) ? FileNameOf(uri) : Path.GetFileName(source);
        foreach (var extension in new[] { ".sky.zip", ".skyp", ".zip", ".sky" })
        {
            if (name.EndsWith(extension, StringComparison.OrdinalIgnoreCase))
                return name[..^extension.Length];
        }
        return name;
    }

    private static string FileNameOf(Uri uri) => Uri.UnescapeDataString(Path.GetFileName(uri.AbsolutePath));

    /// <summary>
    /// Opens a remote document: reads the end of the file, and from it the zip's directory.
    /// </summary>
    /// <param name="source">An http(s) URL of a <c>.sky.zip</c> or <c>.sky</c>, or the path of a
    /// <c>.skyp</c> pointer to one.</param>
    /// <param name="access">How to reach the server; <see cref="RemoteAccess.Default"/> for this computer.</param>
    /// <param name="log">Told what was tried, never a secret.</param>
    /// <exception cref="HttpRequestException">The server refused every credential (or there were
    /// none), with the status; or it could not be reached.</exception>
    /// <exception cref="IOException">The server cannot send part of a file.</exception>
    /// <exception cref="InvalidDataException">The archive holds no <c>.sky</c>.</exception>
    public static RemoteSkyDocument Open(string source, RemoteAccess? access = null, Action<string>? log = null)
    {
        access ??= RemoteAccess.Default;
        log ??= _ => { };
        SkypFile? skyp = null;
        Uri uri;
        if (SkypFile.IsSkypPath(source) && File.Exists(source))
        {
            skyp = SkypFile.Load(source);
            uri = skyp.SkyZipUri;
        }
        else if (!TryParseUrl(source, out uri))
        {
            throw new ArgumentException($"'{source}' is not an http(s) URL or a .skyp file.", nameof(source));
        }

        var (client, stream, credential) = Connect(uri, access, log);
        try
        {
            if (skyp?.FileSize is { } expected && expected != stream.Length)
            {
                log($"WARNING: {Path.GetFileName(source)} says the archive is {expected:N0} bytes, but it is "
                    + $"{stream.Length:N0} bytes on the server; it may have been replaced since the pointer was made.");
            }
            var entry = FindSkyEntry(stream, uri);
            return new RemoteSkyDocument(uri, client, stream, entry, credential);
        }
        catch
        {
            stream.Dispose();
            client.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Anonymous first; then each credential this computer has for the server, while the server
    /// answers 401 or 403. Anything else - a missing file, an unreachable host - is not a sign-in
    /// problem and is thrown at once.
    /// </summary>
    private static (HttpClient, HttpRangeStream, PanoramaCredential?) Connect(Uri uri, RemoteAccess access, Action<string> log)
    {
        HttpRequestException? refused = null;
        var server = new Uri(uri.GetLeftPart(UriPartial.Authority));
        // Evaluated only if anonymous access is refused, so a public folder never touches the store.
        IEnumerable<PanoramaCredential?> Attempts()
        {
            yield return null;
            if (uri.Scheme != Uri.UriSchemeHttps)
                yield break;
            foreach (var credential in access.Credentials(server))
                yield return credential;
        }

        var tried = new List<string>();
        foreach (var credential in Attempts())
        {
            var client = access.CreateClient();
            client.DefaultRequestHeaders.Authorization = credential?.ToAuthenticationHeader();
            try
            {
                var stream = HttpRangeStream.Open(client, uri);
                if (credential is not null)
                    log($"Signed in to {server.Host} with {credential} from {credential.Source}.");
                return (client, stream, credential);
            }
            catch (HttpRequestException e) when (e.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
            {
                client.Dispose();
                refused = e;
                tried.Add(credential is null ? "anonymous access" : $"{credential} from {credential.Source}");
            }
            catch
            {
                client.Dispose();
                throw;
            }
        }

        var advice = uri.Scheme != Uri.UriSchemeHttps
            ? " Credentials are only sent over https; use the https:// address."
            : tried.Count == 1
                ? $" This folder is not public, and this computer has no Panorama sign-in for {server.Host}: "
                  + $"set {PanoramaSignIn.ApiKeyVariable} to an API key, or sign in from PRISM's Publish to Panorama window."
                : " Check that the account can read this folder, and that its API key has not expired.";
        throw new HttpRequestException(
            $"{server.Host} refused {FileNameOf(uri)} (tried {string.Join(", ", tried)}).{advice}",
            refused, refused?.StatusCode);
    }

    /// <summary>
    /// The archive's <c>.sky</c>, or null when the file is not a zip (a <c>.sky</c> served as it is).
    /// A zip is recognized by its content, not its name; the directory is at the end of the file,
    /// which opening the stream has already fetched.
    /// </summary>
    private static ZipEntry? FindSkyEntry(HttpRangeStream stream, Uri uri)
    {
        var directory = new ZipDirectoryReader(stream.Length);
        while (directory.NextRange is { } range)
            directory.Supply(range.Offset, ReadRange(stream, range));
        if (!directory.IsZip)
            return null;
        // Skyline's shared archives hold one document; take the shallowest if there are more.
        return directory.Entries
                   .Where(e => e.Name.EndsWith(".sky", StringComparison.OrdinalIgnoreCase))
                   .OrderBy(e => e.Name.Count(c => c == '/'))
                   .FirstOrDefault()
               ?? throw new InvalidDataException($"{FileNameOf(uri)} does not contain a Skyline document (.sky).");
    }

    /// <summary>The bytes of a range, which may stop short at the end of the file.</summary>
    private static byte[] ReadRange(Stream stream, ByteRange range)
    {
        var bytes = new byte[Math.Min(range.Length, stream.Length - range.Offset)];
        stream.Position = range.Offset;
        stream.ReadExactly(bytes);
        return bytes;
    }

    /// <summary>
    /// The document's XML, inflated as it is read. The download and the inflating run on their own
    /// thread, ahead of the reader, so they overlap with parsing instead of alternating with it.
    /// Open one at a time; the caller disposes it.
    /// </summary>
    public Stream OpenSky()
    {
        Stream xml;
        if (SkyEntry is null)
        {
            _stream.Position = 0;
            xml = new NonClosingStream(_stream);
        }
        else
        {
            var dataRange = SkyEntry.GetDataRange(ReadRange(_stream, SkyEntry.GetLocalHeaderRange(0)));
            xml = SkyEntry.OpenDecompressed(new RangeStream(_stream, dataRange));
        }
        return new ReadAheadStream(xml);
    }

    /// <summary>What reading cost, for the log: requests, bytes and time.</summary>
    public string Statistics =>
        $"{_stream.RequestCount} requests, {_stream.BytesFetched:N0} bytes downloaded "
        + $"({100.0 * _stream.BytesFetched / Math.Max(1, _stream.Length):F1}% of {_stream.Length:N0}), "
        + (_stream.Reconnects > 0 ? $"{_stream.Reconnects} reconnects, " : "")
        + $"{_stopwatch.Elapsed.TotalSeconds:F1} s";

    public void Dispose()
    {
        _stream.Dispose();
        _client.Dispose();
    }

    /// <summary>
    /// One range of a seekable stream, read from start to end. Each read moves the source to where
    /// the last one ended, which <see cref="HttpRangeStream"/> reads from the response it has open.
    /// </summary>
    private sealed class RangeStream(Stream source, ByteRange range) : Stream
    {
        private long _position;

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => range.Length;
        public override long Position { get => _position; set => throw new NotSupportedException(); }

        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> buffer)
        {
            var count = (int)Math.Min(buffer.Length, range.Length - _position);
            if (count <= 0)
                return 0;
            source.Position = range.Offset + _position;
            var read = source.Read(buffer[..count]);
            _position += read;
            return read;
        }

        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    /// <summary>Lets the reader dispose the document's stream while the document still owns it.</summary>
    private sealed class NonClosingStream(Stream inner) : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => inner.Position; set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);
        public override int Read(Span<byte> buffer) => inner.Read(buffer);
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

/// <summary>
/// How <see cref="RemoteSkyDocument"/> reaches a server: the HTTP client it sends with, and the
/// credentials it may try. Settable so a test can put a server in memory behind it.
/// </summary>
public sealed class RemoteAccess
{
    /// <summary>This computer's network, and the Panorama sign-ins it has saved.</summary>
    public static RemoteAccess Default { get; } = new();

    /// <summary>
    /// Makes the client for one attempt. A new one per attempt, because the credential is a default
    /// header. Redirects are not followed: a sign-in page answered as a redirect must not be read as
    /// the file.
    /// </summary>
    public Func<HttpClient> CreateClient { get; init; } =
        () => new HttpClient(new SocketsHttpHandler { AllowAutoRedirect = false, UseCookies = false })
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };

    /// <summary>The credentials to try, in order, after anonymous access is refused.</summary>
    public Func<Uri, IEnumerable<PanoramaCredential>> Credentials { get; init; } =
        server => PanoramaSignIn.ForThisComputer(server).Candidates();
}
