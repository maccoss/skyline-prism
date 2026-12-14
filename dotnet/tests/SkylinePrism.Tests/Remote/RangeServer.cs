using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading;
using System.Threading.Tasks;

namespace SkylinePrism.Tests.Remote;

/// <summary>
/// An in-memory web server for files, answering Range requests as LabKey's WebDAV does: 206 with a
/// Content-Range for a suffix range (<c>bytes=-N</c>) or a closed one (<c>bytes=a-b</c>), and 401 to
/// a request without the one Authorization it accepts, when it has one.
/// </summary>
internal sealed class RangeServer : HttpMessageHandler
{
    private readonly object _lock = new();

    /// <summary>The files, by URL path (escaped, as <see cref="Uri.AbsolutePath"/> gives it).</summary>
    public Dictionary<string, byte[]> Files { get; } = new(StringComparer.Ordinal);

    /// <summary>The Authorization header value a request must carry, or null for a public folder.</summary>
    public string? RequiredAuthorization { get; set; }

    public int Requests { get; private set; }
    public long BytesServed { get; private set; }

    /// <summary>The Authorization header of every request, null where it had none.</summary>
    public List<string?> AuthorizationsSeen { get; } = new();

    public HttpClient CreateClient() => new(this, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan };

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
        Task.FromResult(Send(request, cancellationToken));

    protected override HttpResponseMessage Send(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        lock (_lock)
        {
            Requests++;
            var authorization = request.Headers.Authorization?.ToString();
            AuthorizationsSeen.Add(authorization);
            if (RequiredAuthorization is not null && authorization != RequiredAuthorization)
                return new HttpResponseMessage(HttpStatusCode.Unauthorized);
            if (!Files.TryGetValue(request.RequestUri!.AbsolutePath, out var file))
                return new HttpResponseMessage(HttpStatusCode.NotFound);

            var range = request.Headers.Range?.Ranges is { Count: 1 } ranges ? ranges.First() : null;
            if (range is null)
                return Content(HttpStatusCode.OK, file, 0, file.Length, null);
            long start, end;
            if (range.From is null)
            {
                start = Math.Max(0, file.Length - range.To!.Value);
                end = file.Length - 1;
            }
            else
            {
                start = range.From.Value;
                end = Math.Min(range.To ?? file.Length - 1, file.Length - 1);
            }
            return Content(HttpStatusCode.PartialContent, file, start, end - start + 1,
                new ContentRangeHeaderValue(start, end, file.Length));
        }
    }

    private HttpResponseMessage Content(HttpStatusCode status, byte[] file, long start, long length,
        ContentRangeHeaderValue? contentRange)
    {
        BytesServed += length;
        var response = new HttpResponseMessage(status)
        {
            Content = new ByteArrayContent(file, (int)start, (int)length),
        };
        response.Content.Headers.ContentRange = contentRange;
        response.Content.Headers.ContentLength = length;
        return response;
    }

    public override string ToString() =>
        string.Create(CultureInfo.InvariantCulture, $"{Requests} requests, {BytesServed} bytes");
}
