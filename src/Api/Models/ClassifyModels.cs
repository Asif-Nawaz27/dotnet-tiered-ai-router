namespace Api.Models;

public sealed record ClassifyRequest(string Text);

public sealed record ClassifyResponse(
    string Category,
    float Confidence,
    string Source, // "fast_path" or "deep_path"
    double LatencyMs);
