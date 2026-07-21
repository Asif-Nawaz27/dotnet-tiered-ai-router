namespace Api.Configuration;

/// <summary>
/// Bound from the "Model" configuration section. Kept as a plain singleton (not IOptions&lt;T&gt;)
/// since these values are read once at startup and don't need reload/snapshot semantics.
/// </summary>
public sealed class ModelOptions
{
    public const string SectionName = "Model";

    public required string Path { get; init; }

    public float ConfidenceThreshold { get; init; } = 0.90f;
}
