namespace Api.Configuration;

/// <summary>Bound from the "DeepPath" configuration section.</summary>
public sealed class DeepPathOptions
{
    public const string SectionName = "DeepPath";

    public required string Endpoint { get; init; }

    public required string ApiKey { get; init; }

    public string Model { get; init; } = "gpt-4o-mini";
}
