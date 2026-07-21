using System.ClientModel;
using Api.Configuration;
using Microsoft.Extensions.AI;
using OpenAI;

namespace Api.Extensions;

/// <summary>
/// DI registration for the Deep Path: a provider-agnostic IChatClient backed by an
/// OpenAI-compatible endpoint. Routing/classification code only ever depends on IChatClient, so
/// swapping providers (Azure OpenAI, a self-hosted OpenAI-compatible endpoint, a different vendor
/// entirely) is a change to this file, not to TicketClassificationService.
/// </summary>
public static class DeepPathServiceCollectionExtensions
{
    public static IServiceCollection AddDeepPathChatClient(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        var options = configuration.GetSection(DeepPathOptions.SectionName).Get<DeepPathOptions>()
            ?? throw new InvalidOperationException(
                $"Missing '{DeepPathOptions.SectionName}' configuration section.");

        // ApiKey should come from `dotnet user-secrets` locally or an environment variable in
        // deployment -- never from a committed appsettings.json.
        var openAiClient = new OpenAIClient(
            new ApiKeyCredential(options.ApiKey),
            new OpenAIClientOptions { Endpoint = new Uri(options.Endpoint) });

        IChatClient chatClient = openAiClient.GetChatClient(options.Model).AsIChatClient();

        services.AddChatClient(chatClient);

        return services;
    }
}
