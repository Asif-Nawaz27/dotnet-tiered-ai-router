using Api.Configuration;
using Api.Models;
using Microsoft.Extensions.ML;

namespace Api.Extensions;

/// <summary>
/// DI registration for the Fast Path: the local ML.NET model as a pool of reusable
/// PredictionEngine instances.
/// </summary>
public static class FastPathServiceCollectionExtensions
{
    public static IServiceCollection AddFastPathClassifier(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        var options = configuration.GetSection(ModelOptions.SectionName).Get<ModelOptions>()
            ?? throw new InvalidOperationException(
                $"Missing '{ModelOptions.SectionName}' configuration section.");

        services.AddSingleton(options);

        // A raw PredictionEngine is NOT thread-safe. Under concurrent requests you'd either need
        // a lock around every prediction (kills throughput) or a new engine per request
        // (expensive -- it reloads the model graph). PredictionEnginePool solves both: it keeps
        // a pool of engines built from a single loaded model and hands them out safely per
        // request. watchForChanges: true means dropping a newly trained model.zip in place picks
        // it up without an app restart.
        services.AddPredictionEnginePool<ModelInput, ModelOutput>()
            .FromFile(filePath: options.Path, watchForChanges: true);

        return services;
    }
}
