using System.Diagnostics;
using Api.Configuration;
using Api.Models;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.ML;
using Microsoft.ML.Data;

namespace Api.Services;

/// <summary>
/// Implements the tiered execution pattern: the local ML.NET model always runs first because
/// it's essentially free (in-process, sub-millisecond). Only when it isn't confident enough
/// do we pay for a round trip to a cloud LLM.
/// </summary>
public sealed class TicketClassificationService
{
    private static readonly string[] Categories =
    [
        "billing", "technical_issue", "account_access", "feature_request", "general_inquiry"
    ];

    private readonly PredictionEnginePool<ModelInput, ModelOutput> _predictionEnginePool;
    private readonly IChatClient _chatClient;
    private readonly ILogger<TicketClassificationService> _logger;
    private readonly float _confidenceThreshold;
    private readonly string[] _labelOrder;

    public TicketClassificationService(
        PredictionEnginePool<ModelInput, ModelOutput> predictionEnginePool,
        IChatClient chatClient,
        ModelOptions modelOptions,
        ILogger<TicketClassificationService> logger)
    {
        _predictionEnginePool = predictionEnginePool;
        _chatClient = chatClient;
        _logger = logger;
        _confidenceThreshold = modelOptions.ConfidenceThreshold;

        // Score[] is positional, not labeled -- we read the slot names once at startup so we
        // can translate "index 2" back into "account_access" for every request afterwards.
        _labelOrder = GetSlotNames(predictionEnginePool);
    }

    public async Task<ClassifyResponse> ClassifyAsync(string text, CancellationToken cancellationToken)
    {
        var (fastLabel, fastConfidence, fastLatencyMs) = RunFastPath(text);

        _logger.LogInformation(
            "fast_path label={Label} confidence={Confidence:F3} latencyMs={LatencyMs:F2}",
            fastLabel, fastConfidence, fastLatencyMs);

        // The threshold is a gate, not a blend. Below it, we don't average the ML.NET score
        // with the LLM's answer -- we throw the local prediction away entirely. Blending would
        // let a confidently-wrong local guess quietly drag down (or rubber-stamp) an LLM answer
        // that should be judged on its own merits.
        if (fastConfidence >= _confidenceThreshold)
        {
            return new ClassifyResponse(fastLabel, fastConfidence, "fast_path", fastLatencyMs);
        }

        var (deepLabel, deepLatencyMs) = await RunDeepPathAsync(text, cancellationToken);

        _logger.LogInformation(
            "deep_path label={Label} latencyMs={LatencyMs:F2} fastPathConfidenceWas={FastConfidence:F3}",
            deepLabel, deepLatencyMs, fastConfidence);

        return new ClassifyResponse(deepLabel, 1.0f, "deep_path", deepLatencyMs);
    }

    private (string Label, float Confidence, double LatencyMs) RunFastPath(string text)
    {
        var stopwatch = Stopwatch.StartNew();
        // Predict() rents a PredictionEngine from the pool, runs it, and returns it -- safe to
        // call concurrently from many requests without any locking on our side.
        var prediction = _predictionEnginePool.Predict(new ModelInput { Text = text });
        stopwatch.Stop();

        var (label, confidence) = MapPrediction(prediction);
        return (label, confidence, stopwatch.Elapsed.TotalMilliseconds);
    }

    /// <summary>
    /// Maps the pipeline's raw Score[] + PredictedLabel into a single (label, confidence) pair.
    /// We look up the predicted label's own score by name rather than just taking Score.Max(),
    /// so this stays correct even if a retrained model reorders the label vocabulary.
    /// </summary>
    private (string Label, float Confidence) MapPrediction(ModelOutput output)
    {
        var index = Array.IndexOf(_labelOrder, output.PredictedLabel);
        var confidence = index >= 0 ? output.Score[index] : output.Score.Max();
        return (output.PredictedLabel, confidence);
    }

    private async Task<(string Label, double LatencyMs)> RunDeepPathAsync(string text, CancellationToken cancellationToken)
    {
        var stopwatch = Stopwatch.StartNew();

        var prompt =
            $"""
            Classify the support ticket below into exactly one of these categories:
            {string.Join(", ", Categories)}

            Respond with only the category name and nothing else.

            Ticket: "{text}"
            """;

        var response = await _chatClient.GetResponseAsync(prompt, cancellationToken: cancellationToken);
        stopwatch.Stop();

        var label = NormalizeLabel(response.Text);
        return (label, stopwatch.Elapsed.TotalMilliseconds);
    }

    private static string NormalizeLabel(string rawResponse)
    {
        var candidate = rawResponse.Trim().Trim('"', '.', ' ').ToLowerInvariant();
        // If the model ever ignores the "respond with only the category name" instruction,
        // fall back to the safest bucket rather than surfacing an unrecognized label downstream.
        return Categories.Contains(candidate) ? candidate : "general_inquiry";
    }

    private static string[] GetSlotNames(PredictionEnginePool<ModelInput, ModelOutput> pool)
    {
        // This engine is pulled only to inspect the output schema at startup; it is not part
        // of the per-request hot path (that goes through pool.Predict() above).
        var engine = pool.GetPredictionEngine();
        var scoreColumn = engine.OutputSchema["Score"];

        VBuffer<ReadOnlyMemory<char>> slotNames = default;
        scoreColumn.GetSlotNames(ref slotNames);

        return slotNames.DenseValues().Select(v => v.ToString()).ToArray();
    }
}
