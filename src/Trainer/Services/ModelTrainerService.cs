using Microsoft.ML;

namespace Trainer.Services;

/// <summary>
/// Owns the full training pipeline: load CSV -> featurize -> fit -> evaluate on a holdout ->
/// refit on all data -> save. Split out of Program.cs so the pipeline definition and the
/// "evaluate honestly, then ship on everything" step are each easy to find and change on their own.
/// </summary>
public sealed class ModelTrainerService
{
    private readonly MLContext _mlContext;

    public ModelTrainerService(MLContext mlContext)
    {
        _mlContext = mlContext;
    }

    public void TrainAndSave(string dataPath, string modelPath)
    {
        Console.WriteLine($"Loading training data from {Path.GetFullPath(dataPath)}");
        var fullData = LoadData(dataPath);
        var pipeline = BuildPipeline();

        EvaluateOnHoldout(pipeline, fullData);

        // Re-fit on the FULL dataset before saving. The holdout split above exists only to
        // measure quality; the model we ship should learn from every labeled example we have,
        // including the ones that happened to land in the test fold.
        Console.WriteLine();
        Console.WriteLine("Refitting on the full dataset for the shipped model...");
        var finalModel = pipeline.Fit(fullData);

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(modelPath))!);
        _mlContext.Model.Save(finalModel, fullData.Schema, modelPath);
        Console.WriteLine($"Model saved to {Path.GetFullPath(modelPath)}");
    }

    private IDataView LoadData(string dataPath) =>
        _mlContext.Data.LoadFromTextFile<TicketData>(
            dataPath,
            hasHeader: true,
            separatorChar: ',',
            allowQuoting: true);

    private IEstimator<ITransformer> BuildPipeline() =>
        _mlContext.Transforms.Conversion
            .MapValueToKey(outputColumnName: "Label", inputColumnName: nameof(TicketData.Label))
            .Append(_mlContext.Transforms.Text.FeaturizeText(
                outputColumnName: "Features",
                inputColumnName: nameof(TicketData.Text)))
            // SDCA makes several passes over the training set; caching the featurized data in
            // memory avoids re-running text featurization on every pass.
            .AppendCacheCheckpoint(_mlContext)
            .Append(_mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                labelColumnName: "Label",
                featureColumnName: "Features"))
            // The trainer emits a numeric key for PredictedLabel; map it back to the original
            // string ("billing", "technical_issue", ...) so the API doesn't need to know about
            // ML.NET's key type.
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue(
                outputColumnName: "PredictedLabel",
                inputColumnName: "PredictedLabel"));

    private void EvaluateOnHoldout(IEstimator<ITransformer> pipeline, IDataView fullData)
    {
        // A fixed seed keeps this split (and therefore the printed metrics) reproducible across
        // runs, which matters when comparing "did my dataset change help?" side by side.
        var split = _mlContext.Data.TrainTestSplit(fullData, testFraction: 0.2, seed: 42);

        Console.WriteLine("Training SdcaMaximumEntropy multiclass classifier on 80% split...");
        var evaluationModel = pipeline.Fit(split.TrainSet);

        var predictions = evaluationModel.Transform(split.TestSet);
        var metrics = _mlContext.MulticlassClassification.Evaluate(predictions, labelColumnName: "Label");

        Console.WriteLine();
        Console.WriteLine("=== Evaluation metrics (held-out 20%) ===");
        Console.WriteLine($"MicroAccuracy:    {metrics.MicroAccuracy:P2}");
        Console.WriteLine($"MacroAccuracy:    {metrics.MacroAccuracy:P2}");
        Console.WriteLine($"LogLoss:          {metrics.LogLoss:F3}");
        Console.WriteLine($"LogLossReduction: {metrics.LogLossReduction:F3}");
    }
}
