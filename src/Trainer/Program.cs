using Microsoft.ML;
using Trainer;
using Trainer.Services;

// Usage: dotnet run [pathToTickets.csv] [pathToOutputModel.zip]
string dataPath;
string modelPath;
if (args.Length >= 2)
{
    dataPath = args[0];
    modelPath = args[1];
}
else
{
    var repoRoot = RepoPathResolver.FindRepoRoot();
    dataPath = Path.Combine(repoRoot, "data", "tickets.csv");
    modelPath = Path.Combine(repoRoot, "models", "ticket-classifier.zip");
}

// A fixed seed keeps results reproducible across runs.
var mlContext = new MLContext(seed: 42);

var trainerService = new ModelTrainerService(mlContext);
trainerService.TrainAndSave(dataPath, modelPath);
