using Microsoft.ML.Data;

namespace Api.Models;

/// <summary>
/// Raw prediction shape produced by the ML.NET pipeline. Score[] is parallel to the label
/// vocabulary learned at training time -- index i is the model's probability for whichever
/// class occupies slot i, not necessarily the class alphabetically or in dataset order.
/// </summary>
public sealed class ModelOutput
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = string.Empty;

    [ColumnName("Score")]
    public float[] Score { get; set; } = Array.Empty<float>();
}
