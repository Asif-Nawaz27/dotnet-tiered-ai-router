namespace Api.Models;

/// <summary>
/// Shape ML.NET expects on the way in. The property name ("Text") must match the column
/// name the pipeline was trained against, since FeaturizeText binds to it by name, not position.
///
/// Label is unused at inference time but must stay on this class: the saved model's input
/// schema still includes the MapValueToKey transform over "Label" from training, and
/// PredictionEnginePool validates the full input schema against TSrc's properties even though
/// prediction never needs a label. Leaving it out throws "Could not find input column 'Label'".
/// </summary>
public sealed class ModelInput
{
    public string Text { get; set; } = string.Empty;

    public string Label { get; set; } = string.Empty;
}
