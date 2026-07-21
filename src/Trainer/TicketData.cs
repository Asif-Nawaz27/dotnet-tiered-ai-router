using Microsoft.ML.Data;

namespace Trainer;

/// <summary>
/// One labeled row from data/tickets.csv. Column indices are positional because
/// LoadFromTextFile reads the CSV by column order, not by header name.
/// </summary>
public sealed class TicketData
{
    [LoadColumn(0)]
    public string Text { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Label { get; set; } = string.Empty;
}
