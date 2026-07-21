using Api.Models;
using Api.Services;

namespace Api.Endpoints;

public static class ClassificationEndpoints
{
    public static IEndpointRouteBuilder MapClassificationEndpoints(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/classify", async (
            ClassifyRequest request,
            TicketClassificationService classifier,
            CancellationToken cancellationToken) =>
        {
            if (string.IsNullOrWhiteSpace(request.Text))
            {
                return Results.BadRequest("Text must not be empty.");
            }

            var result = await classifier.ClassifyAsync(request.Text, cancellationToken);
            return Results.Ok(result);
        });

        return endpoints;
    }
}
