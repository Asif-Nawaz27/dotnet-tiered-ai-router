using Api.Endpoints;
using Api.Extensions;
using Api.Services;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddFastPathClassifier(builder.Configuration);
builder.Services.AddDeepPathChatClient(builder.Configuration);
builder.Services.AddSingleton<TicketClassificationService>();

var app = builder.Build();

app.MapClassificationEndpoints();

app.Run();
