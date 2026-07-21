namespace Trainer;

/// <summary>
/// Locates the repo root by walking up from the build output directory (stable regardless of
/// the shell's current working directory -- `dotnet run` and `dotnet run --project src/Trainer`
/// leave you in different directories) looking for the "data/tickets.csv" marker file.
/// </summary>
public static class RepoPathResolver
{
    public static string FindRepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (File.Exists(Path.Combine(directory.FullName, "data", "tickets.csv")))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        throw new DirectoryNotFoundException(
            $"Could not locate the repo root (looked for 'data/tickets.csv') by walking up from " +
            $"{AppContext.BaseDirectory}. Pass explicit paths instead: dotnet run -- <pathToCsv> <pathToOutputZip>");
    }
}
