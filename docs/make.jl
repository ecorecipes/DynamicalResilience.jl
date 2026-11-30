using Documenter
using DynamicalResilience

tutorials_dir = joinpath(@__DIR__, "src", "tutorials")
tutorials = isdir(tutorials_dir) ? sort(filter(f -> endswith(f, ".md"), readdir(tutorials_dir))) : String[]
titles = Dict("01_tipping_quasipotentials_ews.md" => "Tipping points, quasipotentials, and early-warning signals")

# Source and edit links need a git remote; outside a git checkout, build without them.
ingit = success(pipeline(`git -C $(@__DIR__) rev-parse`; stdout = devnull, stderr = devnull))

pages = Any["Home" => "index.md"]
if !isempty(tutorials)
    push!(pages, "Tutorials" => [get(titles, f, f) => "tutorials/$f" for f in tutorials])
end
push!(pages, "API Reference" => "api.md")

makedocs(;
         modules = [DynamicalResilience],
         authors = "Simon Frost",
         sitename = "DynamicalResilience.jl",
         checkdocs = :exports,
         remotes = ingit ? Dict() : nothing,
         format = Documenter.HTML(;
                                  edit_link = ingit ? "main" : nothing,
                                  prettyurls = get(ENV, "CI", "false") == "true",
                                  canonical = "https://ecorecipes.github.io/DynamicalResilience.jl",
                                  size_threshold = 400 * 1024),
         pages = pages)

if !("--no-deploy" in ARGS) && get(ENV, "CI", "false") == "true"
    deploydocs(; repo = "github.com/ecorecipes/DynamicalResilience.jl.git", push_preview = true)
end
