# Pillar B Julia Environment

`clinical_use=false` · `research_poc_only=true`

The Python bridge in `src/pkdt/pillar_b/api.py` launches Julia with:

```bash
julia -t auto --project=pillars/pillar_B_appjp/julia \
  pillars/pillar_B_appjp/julia/scripts/run_pipeline.jl ...
```

Expected Julia environment:

- Julia `1.9`, `1.10`, or `1.11`.
- Packages declared in `Project.toml`:
  - `CSV`
  - `DataFrames`
  - `JSON3`
  - `YAML`
  - `Optim`

Setup:

```bash
cd /scratch/berrap03/pk-digital-twin-thesis/pillars/pillar_B_appjp/julia
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=. scripts/run_pipeline.jl --help
```

If `julia` is not on `PATH`, load the cluster Julia module first. The Python wrapper
does not install Julia automatically.
