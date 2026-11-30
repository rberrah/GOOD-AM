# GOOD AM container. The CI workflow (.github/workflows/docker-selftest.yml) builds it and runs
# ./install.sh --selftest inside it on every push; the interface and model runs inside it are untested.
#   docker build -t goodam .
#   docker run -p 8501:8501 -v $PWD/runs:/goodam/runs goodam
# The three model files come from models/ in the clone and are installed (SHA-256 checked) at build.
# Research use only (clinical_use=false).
FROM julia:1.10.9-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /goodam
COPY . /goodam
ENV JULIA_DEPOT_PATH=/goodam/.julia_depot GOODAM_JULIA=/usr/local/julia/bin/julia
RUN python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt \
    && julia --project=engine/pillars/pillar_B_appjp/julia scripts/instantiate_julia.jl \
    && scripts/install_models.sh \
    && printf 'GOODAM_JULIA=/usr/local/julia/bin/julia\nJULIA_DEPOT_PATH=/goodam/.julia_depot\n' > goodam.env
EXPOSE 8501
CMD ["bash", "-c", "ADDRESS=0.0.0.0 exec ./run_ui.sh"]
