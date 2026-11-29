# GOOD AM container (UNTESTED: it has not been built or run).
#   docker build -t goodam .
#   docker run -p 8501:8501 -v /path/to/models:/models -v $PWD/runs:/goodam/runs goodam
# The three model files are not in the image: mount the folder that holds them on /models.
# Research use only (clinical_use=false).
FROM julia:1.10.9-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /goodam
COPY . /goodam
ENV JULIA_DEPOT_PATH=/goodam/.julia_depot GOODAM_JULIA=/usr/local/julia/bin/julia
RUN python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt \
    && julia --project=engine/pillars/pillar_B_appjp/julia scripts/instantiate_julia.jl \
    && printf 'GOODAM_JULIA=/usr/local/julia/bin/julia\nJULIA_DEPOT_PATH=/goodam/.julia_depot\n' > goodam.env
EXPOSE 8501
CMD ["bash", "-c", "[ -d /models ] && scripts/install_models.sh /models; ADDRESS=0.0.0.0 exec ./run_ui.sh"]
