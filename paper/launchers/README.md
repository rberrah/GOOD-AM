# Submitted launchers

`submitted/` holds the SLURM scripts that produced the article's results, as they were submitted on
the authors' cluster. They are a record: to reproduce a result, use the `make -C paper <target>`
targets of [`../README.md`](../README.md), which run on your own machine or, through a batch job,
on a cluster.

## The one change made to the record

The authors' scratch directories were replaced by two variables, and nothing else was changed:

| variable | stood for |
| --- | --- |
| `${GOODAM_NFS_SCRATCH}` | `/nfs/scratch/<user>` |
| `${GOODAM_SCRATCH}` | `/scratch/<user>` |

To rerun one of these scripts on a SLURM cluster, export both variables and pass `--output` on the
`sbatch` command line: SLURM does not expand variables inside `#SBATCH` lines.

```bash
export GOODAM_NFS_SCRATCH=/path/to/your/scratch GOODAM_SCRATCH=/path/to/your/scratch
sbatch --export=ALL --output=/path/to/your/logs/%x_%A_%a.log submitted/v168/f4_n120.sbatch
```

`SUBMITTED_SHA256.tsv` keeps both hashes of each file:

- `sha256_at_source` is the hash of the file as submitted;
- `sha256_published` is the hash of the copy here.

Undoing the substitution with the authors' user name gives back `sha256_at_source`. The exception is
`nlmixr2_catalogue.R`, whose two lines quoting a private data set were rewritten before copying
([`../PROVENANCE.md`](../PROVENANCE.md), §3).
