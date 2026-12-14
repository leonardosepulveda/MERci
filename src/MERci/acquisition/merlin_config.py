# MERci/acquisition/merlin_config.py
"""
Generate MERlin's input/config files for one experiment, writing into a
per-experiment ``SAMPLE_DIR/merlin/`` folder instead of a shared cluster
location.

Every schema in this module is verified against real, current
template/output files (microscope-parameter JSONs, codebook CSVs, the
cluster-resource-allocation template, a generated snakemake-parameters
file, and a real, live slurm submit script) — nothing here is a guess.

Functions
---------
create_codebook_csv               — MERlin's gene/barcode codebook CSV
create_cluster_resource_allocation — per-task slurm resource overrides (YAML,
    with calibrated tasks' mem/time commented out for MERlin to compute)
create_snakemake_parameters       — snakemake's top-level parameters YAML
short_experiment_name             — (sample_name, imaging_dir) -> short,
    SLURM-job-name-safe prefix (job_name_prefix for create_snakemake_parameters)
resolve_cluster_sample_dir        — this experiment's acquisition root as
    addressed from the Linux cluster, whether generated on Windows (predicted
    from the sample name) or on the cluster itself (its own real path)
create_slurm_submit_script        — the sbatch script that runs ``merlin``,
    with every path relative to one ``$SAMPLE_DIR`` bash variable
resolve_codebook_filename         — lib_name -> codebook filename (dispatch only)
resolve_sequential_codebook_filename — (lib_name, kind="sequential") -> its non-barcode
    companion codebook filename (dispatch only; caller checks existence -- most
    libraries have none); kind lets one library have more than one companion
    (e.g. "sequential" RNA panel vs "immuno" antibody panel for a disk pipeline)
load_sequential_gene_names       — {bit: gene_name} for lib_name's non-barcode bits
    of the given kind, from that companion file, with an optional per-experiment
    override merged in
load_readout_name_overrides      — {bit: probe_name} per-experiment override for
    readoutName (e.g. an NDB-series adaptor bit), no pipeline-level default
resolve_microscope_parameters_filename — microscope id -> params filename (dispatch only)
load_microscope_parameters       — a microscope's parameters YAML, the single source
    of every camera property (orientation, pixel size, frame size); no defaults
build_merlin_analysis_parameters — assemble MERlin's task-parameters
    JSON/YAML from atomic per-task YAML files (data/configs/merlin/analysis/
    tasks/) plus an explicit ordered recipe YAML (data/configs/merlin/
    analysis/recipes/) -- see that function's own docstring and the module
    comment above it for the recipe/atom format and how its defaults were
    chosen.
"""
from __future__ import annotations

import copy
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

# ── Filename dispatch (ports of the old notebook's hardcoded if/elif chains) ───
# Dispatch-only: never touches file contents, just picks a filename, so there
# is no schema-risk in porting this as-is.

_CODEBOOK_BY_LIB = {
    "P1": "P1_codebook.csv",
    "C3": "C3v1_codebook.csv",
    "C2": "C2v6_codebook_mplx.csv",
    "I0": "I0_codebook.csv",
    "LT1": "LT1v0_codebook.csv",
    "LT2": "LT2v0_codebook.csv",
}

_MICROSCOPE_PARAMETERS_BY_SCOPE = {
    ("ST2", "60X"): "STORM2_60X.yaml",
    ("ST2", "40X"): "STORM2_40X.yaml",
    ("MF2", "60X"): "MERFISH2.yaml",
    ("MF3", "60X"): "MERFISH3.yaml",
    ("MF4", "60X"): "MERFISH4.yaml",
    ("MF5", "60X"): "MERFISH5.yaml",
    ("MFX", "60X"): "MFX_60X.yaml",
}
# Which objective each microscope uses when the caller doesn't name one --
# keeps every existing call site (single objective per scope, historically)
# working unchanged.
_DEFAULT_MICROSCOPE_PARAMETERS_OBJECTIVE = {
    "ST2": "60X", "MF2": "60X", "MF3": "60X", "MF4": "60X", "MF5": "60X", "MFX": "60X",
}


def resolve_codebook_filename(lib_name: str) -> str:
    """Return the codebook CSV filename for *lib_name*, raising if unknown."""
    try:
        return _CODEBOOK_BY_LIB[lib_name]
    except KeyError:
        raise ValueError(
            f"No codebook mapping for lib_name={lib_name!r}. "
            f"Known: {sorted(_CODEBOOK_BY_LIB)}"
        ) from None


def resolve_sequential_codebook_filename(lib_name: str, kind: str = "sequential") -> str:
    """
    Return *lib_name*'s non-barcode companion codebook filename for
    *kind*, by convention: ``<codebook_stem>_<kind>.csv`` alongside the
    primary codebook (e.g. ``"C3v1_codebook.csv"`` + ``kind="sequential"``
    -> ``"C3v1_codebook_sequential.csv"``; + ``kind="immuno"`` ->
    ``"C3v1_codebook_immuno.csv"``).

    *kind* lets one library have more than one non-barcode companion for
    different acquisition modalities of the same sample -- e.g. an
    epifluorescence pipeline's RNA sequential-FISH panel
    (``kind="sequential"``) vs a disk-scope pipeline's immunofluorescence
    panel (``kind="immuno"``) imaging the *same* library's codebook.

    Dispatch only, like ``resolve_codebook_filename`` -- callers check the
    file's existence themselves, since not every lib_name/kind pair has a
    companion file (most codebooks have none at all).
    """
    base = resolve_codebook_filename(lib_name)
    stem = base[:-4] if base.lower().endswith(".csv") else base
    return f"{stem}_{kind}.csv"


def load_sequential_gene_names(
    codebooks_dir: Path,
    lib_name: str,
    experiment_override_path: Optional[Path] = None,
    kind: str = "sequential",
    imaged_bits: Optional[Sequence[int]] = None,
) -> Dict[int, str]:
    """
    ``{bit: gene_name}`` for *lib_name*'s non-barcode bits of the given
    *kind* (see ``resolve_sequential_codebook_filename``).

    Pipeline-level by default: read from *lib_name*'s own
    ``<codebook>_<kind>.csv`` companion file in *codebooks_dir* -- empty
    dict if that file doesn't exist (not every library has one). This is
    what a bit-count check should compare against the real round_bit_color
    table: total bits imaged = the primary codebook's own bit_names count
    + this dict's size.

    If *experiment_override_path* is given and exists, its rows are merged
    in on top (per-bit override) -- e.g. metadata/sequential_genes.csv for
    an experiment using a gene not yet in any codebook's companion file.

    If *imaged_bits* is given (e.g. round_bit_color_map.csv's ``bit``
    column), only those bits are kept -- a companion bit this experiment
    never imaged would otherwise name a channel MERlin doesn't have (and
    can repeat a target the override placed on another bit).
    """
    gene_names: Dict[int, str] = {}
    seq_path = Path(codebooks_dir) / resolve_sequential_codebook_filename(lib_name, kind)
    if seq_path.exists():
        with open(seq_path, newline="") as fh:
            for row in csv.DictReader(fh):
                gene_names[int(row["bit"])] = row["gene_name"]

    if experiment_override_path is not None and Path(experiment_override_path).exists():
        with open(experiment_override_path, newline="") as fh:
            for row in csv.DictReader(fh):
                gene_names[int(row["bit"])] = row["gene_name"]

    if imaged_bits is not None:
        keep = {int(b) for b in imaged_bits}
        gene_names = {b: g for b, g in gene_names.items() if b in keep}
    return gene_names


def load_readout_name_overrides(experiment_override_path: Optional[Path] = None) -> Dict[int, str]:
    """
    ``{bit: probe_name}`` for bits whose ``readoutName`` must come from
    somewhere other than ``data/readouts.csv``'s own ``Bit number`` ->
    ``Probe name`` lookup -- e.g. a disk pipeline's immuno/adaptor-based
    channel using an NDB-series adaptor (``data/ndb_adaptors.csv``) rather
    than an RS-series readout. Unlike ``load_sequential_gene_names``, this
    has no pipeline-level default: which physical adaptor was hybridized
    for a given bit is purely a per-experiment wet-lab fact, so this is
    override-only -- empty dict (no bits overridden) unless
    *experiment_override_path* is given and exists, e.g.
    ``metadata/readout_adaptors.csv`` with columns ``bit,probe_name``.

    ``create_data_organization`` validates every returned name against
    ``readouts.csv``/``ndb_adaptors.csv`` itself (via its own
    ``readouts``/``adaptors`` parameters) -- this function does no
    validation, just reads the file.
    """
    overrides: Dict[int, str] = {}
    if experiment_override_path is not None and Path(experiment_override_path).exists():
        with open(experiment_override_path, newline="") as fh:
            for row in csv.DictReader(fh):
                overrides[int(row["bit"])] = row["probe_name"]
    return overrides


def resolve_microscope_parameters_filename(microscope: str, objective: Optional[str] = None) -> str:
    """
    Return the microscope-parameters YAML filename for *microscope* +
    *objective*, raising if unknown.

    *objective* (e.g. ``"60X"``, ``"40X"``) defaults to that microscope's
    entry in ``_DEFAULT_MICROSCOPE_PARAMETERS_OBJECTIVE``. Some scopes have
    more than one objective file (ST2: 60X default, 40X), so pass
    *objective* to get a non-default one.

    *microscope* is a microscope code (``"ST2"``, ``"MFX"``, ...), not a
    YAML file name.
    """
    microscope = str(microscope).strip().upper()
    obj = objective.strip().upper() if objective is not None else \
        _DEFAULT_MICROSCOPE_PARAMETERS_OBJECTIVE.get(microscope, "")
    try:
        return _MICROSCOPE_PARAMETERS_BY_SCOPE[(microscope, obj)]
    except KeyError:
        raise ValueError(
            f"No microscope-parameters mapping for microscope={microscope!r}, "
            f"objective={obj!r}. microscope must be a code such as 'ST2' or "
            f"'MFX', not a YAML file name. Known: {sorted(_MICROSCOPE_PARAMETERS_BY_SCOPE)}"
        ) from None


# ── Microscope parameters ───────────────────────────────────────────────────

MICROSCOPE_PARAMETERS_DIR = Path(__file__).resolve().parents[3] / "data" / "configs" / "merlin" / "microscope"
# Every camera property MERci takes from a microscope-parameters YAML. Each
# file must state all of them: MERci has no defaults of its own.
_CAMERA_FIELDS = ("flip_horizontal", "flip_vertical", "transpose", "microns_per_pixel", "image_dimensions")


def load_microscope_parameters(
    microscope:      str,
    objective:       Optional[str] = None,
    microscope_dir:  Path          = MICROSCOPE_PARAMETERS_DIR,
) -> Dict[str, Any]:
    """
    The MERlin microscope-parameters YAML for *microscope* + *objective*
    (resolved via :func:`resolve_microscope_parameters_filename`), the single
    source of every camera property: orientation, pixel size, frame size.

    Raises ``ValueError`` for an unknown microscope/objective or a file
    missing any of ``_CAMERA_FIELDS``.
    """
    path = Path(microscope_dir) / resolve_microscope_parameters_filename(microscope, objective)
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in _CAMERA_FIELDS if k not in params]
    if missing:
        raise ValueError(f"{path.name} is missing {missing}")
    return params


# ── Codebook ─────────────────────────────────────────────────────────────────

def create_codebook_csv(
    output_path:    Path,
    codebook_name:  str,
    bit_names:      Sequence[str],
    genes:          Sequence[Tuple[str, str, str]],
    version:        str = "0.000000",
) -> Path:
    """
    Write a MERlin codebook CSV: ``version``/``codebook_name``/``bit_names``
    header rows, then one ``name, id, barcode`` row per entry in *genes*.

    Format verified against ``LT2v0_codebook.csv``/``C3v1_codebook.csv``
    (``MERci/data/configs/merlin/codebooks/``).

    Parameters
    ----------
    bit_names : ordered readout-probe names (bit 1..N), e.g. ``["RS0015",
                "RS0083", ...]``. Derivable from ``round_bit_color_map.csv``
                (bit -> round/color) + ``readouts.csv`` (bit -> probe name),
                both of which already exist per experiment.
    genes     : ``(name, id, barcode)`` rows, INCLUDING the ``Blank-N`` rows —
                this is a wet-lab library-design decision (which gene lights
                up in which bit combination) that MERci cannot generate; the
                caller supplies it (e.g. read from an existing codebook-design
                spreadsheet). ``barcode`` is a string of ``"0"``/``"1"``
                characters, one per entry in *bit_names*, in the same order.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"version, {version}\n")
        fh.write(f"codebook_name, {codebook_name}\n")
        fh.write("bit_names, " + ", ".join(bit_names) + "\n")
        fh.write("name, id, barcode\n")
        for name, gene_id, barcode in genes:
            if len(barcode) != len(bit_names):
                raise ValueError(
                    f"Barcode for {name!r} has {len(barcode)} bits, "
                    f"expected {len(bit_names)} (len(bit_names))."
                )
            fh.write(f"{name}, {gene_id}, {barcode}\n")
    return output_path


# ── Cluster resource allocation ─────────────────────────────────────────────

# Tasks with a real, calibrated MERlin estimator (AnalysisTask.
# providesMemoryEstimate/providesTimeEstimate = True, validated against real
# sacct data -- see MERlin's own FINDINGS.md). For these, the fields listed
# are commented out in the generated YAML (blank if the template has no
# value for that field) so MERlin computes them; uncomment a field to pin an
# explicit override instead. Any other field on the same task (e.g.
# CellPoseEvalSAM's GPU partition/gres, which MERlin does not estimate)
# is left active, unchanged.
_VALIDATED_ESTIMATE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "FiducialCorrelationWarp": ("mem", "time"),
    "DeconvolutionPreprocess": ("mem", "time"),
    # time: measured stages x2 (MERlin 4b30815).
    "CellPoseSegmentSAM":      ("mem", "time"),
    # Batched GPU half of two-task CellPose (MERlin 3323ebc).
    "CellPoseEvalSAM":         ("mem", "time"),
    # mem: estimate 1.5-1.8 GB vs. measured peak <= 0.4 GB (Sept 2026 runs).
    # time: 4-min floor, max projection measured (MERlin 9ad7a3e).
    "RegisterFovNeighbors":    ("mem", "time"),
    # Calibrated against the split, current-code runs (MERlin 9ad7a3e).
    "LeastSquaresGlobalAlignment": ("mem", "time"),
    # 500 MB + 12 bytes per mosaic pixel (MERlin 9ad7a3e).
    "CombineMosaicTiles":      ("mem",),
    # Fit to every completed job of LT066, BC553 d/e and BC555 d/e (MERlin
    # 207196a, feature/data-based-resource-estimates).
    "Decode":                  ("mem", "time"),
    "SmfishSignal":            ("mem", "time"),
    "SumSignal":               ("mem", "time"),
    "CleanCellBoundaries":     ("mem", "time"),
    "RefineCellDatabases":     ("mem", "time"),
    "AdaptiveFilterBarcodes":  ("mem", "time"),
    "GenerateMosaicTile":      ("mem", "time"),
    # Every OptimizeIteration rule (Optimize01, Optimize02, ...), whose rule
    # names are their analysis names -- see _estimate_fields.
    "Optimize":                ("mem", "time"),
}

# Tasks that also opt into estimation but whose formula is not yet
# calibrated against real data. Left commented, an unvalidated estimate
# could silently apply -- so instead every field below is pinned to an
# explicit value (the template's own, or __default__'s if the template has
# none) and stays active.
_UNVALIDATED_ESTIMATE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "CAREPreprocess": ("mem", "time"),
}


def _estimate_fields(table: Dict[str, Tuple[str, ...]], name: str) -> Tuple[str, ...]:
    """*table*'s fields for rule *name*; ``OptimizeNN`` rules share the
    ``"Optimize"`` entry."""
    if re.fullmatch(r"Optimize\d+", name):
        name = "Optimize"
    return table.get(name, ())


def _yaml_scalar_line(key: str, value: Any) -> str:
    """Render one ``key: value`` YAML line for a scalar leaf value.

    ``time`` values (``"H:MM:SS"``) are always force-quoted: YAML 1.1's
    sexagesimal-int resolver silently reinterprets some but not all such
    strings as an integer of seconds (e.g. ``3:00:00`` -> ``10800``,
    ``0:05:00`` stays a string) depending on the digit pattern, so relying
    on ``yaml.safe_dump``'s own quoting choice here is not safe.
    """
    if key == "time":
        return f"time: '{value}'"
    return yaml.safe_dump(
        {key: value}, default_flow_style=False, sort_keys=False
    ).rstrip("\n")


def _render_task_block(name: str, entry: Dict[str, Any], default: Dict[str, Any]) -> List[str]:
    """Render one task's YAML block, applying the commented/pinned estimate
    conventions above; every other task is emitted unchanged.

    If every field of the task ends up commented (e.g.
    ``FiducialCorrelationWarp``, both of whose estimated fields are
    validated), the header is written as ``name: {}`` rather than bare
    ``name:`` -- otherwise the block would parse as ``None`` instead of an
    empty mapping, and MERlin's own ``dict.update(override)`` in
    ``snakewriter._cluster_resources_for_rule`` would raise on it.
    """
    validated = _estimate_fields(_VALIDATED_ESTIMATE_FIELDS, name)
    unvalidated = _estimate_fields(_UNVALIDATED_ESTIMATE_FIELDS, name)

    body: List[str] = []
    has_active = False

    for key, value in entry.items():
        if key in validated:
            body.append(f"  # {_yaml_scalar_line(key, value)}")
        else:
            body.append(f"  {_yaml_scalar_line(key, value)}")
            has_active = True

    for key in validated:
        if key not in entry:
            body.append(f"  # {key}: ")

    missing_unvalidated = [k for k in unvalidated if k not in entry]
    if missing_unvalidated:
        body.append(
            "  # no accurate estimate for this task yet -- "
            + ", ".join(missing_unvalidated)
            + " pinned explicitly so the"
        )
        body.append("  # unvalidated formula can't silently apply")
        for key in missing_unvalidated:
            body.append(f"  {_yaml_scalar_line(key, default.get(key))}")
            has_active = True

    header = f"{name}: {{}}" if not has_active else f"{name}:"
    return [header, *body]


def create_cluster_resource_allocation(
    template_path:          Path,
    exp_name:                str,
    n_optimize_iterations:   int,
    output_path:             Path,
    cellpose_eval:           bool = True,
) -> Path:
    """
    Build a per-experiment cluster-resource-allocation YAML from the shared
    JSON *template_path* (e.g. ``MERci/data/configs/merlin/snakemake/
    cluster_resource_allocation_basic.json``):

    1. Replace the ``"YourExperimentName"`` placeholder in
       ``__default__["out"]``/``["err"]`` with *exp_name*.
    2. Duplicate the template's ``"Optimize01"`` block into
       ``"Optimize02"``..``"Optimize{n:02d}"``.
    3. For tasks MERlin can estimate (see ``_VALIDATED_ESTIMATE_FIELDS``),
       comment out the estimated field(s) -- MERlin computes them; uncomment
       to pin an explicit value instead. For tasks whose estimate exists but
       isn't calibrated yet (``_UNVALIDATED_ESTIMATE_FIELDS``), pin an
       explicit value instead of commenting, so the unvalidated formula
       can't silently apply. Every other task is written active, unchanged.
    4. With *cellpose_eval* False (a recipe without ``cellpose_eval_sam``,
       i.e. one-task CellPose), ``CellPoseSegmentSAM`` runs cellpose itself,
       so it gets ``CellPoseEvalSAM``'s GPU fields (partition, gres,
       constraint). The template's ``CellPoseSegmentSAM`` is CPU-only, for
       the two-task form.

    The output is YAML (not JSON) because plain JSON has no comment syntax
    -- MERlin's cluster-config loader already dispatches on file extension
    (``.json`` vs ``.yaml``/``.yml``), so this is a drop-in format change.

    Verified safe as a plain per-task dict walk (no recursive string-rewrite
    needed): in the real template, each per-task entry is a flat
    resource-override dict (e.g. ``{"mem": 10000}``, occasionally with
    ``partition``/``gres``/``time``/``exclude`` for GPU tasks) — nothing
    embeds its own task name in a leaf value, unlike the ``__default__``
    block's ``out``/``err`` log paths.
    """
    with open(template_path, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    default = config.get("__default__", {})
    for key in ("out", "err"):
        if key in default:
            default[key] = default[key].replace("YourExperimentName", exp_name)

    if "Optimize01" in config:
        base = config["Optimize01"]
        for i in range(2, n_optimize_iterations + 1):
            config[f"Optimize{i:02d}"] = copy.deepcopy(base)

    if not cellpose_eval and "CellPoseEvalSAM" in config:
        gpu = {k: v for k, v in config.pop("CellPoseEvalSAM").items()
               if k in ("partition", "gres", "constraint")}
        config["CellPoseSegmentSAM"] = {**config.get("CellPoseSegmentSAM", {}), **gpu}

    lines = [
        "# Auto-generated by create_cluster_resource_allocation() -- see that",
        "# function's own docstring for the full convention. In short: a",
        "# commented `# mem:`/`# time:` line means MERlin computes that value",
        "# itself for this task; uncomment it (with a value) to pin an",
        "# explicit override instead. An active, uncommented value is always",
        "# used as-is.",
    ]
    for name, entry in config.items():
        if name == "__default__":
            lines.append("__default__:")
            for key, value in entry.items():
                lines.append(f"  {_yaml_scalar_line(key, value)}")
        else:
            lines.extend(_render_task_block(name, entry, default))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return output_path


# ── Snakemake parameters ─────────────────────────────────────────────────────

# Written verbatim above ``nodes`` in every generated parameters YAML.
_SNAKEMAKE_NODES_COMMENT = [
    "# nodes: cap on how many jobs this MERlin run has submitted at once.",
    "# Default lowered 1000 -> 150 (2026-10-02). With many of our jobs running",
    "# or starting at once, Slurm took minutes to start the merlin step inside",
    "# each job (srun step .0). That wait counts against the job's time limit:",
    "# short DeconvolutionPreprocess jobs (25 min) timed out before merlin ran.",
    "# 150 keeps two or three runs together under about 250-450 jobs.",
    "#",
    "# Delay = step .0 start minus job start, in minutes (10509 jobs, 3 runs:",
    "# BC553d, BC553e, LT066m), measured with MERlin's",
    "#   python -m merlin.util.slurmlaunchdelay --since 2026-10-01T15:00",
    "#",
    "#   Our jobs running     n   Median   p90    Max   Over 10 min",
    "#   1-100             7450    0.15   0.53   25.8        0%",
    "#   101-250           2600    0.25   1.43   28.7        3%",
    "#   251-500            375    4.52  17.9    28.8       29%",
    "#   501-1000            84    8.12  19.6    22.4       42%",
    "#",
    "# A correlation: busy cluster-wide hours can't be fully separated from our",
    "# own peaks.",
]

def create_snakemake_parameters(
    exp_name:             str,
    cluster_config_path:  Path,
    output_path:          Path,
    nodes:                int = 150,
    restart_times:        int = 2,
    job_name_prefix:      Optional[str] = None,
) -> Path:
    """
    Write snakemake's top-level parameters YAML (MERlin's ``-k`` file). Keys
    verified against a real generated file (``parameters_LT048.json``).

    YAML rather than JSON so the file can carry a comment above ``nodes``
    recording why it has its value. Needs a MERlin whose ``-k`` loader
    dispatches on extension (MERlin commit 43986a9, "Accept YAML for the -k
    snakemake parameters file"); older MERlin reads it with ``json.load``.

    nodes : cap on how many jobs one MERlin run has submitted at once. See
        ``_SNAKEMAKE_NODES_COMMENT`` (written into the file) for the
        measurement behind the default.
    job_name_prefix : optional SLURM job-name prefix (MERlin's
        ``run_with_snakemake`` defaults to ``"merlin"`` when this key is
        absent) -- see :func:`short_experiment_name` to derive one from
        ``(sample_name, imaging_dir)``.
    """
    config = {
        "cluster": (
            "sbatch --gres={cluster.gres} --mem={cluster.mem} "
            "--constraint={cluster.constraint} --exclude={cluster.exclude} "
            "-A {cluster.account} -p {cluster.partition} -n {cluster.n}  "
            "-t {cluster.time} -o {cluster.out} -e {cluster.err} "
        ),
        "cluster_config": str(cluster_config_path),
        "nodes": nodes,
        "restart_times": restart_times,
    }
    if job_name_prefix is not None:
        config["job_name_prefix"] = job_name_prefix

    lines = ["# Auto-generated by create_snakemake_parameters()."]
    for key, value in config.items():
        if key == "nodes":
            lines.extend(_SNAKEMAKE_NODES_COMMENT)
        lines.append(yaml.safe_dump({key: value}, sort_keys=False, width=1000).rstrip("\n"))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return output_path


# ── Slurm submit script ─────────────────────────────────────────────────────

# Cluster project roots, keyed by a token searched for (case-insensitively) in
# the sample name. Extend this for other projects -- see
# resolve_cluster_sample_dir.
_PROJECT_CLUSTER_ROOTS: Dict[str, str] = {
    "BC": "/n/holylfs05/LABS/zhuang_lab/Lab/shared/projects/breast_cancer/experiments",
    "LT": "/n/holylfs06/LABS/zhuang_lab/Lab/shared/Leonardo/projects/lineage_tracing/experiments",
}


def short_experiment_name(sample_name: str, imaging_dir: str) -> str:
    """
    Turn ``(sample_name, imaging_dir)`` -- the same two values
    :func:`resolve_cluster_sample_dir` takes -- into a short,
    SLURM-job-name-safe string, for use as ``job_name_prefix`` in
    :func:`create_snakemake_parameters`.

    Inferred from only two real examples -- verify/extend against more real
    sample names before relying on it beyond MERlin job-name prefixes:

    ============================  ===========  ===========
    sample_name                   imaging_dir  short name
    ============================  ===========  ===========
    BC553_sample_02_test          epi          s2-BC553e-t
    LT060_sample_05               merfish      s5-LT060m
    ============================  ===========  ===========

    Rule, for *sample_name* matching ``{exp_id}_sample_{NN}[_{suffix}]``:

    1. ``sample_{NN}`` -> ``s{int(NN)}`` (leading zeros stripped)
    2. ``{exp_id}`` + first letter of *imaging_dir* -> ``{exp_id}{c}``
       (no separator; omitted when *imaging_dir* is ``""``)
    3. optional trailing ``_{suffix}`` -> ``-{first letter of suffix}``
    4. join non-empty parts with ``-``: ``s{N}-{exp_id}{c}[-{suffix_letter}]``

    Falls back to *sample_name* unchanged when it doesn't match the
    ``{exp_id}_sample_{NN}[_{suffix}]`` pattern -- SLURM job names already
    accept any alphanumeric/underscore/hyphen string (enforced by
    ``snakemake-executor-plugin-slurm``), so this is always safe, just not
    necessarily short.

    Parameters
    ----------
    sample_name : experiment id, e.g. ``"LT048_sample_26"``
    imaging_dir : acquisition-type subfolder name, e.g. ``"epi"``/``"merfish"``;
        ``""`` when this acquisition isn't split into its own subfolder

    Returns
    -------
    str : short SLURM-job-name-safe string
    """
    match = re.match(r"^(?P<exp_id>.+)_sample_(?P<nn>\d+)(?:_(?P<suffix>.+))?$", sample_name)
    if match is None:
        return sample_name

    exp_part = match["exp_id"] + (imaging_dir[0] if imaging_dir else "")
    parts = [f"s{int(match['nn'])}", exp_part]
    if match["suffix"]:
        parts.append(match["suffix"][0])
    return "-".join(parts)


def resolve_cluster_sample_dir(sample_dir: Path, sample_name: str, imaging_dir: str) -> str:
    """
    Resolve this experiment's acquisition-root path as it will be addressed
    from the Linux cluster -- the directory holding this MERci clone,
    metadata/, positions/, and merlin/ as siblings.

    The generated slurm script works identically whether it's produced on the
    microscope computer / a laptop (Windows), before the experiment folder is
    transferred to the cluster, or regenerated on the cluster itself
    afterwards:

    * On Linux (already running on the cluster), *sample_dir*'s own current
      absolute path already IS that answer -- no guessing needed.
    * On Windows, that path doesn't exist yet, so it is predicted from
      *sample_name*: a name containing ``"BC"`` resolves under the
      breast_cancer project root, ``"LT"`` under lineage_tracing (see
      ``_PROJECT_CLUSTER_ROOTS``), joined with *imaging_dir* (the acquisition-
      type subfolder between the sample and its MERci clone -- ``"merfish"``,
      ``"lineage"``, ``"epi"``, ``"disk"`` -- or nothing when this acquisition
      doesn't (yet) live under its own subfolder).
    * **Fallback** when *sample_name* itself has no project token: this
      happens once an acquisition actually lives under its own subfolder
      (``sample_dir`` = e.g. ``.../LT058_sample_07/merfish``) and
      *sample_name* is really that subfolder's own local file-naming
      convention (``"merfish"``) rather than the true top-level experiment
      id -- the experiment-info notebook derives ``sample_name`` from ``SAMPLE_DIR.name``,
      which is only the parent experiment folder in the flat, unsplit
      layout. In that case the true experiment id is one level up
      (``sample_dir.parent.name``); if *that* contains a project token, it
      is used instead, together with ``sample_dir.name`` as the acquisition
      subfolder -- regardless of what *imaging_dir* was set to, since the
      real folder structure is more reliable than possibly-stale metadata.

    Parameters
    ----------
    sample_dir  : this experiment's local acquisition-root ``Path`` (whatever
                  OS the notebook is currently running on)
    sample_name : experiment id, e.g. ``"251225_LT027_saving_time"`` -- or,
                  in the split-subfolder layout, this acquisition's own local
                  file-naming convention (e.g. ``"merfish"``); see the
                  fallback above
    imaging_dir : acquisition-type subfolder name (``experiment_info.yaml``'s
                  ``extra["imaging_dir"]``), e.g. ``"merfish"``; ``""`` when
                  this acquisition's data/metadata/positions/settings/merlin
                  sit directly under the sample folder (no subfolder)

    Returns
    -------
    str : POSIX absolute path to the acquisition root, for use as the
          generated script's ``$SAMPLE_DIR``
    """
    sample_dir = Path(sample_dir)
    if sys.platform.startswith("linux"):
        return sample_dir.as_posix()

    def _cluster_root(experiment_id: str) -> Optional[str]:
        upper = experiment_id.upper()
        for token, root in _PROJECT_CLUSTER_ROOTS.items():
            if token in upper:
                return root
        return None

    # Usual case: sample_name IS the top-level experiment id (unsplit layout,
    # or imaging_dir was set so sample_name was derived from the parent
    # folder already).
    root = _cluster_root(sample_name)
    if root is not None:
        acquisition_subpath = f"{sample_name}/{imaging_dir}" if imaging_dir else sample_name
        return f"{root}/{acquisition_subpath}"

    # Fallback: this acquisition already lives under its own acquisition-type
    # subfolder (sample_dir.name, e.g. "merfish"/"lineage"/"epi"/"disk") but
    # sample_name is that subfolder's own local file-naming convention, not
    # the true top-level experiment id -- which is one level up
    # (sample_dir.parent.name). Trust the actual folder structure over
    # possibly-unset/stale imaging_dir metadata, rather than requiring the
    # caller to have set imaging_dir correctly for this to work.
    parent_root = _cluster_root(sample_dir.parent.name)
    if parent_root is not None:
        return f"{parent_root}/{sample_dir.parent.name}/{sample_dir.name}"

    raise ValueError(
        f"Cannot infer the cluster project root for sample_name={sample_name!r} "
        f"or its parent folder {sample_dir.parent.name!r}: expected one of them "
        f"to contain one of {list(_PROJECT_CLUSTER_ROOTS)}. "
        f"Extend _PROJECT_CLUSTER_ROOTS in merlin_config.py for other projects."
    )


def create_slurm_submit_script(
    label:                    str,
    sample_dir:               str,
    parameters_file:          str,
    analysis_file:            str,
    data_organization_file:   str,
    positions_file:           str,
    codebook_file:            str,
    microscope_file:          str,
    data_home:                str,
    folder_name:              str,
    output_path:              Path,
    slurm_out_path:            Optional[str] = None,
    slurm_err_path:            Optional[str] = None,
    mem_mb:                    int    = 5000,
    time_limit:                str    = "2-00:00:00",
    partition:                 str    = "zhuang",
    conda_env:                 str    = "merlin_cc_env",
    conda_pkgs_dir:            str    = "/n/holylabs/zhuang_lab/Lab/lsepulvedaduran/conda/pkgs",
    conda_envs_path:           str    = "/n/holylabs/zhuang_lab/Lab/lsepulvedaduran/conda/envs",
    allow_ragged_z_stacks:     bool   = False,
    analysis_name:             Optional[str] = None,
    allow_missing_channels:    bool   = False,
    recalculate_filemap:       bool   = False,
) -> Path:
    """
    Write the sbatch script that runs ``merlin`` for one experiment.

    Ports the CURRENT live template (``merlin_slurm_LT048_sample_26_epi_
    deconv.sh``, May 2026) — this is newer than, and differs from, the old
    analysis notebook's own hardcoded version (that one used an older conda
    env and no cuda/cudnn modules; the notebook itself had drifted out of
    sync with current cluster practice).

    Every path the script needs is written relative to one ``$SAMPLE_DIR``
    bash variable (see *sample_dir*) instead of five separately-resolved
    absolute paths, so the script stays readable and portable between the
    machine that generated it and the cluster that runs it.

    Parameters
    ----------
    label          : job label, used in ``echo`` and default log filenames
                     (e.g. ``"LT048_sample_26_epi_deconv"``)
    sample_dir     : this experiment's acquisition-root path as addressed from
                     the cluster (see :func:`resolve_cluster_sample_dir`) —
                     written into the script as ``SAMPLE_DIR="..."``, which
                     every ``*_file`` below is resolved against
    *_file         : POSIX paths *relative to sample_dir* (e.g.
                     ``"merlin/analysis/merlin_analysis_X.json"``) — matches
                     the ``-k -a -o -p -c -m`` flags below, each emitted as
                     ``"$SAMPLE_DIR/<file>"``
    data_home      : merlin's ``-e`` flag — the root of ALL experiments on the
                     cluster; independent of *sample_dir* (a different,
                     broader root), so passed through as-is
    folder_name    : merlin's positional arg — the raw-data path, relative to
                     *data_home*
    output_path    : where to write this script
    slurm_out_path/slurm_err_path : POSIX paths *relative to sample_dir* for
                     the SBATCH log files; default to
                     ``"merlin/slurm/{out,err}/{label}.{out,err}"``. SBATCH
                     directives are parsed by the scheduler before the script
                     runs as shell, so they can't expand ``$SAMPLE_DIR`` —
                     these are written as a literal ``{sample_dir}/...`` path
    conda_pkgs_dir/conda_envs_path : lab-wide conda storage convention;
                     override if this changes
    allow_ragged_z_stacks : passes ``--allow-ragged-z-stacks`` to ``merlin``
                     -- lets a variable-z-per-FOV experiment's raw files have
                     fewer frames than the deepest FOV's without erroring.
                     Requires a MERlin checkout with ragged-z-stack support.
                     ``False`` (default) omits the flag.
    analysis_name  : passes ``-x <analysis_name>`` to ``merlin``, so its
                     analysis/output folder is ``analysisHome/<analysis_name>``
                     (e.g. ``"$SAMPLE_DIR/merlin/output"``) instead of
                     ``analysisHome/<folder_name>`` -- MERlin otherwise mirrors
                     the raw-data folder's own (possibly deep/nested) path
                     under the analysis home. Requires a MERlin checkout with
                     the ``-x``/``--analysis-name`` flag. ``None`` (default)
                     omits the flag.
    allow_missing_channels : passes ``--allow-missing-channels`` to
                     ``merlin`` -- tolerates a data channel with zero raw
                     files present instead of raising, e.g. running
                     before every round is imaged. Requires a MERlin
                     checkout with this flag.
                     ``False`` (default) omits it.
    recalculate_filemap : passes ``--recalculate-filemap`` to ``merlin`` --
                     rebuilds the cached raw-file map instead of reusing
                     one cached during an earlier ``allow_missing_channels``
                     run, so newly-arrived rounds are picked up. Requires a
                     MERlin checkout with this flag. ``False`` (default)
                     omits it.

    Always passes ``-f "$SAMPLE_DIR/figures"`` (mirrors ``-s
    "$SAMPLE_DIR/merlin"`` -- unconditional, not a parameter), so every
    per-task verification figure (e.g. ``FiducialCorrelationWarp``'s
    ``drift_qc``, named ``merlin.<taskName>.<figureName>.png``) lands in
    ``SAMPLE_DIR/figures``, alongside ``merci/``, ``merlin/``, ``analysis/``.
    Requires a MERlin checkout with the ``-f``/``--figures-path`` flag.
    """
    output_path = Path(output_path)
    if slurm_out_path is None:
        slurm_out_path = f"merlin/slurm/out/{label}.out"
    if slurm_err_path is None:
        slurm_err_path = f"merlin/slurm/err/{label}.err"

    sample_dir = sample_dir.rstrip("/")
    ragged_flag = " \\\n       --allow-ragged-z-stacks" if allow_ragged_z_stacks else ""
    analysis_name_flag = f' \\\n       -x "{analysis_name}"' if analysis_name else ""
    allow_missing_channels_flag = " \\\n       --allow-missing-channels" if allow_missing_channels else ""
    recalculate_filemap_flag = " \\\n       --recalculate-filemap" if recalculate_filemap else ""

    script = f"""#!/bin/bash
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -p {partition}
#SBATCH -t {time_limit}
#SBATCH --mem {mem_mb}
#SBATCH --open-mode=append
#SBATCH -o {sample_dir}/{slurm_out_path}
#SBATCH -e {sample_dir}/{slurm_err_path}

date +'Starting at %R.'

module load cuda/12.9.1-fasrc01
module load cudnn/9.10.2.21_cuda12-fasrc01
module load python
export CONDA_PKGS_DIRS={conda_pkgs_dir}
export CONDA_ENVS_PATH={conda_envs_path}
source activate {conda_env}
echo {label}

SAMPLE_DIR="{sample_dir}"

merlin -k "$SAMPLE_DIR/{parameters_file}" \\
       -a "$SAMPLE_DIR/{analysis_file}" \\
       -o "$SAMPLE_DIR/{data_organization_file}" \\
       -p "$SAMPLE_DIR/{positions_file}" \\
       -c "$SAMPLE_DIR/{codebook_file}" \\
       -m "$SAMPLE_DIR/{microscope_file}" \\
       -n 1000 \\
       -e {data_home} \\
       -s "$SAMPLE_DIR/merlin" \\
       -f "$SAMPLE_DIR/figures"{analysis_name_flag}{ragged_flag}{allow_missing_channels_flag}{recalculate_filemap_flag} \\
       {folder_name}

date +'Finished at %R.'
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(script)
    return output_path


# ── MERlin analysis-parameters JSON (atomic tasks + recipe) ─────────────────
# Each MERlin task's tunable defaults live in one YAML "atom" under
# data/configs/merlin/analysis/tasks/; a "recipe" under .../recipes/ lists
# the atoms to assemble, in order. Cross-references between tasks
# (warp_task, preprocess_task, optimize_task, global_align_task, ...) are
# never stored in an atom: build_merlin_analysis_parameters injects them
# from whichever atoms the recipe includes (see _CROSS_REFS).
#
# Default atom values match the reference analysis_decode_v2_aaron_260816.json
# for every task it defines; fields it leaves unset are left unset here too,
# so MERlin's own defaults apply. Deliberate departures from it:
#
# - global_align_least_squares instead of SimpleGlobalAlignment.
#
# - slurm_report and generate_mosaic/combine_mosaic_tiles are added.
#   The mosaic pair needs z_index/data_channels via overrides (no MERlin
#   default) and always uses create_ffc as its ffc_task.
#
# - chromatic_correction_file (a machine-specific path) is unset; supply
#   it per experiment via overrides.
#
# Segmentation/smfish/sum_signal atoms (absent from that file) keep the
# values of the older Python-dataclass builder this replaced.

# Atom names that name ONE of several mutually-exclusive alternatives for the
# same structural role -- build_merlin_analysis_parameters uses whichever one
# is actually present in the recipe's task list to fill every OTHER task's
# global_align_task/segment_task/warp_task reference.
# Task groups, in the order build_merlin_analysis_parameters writes them;
# each group's label becomes a "# --- label ---" header in the YAML. The
# order is dependency-safe: MERlin needs a task declared before any task
# that loads it by name. A new atom must be added to one group.
_TASK_GROUPS = (
    ("Acquisition QC",               ("acquisition_qc",)),
    ("Registration between rounds", ("fiducial_template", "fiducial_correlation_warp")),
    ("Stitching",                    ("register_fov_neighbors", "global_align_least_squares",
                                      "global_align_simple")),
    ("Registration QC",              ("registration_diagnostics",)),
    ("Preprocessing",                ("deconvolution_preprocess",)),
    ("Decoding",                     ("optimize_iteration", "decode", "generate_adaptive_threshold",
                                      "adaptive_filter_barcodes", "export_barcodes",
                                      "slurm_report")),
    ("Mosaic",                       ("create_ffc", "generate_mosaic", "combine_mosaic_tiles")),
    ("Segmentation",                 ("cellpose_segment_3d", "cellpose_eval_sam", "cellpose_segment_sam",
                                      "clean_cell_boundaries", "combine_cleaned_boundaries",
                                      "refine_cell_databases", "export_cell_metadata")),
    ("Barcode-to-cell assignment",   ("partition_barcodes", "export_partitioned_barcodes")),
    ("Sequential signal per cell",   ("smfish_signal", "sum_signal", "export_sum_signals")),
)
_ATOM_GROUP = {atom: i for i, (_, atoms) in enumerate(_TASK_GROUPS) for atom in atoms}

# Atoms whose MERlin task no longer exists. Older pipeline.yaml copies may
# still list them; build_merlin_analysis_parameters drops them with a warning.
_REMOVED_ATOMS = {
    "plot_performance": "MERlin removed PlotPerformance (merge f3fb319); "
                        "MakeFigures, which MERlin adds itself, draws its plots.",
}

_ALIGN_ATOM_NAMES = ("global_align_simple", "global_align_least_squares")
_SEGMENT_ATOM_NAMES = ("cellpose_segment_3d", "cellpose_segment_sam")


def _load_task_atom(name: str, tasks_dir: Path) -> dict:
    path = Path(tasks_dir) / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _task(task: str, module: str, parameters: Optional[dict] = None,
          analysis_name: Optional[str] = None) -> dict:
    entry: Dict[str, Any] = {"task": task, "module": module}
    if analysis_name is not None:
        entry["analysis_name"] = analysis_name
    if parameters is not None:
        entry["parameters"] = parameters
    return entry


# Structural cross-references injected into each atom's parameters by
# build_merlin_analysis_parameters. The placeholders resolve to the recipe's
# own warp/align/segment task names and last optimize iteration.
_WARP, _ALIGN, _SEGMENT, _OPTIMIZE = "<warp>", "<align>", "<segment>", "<optimize>"
_CROSS_REFS: Dict[str, Dict[str, str]] = {
    "deconvolution_preprocess":    {"warp_task": _WARP},
    "global_align_least_squares":  {"neighbor_registration_task": "RegisterFovNeighbors"},
    "registration_diagnostics":    {"warp_task": _WARP, "global_alignment_task": _ALIGN},
    "decode":                      {"preprocess_task": "DeconvolutionPreprocess",
                                    "optimize_task": _OPTIMIZE, "global_align_task": _ALIGN},
    "generate_adaptive_threshold": {"decode_task": "Decode", "run_after_task": "Decode"},
    "adaptive_filter_barcodes":    {"decode_task": "Decode",
                                    "adaptive_task": "GenerateAdaptiveThreshold"},
    "export_barcodes":             {"filter_task": "AdaptiveFilterBarcodes"},
    "slurm_report":                {"run_after_task": "ExportBarcodes"},
    "generate_mosaic":             {"warp_task": _WARP,
                                    "preprocess_task": "DeconvolutionPreprocess",
                                    "global_align_task": _ALIGN, "ffc_task": "CreateFfc"},
    "combine_mosaic_tiles":        {"tile_task": "GenerateMosaicTile"},
    "clean_cell_boundaries":       {"segment_task": _SEGMENT, "global_align_task": _ALIGN},
    "combine_cleaned_boundaries":  {"cleaning_task": "CleanCellBoundaries"},
    "refine_cell_databases":       {"segment_task": _SEGMENT,
                                    "combine_cleaning_task": "CombineCleanedBoundaries"},
    "partition_barcodes":          {"filter_task": "AdaptiveFilterBarcodes",
                                    "assignment_task": "RefineCellDatabases",
                                    "alignment_task": _ALIGN},
    "export_partitioned_barcodes": {"partition_task": "PartitionBarcodes"},
    "export_cell_metadata":        {"segment_task": "RefineCellDatabases"},
    "smfish_signal":               {"warp_task": _WARP, "global_align_task": _ALIGN},
    "sum_signal":                  {"warp_task": _WARP, "global_align_task": _ALIGN,
                                    "segment_task": "RefineCellDatabases"},
    "export_sum_signals":          {"sequential_task": "SumSignal"},
}


def build_merlin_analysis_parameters(
    recipe_path:            Path,
    tasks_dir:               Path,
    output_path:             Path,
    overrides:                Optional[Dict[str, Dict[str, Any]]] = None,
    extra_tasks:              Optional[List[str]] = None,
    n_optimize_iterations:    Optional[int] = None,
) -> Path:
    """
    Build MERlin's ``analysis_tasks`` from a recipe (an ordered list of
    atom names; see the section comment above). Written as YAML for a
    ``.yaml``/``.yml`` *output_path*, else JSON, as ``merlin.py`` expects.

    Parameters
    ----------
    recipe_path : YAML file with ``n_optimize_iterations`` and an ordered
        ``tasks`` list of atom names (files under *tasks_dir*, without the
        ``.yaml`` extension) -- e.g. ``data/configs/merlin/analysis/recipes/
        default_no_segmentation.yaml``.
    tasks_dir   : directory holding the atom YAML files (``data/configs/
        merlin/analysis/tasks/`` in this repo).
    overrides   : optional ``{atom_name: {param: value}}`` -- merged OVER
        that atom's own YAML parameters (and over any structural
        cross-reference this function injects), for per-experiment tuning
        without editing the shared atom/recipe files. ``smfish_signal``
        needs ``channel_names`` supplied this way (no sane shared default);
        ``generate_mosaic`` needs ``z_index``/``data_channels`` the same way;
        ``optimize_iteration`` overrides apply identically to every
        iteration.
    extra_tasks : optional atom names appended after the recipe's own
        ``tasks`` list (e.g. ``["smfish_signal"]``), for opt-in tails the
        shared default recipe doesn't include.
    n_optimize_iterations : overrides the recipe file's own value if given
        (e.g. sourced from ``experiment_info.yaml``'s ``extra.n_opt``).

    Tasks are written grouped (``_TASK_GROUPS``: registration, stitching,
    ..., keeping the recipe's order within a group), with a comment header
    per group in YAML output.

    Registration/stitching wiring: ``global_align_least_squares`` needs
    ``register_fov_neighbors`` earlier in the list (MERlin loads it by name
    at construction). With a ``fiducial_template`` atom present, the warp
    gets ``fiducial_template_task``. When ``register_fov_neighbors`` stitches
    on a max projection (``max_projection_data_channel`` override), the warp
    gets that channel as its ``reference_channel``, so every round is
    registered into the same round the fov positions were measured in.

    ``generate_mosaic`` with ``use_ffc`` true (its atom default) needs
    ``create_ffc`` in the list too. Skip FFC via a ``use_ffc: false``
    override, not by dropping ``create_ffc``.

    A recipe with no ``optimize_iteration``/``decode`` atom gets
    ``save_pixel_histogram: false`` on ``deconvolution_preprocess``.

    Two-task CellPose: with ``cellpose_eval_sam`` (GPU, batched) next to
    ``cellpose_segment_sam``, the latter gets ``eval_task`` and runs on a
    CPU. An atom with ``parameters_from: <atom>`` starts from that atom's
    parameters and overrides, so both tasks share one set of cellpose
    parameters.

    Returns
    -------
    Path : *output_path*, unchanged
    """
    with open(recipe_path, "r", encoding="utf-8") as fh:
        recipe = yaml.safe_load(fh) or {}
    n_opt = n_optimize_iterations if n_optimize_iterations is not None else recipe.get("n_optimize_iterations", 1)
    task_names = list(recipe.get("tasks", [])) + list(extra_tasks or [])
    for name in [n for n in task_names if n in _REMOVED_ATOMS]:
        print(f"WARNING: dropping atom {name!r}: {_REMOVED_ATOMS[name]}", file=sys.stderr)
        task_names.remove(name)
    unknown = [n for n in task_names if n not in _ATOM_GROUP]
    if unknown:
        raise ValueError(f"No task group for atom(s) {unknown} -- add them to _TASK_GROUPS.")
    task_names.sort(key=_ATOM_GROUP.__getitem__)   # stable: keeps recipe order within a group
    overrides = overrides or {}
    tasks_dir = Path(tasks_dir)

    if "smfish_signal" in task_names and not overrides.get("smfish_signal", {}).get("channel_names"):
        raise ValueError("smfish_signal requires overrides={'smfish_signal': {'channel_names': [...]}}.")
    mosaic_overrides = overrides.get("generate_mosaic", {})
    if "generate_mosaic" in task_names and (
            "z_index" not in mosaic_overrides or not mosaic_overrides.get("data_channels")):
        raise ValueError("generate_mosaic requires overrides={'generate_mosaic': "
                          "{'z_index': ..., 'data_channels': [...]}}.")
    if "generate_mosaic" in task_names and "create_ffc" not in task_names and {
            **_load_task_atom("generate_mosaic", tasks_dir).get("parameters", {}),
            **mosaic_overrides}.get("use_ffc"):
        raise ValueError("generate_mosaic with use_ffc requires create_ffc in the recipe "
                          "-- GenerateMosaicTile depends on CreateFfc as its ffc_task.")
    if "sum_signal" in task_names and "cellpose_segment_3d" not in task_names and "cellpose_segment_sam" not in task_names:
        raise ValueError("sum_signal requires a segmentation atom (cellpose_segment_3d/cellpose_segment_sam) "
                          "in the recipe -- SumSignal needs a segment_task.")
    if "cellpose_eval_sam" in task_names and (
            "cellpose_segment_sam" not in task_names
            or task_names.index("cellpose_eval_sam") > task_names.index("cellpose_segment_sam")):
        raise ValueError("cellpose_eval_sam requires cellpose_segment_sam later in the recipe "
                          "-- CellPoseSegmentSAM loads it by name as its eval_task.")
    if "global_align_least_squares" in task_names and (
            "register_fov_neighbors" not in task_names
            or task_names.index("register_fov_neighbors") > task_names.index("global_align_least_squares")):
        raise ValueError("global_align_least_squares requires register_fov_neighbors earlier in the recipe "
                          "-- LeastSquaresGlobalAlignment loads RegisterFovNeighbors by name.")

    align_atom = next((n for n in task_names if n in _ALIGN_ATOM_NAMES), None)
    segment_atom = next((n for n in task_names if n in _SEGMENT_ATOM_NAMES), None)
    align_task_name = _load_task_atom(align_atom, tasks_dir)["task"] if align_atom else None
    segment_task_name = _load_task_atom(segment_atom, tasks_dir)["task"] if segment_atom else None
    warp_task_name = (_load_task_atom("fiducial_correlation_warp", tasks_dir)["task"]
                      if "fiducial_correlation_warp" in task_names else None)
    stitch_channel = overrides.get("register_fov_neighbors", {}).get("max_projection_data_channel")

    tasks = []
    task_groups = []   # group label of each entry in tasks, for the YAML headers
    for name in task_names:
        atom = _load_task_atom(name, tasks_dir)

        if name == "optimize_iteration":
            for i in range(1, n_opt + 1):
                params = {
                    **atom.get("parameters", {}),
                    "preprocess_task": "DeconvolutionPreprocess",
                    "warp_task": warp_task_name,
                    "random_seed": i,
                }
                if i > 1:
                    params["previous_iteration"] = f"Optimize{i - 1:02d}"
                params.update(overrides.get(name, {}))
                tasks.append(_task("OptimizeIteration", atom["module"], params, f"Optimize{i:02d}"))
                task_groups.append(_TASK_GROUPS[_ATOM_GROUP[name]][0])
            continue

        params = dict(atom.get("parameters", {}))
        if "parameters_from" in atom:
            source = atom["parameters_from"]
            params = {**_load_task_atom(source, tasks_dir).get("parameters", {}),
                      **overrides.get(source, {}), **params}
        refs = dict(_CROSS_REFS.get(name, {}))
        if name in _SEGMENT_ATOM_NAMES or name == "cellpose_eval_sam":
            refs = {"warp_task": _WARP, "global_align_task": _ALIGN}
            if name == "cellpose_segment_sam" and "cellpose_eval_sam" in task_names:
                refs["eval_task"] = _load_task_atom("cellpose_eval_sam", tasks_dir)["task"]
        elif name == "smfish_signal" and segment_atom:
            refs["segment_task"] = "RefineCellDatabases"
        elif name == "fiducial_correlation_warp":
            if "fiducial_template" in task_names:
                refs["fiducial_template_task"] = "FiducialTemplate"
            if stitch_channel is not None:
                refs["reference_channel"] = stitch_channel
        elif name == "deconvolution_preprocess" and not {"optimize_iteration", "decode"} & set(task_names):
            # The histogram only seeds Optimize's scale factors, and MERlin
            # builds it per codebook bit -- a decode-free dataorg (smFISH/
            # immuno) has none of those bits and every fov crashes.
            params["save_pixel_histogram"] = False
        resolve = {_WARP: warp_task_name, _ALIGN: align_task_name,
                   _SEGMENT: segment_task_name, _OPTIMIZE: f"Optimize{n_opt:02d}"}
        params.update({k: resolve.get(v, v) for k, v in refs.items()})

        params.update(overrides.get(name, {}))
        tasks.append(_task(atom["task"], atom["module"], params if params else None, atom.get("analysis_name")))
        task_groups.append(_TASK_GROUPS[_ATOM_GROUP[name]][0])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        if output_path.suffix.lower() in (".yaml", ".yml"):
            dumped = yaml.safe_dump({"analysis_tasks": tasks}, sort_keys=False)
            # Blank line between top-level tasks (lines starting "- " with no
            # indent) for readability, plus a header comment where a new
            # group starts -- doesn't touch nested lists (e.g.
            # ExportBarcodes' "columns"), which are indented.
            out_lines = []
            task_index = 0
            for line in dumped.splitlines():
                if line.startswith("- "):
                    group = task_groups[task_index]
                    if task_index > 0:
                        out_lines.append("")
                    if task_index == 0 or group != task_groups[task_index - 1]:
                        out_lines.append(f"# --- {group} ---")
                    task_index += 1
                out_lines.append(line)
            fh.write("\n".join(out_lines) + "\n")
        else:
            json.dump({"analysis_tasks": tasks}, fh, indent=4)
    return output_path


def ffc_dark_frame_indices(data_org, bits_frame_tables: dict, cells_frame_table) -> List[int]:
    """
    Blank-frame indices for ``create_ffc``'s ``dark_frame_indices``.

    MERlin's CreateFfc estimates the dark frame from the movie of one data
    channel: the first channel of the lowest color, colors compared as
    strings (``DataOrganization.get_data_channel_color``). This picks the
    same channel in *data_org* and returns the frame-table rows with no
    color (blank, laser-off frames, z-return frames included) of that
    channel's movie. Empty list when the movie has none.

    *bits_frame_tables* is ``{round_1indexed: DataFrame}`` as passed to
    ``create_data_organization``; ``imagingRound`` -1 is the cells movie.
    """
    color = min(data_org["color"].astype(str))
    row = data_org[data_org["color"].astype(str) == color].iloc[0]
    ft = cells_frame_table if row["imagingRound"] == -1 else bits_frame_tables[row["imagingRound"]]
    return [int(i) for i in ft.index[ft["color"].isna()]]


def __getattr__(name):
    # Orientation moved to acquisition.configs; keep old imports working
    # (e.g. notebooks already exported into an experiment folder).
    if name in ("load_microscope_orientation", "apply_microscope_orientation"):
        from . import configs
        return getattr(configs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
