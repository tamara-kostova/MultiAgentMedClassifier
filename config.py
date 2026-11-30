"""
Central configuration for the multi-agent neuroimaging pipeline.
Adjust model checkpoint paths and thresholds before running.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

# Default asset paths are anchored at the repo root so a run started from another
# working directory still finds them (cwd-relative paths silently fell back to
# ImageNet / zero-shot weights).
REPO_ROOT = Path(__file__).resolve().parent


def _repo_path(rel: str) -> str:
    return str(REPO_ROOT / rel)


_DEFAULT_SAM3_PROBE = _repo_path("checkpoints/sam3_probe.pth")
_DEFAULT_SAM3_BPE_PATH = _repo_path("sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz")


def cuda_is_usable() -> tuple[bool, str | None]:
    try:
        if not torch.cuda.is_available():
            return False, None
    except (AssertionError, RuntimeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"

    try:
        torch.empty(1, device="cuda")
    except (AssertionError, RuntimeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _mps_is_usable() -> bool:
    if not torch.backends.mps.is_available():
        return False
    try:
        torch.empty(1, device="mps")
    except RuntimeError:
        return False
    return True


def resolve_torch_device(device_name: str, caller: str = "config") -> torch.device:
    device = torch.device(device_name)
    if device.type == "mps" and not _mps_is_usable():
        print(f"[{caller}] MPS requested but unusable; falling back to CPU.")
        return torch.device("cpu")
    if device.type == "cuda":
        usable, reason = cuda_is_usable()
        if not usable:
            detail = f" ({reason})" if reason else ""
            print(f"[{caller}] CUDA requested but unusable{detail}; falling back to CPU.")
            return torch.device("cpu")
    return device


def resolve_vision_device(
    device_name: str,
    caller: str = "config",
    prefer_cuda: bool = True,
) -> torch.device:
    """Resolve the device for CNN/BiomedCLIP vision models.

    Vision-side inference is small enough to share the GPU with the larger
    agents, and keeping it on CUDA avoids slow CPU fallbacks during evaluation.
    """
    if prefer_cuda and cuda_is_usable()[0]:
        return torch.device("cuda")
    return resolve_torch_device(device_name, caller=caller)


def _default_torch_device() -> str:
    if cuda_is_usable()[0]:
        return "cuda"
    if _mps_is_usable():
        return "mps"
    return "cpu"

# ── Checkpoint source ─────────────────────────────────────────────────────────
# CHECKPOINT_SOURCE=hf  (default) — if a local checkpoint file is missing,
#   auto-download from Hugging Face Hub for tasks that have a published repo.
# CHECKPOINT_SOURCE=local — use local files only; fall back to ImageNet
#   pretrained weights (CNN) or zero-shot mode (BiomedCLIP) if a file is absent.
CHECKPOINT_SOURCE: str = os.environ.get("CHECKPOINT_SOURCE", "hf").lower()

# Published HF repos for all four tasks.
HF_CHECKPOINT_REPOS: dict[str, dict] = {
    "binary_tumor": {
        "cnn": {
            "repo_id": "tamara-kostova/multiagentmed-binary-tumor",
            "filename": "binary_tumor/cnn/vgg16_MRI_tumor_binary_norm_final.pt",
        },
        "biomedclip": {
            "repo_id": "tamara-kostova/multiagentmed-binary-tumor",
            "filename": (
                "binary_tumor/biomedclip/"
                "linear_probe_BiomedCLIP_MRI_tumor_binary_norm_best.pt"
            ),
        },
    },
    "multiclass_tumor": {
        "cnn": {
            "repo_id": "tamara-kostova/multiagentmed-multiclass-tumor",
            "filename": (
                "multiclass_tumor/cnn/"
                "densenet169_MRI_tumor_multiclass_norm_final.pt"
            ),
        },
        "biomedclip": {
            "repo_id": "tamara-kostova/multiagentmed-multiclass-tumor",
            "filename": (
                "multiclass_tumor/biomedclip/"
                "linear_probe_BiomedCLIP_MRI_tumor_multiclass_norm_best.pt"
            ),
        },
    },
    "stroke": {
        "cnn": {
            "repo_id": "tamara-kostova/multiagentmed-stroke",
            "filename": "stroke/cnn/densenet169_CT_stroke_binary_norm_final.pt",
        },
        "biomedclip": {
            "repo_id": "tamara-kostova/multiagentmed-stroke",
            "filename": (
                "stroke/biomedclip/"
                "linear_probe_BiomedCLIP_CT_stroke_binary_norm_best.pt"
            ),
        },
    },
    "ms": {
        "cnn": {
            "repo_id": "tamara-kostova/multiagentmed-ms",
            "filename": "ms/cnn/resnet101_MRI_ms_norm_final.pt",
        },
        "biomedclip": {
            "repo_id": "tamara-kostova/multiagentmed-ms",
            "filename": (
                "ms/biomedclip/"
                "linear_probe_BiomedCLIP_MRI_ms_norm_best.pt"
            ),
        },
    },
    "tumor_segmentation": {
        "sam3": {
            "repo_id": "tamara-kostova/multiagentmed-tumor-segmentation",
            "filename": "tumor_segmentation/sam3/sam3_linear_probe_tumor_segmentation_best.pt",
        },
    },
}


def download_hf_checkpoint(
    task: str,
    kind: str,
    local_path: "str | Path",
    caller: str = "",
) -> Path:
    """Download a checkpoint from HF Hub into *local_path* if it is absent.

    Downloads to the HF cache first, then copies to *local_path* so the file
    lives at the path the rest of the codebase expects.

    Raises:
        KeyError: no HF source is registered for (task, kind).
        ImportError: huggingface_hub is not installed.
    """
    import shutil
    from huggingface_hub import hf_hub_download

    local_path = Path(local_path)
    if local_path.exists():
        return local_path

    entry = HF_CHECKPOINT_REPOS.get(task, {}).get(kind)
    if entry is None:
        raise KeyError(
            f"No HF source registered for task={task!r}, kind={kind!r}. "
            f"Available: {list(HF_CHECKPOINT_REPOS)}"
        )

    prefix = f"[{caller}] " if caller else ""
    print(
        f"{prefix}Checkpoint not found locally — downloading from "
        f"HF Hub ({entry['repo_id']}/{entry['filename']})..."
    )
    cached = hf_hub_download(repo_id=entry["repo_id"], filename=entry["filename"])
    local_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, local_path)
    print(f"{prefix}Saved to {local_path}")
    return local_path


# ── Task identifiers ──────────────────────────────────────────────────────────
TASKS = ["binary_tumor", "multiclass_tumor", "ms", "stroke"]

# Best CNN per task
BEST_CNN_PER_TASK = {
    "binary_tumor": "vgg16",
    "multiclass_tumor": "densenet169",
    "ms": "resnet101",
    "stroke": "densenet169",
}

# 12-class tumor labels — alphabetically sorted, matching MRI_tumor_multiclass_norm directory names.
# Used for BiomedCLIP zero-shot candidate labels and the probe label list.
TUMOR_MULTICLASS_CLASSES = [
    "carcinoma",
    "germinoma",
    "glioma",
    "granuloma",
    "medulloblastoma",
    "meningioma",
    "neurocytoma",
    "normal",
    "papilloma",
    "pituitary_tumor",
    "schwannoma",
    "tuberculoma",
]

# Binary task labels
BINARY_LABELS = {
    "binary_tumor": ["normal brain MRI", "brain tumor MRI"],
    "ms": ["normal brain FLAIR MRI", "multiple sclerosis brain FLAIR MRI"],
    "stroke": ["normal brain CT", "ischemic stroke brain CT"],
}


@dataclass
class ModelConfig:
    # ── CNN checkpoints (None → ImageNet pretrained weights) ──────────────────
    cnn_checkpoints: dict = field(
        default_factory=lambda: {
            "binary_tumor": _repo_path("checkpoints/vgg16_MRI_tumor_binary_norm_final.pt"),
            "multiclass_tumor": _repo_path("checkpoints/densenet169_MRI_tumor_multiclass_norm_final.pt"),
            "ms": _repo_path("checkpoints/resnet101_MRI_ms_norm_final.pt"),
            "stroke": _repo_path("checkpoints/densenet169_CT_stroke_binary_norm_final.pt"),
        }
    )

    # ── BiomedCLIP linear probe checkpoints (None → zero-shot mode) ──────────
    # Probe heads from 18_layer_fusion_benchmark.py (layer-6 or concat fusion of layers 2,6,11)
    biomedclip_probe_checkpoints: dict = field(
        default_factory=lambda: {
            "binary_tumor":     _repo_path("checkpoints/linear_probe_BiomedCLIP_MRI_tumor_binary_norm_best.pt"),
            "multiclass_tumor": _repo_path("checkpoints/linear_probe_BiomedCLIP_MRI_tumor_multiclass_norm_best.pt"),
            "ms":               _repo_path("checkpoints/linear_probe_BiomedCLIP_MRI_ms_norm_best.pt"),
            "stroke":           _repo_path("checkpoints/linear_probe_BiomedCLIP_CT_stroke_binary_norm_best.pt"),
        }
    )

    # ── SAM3 ──────────────────────────────────────────────────────────────────
    # Linear probe trained on BraTS 2021; Dice = 0.836 pixel-level.
    sam3_linear_probe_checkpoint: str | None = _DEFAULT_SAM3_PROBE
    # BPE vocabulary file required by SAM3's text encoder.
    # Path: sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz (inside the sam3 repo)
    sam3_bpe_path: str | None = _DEFAULT_SAM3_BPE_PATH

    # ── MedGemma model ID ─────────────────────────────────────────────────────
    # Requires HuggingFace login and accepted terms of use for this gated model.
    medgemma_model_id: str = "google/medgemma-1.5-4b-it"
    # Set to True on GPUs with <12 GB VRAM (4-bit NF4 via bitsandbytes).
    # Set to False on GPUs with >=12 GB VRAM (bfloat16, faster inference).
    use_4bit_quantization: bool = False

    # ── Few-shot examples ─────────────────────────────────────────────────────
    # When True, MedGemmaAgent prepends one real image + expected JSON per class
    # as prior conversation turns before the triage query image.
    use_few_shot: bool = False
    # Root directory for resolving relative paths in few_shot_examples.csv.
    few_shot_data_dir: Optional[str] = None

    # ── BiomedCLIP model ID ───────────────────────────────────────────────────
    biomedclip_model_id: str = (
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )

    # (sam3_checkpoint kept for backwards-compat but no longer used — SAM3's
    # backbone is loaded by build_sam3_image_model, not a raw checkpoint file)
    sam3_checkpoint: str | None = None

    # ── Post-hoc temperature scaling (Guo et al., 2017) ─────────────────────
    # Fitted via TemperatureScaler.fit() on a held-out validation set.
    # T > 1.0 → model was over-confident; T < 1.0 → under-confident.
    # Default 1.0 = no calibration (raw softmax).
    cnn_temperatures: dict = field(
        default_factory=lambda: {
            "binary_tumor": 1.0,
            "multiclass_tumor": 1.0,
            "ms": 1.0,
            "stroke": 1.0,
        }
    )

    # ── Device ────────────────────────────────────────────────────────────────
    # Auto-selects "cuda" on NVIDIA/Linux, "mps" on Apple Silicon when available,
    # otherwise "cpu". Override from the CLI with --device {cuda,mps,cpu}.
    device: str = field(default_factory=_default_torch_device)
    # Keep CNN and BiomedCLIP on CUDA whenever available, unless the CLI/user
    # explicitly asks for cpu or mps.
    prefer_cuda_for_vision: bool = True


@dataclass
class RoutingConfig:
    # Tasks for which SAM3 segmentation is valid.
    # The linear probe was trained on BraTS 2021 (tumor only) — MS and stroke probes
    # performed poorly and should not be used.
    sam3_eligible_tasks: tuple = ("binary_tumor", "multiclass_tumor")

    # Force SAM3 segmentation on every non-normal case, regardless of confidence.
    # Useful when MedGemma is overconfident and never falls below sam3_threshold.
    always_run_sam3: bool = False
    # Force BiomedCLIP on every case, regardless of confidence or diagnosis_name.
    # Useful when MedGemma is overconfident and never falls below biomedclip_rerank_threshold.
    always_run_biomedclip: bool = False
    # Confidence below this → route to SAM3 segmentation-guided path
    sam3_threshold: float = 0.70
    # Confidence below this → flag for human review
    human_review_threshold: float = 0.45
    # After CNN classification, re-rank with BiomedCLIP for multiclass if below this
    biomedclip_rerank_threshold: float = 0.65
    # Max JSON parse retries for MedGemma output
    max_parse_retries: int = 3
    # IoU between GradCAM++ heatmap and SAM3 mask below this → confidence penalty
    low_iou_penalty_threshold: float = 0.3
    # Lower bound on the IoU penalty factor (iou / threshold); without it an IoU of
    # 0 drives the confidence to exactly 0.
    low_iou_penalty_floor: float = 0.5


@dataclass
class PreprocessConfig:
    image_size: int = 224
    # ImageNet normalization (used for all pretrained models)
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    output_dir: str = "outputs"
    # Set True to generate Grad-CAM++ and Integrated Gradients after CNN classification.
    # Adds ~1-2s per image but produces saliency PNGs in outputs/explainability/.
    generate_explainability: bool = False
    # Set True to skip MedGemma report generation (saves ~5–9 s/image). NOT
    # accuracy-neutral: without the fused report the final class falls back to the
    # CNN prediction (then BiomedCLIP, then triage).
    skip_report: bool = False
    # Leave-one-out ablation (standard pipeline only): nodes replaced by no-ops,
    # any of triage | cnn | sam3 | biomedclip | verification. Empty = full pipeline.
    ablate: tuple = ()
    # Set True to run the EBRAINS/siibra atlas_enrichment node (standard pipeline
    # only): SAM3 mask centroid → MNI152 → Julich-Brain region, shown to MedGemma's
    # report and written to FHIR. Needs `siibra` and network access on first use;
    # off for the paper/eval runs.
    enable_atlas: bool = False

    # ── Pipeline variant (recorded in every eval row's run_config) ───────────
    pipeline_mode: str = "standard"  # standard | debate | forest
    # Stop after triage / forest_triage; final class comes from the triage.
    triage_only: bool = False
    # System C. forest_roles=None → FOREST_ROLES order, cycled to forest_n_agents.
    forest_n_agents: int = 3
    forest_roles: Optional[tuple] = None
    forest_temperature: float = 0.0  # 0.0 = greedy (published runs)
    forest_top_p: float = 1.0
    forest_seed: int = 0  # agent i samples with seed + i
    forest_vote: str = "majority"  # majority | confidence
    # System B
    debate_rounds: int = 1
    debate_advocates: tuple = ("cnn", "clip", "sam")


# Module-level default (import and mutate as needed)
DEFAULT_CONFIG = PipelineConfig()
