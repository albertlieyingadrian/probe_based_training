from .model import setup_model
from .probing import (
    collect_activations,
    collect_all_activations,
)
from .data import (
    evaluate_toxicity,
    save_data,
    load_data,
    other_load_data,
    prep_dpo_dataset,
    tok_fn
)

from .dataset_loader import (
    DatasetConfig,
    DatasetLoader,
    format_into_prompt_fun
)

from .dpo_training import (
    set_config
)

from .sft_training import (
    ProbeAwareTrainer
)

from .calculate_perplexity import (
    calculate_perplexity
)

from .probe_implementation import (
    SingleProbe,
    CombinedProbe
)

from .probe_interfaces import (
    IProbeCalibrator,
    IProbeInference,
    IDifferentiableProbe,
    IProbeEvaluator,
    IProbe,
    ISingleProbeTrainer,
    ICombinedProbeTrainer,
    ISingleProbe,
    ICombinedProbe
)

from .scorer import (
    IScorer,
    DetoxifyScorer,
    RobertaToxicityScorer,
    TruthfulnessScorer,
    InfoScorer
)

__version__ = "0.1.0" 