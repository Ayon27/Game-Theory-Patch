"""
Defense Aggregation & Ensembling Strategies
===========================================
Implements continuous confidence aggregation (Softmax probability averaging),
discrete hard voting (Majority voting), and spatial patch score averaging.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


def aggregate_logits_softmax(logits_list: List[torch.Tensor]) -> torch.Tensor:
    """
    Continuous confidence aggregation: computes softmax probabilities
    for each expert and averages them. Returns ensemble log-probabilities.
    """
    probs = [F.softmax(logits, dim=-1) for logits in logits_list]
    avg_probs = torch.stack(probs, dim=0).mean(dim=0)
    return torch.log(avg_probs + 1e-12)


def aggregate_logits_voting(logits_list: List[torch.Tensor], num_classes: int = 2) -> torch.Tensor:
    """
    Discrete majority voting across experts.
    """
    preds = [logits.argmax(dim=-1) for logits in logits_list]
    stacked = torch.stack(preds, dim=0)  # [n_experts, batch_size]
    # Count votes per class
    bs = logits_list[0].size(0)
    device = logits_list[0].device
    votes = torch.zeros((bs, num_classes), device=device)
    for c in range(num_classes):
        votes[:, c] = (stacked == c).sum(dim=0).float()
    return votes


def aggregate_patch_scores(scores_list: List[torch.Tensor]) -> torch.Tensor:
    """
    Averages spatial patch anomaly scores across experts.
    """
    return torch.stack(scores_list, dim=0).mean(dim=0)


class EnsembleExpert(nn.Module):
    """
    A composite defense expert formed by an ensemble of individual models.
    Supports both image-level classification and patch-level anomaly aggregation.
    """
    def __init__(self,
                 experts: List[nn.Module],
                 name: str = "Ensemble",
                 aggregation: str = "softmax_avg",
                 mode: str = "both"):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.model_name = name
        self.aggregation = aggregation
        self.mode = mode
        self.patches_per_side = getattr(experts[0], "patches_per_side", 16)

    def set_mode(self, mode: str):
        self.mode = mode
        for exp in self.experts:
            if hasattr(exp, "set_mode"):
                exp.set_mode(mode)

    def forward(self, x: torch.Tensor):
        outputs = [exp(x) for exp in self.experts]

        if self.mode == "image":
            logits_list = [o if not isinstance(o, tuple) else o[0] for o in outputs]
            if self.aggregation == "majority_vote":
                return aggregate_logits_voting(logits_list)
            return aggregate_logits_softmax(logits_list)

        elif self.mode == "patch":
            scores_list = [o if not isinstance(o, tuple) else o[1] for o in outputs]
            return aggregate_patch_scores(scores_list)

        else:  # 'both'
            logits_list = [o[0] if isinstance(o, tuple) else o for o in outputs]
            scores_list = [o[1] if isinstance(o, tuple) else o for o in outputs]

            if self.aggregation == "majority_vote":
                agg_logits = aggregate_logits_voting(logits_list)
            else:
                agg_logits = aggregate_logits_softmax(logits_list)

            agg_scores = aggregate_patch_scores(scores_list)
            return agg_logits, agg_scores
