from math import ceil

import torch
from torch import nn
from torch.nn import functional as F


class GatedAttentionPool(nn.Module):
    def __init__(self, features, attention_dim=64):
        super().__init__()
        self.value = nn.Linear(features, attention_dim)
        self.gate = nn.Linear(features, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def attention_weights(self, instances):
        gated = self.value(instances).tanh() * self.gate(instances).sigmoid()
        return self.score(gated).softmax(dim=1)

    def forward(self, instances):
        return (instances * self.attention_weights(instances)).sum(dim=1)


class ClamHead(nn.Module):
    def __init__(
        self, features, classes, bias=True, k=1, attention_dim=64, bag_loss_weight=0.7
    ):
        super().__init__()
        self.k = k
        self.bag_loss_weight = bag_loss_weight
        self.attention = GatedAttentionPool(features, attention_dim)
        self.classifier = nn.Linear(features, classes, bias=bias)
        self.instance_classifiers = nn.Linear(features, classes * 2)

    def forward(self, instances, labels=None):
        weights = self.attention.attention_weights(instances)
        logits = self.classifier((weights * instances).sum(dim=1))
        if labels is None:
            return logits

        if instances.size(1) < 2 * self.k:
            raise ValueError(
                "CLAM needs at least twice as many tiles as selected per tail."
            )
        order = weights.argsort(dim=1, descending=True, stable=True)
        selected = torch.cat((order[:, : self.k], order[:, -self.k :]), dim=1)
        features = instances.gather(1, selected.expand(-1, -1, instances.size(-1)))
        instance_logits = self.instance_classifiers(features).unflatten(-1, (-1, 2))
        class_indices = labels[:, None, None, None].expand(-1, 2 * self.k, 1, 2)
        active_logits = instance_logits.gather(2, class_indices).squeeze(2)
        targets = torch.zeros_like(selected.squeeze(-1))
        targets[:, : self.k] = 1
        return logits, F.cross_entropy(active_logits.flatten(0, 1), targets.flatten())


class ChowderHead(nn.Module):
    def __init__(self, features, classes, dropout, bias=True, k=1, hidden=(200, 100)):
        super().__init__()
        self.k = k
        self.tile_score = nn.Linear(features, 1, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(2 * k, hidden[0]),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], classes, bias=bias),
        )

    def evidence(self, instances):
        if instances.size(1) < 2 * self.k:
            raise ValueError(
                "CHOWDER needs at least twice as many tiles as selected per tail."
            )
        scores = self.tile_score(instances).squeeze(-1)
        ranked = scores.sort(dim=1, descending=True).values
        return torch.cat((ranked[:, : self.k], ranked[:, -self.k :].flip((1,))), dim=1)

    def forward(self, instances):
        return self.classifier(self.evidence(instances))


class AbmilxHead(nn.Module):
    def __init__(self, features, classes, bias=True, heads=8):
        super().__init__()
        self.features = features
        self.heads = heads
        self.head_dim = ceil(features / heads)
        self.local_score = nn.Sequential(
            nn.Linear(self.head_dim, self.head_dim, bias=False),
            nn.GELU(),
            nn.Linear(self.head_dim, 1, bias=False),
        )
        self.query_key = nn.Linear(self.head_dim, 2 * self.head_dim, bias=False)
        self.alpha = nn.Parameter(torch.ones(()))
        self.classifier = nn.Linear(features, classes, bias=bias)

    def head_weights(self, head_features):
        local = self.local_score(head_features)
        query, key = self.query_key(head_features).chunk(2, dim=-1)
        similarity = (query @ key.transpose(-1, -2)) * self.head_dim**-0.5
        propagated = similarity.softmax(dim=-1) @ local
        return (local + self.alpha * propagated).softmax(dim=-2)

    def forward(self, instances):
        padded = F.pad(instances, (0, self.heads * self.head_dim - self.features))
        head_features = padded.unflatten(-1, (self.heads, self.head_dim)).transpose(
            1, 2
        )
        pooled = (self.head_weights(head_features) * head_features).sum(dim=-2)
        return self.classifier(pooled.flatten(1)[:, : self.features])
