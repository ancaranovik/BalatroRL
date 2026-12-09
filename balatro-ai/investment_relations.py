"""Player-visible item-to-resource relations; no recommendations or new reward."""
from __future__ import annotations

import torch
from torch import nn
from jackdaw.engine.data import load

from observation_encoder import CENTERS, HANDS, HAND_LEVEL_SCHEMA, ITEM_SCHEMA, SCHEMAS, log_scaled


INVESTMENT_GROUPS = ("jokers", "consumables", "shop_jokers", "shop_vouchers", "shop_boosters", "pack")
SOURCE_GROUPS = tuple(SCHEMAS)


class InvestmentRelations(nn.Module):
    """Each visible item can query all visible resource areas, with a factual
    Planet->poker-hand link. Both learned residual outputs start at zero.

    Keys are the existing state embeddings, not private engine objects. Deck
    tokens describe the visible multiset, never the future draw order.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.area_embedding = nn.Embedding(len(SOURCE_GROUPS), dim)
        nn.init.normal_(self.area_embedding.weight, std=.02)
        self.attention = nn.MultiheadAttention(dim, 4, dropout=0., batch_first=True)
        self.planet_projection = nn.Sequential(nn.Linear(HAND_LEVEL_SCHEMA.width + 2, 32),
                                               nn.Tanh(), nn.Linear(32, dim))
        for projection in (self.attention.out_proj, self.planet_projection[-1]):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

        # Static rules the player can read from Planet descriptions. Only
        # identities present in the encoded observation can select these rows.
        planets = [(k, c['config']['hand_type']) for k, c in CENTERS.items()
                   if c.get('set') == 'Planet']
        hand_rules = load('hands')
        mapping = torch.zeros(len(planets), len(HANDS))
        gains = torch.zeros(len(planets), 2)
        for i, (_, kind) in enumerate(planets):
            mapping[i, HANDS.index(kind)] = 1.
            gains[i] = torch.tensor([log_scaled(hand_rules[kind]['l_chips'], 100),
                                     log_scaled(hand_rules[kind]['l_mult'], 10)])
        # Derived from the versioned public rules; no checkpoint duplication.
        self.register_buffer('planet_indices', torch.tensor([ITEM_SCHEMA.index[f'identity={k}'] for k, _ in planets]), persistent=False)
        self.register_buffer('hand_indices', torch.tensor([HAND_LEVEL_SCHEMA.index[f'hand_type={kind}'] for kind in HANDS]), persistent=False)
        self.register_buffer('planet_to_hand', mapping, persistent=False)
        self.register_buffer('planet_gains', gains, persistent=False)

    def planet_features(self, items, hands, hand_mask):
        """Exact observed target hand row + public per-level chip/mult increments.

        Non-Planets, concealed identities, absent hands and padding do not
        produce a direct link. Hand rows may appear in any order.
        """
        planets = items.index_select(-1, self.planet_indices)
        target = planets @ self.planet_to_hand
        hand_types = hands.index_select(-1, self.hand_indices)
        match = (target @ hand_types.transpose(-1, -2)) * hand_mask.unsqueeze(1)
        present = match.sum(-1, keepdim=True) > 0
        rows = match @ hands
        gains = planets @ self.planet_gains
        return torch.cat((rows, gains), dim=-1) * present, present

    def forward(self, global_vector, vectors, batch):
        typed = {group: x + self.area_embedding.weight[SOURCE_GROUPS.index(group)]
                 for group, x in vectors.items()}
        global_token = global_vector.unsqueeze(1) + self.area_embedding.weight[SOURCE_GROUPS.index('global')]
        keys = torch.cat([global_token, *[typed[g] for g in SOURCE_GROUPS if g != 'global']], dim=1)
        masks = torch.cat([torch.ones_like(global_token[:, :, 0], dtype=torch.bool),
                           *[batch.masks[g] for g in SOURCE_GROUPS if g != 'global']], dim=1)
        query = torch.cat([typed[g] for g in INVESTMENT_GROUPS], dim=1)
        item_rows = torch.cat([batch.entities[g] for g in INVESTMENT_GROUPS], dim=1)
        valid = torch.cat([batch.masks[g] for g in INVESTMENT_GROUPS], dim=1).unsqueeze(-1)
        planet, linked = self.planet_features(item_rows, batch.entities['hands'], batch.masks['hands'])
        direct = self.planet_projection(planet).masked_fill(~linked, 0.)
        delta, _ = self.attention(query + direct, keys, keys, key_padding_mask=~masks, need_weights=False)
        residual = (direct + delta).masked_fill(~valid, 0.)
        sizes = [vectors[g].shape[1] for g in INVESTMENT_GROUPS]
        return {**vectors, **{g: vectors[g] + r for g, r in zip(INVESTMENT_GROUPS, residual.split(sizes, dim=1), strict=True)}}
