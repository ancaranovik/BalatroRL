"""Versioned, partial public Joker mechanics facts, never item rankings.

Facts follow Jackdaw 0.3.1 joker batch_a..e.rs and shared dispatch. Numeric
constants are read from the installed public catalog; unsupported mechanics
are omitted, not encoded as a zero-strength Joker. No simulator/RNG access.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import torch
from torch import nn
from observation_encoder import CENTERS, ITEM_SCHEMA


RULE_VERSION = 'public-joker-facts-v1'


@dataclass(frozen=True)
class Rule:
    event: str
    resource: str
    op: str
    condition: str = 'always'
    magnitude: str | float | None = None  # catalog path or documented rule constant


def r(event,resource,op,condition='always',magnitude=None):
    return Rule(event,resource,op,condition,magnitude)


# Each entry is a subset of verified facts; no claim of exhaustive rules.
# A stored value at scoring time is distinct from an increment to the value.
RULES = {
    'j_joker': (r('score_main','score_mult','add',magnitude='mult'),),
    'j_green_joker': (r('before_hand','stored_mult','add',magnitude='extra.hand_add'),r('discard','stored_mult','subtract_floor0',magnitude='extra.discard_sub'),r('score_main','score_mult','add','stored')),
    'j_hologram': (r('card_added','stored_xmult','add','per_added_playing_card','extra'),r('score_main','score_mult','multiply','stored')),
    'j_constellation': (r('consumable_used','stored_xmult','add','planet','extra'),r('score_main','score_mult','multiply','stored')),
    'j_blueprint': (r('joker_dispatch','joker_ability','copy','right_neighbor_compatible'),),
    'j_brainstorm': (r('joker_dispatch','joker_ability','copy','leftmost_compatible'),),
    'j_ride_the_bus': (r('before_hand','stored_mult','add','no_scoring_face','extra'),r('before_hand','stored_mult','reset','scoring_face',0.),r('score_main','score_mult','add','stored')),
    'j_trousers': (r('before_hand','stored_mult','add','contains_two_pair_or_full_house','extra'),r('score_main','score_mult','add','stored')),
    'j_supernova': (r('score_main','score_mult','add','times_scored_hand_played_including_current',1.),),
    'j_square': (r('before_hand','stored_chips','add','exactly_four_played','extra.chip_mod'),r('score_main','score_chips','add','stored')),
    'j_runner': (r('before_hand','stored_chips','add','contains_straight','extra.chip_mod'),r('score_main','score_chips','add','stored')),
    'j_castle': (r('discard','stored_chips','add','per_round_target_suit_card','extra.chip_mod'),r('score_main','score_chips','add','stored')),
    'j_wee': (r('scored_card','stored_chips','add','rank_two','extra.chip_mod'),r('score_main','score_chips','add','stored')),
    'j_bull': (r('score_main','score_chips','add','per_dollar_held','extra'),),
    'j_bootstraps': (r('score_main','score_mult','add','per_money_group','extra.mult'),r('score_main','money_group_size','parameter',magnitude='extra.dollars')),
    'j_flash': (r('reroll','stored_mult','add',magnitude='extra'),r('score_main','score_mult','add','stored')),
    'j_red_card': (r('skip_pack','stored_mult','add',magnitude='extra'),r('score_main','score_mult','add','stored')),
    'j_campfire': (r('sell_other_card','stored_xmult','add',magnitude='extra'),r('boss_end','stored_xmult','reset',magnitude=1.),r('score_main','score_mult','multiply','stored')),
    'j_throwback': (r('run_update','stored_xmult','set_one_plus','per_blind_skipped_run','extra'),r('score_main','score_mult','multiply','stored')),
    'j_vampire': (r('before_hand','stored_xmult','add','per_enhanced_scoring_nondebuffed_card','extra'),r('before_hand','card_enhancement','remove','per_enhanced_scoring_nondebuffed_card'),r('score_main','score_mult','multiply','stored')),
    'j_photograph': (r('scored_card','score_mult','multiply','first_scoring_face','extra'),),
    'j_half': (r('score_main','score_mult','add','at_most_hand_limit','extra.mult'),r('score_main','hand_limit','parameter',magnitude='extra.size')),
    'j_abstract': (r('score_main','score_mult','add','per_owned_joker','extra'),),
    'j_stuntman': (r('score_main','score_chips','add',magnitude='extra.chip_mod'),r('own_joker','hand_size','subtract',magnitude='extra.h_size')),
    'j_fortune_teller': (r('score_main','score_mult','add','per_tarot_used',1.),),
    'j_popcorn': (r('round_end','stored_mult','subtract',magnitude='extra'),r('round_end','joker','remove','would_reach_zero_mult'),r('score_main','score_mult','add','stored')),
    'j_ice_cream': (r('after_hand','stored_chips','subtract',magnitude='extra.chip_mod'),r('after_hand','joker','remove','would_reach_zero_chips'),r('score_main','score_chips','add','stored')),
    'j_ramen': (r('discard','stored_xmult','subtract','per_discarded_card','extra'),r('discard','joker','remove','would_reach_one_xmult'),r('score_main','score_mult','multiply','stored')),
    'j_madness': (r('select_blind','stored_xmult','add','nonboss','extra'),r('select_blind','other_joker','destroy','nonboss_random_eligible'),r('score_main','score_mult','multiply','stored')),
    'j_lucky_cat': (r('lucky_trigger','stored_xmult','add',magnitude='extra'),r('score_main','score_mult','multiply','stored')),
    'j_glass': (r('card_destroyed','stored_xmult','add','per_shattered_glass','extra'),r('score_main','score_mult','multiply','stored')),
    'j_cavendish': (r('score_main','score_mult','multiply',magnitude='extra.Xmult'),r('round_end','joker','random_remove','probability_denominator','extra.odds')),
    'j_gros_michel': (r('score_main','score_mult','add',magnitude='extra.mult'),r('round_end','joker','random_remove','probability_denominator','extra.odds')),
    'j_obelisk': (r('before_hand','stored_xmult','add','another_visible_hand_played_at_least_as_often','extra'),r('before_hand','stored_xmult','reset','unique_most_played_visible_hand',1.),r('score_main','score_mult','multiply','stored')),
    'j_hiker': (r('scored_card','permanent_card_chips','add',magnitude='extra'),),
    'j_rocket': (r('cashout','money','add','stored'),r('boss_end','stored_money','add',magnitude='extra.increase')),
}

AXES=tuple(tuple(sorted({getattr(f,k) for facts in RULES.values() for f in facts})) for k in ('event','resource','op','condition'))
RULE_DIM=sum(map(len,AXES))+2
MAX_FACTS=max(map(len,RULES.values()))
RULE_GROUPS=('jokers','shop_jokers','pack')


def magnitude(key,fact):
    v=fact.magnitude
    if isinstance(v,str):
        data=CENTERS[key]['config']
        for k in v.split('.'):data=data[k]
        v=data
    if v is not None and (not isinstance(v,(float,int)) or not math.isfinite(v)):
        raise ValueError(f'Invalid public rule constant {key}: {v}')
    return v


def fact_vector(key,fact):
    out=[]
    for field,cats in zip(('event','resource','op','condition'),AXES,strict=True):
        out.extend(float(getattr(fact,field)==cat) for cat in cats)
    v=magnitude(key,fact)
    out.extend((float(v is not None), math.copysign(math.log1p(abs(v)),v) if v is not None else 0.))
    return out


def facts_fingerprint():
    """Include resolved catalog constants, axis order, and token encoding."""
    data = (RULE_VERSION, AXES, {k:[fact_vector(k,f) for f in fs] for k,fs in RULES.items()})
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class JokerRuleRelations(nn.Module):
    """Encode per-rule fact tokens and add a zero-initialized residual.

    Only visible one-hot identities select static buffers. No private data,
    no gameplay simulation, no expected return or strength feature. Shared
    projection applies equally to owned/available Joker rows.
    """
    def __init__(self,dim):
        super().__init__()
        keys=[k for k,c in CENTERS.items() if c.get('set')=='Joker']
        ids=[ITEM_SCHEMA.index['identity='+k] for k in keys]
        table=torch.zeros(len(keys),MAX_FACTS,RULE_DIM);mask=torch.zeros(len(keys),MAX_FACTS,dtype=torch.bool)
        for i,k in enumerate(keys):
            for j,f in enumerate(RULES.get(k,())):table[i,j]=torch.tensor(fact_vector(k,f));mask[i,j]=True
        self.register_buffer('identity_indices',torch.tensor(ids),persistent=False)
        self.register_buffer('fact_table',table,persistent=False)
        self.register_buffer('fact_mask',mask,persistent=False)
        self.token_encoder=nn.Sequential(nn.Linear(RULE_DIM,32),nn.Tanh())
        self.projection=nn.Linear(32,dim)
        nn.init.zeros_(self.projection.weight);nn.init.zeros_(self.projection.bias)

    def facts(self,rows):
        identity=rows.index_select(-1,self.identity_indices)
        index=identity.argmax(-1);visible=identity.sum(-1)==1
        valid=self.fact_mask[index]&visible.unsqueeze(-1)
        return self.fact_table[index]*valid.unsqueeze(-1),valid

    def forward(self,vectors,batch):
        out=dict(vectors)
        for g in RULE_GROUPS:
            facts,valid=self.facts(batch.entities[g]);valid=valid&batch.masks[g].unsqueeze(-1)
            tokens=self.token_encoder(facts).masked_fill(~valid.unsqueeze(-1),0.)
            pooled=tokens.sum(-2)/valid.sum(-1,keepdim=True).clamp(min=1)
            residual=self.projection(pooled).masked_fill(~valid.any(-1,keepdim=True),0.)
            out[g]=vectors[g]+residual
        return out
