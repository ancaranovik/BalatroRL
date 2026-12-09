"""Partial public rule tokens for every Joker in Jackdaw 0.3.1.

Source: joker/batch_a..e.rs, joker/mod.rs, cards.rs, card.rs, round.rs,
flow.rs, scoring.rs, hand_eval.rs and pools.rs. Constants use public catalog
paths where available. Conditions are descriptions, not executable predicates.
No strength estimates, recommended actions or hidden state.
"""
import hashlib
import json
import math

import torch
from torch import nn

from joker_rules import RULES as V1, r, magnitude, JokerRuleRelations
from observation_encoder import CENTERS, ITEM_SCHEMA


RULES = {**V1,
    # Scoring and round/hand conditions (batch_a, batch_b, shared dispatch).
    'j_stencil': (r('run_update','stored_xmult','set','empty_joker_slots_plus_stencils'),r('score_main','score_mult','multiply','stored')),
    'j_banner': (r('score_main','score_chips','add','per_discard_left','extra'),),
    'j_mystic_summit': (r('score_main','score_mult','add','no_discards_left','extra.mult'),),
    'j_misprint': (r('score_main','score_mult','random_add','uniform_integer_range'),r('score_main','random_min','parameter',magnitude='extra.min'),r('score_main','random_max','parameter',magnitude='extra.max')),
    'j_steel_joker': (r('score_main','score_mult','multiply_one_plus','per_steel_card_in_deck','extra'),),
    'j_card_sharp': (r('score_main','score_mult','multiply','hand_already_played_this_round','extra.Xmult'),),
    'j_blue_joker': (r('score_main','score_chips','add','per_card_remaining_draw_pile','extra'),),
    'j_erosion': (r('score_main','score_mult','add','per_card_below_initial_deck_size','extra'),),
    'j_stone': (r('score_main','score_chips','add','per_stone_card_in_deck','extra'),),
    'j_acrobat': (r('score_main','score_mult','multiply','last_hand_of_round','extra'),),
    'j_swashbuckler': (r('run_update','stored_mult','set','sum_other_joker_sell_values'),r('score_main','score_mult','add','stored')),
    'j_flower_pot': (r('score_main','score_mult','multiply','scoring_hand_all_four_suits','extra'),),
    'j_seeing_double': (r('score_main','score_mult','multiply','scoring_club_and_other_suit','extra'),),
    'j_drivers_license': (r('score_main','score_mult','multiply','at_least_enhanced_card_threshold','extra'),r('score_main','enhanced_card_threshold','parameter',magnitude=16.)),
    'j_blackboard': (r('score_main','score_mult','multiply','all_held_cards_black_suits','extra'),),
    'j_superposition': (r('score_main','tarot','create','contains_straight_scoring_ace_with_room',1.),),
    'j_seance': (r('score_main','spectral','create','contains_straight_flush_with_room',1.),),
    'j_vagabond': (r('score_main','tarot','create','money_at_most_limit_with_room',1.),r('score_main','money_limit','parameter',magnitude='extra')),
    'j_space': (r('before_hand','hand_level','random_add','scored_hand',1.),r('before_hand','probability_denominator','parameter',magnitude='extra')),
    'j_midas_mask': (r('before_hand','card_enhancement','set_gold','per_scoring_face'),),
    'j_loyalty_card': (r('score_main','score_mult','multiply','periodic_hand_since_acquisition','extra.Xmult'),r('score_main','hand_period_minus_one','parameter',magnitude='extra.every')),
    # Individual scoring, retriggers and held cards (batch_c).
    'j_mime': (r('held_card','retrigger','add','held_card_with_effect','extra'),r('round_end','retrigger','add','held_card_with_effect','extra')),
    'j_8_ball': (r('scored_card','tarot','random_create','rank_eight_with_room',1.),r('scored_card','probability_denominator','parameter','rank_eight','extra')),
    'j_dusk': (r('scored_card','retrigger','add','last_hand_of_round','extra'),),
    'j_raised_fist': (r('held_card','score_mult','add','per_nominal_chips_of_lowest_rank_held_card',2.),),
    'j_fibonacci': (r('scored_card','score_mult','add','rank_ace_2_3_5_8','extra'),),
    'j_scary_face': (r('scored_card','score_chips','add','face_card','extra'),),
    'j_even_steven': (r('scored_card','score_mult','add','rank_2_4_6_8_10','extra'),),
    'j_odd_todd': (r('scored_card','score_chips','add','rank_ace_3_5_7_9','extra'),),
    'j_scholar': (r('scored_card','score_chips','add','rank_ace','extra.chips'),r('scored_card','score_mult','add','rank_ace','extra.mult')),
    'j_business': (r('scored_card','money','random_add','face_card',2.),r('scored_card','probability_denominator','parameter','face_card','extra')),
    'j_baron': (r('held_card','score_mult','multiply','rank_king','extra'),),
    'j_reserved_parking': (r('held_card','money','random_add','face_card','extra.dollars'),r('held_card','probability_denominator','parameter','face_card','extra.odds')),
    'j_ancient': (r('scored_card','score_mult','multiply','round_target_suit','extra'),),
    'j_walkie_talkie': (r('scored_card','score_chips','add','rank_10_or_4','extra.chips'),r('scored_card','score_mult','add','rank_10_or_4','extra.mult')),
    'j_selzer': (r('scored_card','retrigger','add',magnitude=1.),r('after_hand','stored_hands','subtract',magnitude=1.),r('after_hand','joker','remove','last_remaining_hand')),
    'j_smiley': (r('scored_card','score_mult','add','face_card','extra'),),
    'j_ticket': (r('scored_card','money','add','gold_card','extra'),),
    'j_sock_and_buskin': (r('scored_card','retrigger','add','face_card','extra'),),
    'j_hanging_chad': (r('scored_card','retrigger','add','first_scoring_card','extra'),),
    'j_rough_gem': (r('scored_card','money','add','suit_diamonds','extra'),),
    'j_bloodstone': (r('scored_card','score_mult','random_multiply','suit_hearts','extra.Xmult'),r('scored_card','probability_denominator','parameter','suit_hearts','extra.odds')),
    'j_arrowhead': (r('scored_card','score_chips','add','suit_spades','extra'),),
    'j_onyx_agate': (r('scored_card','score_mult','add','suit_clubs','extra'),),
    'j_idol': (r('scored_card','score_mult','multiply','round_target_rank_and_suit','extra'),),
    'j_shoot_the_moon': (r('held_card','score_mult','add','rank_queen','extra'),),
    'j_triboulet': (r('scored_card','score_mult','multiply','rank_king_or_queen','extra'),),
    'j_baseball': (r('joker_scored','score_mult','multiply','per_uncommon_joker','extra'),),
    'j_hack': (r('scored_card','retrigger','add','rank_2_3_4_5','extra'),),
    # Blind selection, discard, destruction, creation, economy (batch_d/e).
    'j_ceremonial': (r('select_blind','other_joker','destroy','right_neighbor_eligible'),r('select_blind','stored_mult','add','per_dollar_destroyed_joker_sell_value',2.),r('score_main','score_mult','add','stored')),
    'j_marble': (r('select_blind','playing_card','create','stone_card',1.),),
    'j_egg': (r('round_end','joker_sell_value','add','self','extra'),),
    'j_burglar': (r('select_blind','hands_left','add',magnitude='extra'),r('select_blind','discards_left','reset',magnitude=0.)),
    'j_dna': (r('before_hand','playing_card','copy','first_hand_single_card',1.),),
    'j_sixth_sense': (r('destroying_scored_card','playing_card','destroy','first_hand_single_six'),r('destroying_scored_card','spectral','create','first_hand_single_six_with_room',1.)),
    'j_faceless': (r('discard','money','add','at_least_face_card_threshold','extra.dollars'),r('discard','face_card_threshold','parameter',magnitude='extra.faces')),
    'j_todo_list': (r('before_hand','money','add','round_target_hand','extra.dollars'),r('round_end','target_hand','random_set','different_visible_hand')),
    'j_riff_raff': (r('select_blind','joker','create','common_up_to_free_slots','extra'),),
    'j_gift': (r('round_end','joker_sell_value','add','per_owned_joker','extra'),r('round_end','consumable_sell_value','add','per_owned_consumable','extra')),
    'j_turtle_bean': (r('own_joker','hand_size','add','stored'),r('round_end','hand_size','subtract',magnitude='extra.h_mod'),r('round_end','joker','remove','would_reach_zero_hand_size_bonus')),
    'j_mail': (r('discard','money','add','per_round_target_rank_card','extra'),),
    'j_trading': (r('discard','playing_card','destroy','first_discard_single_card'),r('discard','money','add','first_discard_single_card','extra')),
    'j_mr_bones': (r('round_loss','loss','prevent','at_least_fraction_blind_target',.25),r('round_loss','joker','remove','saved_loss')),
    'j_certificate': (r('first_hand_drawn','playing_card','random_create','random_seal',1.),),
    'j_hit_the_road': (r('discard','stored_xmult','add','per_discarded_jack','extra'),r('round_end','stored_xmult','reset',magnitude=1.),r('score_main','score_mult','multiply','stored')),
    'j_cartomancer': (r('select_blind','tarot','create','with_consumable_room',1.),),
    'j_burnt': (r('discard','hand_level','add','first_discard_not_hook',1.),),
    'j_caino': (r('card_destroyed','stored_xmult','add','per_destroyed_face','extra'),r('score_main','score_mult','multiply','stored')),
    'j_yorick': (r('discard','stored_xmult','add','every_discarded_card_group','extra.xmult'),r('discard','discard_group_size','parameter',magnitude='extra.discards'),r('score_main','score_mult','multiply','stored')),
    'j_chicot': (r('select_blind','boss_ability','disable','boss'),r('own_joker','boss_ability','disable','active_boss')),
    'j_matador': (r('score_or_debuffed_hand','money','add','boss_ability_triggered_this_hand','extra'),),
    'j_luchador': (r('sell_self','boss_ability','disable','active_boss'),),
    'j_hallucination': (r('open_pack','tarot','random_create','with_consumable_room',1.),r('open_pack','probability_denominator','parameter',magnitude='extra')),
    'j_diet_cola': (r('sell_self','tag','create_double'),),
    'j_perkeo': (r('leave_shop','consumable','copy_negative','random_owned_consumable',1.),),
    'j_invisible': (r('round_end','stored_rounds','add',magnitude=1.),r('sell_self','other_joker','copy','after_round_threshold_with_room'),r('sell_self','round_threshold','parameter',magnitude='extra')),
    # Passive and cashout mechanics (cards.rs/round.rs/hand_eval.rs/pools.rs).
    'j_juggler': (r('own_joker','hand_size','add',magnitude='h_size'),),
    'j_drunkard': (r('own_joker','discards_per_round','add',magnitude='d_size'),),
    'j_merry_andy': (r('own_joker','discards_per_round','add',magnitude='d_size'),r('own_joker','hand_size','add',magnitude='h_size')),
    'j_troubadour': (r('own_joker','hand_size','add',magnitude='extra.h_size'),r('own_joker','hands_per_round','add',magnitude='extra.h_plays')),
    'j_credit_card': (r('own_joker','money_floor','subtract',magnitude='extra'),),
    'j_chaos': (r('own_joker','free_rerolls','add',magnitude=1.),r('new_shop','free_rerolls','add',magnitude=1.)),
    'j_oops': (r('own_joker','normal_probability_numerator','multiply',magnitude=2.),),
    'j_to_the_moon': (r('own_joker','interest_per_money_group','add',magnitude='extra'),),
    'j_astronomer': (r('own_joker','shop_cost','set','planet_or_celestial_pack',0.),),
    'j_golden': (r('cashout','money','add',magnitude='extra'),),
    'j_cloud_9': (r('cashout','money','add','per_rank_nine_in_deck','extra'),),
    'j_satellite': (r('cashout','money','add','per_distinct_planet_used_run','extra'),),
    'j_delayed_grat': (r('cashout','money','add','per_discard_left_if_none_used','extra'),),
    'j_four_fingers': (r('own_joker','straight_min_cards','set',magnitude=4.),r('own_joker','flush_min_cards','set',magnitude=4.)),
    'j_shortcut': (r('own_joker','straight_rank_gap','allow',magnitude=1.),),
    'j_smeared': (r('own_joker','suit_matching','merge','same_color'),),
    'j_pareidolia': (r('own_joker','face_matching','all_ranks'),),
    'j_splash': (r('own_joker','scoring_cards','all_played'),),
    'j_ring_master': (r('own_joker','item_pool','allow_duplicates','joker_tarot_planet_spectral'),),
}

# Identical dispatch rules for the printed poker-hand families.
for key in ('j_jolly','j_zany','j_mad','j_crazy','j_droll','j_sly','j_wily','j_clever','j_devious','j_crafty','j_duo','j_trio','j_family','j_order','j_tribe'):
    config=CENTERS[key]['config'];field=next(f for f in ('t_mult','t_chips','Xmult') if f in config)
    hand='contains_'+config['type'].lower().replace(' ','_')
    RULES[key]=(r('score_main','score_chips' if field=='t_chips' else 'score_mult','multiply' if field=='Xmult' else 'add',hand,field),)
for key in ('j_greedy_joker','j_lusty_joker','j_wrathful_joker','j_gluttenous_joker'):
    RULES[key]=(r('scored_card','score_mult','add','suit_'+CENTERS[key]['config']['extra']['suit'].lower(),'extra.s_mult'),)

KEYS=tuple(sorted(k for k,c in CENTERS.items() if c.get('set')=='Joker'))
assert set(RULES)==set(KEYS), (set(KEYS)-set(RULES),set(RULES)-set(KEYS))
FIELDS=('event','resource','op','condition')
AXES=tuple(tuple(sorted({getattr(f,k) for facts in RULES.values() for f in facts})) for k in FIELDS)
WIDTH=max(len(KEYS),sum(map(len,AXES))+2)
MAX_FACTS=max(map(len,RULES.values()))


def vector(key,fact):
    out=[float(getattr(fact,field)==cat) for field,cats in zip(FIELDS,AXES,strict=True) for cat in cats]
    v=magnitude(key,fact)
    out.extend((float(v is not None), math.copysign(math.log1p(abs(v)),v) if v is not None else 0.))
    return out+[0.]*(WIDTH-len(out))


def build_table(mode):
    if mode not in ('v2-facts','v2-identity'):raise ValueError(mode)
    table=torch.zeros(len(KEYS),MAX_FACTS,WIDTH);mask=torch.zeros(len(KEYS),MAX_FACTS,dtype=torch.bool)
    for i,key in enumerate(KEYS):
        if mode=='v2-facts':
            for j,fact in enumerate(RULES[key]):table[i,j]=torch.tensor(vector(key,fact));mask[i,j]=True
        else:
            # No semantic relationships, constants, or per-Joker rule counts.
            # Same encoder width, hidden size, projection and zero init.
            table[i,0,i]=1.;mask[i,0]=True
    return table,mask


def fingerprint(mode):
    t,m=build_table(mode)
    return hashlib.sha256(json.dumps((mode,KEYS,AXES,WIDTH,MAX_FACTS),sort_keys=True).encode()+t.numpy().tobytes()+m.numpy().tobytes()).hexdigest()


class JokerRuleRelationsV2(JokerRuleRelations):
    def __init__(self,dim,mode):
        nn.Module.__init__(self)
        table,mask=build_table(mode)
        self.register_buffer('identity_indices',torch.tensor([ITEM_SCHEMA.index['identity='+k] for k in KEYS]),persistent=False)
        self.register_buffer('fact_table',table,persistent=False)
        self.register_buffer('fact_mask',mask,persistent=False)
        self.token_encoder=nn.Sequential(nn.Linear(WIDTH,32),nn.Tanh())
        self.projection=nn.Linear(32,dim)
        nn.init.zeros_(self.projection.weight);nn.init.zeros_(self.projection.bias)
