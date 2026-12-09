"""Visible-only, order-sensitive scoring estimate for PPO-B2.

This deliberately does not call Game, preview_play, or RNG. Unmodelled
interactions are flagged; the estimate is not an oracle or a lower bound.
"""
from collections import Counter
from dataclasses import dataclass
import math

from jackdaw.engine.data import load
from observation_encoder import (CARD_SCHEMA, ITEM_SCHEMA, GLOBAL_SCHEMA, HAND_LEVEL_SCHEMA,
    DECK_SCHEMA, HANDS, RANKS, SUITS, ITEMS, CENTERS, ENHANCEMENTS, EDITIONS, SEALS, BLINDS)
from visible_heuristic import category, decode_log

HAND_DATA = load("hands")
RANK_VALUE = dict(zip(RANKS, range(2, 15)))
CONDITIONAL = {k: c["config"] for k, c in CENTERS.items()
               if c.get("set") == "Joker" and isinstance(c.get("config"), dict)
               and "type" in c["config"]}
ADD_MULT = set("j_joker j_ceremonial j_flash j_popcorn j_red_card j_swashbuckler".split())
X_MULT = set("j_caino j_campfire j_constellation j_glass j_hologram j_lucky_cat j_madness j_ramen j_throwback j_hit_the_road".split())
CARD_JOKERS = set("""j_fibonacci j_even_steven j_odd_todd j_scholar j_scary_face j_smiley
j_walkie_talkie j_arrowhead j_onyx_agate j_greedy_joker j_lusty_joker j_wrathful_joker
j_gluttenous_joker j_triboulet j_photograph j_ancient j_idol j_bloodstone""".split())
RETRIGGER = set("j_hanging_chad j_hack j_sock_and_buskin j_dusk j_selzer j_mime".split())
MAIN = set("""j_gros_michel j_cavendish j_half j_banner j_mystic_summit j_abstract j_supernova
j_ride_the_bus j_green_joker j_runner j_square j_ice_cream j_blue_joker j_card_sharp
j_bull j_trousers j_acrobat j_stuntman j_bootstraps j_blackboard j_loyalty_card
j_steel_joker j_stone j_drivers_license j_stencil j_castle j_wee j_yorick j_misprint
j_fortune_teller j_flower_pot j_seeing_double j_obelisk j_erosion j_baseball""".split())
# These do not change Chips/Mult for the immediate hand (economy/setup effects).
NON_SCORE = set("""j_8_ball j_astronomer j_burglar j_burnt j_business j_cartomancer
j_certificate j_chaos j_cloud_9 j_credit_card j_delayed_grat j_diet_cola j_dna
j_drunkard j_egg j_faceless j_gift j_golden j_hallucination j_invisible j_juggler
j_luchador j_mail j_marble j_matador j_merry_andy j_mr_bones j_oops j_perkeo
j_reserved_parking j_riff_raff j_ring_master j_rocket j_rough_gem j_satellite
j_seance j_sixth_sense j_superposition j_ticket j_to_the_moon j_todo_list j_trading
j_troubadour j_turtle_bean j_vagabond""".split())
SUPPORTED = (set(CONDITIONAL) | ADD_MULT | X_MULT | CARD_JOKERS | RETRIGGER | MAIN | NON_SCORE
             | {"j_splash", "j_baron", "j_shoot_the_moon", "j_pareidolia", "j_smeared",
                "j_raised_fist", "j_chicot"})

NUM_FIELDS = {schema: {f.name:f for f in schema.fields} for schema in
              (CARD_SCHEMA, ITEM_SCHEMA, GLOBAL_SCHEMA, HAND_LEVEL_SCHEMA, DECK_SCHEMA)}


def numeric(row, schema, name):
    idx = schema.index.get(name)
    if idx is None:
        return 0.
    field = NUM_FIELDS[schema][name]
    x = decode_log(row[idx], field.scale) if field.logarithmic else float(row[idx])*field.scale
    # Float32 encoding noise must not flip integer thresholds.
    return float(round(x)) if abs(x-round(x)) < 1e-4 else x


@dataclass
class Entity:
    key: str | None
    rank: int | None
    suit: str | None
    edition: str | None
    seal: str | None
    hidden: bool
    debuff: bool
    shaking: bool
    values: dict

    def n(self, name):
        return self.values.get(name, 0.)

    def a(self, name):
        return self.n("ability."+name)

    def e(self, name="scalar"):
        return self.n("extra."+name)


def entity(row, schema):
    key = (category(row, schema, "identity", ITEMS) if schema is ITEM_SCHEMA
           else category(row, schema, "enhancement", ENHANCEMENTS))
    return Entity(key, RANK_VALUE.get(category(row,schema,"rank",RANKS)),
                  category(row,schema,"suit",SUITS), category(row,schema,"edition",EDITIONS),
                  category(row,schema,"seal",SEALS), bool(row[schema.index["face_down"]]),
                  bool(row[schema.index["debuff"]]), bool(row[schema.index["shaking"]]),
                  {f.name:numeric(row,schema,f.name) for f in schema.fields
                   if f.name.startswith(("ability.","extra.")) and f.categories is None})


@dataclass(frozen=True)
class Estimate:
    kind: str
    base_chips: float
    base_mult: float
    chips: float
    mult: float
    xmult: float
    uncertain: bool
    planet_count: int = 0
    planet_total: float = 0.

    @property
    def total(self):
        return float(math.floor(max(0., min(self.chips*self.mult, 1e300))))


class VisibleScorer:
    def __init__(self, observation):
        a = observation.arrays
        self.hand = [entity(r,CARD_SCHEMA) for r in a["hand"]]
        self.jokers = [entity(r,ITEM_SCHEMA) for r in a["jokers"]]
        self.consumables = [entity(r,ITEM_SCHEMA) for r in a["consumables"]]
        self.active = [j for j in self.jokers if not j.hidden and not j.debuff]
        self.keys = Counter(j.key for j in self.active)
        self.levels = {k: {f: numeric(r,HAND_LEVEL_SCHEMA,f) for f in
                        ("chips","mult","played","played_this_round")} for k,r in zip(HANDS,a["hands"])}
        g = a["global"]
        self.g = {f:numeric(g,GLOBAL_SCHEMA,f) for f in ("hands_left","discards_left","dollars",
                  "deck_size","joker_slots","skips","probabilities_normal")}
        self.g["tarots"] = sum(numeric(g,GLOBAL_SCHEMA,"used."+k) for k,c in CENTERS.items()
                                if c.get("set")=="Tarot")
        self.blind = category(g,GLOBAL_SCHEMA,"blind",BLINDS)
        self.boss = bool(g[GLOBAL_SCHEMA.index["blind_boss"]]) and not bool(g[GLOBAL_SCHEMA.index["blind_disabled"]])
        self.plasma = bool(g[GLOBAL_SCHEMA.index["back=b_plasma"]])
        self.observatory = bool(g[GLOBAL_SCHEMA.index["voucher.v_observatory"]])
        self.ancient = category(g,GLOBAL_SCHEMA,"ancient_suit",SUITS)
        self.idol_rank = RANK_VALUE.get(category(g,GLOBAL_SCHEMA,"idol_rank",RANKS))
        self.idol_suit = category(g,GLOBAL_SCHEMA,"idol_suit",SUITS)
        self.deck = Counter()
        for r in a["deck"]:
            self.deck[category(r,DECK_SCHEMA,"enhancement",ENHANCEMENTS)] += numeric(r,DECK_SCHEMA,"total_count")
        self.planets = Counter(CENTERS[p.key]["config"]["hand_type"] for p in self.consumables
                               if p.key in CENTERS and CENTERS[p.key].get("set")=="Planet")
        self.uncertain = (any(j.hidden or (not j.debuff and j.key not in SUPPORTED) for j in self.jokers)
                          or self.boss or any(c.hidden for c in self.hand)
                          or any(self.keys[k] for k in ("j_misprint","j_lucky_cat","j_bloodstone","j_erosion")))

    def suit(self,c,suit):
        if c.key=="m_stone" or c.hidden:
            return False
        if c.key=="m_wild" and not c.debuff:
            return True
        if self.keys["j_smeared"]:
            return (c.suit in ("Hearts","Diamonds") and suit in ("Hearts","Diamonds")
                    or c.suit in ("Clubs","Spades") and suit in ("Clubs","Spades"))
        return c.suit==suit

    def face(self,c):
        return c.rank is not None and c.key!="m_stone" and (c.rank in (11,12,13) or self.keys["j_pareidolia"])

    def identify(self, selected):
        groups = {}
        for i in selected:
            c = self.hand[i]
            if c.rank is not None and c.key!="m_stone":
                groups.setdefault(c.rank,[]).append(i)
        sets = sorted(groups.values(),key=lambda x:(len(x),self.hand[x[0]].rank),reverse=True)
        shape = [len(x) for x in sets]
        flush = len(selected)==5 and any(all(self.suit(self.hand[i],s) for i in selected) for s in SUITS)
        straight = len(groups)==5 and (max(groups)-min(groups)==4 or set(groups)=={14,2,3,4,5})
        n = shape[0] if shape else 0
        two = len(shape)>1 and shape[1]>=2
        contains = {k for k,yes in (("Pair",n>=2),("Two Pair",n>=2 and two),("Three of a Kind",n>=3),
                    ("Four of a Kind",n>=4),("Straight",straight),("Flush",flush)) if yes}
        if n==5 and flush: kind, scoring = "Flush Five",selected
        elif shape==[3,2] and flush: kind, scoring = "Flush House",selected
        elif n==5: kind, scoring = "Five of a Kind",selected
        elif straight and flush: kind, scoring = "Straight Flush",selected
        elif n==4: kind, scoring = "Four of a Kind",sets[0]
        elif shape==[3,2]: kind, scoring = "Full House",selected
        elif flush: kind, scoring = "Flush",selected
        elif straight: kind, scoring = "Straight",selected
        elif n==3: kind, scoring = "Three of a Kind",sets[0]
        elif n==2 and two: kind, scoring = "Two Pair",sets[0]+sets[1]
        elif n==2: kind, scoring = "Pair",sets[0]
        else:
            kind, scoring = "High Card", [groups[max(groups)][0]] if groups else []
            # Equal ranks normally constitute a Pair; unknown/Stone evaluation
            # has its own uncertainty instead of guessing unseen identity.
        scoring = set(scoring) | {i for i in selected if self.hand[i].key=="m_stone"}
        if self.keys["j_splash"]:
            scoring = set(selected)
        return kind, tuple(i for i in selected if i in scoring), contains

    def estimate(self, prefix):
        if not prefix:
            return Estimate("High Card",0,0,0,0,1,True)
        selected = tuple(sorted(prefix))
        kind, scoring, contains = self.identify(selected)
        count = self.planets[kind]
        current = self._calculate(selected,kind,scoring,contains,0)
        future = self._calculate(selected,kind,scoring,contains,count) if count else current
        return Estimate(kind,current.base_chips,current.base_mult,current.chips,current.mult,
                        current.xmult,current.uncertain,count,future.total)

    def _calculate(self, selected, kind, scoring, contains, upgrades):
        level = self.levels[kind]
        chips = base_chips = level["chips"] + upgrades*HAND_DATA[kind]["l_chips"]
        mult = base_mult = level["mult"] + upgrades*HAND_DATA[kind]["l_mult"]
        xmult = 1.
        uncertain = self.uncertain
        if self.boss and self.blind=="bl_flint":
            chips, mult = max(0,math.floor(chips/2)),max(1,math.floor(mult/2))
        held = [c for i,c in enumerate(self.hand) if i not in selected]
        raised = min((c for c in reversed(held) if c.key!="m_stone" and c.rank is not None),
                     key=lambda c:c.rank,default=None)
        def add(c=0.,m=0.,x=1.):
            nonlocal chips,mult,xmult
            chips = min(1e300,max(0.,chips+c))
            mult = min(1e300,max(1.,(mult+m)*x))
            xmult = min(1e300,xmult*x)
        def edition(c):
            if c.edition=="foil": add(c=50)
            if c.edition=="holo": add(m=10)
            if c.edition=="polychrome": add(x=1.5)
        first_face = next((i for i in scoring if self.face(self.hand[i])),None)
        for i in scoring:
            c = self.hand[i]
            if c.hidden or c.debuff:
                continue
            r = c.rank or 0
            stone = c.key=="m_stone"
            face = self.face(c)
            reps = 1+int(c.seal=="Red")
            for j in self.active:
                if j.key=="j_hanging_chad" and i==scoring[0]: reps += int(j.e())
                if j.key=="j_hack" and 2<=r<=5 and not stone: reps += int(j.e())
                if j.key=="j_sock_and_buskin" and face: reps += int(j.e())
                if j.key=="j_dusk" and self.g["hands_left"]==1: reps += int(j.e())
                if j.key=="j_selzer": reps += 1
            for _ in range(reps):
                add(c=(0 if stone else 11 if r==14 else min(r,10))+c.a("bonus")+c.a("perma_bonus"),
                    m=0 if c.key=="m_lucky" else c.a("mult"),
                    x=c.a("x_mult") or 1.)
                if c.key=="m_lucky":
                    uncertain = True
                edition(c)
                for j in self.active:
                    k = j.key
                    if k not in CARD_JOKERS:
                        continue
                    cfg = CENTERS[k]["config"]
                    if "joker" in k and isinstance(cfg.get("extra"),dict) and "suit" in cfg["extra"]:
                        if self.suit(c,cfg["extra"]["suit"]): add(m=j.e("s_mult"))
                    elif k=="j_fibonacci" and r in (14,2,3,5,8) and not stone: add(m=j.e())
                    elif k=="j_even_steven" and 2<=r<=10 and r%2==0 and not stone: add(m=j.e())
                    elif k=="j_odd_todd" and (r in (3,5,7,9,14)) and not stone: add(c=j.e())
                    elif k=="j_scholar" and r==14 and not stone: add(c=j.e("chips"),m=j.e("mult"))
                    elif k=="j_scary_face" and face: add(c=j.e())
                    elif k=="j_smiley" and face: add(m=j.e())
                    elif k=="j_walkie_talkie" and r in (4,10) and not stone: add(c=j.e("chips"),m=j.e("mult"))
                    elif k=="j_arrowhead" and self.suit(c,"Spades"): add(c=j.e())
                    elif k=="j_onyx_agate" and self.suit(c,"Clubs"): add(m=j.e())
                    elif k=="j_triboulet" and r in (12,13) and not stone: add(x=j.e())
                    elif k=="j_photograph" and i==first_face: add(x=j.e())
                    elif k=="j_ancient" and self.suit(c,self.ancient): add(x=j.e())
                    elif k=="j_idol" and r==self.idol_rank and self.suit(c,self.idol_suit): add(x=j.e())
                    elif k=="j_bloodstone" and self.suit(c,"Hearts"):
                        probability = min(1.,self.g["probabilities_normal"]/max(1.,j.e("odds")))
                        add(x=1+probability*(j.e("Xmult")-1))
        for c in held:
            if c.hidden or c.debuff:
                continue
            for _ in range(1+int(c.seal=="Red")+self.keys["j_mime"]):
                add(m=c.a("h_mult"),x=c.a("h_x_mult") or 1.)
                for j in self.active:
                    if c.key!="m_stone" and j.key=="j_baron" and c.rank==13: add(x=j.e())
                    if c.key!="m_stone" and j.key=="j_shoot_the_moon" and c.rank==12: add(m=j.e())
                    if j.key=="j_raised_fist" and c is raised: add(m=2*(11 if c.rank==14 else min(c.rank,10)))
        for j in self.active:
            k = j.key
            if j.edition!="polychrome": edition(j)
            if k in CONDITIONAL and CONDITIONAL[k]["type"] in contains:
                add(c=j.a("t_chips"),m=j.a("t_mult"),x=j.a("x_mult") or 1.)
            elif k in ADD_MULT: add(m=j.a("mult"))
            elif k in X_MULT:
                add(x=(j.a("x_mult") or 1.)+(upgrades*j.e() if k=="j_constellation" else 0))
            elif k=="j_gros_michel": add(m=j.e("mult"))
            elif k=="j_cavendish": add(x=j.e("Xmult"))
            elif k=="j_half" and len(selected)<=j.e("size"): add(m=j.e("mult"))
            elif k=="j_banner": add(c=j.e()*self.g["discards_left"])
            elif k=="j_mystic_summit" and self.g["discards_left"]==0: add(m=j.e("mult"))
            elif k=="j_abstract": add(m=j.e()*len(self.jokers))
            elif k=="j_supernova": add(m=(level["played"]+1)*j.e())
            elif k=="j_ride_the_bus":
                add(m=0 if any(self.face(self.hand[i]) and not self.hand[i].debuff for i in scoring) else j.a("mult")+j.e())
            elif k=="j_green_joker": add(m=j.a("mult")+j.e("hand_add"))
            elif k=="j_runner": add(c=j.e("chips")+(j.e("chip_mod") if "Straight" in contains else 0))
            elif k=="j_square": add(c=j.e("chips")+(j.e("chip_mod") if len(selected)==4 else 0))
            elif k in ("j_ice_cream","j_castle"): add(c=j.e("chips"))
            elif k=="j_wee": add(c=j.e("chips")+j.e("chip_mod")*sum(self.hand[i].rank==2 and not self.hand[i].debuff for i in scoring)); uncertain=True
            elif k=="j_blue_joker": add(c=j.e()*self.g["deck_size"])
            elif k=="j_card_sharp" and level["played_this_round"]>0: add(x=j.e("Xmult"))
            elif k=="j_bull": add(c=max(0,self.g["dollars"])*j.e())
            elif k=="j_trousers": add(m=j.a("mult")+(j.e() if "Two Pair" in contains else 0))
            elif k=="j_acrobat" and self.g["hands_left"]==1: add(x=j.e())
            elif k=="j_stuntman": add(c=j.e("chip_mod"))
            elif k=="j_bootstraps": add(m=max(0,math.floor(self.g["dollars"]/max(1,j.e("dollars"))))*j.e("mult"))
            elif k=="j_blackboard" and all(self.suit(c,"Clubs") or self.suit(c,"Spades") for c in held): add(x=j.e())
            elif k=="j_loyalty_card" and j.shaking: add(x=j.e("Xmult"))
            elif k=="j_steel_joker": add(x=1+j.e()*self.deck["m_steel"])
            elif k=="j_stone": add(c=j.e()*self.deck["m_stone"])
            elif k=="j_drivers_license" and sum(v for key,v in self.deck.items() if key in ENHANCEMENTS and key!="c_base")>=16: add(x=j.e())
            elif k=="j_stencil": add(x=max(1,self.g["joker_slots"]-len(self.jokers)+self.keys[k]))
            elif k=="j_yorick": add(x=j.e("xmult") or 1.)
            elif k=="j_misprint": add(m=(j.e("min")+j.e("max"))/2)
            elif k=="j_fortune_teller": add(m=j.e()*self.g["tarots"])
            elif k=="j_obelisk":
                other_max=max(v["played"] for h,v in self.levels.items() if h!=kind)
                add(x=j.a("x_mult")+j.e() if other_max>=level["played"]+1 else 1.)
            elif k=="j_erosion": add(m=max(0,52-sum(self.deck.values()))*j.e())
            elif k in ("j_flower_pot","j_seeing_double"):
                # Each Wild fills one still-missing suit. Follow the game's
                # distinct priorities for these two Jokers.
                order=("Hearts","Diamonds","Spades","Clubs") if k=="j_flower_pot" else ("Clubs","Diamonds","Spades","Hearts")
                found=set()
                for i in sorted(scoring,key=lambda i:self.hand[i].key=="m_wild"):
                    c=self.hand[i]
                    if c.debuff: continue
                    hits=[s for s in order if s not in found and self.suit(c,s)]
                    if hits: found.update(hits if k=="j_seeing_double" and c.key!="m_wild" else hits[:1])
                if (len(found)==4 if k=="j_flower_pot" else "Clubs" in found and len(found)>1): add(x=j.e())
            if CENTERS.get(k,{}).get("rarity")==2:
                for other in self.active:
                    if other.key=="j_baseball" and other is not j: add(x=other.e())
            if j.edition=="polychrome": edition(j)
        # Observatory consumes the corresponding planet bonus if we hypothetically use it.
        for p in self.consumables:
            if p.hidden or p.debuff:
                uncertain = True
                continue
            matches = p.key in CENTERS and CENTERS[p.key].get("set")=="Planet" and CENTERS[p.key]["config"]["hand_type"]==kind
            if matches and upgrades:
                continue
            if p.edition!="polychrome": edition(p)
            if matches and self.observatory: add(x=1.5)
            if p.edition=="polychrome": edition(p)
        if self.plasma:
            chips = mult = math.floor((chips+mult)/2)
        return Estimate(kind,base_chips,base_mult,chips,mult,xmult,uncertain)
