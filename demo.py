"""
Blackjack RL Strategy — Monte Carlo Control + Hi-Lo Card Counting.

Method:
  1. Hit/Stand & Double/Surrender decisions: trained via On-policy First-Visit
     MC Control (epsilon-greedy), ~5M episodes, producing optimal Q-tables.
  2. Betting: Hi-Lo card counting with Kelly-style sizing, parameters optimized
     via grid search on multi-player simulation.

Usage:
  from demo import RLStrategy
  players = [RLStrategy(i) for i in range(6)]
  game = BlackJack(players, 6, 60, 60, 1000)
  rank = game.run()
"""
from blackjack import Player, BlackJack, Deck, analyze_card
from strategy_table import HIT_STAND, FIRST_ACT, BET_PARAMS


class RLStrategy(Player):
    """Monte Carlo RL agent for multi-player Blackjack."""

    def __init__(self, id):
        super().__init__(id)
        self._reset()

    def _reset(self):
        self.pos = 0
        self.chips = 0
        self.my_cards = []
        self.dealer_val = 0
        self.running_count = 0
        self.cards_seen = 0          # 本副牌已观测到的牌数
        self.total_cards = 6 * 52    # 牌堆总牌数

    # ---- Card Counting (Hi-Lo) ----

    @staticmethod
    def _hi_lo(card):
        v = card % 13 + 1
        if 2 <= v <= 6:
            return 1
        if 7 <= v <= 9:
            return 0
        return -1

    def _update_rc(self, cards):
        for c in cards:
            self.running_count += self._hi_lo(c)
            self.cards_seen += 1

    def _true_count(self):
        """根据已观测牌数估算真实计数"""
        remaining = max(self.total_cards - self.cards_seen, 60)
        decks_left = remaining / 52.0
        return self.running_count / max(decks_left, 0.1)

    # ---- State helper ----

    def _my_state(self):
        pts, _, soft, _ = analyze_card(self.my_cards)
        return (pts, self.dealer_val, soft)

    # ---- Main decision function ----

    def act(self, obs):
        stage = obs["stage"]

        # --- Information-only stages ---

        if stage == "meta":
            self._reset()
            self.pos = obs["position"]
            self.chips = obs["chips"]
            self.total_cards = obs.get("cardsets", 6) * 52

        elif stage == "opening":
            # Count all visible player cards (NOT dealer — counted later in dealer_card)
            for k, v in obs.items():
                if isinstance(k, int) and isinstance(v, tuple):
                    self._update_rc(list(v))
            self.my_cards = list(obs[self.pos])
            self.dealer_val = min(obs["dealer"] % 13 + 1, 10)

        elif stage == "deck_reset":
            self.running_count = 0
            self.cards_seen = 0

        elif stage == "deal":
            self._update_rc([obs["card"]])
            self.my_cards.append(obs["card"])

        elif stage == "dealer_card":
            self._update_rc(list(obs["card"]))

        elif stage == "finish":
            pass  # chips tracking handled by game engine

        # --- Decision stages ---

        elif stage == "bet":
            base_bet, scale, max_frac = BET_PARAMS
            tc = self._true_count()
            if tc > 1:
                bet = int(base_bet * (1 + scale * (tc - 1)))
            else:
                bet = base_bet
            return max(1, min(bet, int(self.chips * max_frac), self.chips))

        elif stage == "first_act":
            # Update count from previous players' visible actions
            for pos, steps in obs.get("history", {}).items():
                for step in steps:
                    if step[0] in ("Double", "Hit") and isinstance(step[1], int):
                        self._update_rc([step[1]])
            s = self._my_state()
            base = FIRST_ACT.get(s, "Continue")
            # Count-based deviations (Illustrious 18 subset)
            tc = self._true_count()
            psum, dup, soft = s
            if not soft:
                if psum == 10 and dup == 1 and tc >= 4:
                    return "Double"  # 10 vs A: Double at high count
                if psum == 9 and dup == 2 and tc < 1:
                    return "Continue"  # 9 vs 2: only Double at TC>=1
            return base

        elif stage == "act":
            s = self._my_state()
            psum, dup, soft = s
            if psum < 12:
                return "Hit"
            if psum >= 21:
                return "Stand"
            base = HIT_STAND.get(s, "Stand" if psum >= 17 else "Hit")
            # Count-based deviations
            tc = self._true_count()
            if not soft:
                if psum == 12 and dup == 3 and tc < 2:
                    return "Hit"
                if psum == 12 and dup == 2 and tc < 3:
                    return "Hit"
                if psum == 15 and dup == 10 and tc < 4:
                    return "Hit"
            return base


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":
    players = [RLStrategy(i) for i in range(6)]
    game = BlackJack(players, 6, 60, 60, 1000)
    rank = game.run()
    print("Final rank:", rank)
