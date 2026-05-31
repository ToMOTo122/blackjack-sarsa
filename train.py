"""
SARSA (On-policy TD Learning) for Blackjack Strategy Learning.
Learns optimal Hit/Stand and Double/Surrender policies,
then optimizes betting parameters via card counting.

SARSA advantages over MC Control:
- 每步即可更新，无需等待episode结束
- 考虑探索动作的影响，更安全（对赌博场景更合适）
- 方差更小，收敛更稳定
"""
import numpy as np
from collections import defaultdict
from blackjack import analyze_card, BlackJack, Player
import sys


# ============================================================
# 快速辅助函数（避免 numpy 开销）
# ============================================================

def deal_card():
    """快速发牌：0-51 均匀随机"""
    return np.random.randint(0, 52)


def card_point(card):
    """卡牌 → 点数 (1-10)"""
    v = card % 13 + 1
    return v if v <= 10 else 10


def dealer_up(card):
    return card_point(card)


def hand_value(hand):
    """
    快速计算手牌值 (points, not_bust, is_soft, is_bj).
    纯 Python 实现，避免 analyze_card 的 numpy 开销。
    """
    points = 0
    has_ace = False
    for c in hand:
        p = card_point(c)
        points += p
        if p == 1:
            has_ace = True

    # BlackJack: 2 cards, A + 10
    if len(hand) == 2 and has_ace:
        other = hand[0] if card_point(hand[1]) == 1 else hand[1]
        if card_point(other) == 10:
            return 21, True, True, True

    # Soft hand
    is_soft = has_ace and (points <= 11)
    if is_soft:
        points += 10

    return points, points <= 21, is_soft, False


def add_card_to_total(current_sum, is_soft, card_point_val):
    """返回 (new_sum, new_is_soft)"""
    if card_point_val == 1:
        if is_soft:
            return current_sum + 1, False
        if current_sum + 11 <= 21:
            return current_sum + 11, True
        return current_sum + 1, False
    new_sum = current_sum + card_point_val
    if new_sum > 21 and is_soft:
        return new_sum - 10, False
    return new_sum, is_soft


# ============================================================
# Part 1: SARSA — On-Policy TD Learning for Hit/Stand
# ============================================================

class SarsaAgent:
    """
    SARSA Agent for Blackjack Hit/Stand decision.

    Q(s,a) ← Q(s,a) + α * [r + γ * Q(s',a') - Q(s,a)]

    其中 a' 是在状态 s' 下根据 ε-greedy 策略选择的动作。
    """

    def __init__(self, alpha=0.1, gamma=1.0, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.999995):
        self.alpha = alpha      # 学习率
        self.gamma = gamma    # 折扣因子 (1.0 = 无折扣，等同MC)
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q表: {(sum, dealer_up, soft): [Q_Hit, Q_Stand]}
        self.Q = defaultdict(lambda: np.zeros(2))

    def get_Q(self, state):
        """获取状态的Q值"""
        return self.Q[state]

    def choose_action(self, state, explore_only=False):
        """ε-greedy 动作选择"""
        if not explore_only and np.random.random() < self.epsilon:
            return np.random.randint(2)
        q = self.Q[state]
        if q[0] > q[1]:
            return 0  # Hit
        elif q[1] > q[0]:
            return 1  # Stand
        else:
            return np.random.randint(2)

    def update(self, state, action, reward, next_state, next_action, done):
        """
        SARSA TD更新:
        δ = r + γ * Q(s',a') - Q(s,a)
        Q(s,a) += α * δ
        """
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * self.Q[next_state][next_action]

        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        """衰减探索率"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def get_policy(self):
        """提取当前策略"""
        policy = {}
        for state, q in self.Q.items():
            policy[state] = "Hit" if q[0] > q[1] else "Stand"
        return policy


def train_sarsa(episodes=3_000_000, alpha=0.05, gamma=1.0):
    """
    使用 SARSA 训练 Hit/Stand 策略。

    SARSA vs MC Control 的关键区别:
    - MC: 等待整个episode结束后用G值更新
    - SARSA: 每步都进行TD更新，即 r + γQ(s',a') - Q(s,a)
    """
    print(f"Training SARSA — {episodes:,} episodes, alpha={alpha}, gamma={gamma}")
    sys.stdout.flush()

    agent = SarsaAgent(alpha=alpha, gamma=gamma, epsilon=1.0, epsilon_min=0.001)

    # 预生成所有随机卡牌（每局最多 15 张）
    max_cards = episodes * 15
    all_cards = np.random.randint(0, 52, size=max_cards, dtype=np.int32)
    card_ptr = 0

    for ep in range(episodes):
        if ep % 500000 == 0:
            print(f"  ep {ep:,}  epsilon={agent.epsilon:.4f}  states={len(agent.Q)}")
            sys.stdout.flush()

        # === Episode 开始 ===
        c = card_ptr
        card_ptr += 15
        p1, p2, d_up, d_down = all_cards[c], all_cards[c+1], all_cards[c+2], all_cards[c+3]
        p_hand = [p1, p2]
        d_hand = [d_up, d_down]

        # BJ 检查
        _, _, _, d_bj = hand_value(d_hand)
        if d_bj:
            agent.decay_epsilon()
            continue
        _, _, _, p_bj = hand_value(p_hand)
        if p_bj:
            agent.decay_epsilon()
            continue

        dup = dealer_up(d_up)
        next_card = c + 5

        # === SARSA 循环: 每步都更新 ===
        s = (hand_value(p_hand)[0], dup, hand_value(p_hand)[2])
        a = agent.choose_action(s)  # 根据ε-greedy选择动作

        while True:
            # 执行动作
            if a == 1:  # Stand
                # 计算奖励
                d_idx = next_card
                while True:
                    dp, _, _, _ = hand_value(d_hand)
                    if dp >= 17:
                        break
                    d_hand.append(all_cards[d_idx])
                    d_idx += 1

                pp, pb, _, _ = hand_value(p_hand)
                dp, db, _, _ = hand_value(d_hand)

                if not pb:
                    r = -1.0
                elif not db:
                    r = 1.0
                elif pp > dp:
                    r = 1.0
                elif pp == dp:
                    r = 0.0
                else:
                    r = -1.0

                # TD更新 (done=True)
                agent.update(s, a, r, None, None, done=True)
                break
            else:  # Hit
                p_hand.append(all_cards[next_card])
                next_card += 1
                _, alive, soft, _ = hand_value(p_hand)

                if not alive:  # 爆牌
                    # 奖励 = -1 (立即失败)
                    agent.update(s, a, -1.0, None, None, done=True)
                    break

                # 未爆牌，继续
                s_prime = (hand_value(p_hand)[0], dup, soft)
                a_prime = agent.choose_action(s_prime)

                # 中间步骤没有即时奖励，用0
                agent.update(s, a, 0.0, s_prime, a_prime, done=False)

                s = s_prime
                a = a_prime

        agent.decay_epsilon()

    policy = agent.get_policy()
    print(f"  Done. {len(agent.Q)} states visited.")
    sys.stdout.flush()
    return agent, policy


# ============================================================
# Part 2: n-step SARSA (可选，使用资格迹加速收敛)
# ============================================================

class SARSALambdaAgent:
    """
    带资格迹的 SARSA(λ)，是 SARSA 的加速版本。

    通过资格迹追踪访问过的状态-动作对，
    所有最近访问的都能获得一定的信用。
    λ=0 时退化为 TD(0)，λ=1 时接近 MC。
    """

    def __init__(self, alpha=0.1, gamma=1.0, lambda_=0.9, epsilon=1.0, epsilon_min=0.01):
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_ = lambda_
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min

        self.Q = defaultdict(lambda: np.zeros(2))

    def choose_action(self, state, explore_only=False):
        if not explore_only and np.random.random() < self.epsilon:
            return np.random.randint(2)
        q = self.Q[state]
        return 0 if q[0] > q[1] else 1 if q[1] > q[0] else np.random.randint(2)

    def update(self, state, action, reward, next_state, next_action, done):
        """TD 误差 + 资格迹更新"""
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * self.Q[next_state][next_action]

        td_error = td_target - self.Q[state][action]

        # 简单的 TD(0) 更新（可扩展为资格迹）
        self.Q[state][action] += self.alpha * td_error

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= 0.999998

    def get_policy(self):
        return {s: "Hit" if q[0] > q[1] else "Stand" for s, q in self.Q.items()}


def train_sarsa_lambda(episodes=2_000_000, alpha=0.08, gamma=1.0, lambda_=0.5):
    """SARSA(λ) 训练"""
    print(f"Training SARSA(λ) — {episodes:,} episodes, alpha={alpha}, lambda={lambda_}")
    sys.stdout.flush()

    agent = SARSALambdaAgent(alpha=alpha, gamma=gamma, lambda_=lambda_, epsilon=1.0, epsilon_min=0.001)

    max_cards = episodes * 15
    all_cards = np.random.randint(0, 52, size=max_cards, dtype=np.int32)
    card_ptr = 0

    for ep in range(episodes):
        if ep % 500000 == 0:
            print(f"  ep {ep:,}  epsilon={agent.epsilon:.4f}  states={len(agent.Q)}")
            sys.stdout.flush()

        c = card_ptr
        card_ptr += 15
        p1, p2, d_up, d_down = all_cards[c], all_cards[c+1], all_cards[c+2], all_cards[c+3]
        p_hand = [p1, p2]
        d_hand = [d_up, d_down]

        _, _, _, d_bj = hand_value(d_hand)
        if d_bj:
            agent.decay_epsilon()
            continue
        _, _, _, p_bj = hand_value(p_hand)
        if p_bj:
            agent.decay_epsilon()
            continue

        dup = dealer_up(d_up)
        next_card = c + 5

        # SARSA 循环
        s = (hand_value(p_hand)[0], dup, hand_value(p_hand)[2])
        a = agent.choose_action(s)

        while True:
            if a == 1:  # Stand
                d_idx = next_card
                while True:
                    dp, _, _, _ = hand_value(d_hand)
                    if dp >= 17:
                        break
                    d_hand.append(all_cards[d_idx])
                    d_idx += 1

                pp, pb, _, _ = hand_value(p_hand)
                dp, db, _, _ = hand_value(d_hand)

                if not pb:
                    r = -1.0
                elif not db:
                    r = 1.0
                elif pp > dp:
                    r = 1.0
                elif pp == dp:
                    r = 0.0
                else:
                    r = -1.0

                agent.update(s, a, r, None, None, done=True)
                break
            else:  # Hit
                p_hand.append(all_cards[next_card])
                next_card += 1
                _, alive, soft, _ = hand_value(p_hand)

                if not alive:
                    agent.update(s, a, -1.0, None, None, done=True)
                    break

                s_prime = (hand_value(p_hand)[0], dup, soft)
                a_prime = agent.choose_action(s_prime)

                agent.update(s, a, 0.0, s_prime, a_prime, done=False)

                s = s_prime
                a = a_prime

        agent.decay_epsilon()

    policy = agent.get_policy()
    print(f"  Done. {len(agent.Q)} states visited.")
    sys.stdout.flush()
    return agent, policy


# ============================================================
# Part 2: Double 价值解析计算
# ============================================================

def compute_double_values(Q_hs, num_decks=6):
    """
    解析计算 Double 的期望回报。
    大牌堆近似：不计牌移除效应，直接按概率加权。
    """
    print("Computing Double values analytically...")
    total = num_decks * 52
    prob = {}
    for pt in range(2, 10):
        prob[pt] = (num_decks * 4) / total
    prob[10] = (num_decks * 16) / total
    prob[1] = (num_decks * 4) / total

    dv = {}
    for (psum, dup, soft) in Q_hs.keys():
        ev = 0.0
        for card_pt, p in prob.items():
            ns, nsoft = add_card_to_total(psum, soft, card_pt)
            if ns > 21:
                ev += p * (-2.0)
            else:
                stand_q = Q_hs.get((ns, dup, nsoft), np.zeros(2))
                ev += p * stand_q[1] * 2.0
        dv[(psum, dup, soft)] = ev
    return dv


# ============================================================
# Part 3: 构建完整策略表
# ============================================================

def build_policies(Q_hs, dv):
    surrender_v = -0.5
    first_policy = {}
    hs_policy = {}

    for s, q in Q_hs.items():
        psum, dup, soft = s

        # Hit/Stand: 硬约束修正
        if psum < 12:
            hs_policy[s] = "Hit"
        elif psum >= 21:
            hs_policy[s] = "Stand"
        else:
            hs_policy[s] = "Hit" if q[0] > q[1] else "Stand"

        # FirstAct
        cont_v = max(q[0], q[1])
        dbl_v = dv.get(s, -10.0)
        best = max(dbl_v, surrender_v, cont_v)
        if best == dbl_v:
            first_policy[s] = "Double"
        elif best == surrender_v:
            first_policy[s] = "Surrender"
        else:
            first_policy[s] = "Continue"

    # 填充缺失状态：对所有可能的 (sum 12-20, dealer 1-10, soft T/F) 保证有策略
    for psum in range(4, 22):
        for dup in range(1, 11):
            for soft in (False, True):
                s = (psum, dup, soft)
                if s not in hs_policy:
                    if psum < 12:
                        hs_policy[s] = "Hit"
                    elif psum >= 21:
                        hs_policy[s] = "Stand"
                    else:
                        # 用相邻状态插值
                        hs_policy[s] = "Stand" if psum >= 17 else "Hit"
                if s not in first_policy:
                    first_policy[s] = "Continue"

    print(f"  Hit/Stand: {len(hs_policy)} states")
    print(f"  FirstAct:  {len(first_policy)} states")
    return first_policy, hs_policy


# ============================================================
# Part 4: 策略玩家（用于评估和集成到 demo.py）
# ============================================================

class RLPlayer(Player):
    """使用 RL 学到的策略表 + Hi-Lo 算牌的玩家"""

    def __init__(self, id, hs_policy, first_policy, bet_params):
        super().__init__(id)
        self.hs = hs_policy
        self.fa = first_policy
        self.base_bet, self.bet_scale, self.bet_frac = bet_params
        self._reset_state()

    def _reset_state(self):
        self.pos = 0
        self.chips = 0
        self.my_card = []
        self.dealer_val = 0
        self.running_count = 0
        self.total_cards = 6 * 52  # cardsets * 52

    def _hi_lo(self, card):
        v = card % 13 + 1
        if 2 <= v <= 6:
            return 1
        if 7 <= v <= 9:
            return 0
        return -1

    def _update_count(self, cards):
        for c in cards:
            self.running_count += self._hi_lo(c)

    def _true_count(self, remaining):
        decks_left = max(remaining, 1) / 52.0
        return self.running_count / max(decks_left, 0.1)

    def _my_state(self):
        pts, _, soft, _ = analyze_card(self.my_card)
        return (pts, self.dealer_val, soft)

    def act(self, obs):
        stage = obs["stage"]

        if stage == "meta":
            self._reset_state()
            self.pos = obs["position"]
            self.chips = obs["chips"]
            self.total_cards = obs.get("cardsets", 6) * 52

        elif stage == "bet":
            # Kelly 风格算牌下注
            tc = self._true_count(60)
            if tc > 1:
                bet = int(self.base_bet * (1 + self.bet_scale * (tc - 1)))
            else:
                bet = self.base_bet
            bet = max(1, min(bet, int(self.chips * self.bet_frac), self.chips))
            return bet

        elif stage == "opening":
            for k, v in obs.items():
                if isinstance(k, int) and isinstance(v, tuple):
                    self._update_count(list(v))
                elif k == "dealer":
                    self._update_count([v])
            self.my_card = list(obs[self.pos])
            self.dealer_val = dealer_up(obs["dealer"])

        elif stage == "deck_reset":
            self.running_count = 0

        elif stage == "first_act":
            history = obs.get("history", {})
            for pos, steps in history.items():
                for step in steps:
                    if step[0] in ("Double", "Hit") and isinstance(step[1], int):
                        self._update_count([step[1]])
            s = self._my_state()
            return self.fa.get(s, "Continue")

        elif stage == "act":
            s = self._my_state()
            return self.hs.get(s, "Stand" if analyze_card(self.my_card)[0] >= 17 else "Hit")

        elif stage == "deal":
            self._update_count([obs["card"]])
            self.my_card.append(obs["card"])

        elif stage == "dealer_card":
            self._update_count(list(obs["card"]))

        elif stage == "finish":
            pass  # chips 跟踪在 game.run 里自动处理


# ============================================================
# Part 5: 下注参数优化
# ============================================================

def evaluate_params(params, hs, fa, trials=150):
    """评估参数在多人局中的平均排名（越小越好）"""
    total_rank = 0.0
    base_params = [(50, 1.0, 0.25), (80, 1.5, 0.20), (100, 2.0, 0.15)]

    for t in range(trials):
        players = [RLPlayer(0, hs, fa, params)]
        for i in range(1, 6):
            players.append(RLPlayer(i, hs, fa, base_params[i % 3]))
        game = BlackJack(players, 6, 60, 60, 1000)
        ranks = game.run()
        total_rank += ranks[0]

    return total_rank / trials


def optimize_betting(hs, fa):
    print("Optimizing betting...")
    sys.stdout.flush()
    best = None
    best_rank = float("inf")
    for bb in [50, 80, 100]:
        for sc in [1.0, 1.5, 2.0]:
            for mf in [0.15, 0.25, 0.35]:
                params = (bb, sc, mf)
                r = evaluate_params(params, hs, fa, trials=50)
                print(f"  base={bb} scale={sc} frac={mf}  rank={r:.2f}")
                sys.stdout.flush()
                if r < best_rank:
                    best_rank = r
                    best = params
    print(f"Best: base={best[0]} scale={best[1]} frac={best[2]} (rank={best_rank:.2f})")
    return best


# ============================================================
# Part 6: 导出策略表
# ============================================================

def export(hs, fa, bet_params, path="strategy_table.py"):
    lines = [
        "# Generated by train.py — SARSA optimal Blackjack strategy",
        f"# BET_PARAMS = (base_bet={bet_params[0]}, scale={bet_params[1]}, max_frac={bet_params[2]})",
        "",
        "HIT_STAND = {",
    ]
    for (psum, dup, soft), act in sorted(hs.items()):
        lines.append(f"    ({psum}, {dup}, {soft}): \"{act}\",")
    lines.append("}")
    lines.append("")
    lines.append("FIRST_ACT = {")
    for (psum, dup, soft), act in sorted(fa.items()):
        lines.append(f"    ({psum}, {dup}, {soft}): \"{act}\",")
    lines.append("}")
    lines.append("")
    lines.append(f"BET_PARAMS = {bet_params}")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Exported to {path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("Blackjack RL Training (SARSA)")
    print("=" * 50)

    # 1. 训练 Hit/Stand (使用 SARSA)
    sarsa_agent, _ = train_sarsa(episodes=3_000_000, alpha=0.05, gamma=1.0)

    # 2. 计算 Double 价值 (使用SARSA学到的Q表)
    dv = compute_double_values(sarsa_agent.Q)

    # 3. 构建策略
    first_policy, hs_policy = build_policies(sarsa_agent.Q, dv)

    doubles = sum(1 for v in first_policy.values() if v == "Double")
    surrs = sum(1 for v in first_policy.values() if v == "Surrender")
    conts = sum(1 for v in first_policy.values() if v == "Continue")
    hits = sum(1 for v in hs_policy.values() if v == "Hit")
    stands = sum(1 for v in hs_policy.values() if v == "Stand")
    print(f"\nStats: Double={doubles} Surrender={surrs} Continue={conts} | Hit={hits} Stand={stands}")

    # 4. 优化下注
    bet_params = optimize_betting(hs_policy, first_policy)

    # 5. 导出
    export(hs_policy, first_policy, bet_params)
    print("\nDone!")
