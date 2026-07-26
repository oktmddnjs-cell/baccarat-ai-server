# ai_core.py - AI 핵심 로직 (서버용)
import os, math, random, pickle
import numpy as np
from collections import defaultdict, deque
import itertools

gui_state = {
    'stat_text': '',
    'live_text': '',
    'pick_text': '',
    'pick_bg': 'black',
    'pick_fg': 'white',
    'pick_font_size': 64
}

def play_sound(sound): pass

# =========================
# 🔒 [찐 최종 완전판 - 복구 모드 루프 해결 및 Undo 완전 복구]
# ※ 주요 수정:
#   - 복구 모드 결과 처리(rec_dir == 'RECOVER') 누락 복원
#   - 복구 모드 내 sys_pick None 시 강제 방향 할당
#   - pending_exit 시 force_go=True로 무조건 베팅
#   - 실제 베팅 직후 recovery_mode 완전 종료
#   - Undo를 위한 스냅샷 pickle 직렬화 문제 해결 (람다 제거)
# =========================

# -------- 사운드 초기화 --------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOUND1 = None
SOUND2 = None
try:
    pygame.mixer.quit()
    pygame.mixer.pre_init(frequency=22050, size=-16, channels=1, buffer=256)
    pygame.init()
    pygame.mixer.init()
    def generate_beep(freq=440, duration=0.1, volume=0.5):
        sample_rate = 22050
        t = np.arange(0, duration, 1.0 / sample_rate)
        wave = np.sign(np.sin(2 * np.pi * freq * t))
        wave = (wave * volume * 32767).astype(np.int16)
        return pygame.mixer.Sound(buffer=wave.tobytes())
    SOUND1 = generate_beep(freq=880, duration=0.12)
    SOUND2 = generate_beep(freq=440, duration=0.12)
except:
    pass

def play_sound(sound):
    if sound:
        try:
            pygame.mixer.stop()
            ch = pygame.mixer.find_channel(True)
            if ch:
                ch.play(sound)
        except:
            pass

# -------- 글로벌 데이터 --------
live = []
china_results = {}
predicted_1 = {}
predicted_2 = {}
meta_china_results = {}
meta_pred_1 = {}
meta_pred_2 = {}

# ---- 람다 제거를 위한 팩토리 함수 ----
def _default_pattern_stats():
    return {'R': 0.0, 'B': 0.0, 'total': 0.0}

# ======================== 기존 AI 모듈들 ========================
class TimeWeightedPatternRecognizer:
    def __init__(self, max_pattern_len=10, decay=0.95):
        self.max_len = max_pattern_len
        self.decay = decay
        self.pattern_stats = defaultdict(_default_pattern_stats)
        self.special_stats = defaultdict(_default_pattern_stats)
        self.pred_history = deque(maxlen=100)

    def _apply_decay(self):
        for d in (self.pattern_stats, self.special_stats):
            for v in d.values():
                for k in v: v[k] *= self.decay

    def update(self, seq):
        if len(seq) < 3: return
        self._apply_decay()
        for l in range(1, self.max_len+1):
            if len(seq) >= l+1:
                pat = tuple(seq[-(l+1):-1])
                nxt = seq[-1]
                self.pattern_stats[pat][nxt] += 1.0
                self.pattern_stats[pat]['total'] += 1.0
        if len(seq) >= 5:
            pat4 = tuple(seq[-5:-1])
            nxt = seq[-1]
            m = self._match_special(pat4)
            if m:
                self.special_stats[m][nxt] += 1.0
                self.special_stats[m]['total'] += 1.0

    def _match_special(self, s4):
        if s4 in (('R','B','R','B'),('B','R','B','R')): return 'zigzag'
        if len(set(s4))==1: return 'streak_R' if s4[0]=='R' else 'streak_B'
        if s4[0]==s4[3] and s4[1]==s4[2] and s4[0]!=s4[1]: return 'symmetry'
        if s4[0]==s4[1] and s4[2]==s4[3] and s4[0]!=s4[2]: return 'alternating'
        return None

    def get_prob(self, seq, direction):
        for l in range(min(len(seq), self.max_len), 0, -1):
            pat = tuple(seq[-l:])
            if pat in self.pattern_stats and self.pattern_stats[pat]['total']>0.5:
                return self.pattern_stats[pat][direction]/self.pattern_stats[pat]['total']
        if len(seq)>=4:
            m = self._match_special(tuple(seq[-4:]))
            if m and m in self.special_stats and self.special_stats[m]['total']>0.5:
                return self.special_stats[m][direction]/self.special_stats[m]['total']
        return 0.5

    def get_dominant(self, seq):
        if len(seq)>=4: return self._match_special(tuple(seq[-4:]))
        return None

    def record_prediction(self, probR, actual):
        pred = 'R' if probR >= 0.5 else 'B'
        self.pred_history.append((probR, pred, actual, pred==actual))

    def get_pattern_accuracy(self):
        if not self.pred_history: return 0.5
        return sum(1 for _,_,_,c in self.pred_history if c)/len(self.pred_history)

    def save(self, path): pickle.dump(dict(self.pattern_stats), open(path,'wb'))
    def load(self, path):
        try:
            loaded = pickle.load(open(path,'rb'))
            self.pattern_stats = defaultdict(_default_pattern_stats, loaded)
            return True
        except: return False

class AdaptiveIndicatorTracker:
    def __init__(self):
        self.ind = {name:{'hits':0,'trials':0,'pred':None} for name in
                    ['BOL','RSI','STOCH','CCI','MACD','ADX','ROC','DON','ZSC']}
        self.recent = {name:deque(maxlen=20) for name in self.ind}
        self.prior_hits, self.prior_trials = 5,10

    def update_preds(self, preds):
        for k,v in preds.items():
            if k in self.ind: self.ind[k]['pred'] = v

    def record(self, name, correct):
        if name not in self.ind: return
        self.ind[name]['trials']+=1
        if correct: self.ind[name]['hits']+=1
        self.recent[name].append(1 if correct else 0)

    def adaptive_score(self, name):
        d = self.ind[name]; h = d['hits']+self.prior_hits; t = d['trials']+self.prior_trials
        if t==0: return 0.5
        p = h/t; z=1.96; n=t
        denom=1+z*z/n; center=(p+z*z/(2*n))/denom
        margin=z*math.sqrt((p*(1-p)/n+z*z/(4*n*n)))/denom
        wilson = center-margin
        rec = self.recent[name]; recent_acc = sum(rec)/len(rec) if rec else 0.5
        return wilson*0.6 + recent_acc*0.4

    def save(self, path): pickle.dump({'ind':self.ind, 'recent':{k:list(v) for k,v in self.recent.items()}}, open(path,'wb'))
    def load(self, path):
        try:
            d = pickle.load(open(path,'rb')); self.ind = d['ind']
            self.recent = {k:deque(v,maxlen=20) for k,v in d['recent'].items()}; return True
        except: return False

class RuleDiscoveryEngine:
    def __init__(self):
        self.active_rules = []
        self.broken_rules = []
        self.alternative_queue = []

    def analyze(self, seq):
        if len(seq) < 4: self.active_rules = []; return
        runs = self._runs(seq)
        self.active_rules = []
        self._check_alternation(runs)
        self._check_height_mirror(runs)
        self._check_height_non_repeat(runs)
        self._revive_rules(seq)

    def _runs(self, seq):
        if not seq: return []
        runs = []; cur=seq[0]; cnt=1
        for s in seq[1:]:
            if s==cur: cnt+=1
            else: runs.append((cur,cnt)); cur=s; cnt=1
        runs.append((cur,cnt)); return runs

    def _check_alternation(self, runs):
        for i in range(1, len(runs)):
            if runs[i][0] == runs[i-1][0]: return
        self.active_rules.append({'type':'alternation','conf':0.95})

    def _check_height_mirror(self, runs):
        for i in range(1, len(runs)):
            if runs[i-1][1] >= 2 and runs[i][1] < 2: return
        self.active_rules.append({'type':'height_mirror','conf':0.9})

    def _check_height_non_repeat(self, runs):
        for sym in ['R','B']:
            heights = [h for s,h in runs if s==sym]
            if len(heights)>=2 and all(heights[i]!=heights[i-1] for i in range(1,len(heights))):
                self.active_rules.append({'type':'height_no_repeat','sym':sym,'conf':0.85})

    def _revive_rules(self, seq):
        for broken in self.broken_rules[-10:]:
            rule = broken['rule']
            if self._check_rule_holds(rule, seq):
                self.alternative_queue.append({
                    'rule': rule,
                    'priority': broken.get('fail_count',1)*0.5,
                    'note': f"깨졌던 {rule['type']} 규칙 다시 살아남"
                })

    def _check_rule_holds(self, rule, seq):
        runs = self._runs(seq)
        if rule['type'] == 'alternation':
            return all(runs[i][0]!=runs[i-1][0] for i in range(1,len(runs)))
        elif rule['type'] == 'height_mirror':
            return all(runs[i-1][1]<2 or runs[i][1]>=2 for i in range(1,len(runs)))
        elif rule['type'] == 'height_no_repeat':
            heights = [h for s,h in runs if s==rule['sym']]
            return len(heights)>=2 and all(heights[i]!=heights[i-1] for i in range(1,len(heights)))
        return False

    def on_rule_broken(self, rule, seq):
        self.broken_rules.append({'rule': rule, 'broken_at': len(seq), 'fail_count': 1})
        for alt in self.active_rules:
            if alt != rule:
                self.alternative_queue.append({
                    'rule': alt,
                    'priority': 0.8,
                    'note': f"'{rule['type']}' 깨짐 → '{alt['type']}' 시도"
                })

    def get_reasoning(self, sys_pick, seq):
        reasons = []
        go_score = 0.0
        pass_score = 0.0
        runs = self._runs(seq)
        is_ongoing = len(seq)>=2 and seq[-1]==seq[-2]
        for rule in self.active_rules:
            if rule['type'] == 'alternation' and not is_ongoing and runs:
                next_sym = 'B' if runs[-1][0]=='R' else 'R'
                if (sys_pick=='1' and next_sym=='R') or (sys_pick=='2' and next_sym=='B'):
                    go_score += 0.3; reasons.append("✅ 교대 규칙 유지 → GO")
                else:
                    pass_score += 0.25; reasons.append("⚠️ 교대 규칙 위반 → PASS 권장")
            elif rule['type'] == 'height_mirror' and len(runs)>=2:
                if runs[-2][1] >= 2 and is_ongoing:
                    cur_sym = runs[-1][0]
                    if (sys_pick=='1' and cur_sym=='R') or (sys_pick=='2' and cur_sym=='B'):
                        go_score += 0.2; reasons.append("✅ 높이 미러 유지 → GO")
                    else:
                        pass_score += 0.2; reasons.append("⚠️ 높이 미러 위반 → PASS")
            elif rule['type'] == 'height_no_repeat' and runs and runs[-1][0]==rule['sym'] and is_ongoing:
                heights = [h for s,h in runs if s==rule['sym']]
                if len(heights)>=2 and heights[-1]==heights[-2]:
                    if (sys_pick=='1' and rule['sym']=='R') or (sys_pick=='2' and rule['sym']=='B'):
                        go_score += 0.35; reasons.append(f"🔥 {rule['sym']} 높이 비반복 유지 → 강한 GO")
                    else:
                        pass_score += 0.3; reasons.append(f"⚠️ {rule['sym']} 높이 비반복 위반 → PASS")
        if self.alternative_queue:
            self.alternative_queue.sort(key=lambda x: x['priority'], reverse=True)
            top_alt = self.alternative_queue[0]
            reasons.append(f"💡 다음 규칙 시도: {top_alt['note']}")
        return reasons, go_score, pass_score

    def save(self, path): pickle.dump({'active':self.active_rules,'broken':self.broken_rules,'alt':self.alternative_queue}, open(path,'wb'))
    def load(self, path):
        try:
            d = pickle.load(open(path,'rb')); self.active_rules = d['active']
            self.broken_rules = d['broken']; self.alternative_queue = d['alt']; return True
        except: return False

class FullScaleAI:
    def __init__(self):
        self.pat = TimeWeightedPatternRecognizer()
        self.ind = AdaptiveIndicatorTracker()
        self.rule_engine = RuleDiscoveryEngine()
        self.champ_active = False; self.champ_pred = None
        self.self_hist = deque(maxlen=20)
        self.sys_results = deque(maxlen=20)
        self.last_reasoning = []
        self.champion_age = 0

    def set_champion(self, active, pred=None):
        self.champ_active = active; self.champ_pred = pred
        if not active:
            self.champion_age = 0

    def update_seq(self, seq):
        self.pat.update(seq)
        self.rule_engine.analyze(seq)

    def get_heights(self, seq):
        if not seq: return []
        cols=[]; cur=[seq[0]]
        for s in seq[1:]:
            if s==cur[-1]: cur.append(s)
            else: cols.append(cur); cur=[s]
        cols.append(cur); return [len(c) for c in cols]

    def get_streak(self, seq):
        if not seq: return 0
        last=seq[-1]; cnt=0
        for s in reversed(seq):
            if s==last: cnt+=1
            else: break
        return cnt

    def get_self_acc(self):
        if not self.self_hist: return 0.5
        return sum(self.self_hist)/len(self.self_hist)

    def get_ind_consensus(self):
        wr,wb,tw=0,0,0
        for name in self.ind.ind:
            pred = self.ind.ind[name]['pred']
            if pred is None: continue
            sc = self.ind.adaptive_score(name)
            if pred=='1': wr+=sc
            elif pred=='2': wb+=sc
            tw+=sc
        if tw==0: return '1',0.5
        if wr>=wb: return '1', wr/tw
        else: return '2', wb/tw

    def record_sys_result(self, correct):
        self.sys_results.append(correct)

    def get_recent_sys_acc(self):
        if not self.sys_results: return 0.5
        return sum(self.sys_results)/len(self.sys_results)

    def get_momentum(self, seq, window=10):
        if len(seq) < window + 1: return 0.5
        changes = sum(1 for i in range(len(seq)-window, len(seq)-1) if seq[i] != seq[i+1])
        return changes / (window - 1)

    def get_volatility(self, seq):
        heights = self.get_heights(seq)
        if len(heights) < 5: return 0.5
        mean_h = sum(heights) / len(heights)
        if mean_h == 0: return 0.5
        variance = sum((h - mean_h)**2 for h in heights) / len(heights)
        return min(1.0, math.sqrt(variance) / mean_h)

    def get_champion_decay(self):
        if self.champ_active:
            self.champion_age += 1
        else:
            self.champion_age = 0
        return min(1.0, self.champion_age / 10.0)

    def get_strategy_diversity(self):
        dirs = {'R': 0, 'B': 0}
        total = 0
        for manager in (strat_manager, bonmae_manager):
            for road_name, prefix, conv, turns, correct, lives, direction in manager.get_active_strategies():
                if prefix in {"A","B","R","D"}:
                    if direction in ('R','B'):
                        dirs[direction] += 1
                        total += 1
        if total <= 1: return 0.0
        return 1.0 - (abs(dirs['R'] - dirs['B']) / total)

    def get_last_reasoning(self):
        return self.last_reasoning

    def get_stats(self):
        return f"AI 상점:{0} 벌점:{0} 패턴:{self.pat.get_pattern_accuracy():.2f}"

    def save(self, folder="ai_data"):
        os.makedirs(folder, exist_ok=True)
        self.pat.save(os.path.join(folder,"patterns.pkl"))
        self.ind.save(os.path.join(folder,"indicators.pkl"))
        self.rule_engine.save(os.path.join(folder,"rules.pkl"))

    def load(self, folder="ai_data"):
        if not os.path.exists(folder): return False
        ok = self.pat.load(os.path.join(folder,"patterns.pkl"))
        ok &= self.ind.load(os.path.join(folder,"indicators.pkl"))
        ok &= self.rule_engine.load(os.path.join(folder,"rules.pkl"))
        return ok


# ======================== FTRL + 톰슨 샘플링 + 경험 재생 ========================
class FeatureExtractorV2_56:
    DIM = 56

    @staticmethod
    def extract(ai, seq, sys_pick, sys_wilson, loss_streak):
        base_ai = ai.ai
        pat = base_ai.pat
        ind = base_ai.ind
        rule_engine = base_ai.rule_engine

        probR = pat.get_prob(seq, 'R')
        probB = pat.get_prob(seq, 'B')
        diff = abs(probR - probB)
        _, agree = base_ai.get_ind_consensus()
        heights = base_ai.get_heights(seq)
        regime = 1.0 if (len(heights) >= 10 and max(heights[-10:]) - min(heights[-10:]) >= 3) else 0.0
        streak = min(base_ai.get_streak(seq), 5)
        self_acc = base_ai.get_self_acc()
        pattern_acc = pat.get_pattern_accuracy()
        recent_sys_acc = base_ai.get_recent_sys_acc()
        rule_count = min(len(rule_engine.active_rules), 5)
        momentum = base_ai.get_momentum(seq)
        volatility = base_ai.get_volatility(seq)
        champ_decay = base_ai.get_champion_decay()
        diversity = base_ai.get_strategy_diversity()

        scores = [ind.adaptive_score(name) for name in ind.ind]
        ind_mean = np.mean(scores) if scores else 0.5
        ind_std = np.std(scores) if scores else 0.0
        ind_max = max(scores) if scores else 0.5

        violations = sum(1 for r in base_ai.get_last_reasoning() if '위반' in r)

        champ_active = 1.0 if base_ai.champ_active else 0.0
        champ_dir = 0.0
        if base_ai.champ_pred is not None and sys_pick is not None:
            champ_dir = 1.0 if base_ai.champ_pred == sys_pick else -1.0

        sys_onehot = [1.0, 0.0] if sys_pick == '1' else ([0.0, 1.0] if sys_pick == '2' else [0.0, 0.0])
        pattern_pred = '1' if probR >= probB else '2'
        conflict = 1.0 if (sys_pick and ((probR >= 0.6 or probB >= 0.6) and pattern_pred != sys_pick)) else 0.0
        loss_streak_norm = min(loss_streak, 10) / 10.0

        base_features = [
            probR, probB, diff, agree,
            regime, streak, self_acc, pattern_acc, recent_sys_acc,
            rule_count, momentum, volatility, champ_decay, diversity,
            ind_mean, ind_std, ind_max,
            violations, champ_active, champ_dir,
            conflict, loss_streak_norm,
            sys_onehot[0], sys_onehot[1],
            sys_wilson if sys_wilson is not None else 0.5
        ]  # 25개

        seq_recent5 = seq[-5:] if len(seq) >= 5 else seq
        seq_recent10 = seq[-10:] if len(seq) >= 10 else seq
        seq_recent20 = seq[-20:] if len(seq) >= 20 else seq

        r_rate5 = sum(1 for x in seq_recent5 if x == 'R') / max(len(seq_recent5), 1)
        r_rate10 = sum(1 for x in seq_recent10 if x == 'R') / max(len(seq_recent10), 1)
        r_rate20 = sum(1 for x in seq_recent20 if x == 'R') / max(len(seq_recent20), 1)

        if len(seq) >= 5:
            changes5 = sum(1 for i in range(len(seq)-5, len(seq)-1) if seq[i] != seq[i+1]) / 4.0
        else:
            changes5 = 0.0
        if len(seq) >= 10:
            changes10 = sum(1 for i in range(len(seq)-10, len(seq)-1) if seq[i] != seq[i+1]) / 9.0
        else:
            changes10 = 0.0
        if len(seq) >= 20:
            changes20 = sum(1 for i in range(len(seq)-20, len(seq)-1) if seq[i] != seq[i+1]) / 19.0
        else:
            changes20 = 0.0

        max_runR = max((len(list(g)) for k, g in itertools.groupby(seq_recent20) if k == 'R'), default=0) / 10.0
        max_runB = max((len(list(g)) for k, g in itertools.groupby(seq_recent20) if k == 'B'), default=0) / 10.0

        recent_heights = heights[-10:] if len(heights) >= 10 else heights
        mean_h = (np.mean(recent_heights) / 5.0) if recent_heights else 0.0
        std_h = (np.std(recent_heights) / 5.0) if recent_heights else 0.0

        if len(heights) >= 5:
            x = np.arange(5)
            y = np.array(heights[-5:])
            slope = np.polyfit(x, y, 1)[0] if len(set(y)) > 1 else 0.0
        else:
            slope = 0.0
        slope_norm = np.clip(slope / 2.0, -1.0, 1.0)

        seq_stats = [
            r_rate5, r_rate10, r_rate20,          # 3
            changes5, changes10, changes20,       # 3
            max_runR, max_runB,                   # 2
            mean_h, std_h, slope_norm             # 3
        ]  # 11개

        # -------- 흐름 특성 (6개) --------
        p_rate_10 = sum(1 for x in seq_recent10 if x == 'R') / max(len(seq_recent10), 1)
        b_rate_10 = 1.0 - p_rate_10
        switches_10 = sum(1 for i in range(len(seq_recent10)-1) if seq_recent10[i] != seq_recent10[i+1]) / max(len(seq_recent10)-1, 1)
        max_runR_5 = max((len(list(g)) for k, g in itertools.groupby(seq_recent5) if k == 'R'), default=0) / 5.0
        max_runB_5 = max((len(list(g)) for k, g in itertools.groupby(seq_recent5) if k == 'B'), default=0) / 5.0
        streak_current = min(base_ai.get_streak(seq), 5) / 5.0

        flow_features = [
            p_rate_10, b_rate_10, switches_10,
            max_runR_5, max_runB_5, streak_current
        ]  # 6개

        pattern_active = {'A': 0, 'B': 0, 'R': 0, 'D': 0}
        pattern_acc_dict = {'A': 0.0, 'B': 0.0, 'R': 0.0, 'D': 0.0}
        pattern_turns = {'A': 0, 'B': 0, 'R': 0, 'D': 0}
        for mgr in (strat_manager, bonmae_manager):
            for road_name, pr, conv, turns, correct, lives, direction in mgr.get_active_strategies():
                if pr in pattern_active and turns > 0:
                    if turns > pattern_turns[pr]:
                        pattern_active[pr] = 1
                        pattern_acc_dict[pr] = correct / turns
                        pattern_turns[pr] = turns

        pat_features = []
        for p in ['A', 'B', 'R', 'D']:
            pat_features.append(pattern_active[p])
            pat_features.append(pattern_acc_dict[p])  # 8개

        active_ind_count = sum(1 for name in ind.ind if ind.ind[name]['pred'] is not None)
        ind_active_ratio = active_ind_count / max(len(ind.ind), 1)  # 1개

        champ_age = min(base_ai.champion_age, 20) / 20.0
        champ_acc = 0.0
        if base_ai.champ_active and champion.get('name'):
            for mgr in (strat_manager, bonmae_manager):
                for road_name, pr, conv, turns, correct, lives, direction in mgr.get_active_strategies():
                    if road_name == champion['name'] and turns > 0:
                        champ_acc = correct / turns
                        break  # 2개

        recent_succ = list(ai.engine.recent_successes)
        recent_errs = list(ai.engine.recent_errors)
        go_rate = len(recent_succ) / max(len(recent_succ), 1)
        go_acc = np.mean(recent_succ) if recent_succ else 0.5
        err_mean = np.mean(recent_errs) if recent_errs else 0.0  # 3개

        all_features = np.array(
            base_features +          # 25
            seq_stats +              # 11 -> 36
            flow_features +          # 6 -> 42
            pat_features +           # 8 -> 50
            [ind_active_ratio] +     # 1 -> 51
            [champ_age, champ_acc] + # 2 -> 53
            [go_rate, go_acc, err_mean], # 3 -> 56
            dtype=np.float32
        )
        return all_features


class FTRLProximal:
    def __init__(self, dim, alpha=0.1, beta=1.0, l1=0.01, l2=0.01):
        self.dim = dim
        self.alpha = alpha
        self.beta = beta
        self.l1 = l1
        self.l2 = l2
        self.z = np.zeros(dim, dtype=np.float32)
        self.n = np.zeros(dim, dtype=np.float32)
        self.w = np.zeros(dim, dtype=np.float32)

    def predict(self, x):
        logit = np.dot(x, self.w)
        return 1.0 / (1.0 + np.exp(-logit))

    def update(self, x, y):
        p = self.predict(x)
        g = (p - y) * x
        sigma = (np.sqrt(self.n + g**2) - np.sqrt(self.n)) / self.alpha
        self.z += g - sigma * self.w
        self.n += g**2
        for i in range(self.dim):
            if abs(self.z[i]) <= self.l1:
                self.w[i] = 0.0
            else:
                sign = 1.0 if self.z[i] > 0 else -1.0
                self.w[i] = - (self.z[i] - sign * self.l1) / ((self.beta + np.sqrt(self.n[i])) / self.alpha + self.l2)


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, features, label):
        self.buffer.append((features.copy(), label))

    def sample(self, batch_size=200):
        if len(self.buffer) < batch_size:
            return list(self.buffer)
        return random.sample(self.buffer, batch_size)

    def retrain(self, predictor, epochs=20):
        if len(self.buffer) < 50:
            return
        for _ in range(epochs):
            batch = self.sample(200)
            for x, y in batch:
                predictor.update(x, y)


class DecisionEngine:
    def __init__(self, dim):
        self.success_predictor = FTRLProximal(dim, alpha=0.05, l1=0.005, l2=0.02)
        self.env_predictor = FTRLProximal(dim, alpha=0.05, l1=0.005, l2=0.02)
        self.recent_errors = deque(maxlen=50)
        self.recent_successes = deque(maxlen=50)
        self.threshold = 0.55
        self.threshold_min = 0.50
        self.threshold_max = 0.80
        self.threshold_alpha = 0.05
        self.base_confidence = 10.0
        self.consecutive_passes = 0
        self.force_go_after = 3
        self.champion_just_died = False

    def decide(self, features, seq, ai_instance):
        if self.champion_just_died:
            self.champion_just_died = False
            self.consecutive_passes += 1
            return 'PASS', '[챔피언 사망 직후] 강제 PASS'

        if ai_instance.paranoia_remaining > 0:
            self.threshold = min(0.80, self.threshold + 0.10)
            ai_instance.paranoia_remaining -= 1

        consecutive_losses = 0
        for r in reversed(self.recent_successes):
            if r == 0: consecutive_losses += 1
            else: break

        if consecutive_losses == 0:
            dynamic_confidence = self.base_confidence * 1.2
            self.force_go_after = 4
        else:
            dynamic_confidence = self.base_confidence * (1.0 - 0.1 * consecutive_losses)
            self.force_go_after = max(2, 5 - consecutive_losses)

        if consecutive_losses >= 3:
            p_hat = self.success_predictor.predict(features)
            if p_hat >= 0.85:
                action = 'GO'
                reason = f'[3연패 돌파] 고확률 GO (p={p_hat:.2f})'
                self.consecutive_passes = 0
                return action, reason
            else:
                action = 'PASS'
                reason = '[3연패 방어벽] 강제 PASS'
                self.consecutive_passes += 1
                return action, reason

        p_hat = self.success_predictor.predict(features)

        if len(self.recent_errors) > 0:
            mae = np.mean(self.recent_errors)
            confidence = dynamic_confidence / (1.0 + mae * 5)
        else:
            confidence = dynamic_confidence

        if consecutive_losses >= 2:
            confidence *= (1.0 + 0.5 * consecutive_losses)

        alpha = p_hat * confidence + 1
        beta = (1 - p_hat) * confidence + 1
        sampled_prob = np.random.beta(alpha, beta)

        if self.consecutive_passes >= self.force_go_after:
            action = 'GO'
            reason = f'[강제GO] {self.force_go_after}연속 PASS 탈출'
            self.consecutive_passes = 0
            return action, reason

        lookahead_gain = 0.0
        if sampled_prob < self.threshold:
            lookahead_gain = self._compute_lookahead(features, seq, ai_instance)

        if sampled_prob + lookahead_gain >= self.threshold:
            action = 'GO'
            reason = f'GO (p={p_hat:.2f}, samp={sampled_prob:.2f}, LA={lookahead_gain:.2f}, thr={self.threshold:.2f})'
            self.consecutive_passes = 0
        else:
            action = 'PASS'
            reason = f'PASS (p={p_hat:.2f}, samp={sampled_prob:.2f}, LA={lookahead_gain:.2f}, thr={self.threshold:.2f})'
            self.consecutive_passes += 1
        return action, reason

    def _compute_lookahead(self, features, seq, ai_instance):
        if len(seq) < 3:
            return 0.0
        p_result1 = self.env_predictor.predict(features)
        if p_result1 < 0.5:
            entropy = -p_result1*np.log(p_result1+1e-9) - (1-p_result1)*np.log(1-p_result1+1e-9)
        else:
            entropy = 1.0
        p_hat = self.success_predictor.predict(features)
        return (1.0 - p_hat) * entropy * 0.3

    def update(self, features, actual, sys_pick):
        if sys_pick is None:
            return
        go_success = 1.0 if (sys_pick == actual) else 0.0
        p_hat = self.success_predictor.predict(features)
        self.success_predictor.update(features, go_success)
        self.recent_errors.append(abs(p_hat - go_success))
        self.recent_successes.append(go_success)

        if len(self.recent_successes) >= 10:
            hit_rate = np.mean(list(self.recent_successes)[-10:])
            error = 0.55 - hit_rate
            self.threshold += self.threshold_alpha * error
            self.threshold = np.clip(self.threshold, self.threshold_min, self.threshold_max)

        if len(self.recent_successes) >= 20:
            hit_rate_20 = np.mean(list(self.recent_successes)[-20:])
            if hit_rate_20 > 0.60:
                self.threshold = max(self.threshold_min, self.threshold - 0.03)
            elif hit_rate_20 < 0.45:
                self.threshold = min(self.threshold_max, self.threshold + 0.03)

        env_label = 1.0 if actual == '1' else 0.0
        self.env_predictor.update(features, env_label)


class UpgradedAI:
    def __init__(self, base_ai):
        self.ai = base_ai
        self.engine = DecisionEngine(dim=FeatureExtractorV2_56.DIM)
        self.last_reasoning = []
        self.replay_buffer = ReplayBuffer(capacity=10000)
        self.shoe_decisions = []
        self.streak_analyzed = False
        self.paranoia_remaining = 0

    def make_decision(self, seq, sys_pick=None, sys_wilson=None, loss_streak=0, force_go=False):
        if self.ai.champ_active and self.ai.champ_pred is not None:
            return 'GO'
        if force_go:
            self.last_reasoning = ['[강제GO] 복구 모드 탈출 or 4연패 탈출']
            return 'GO'
        features = FeatureExtractorV2_56.extract(self, seq, sys_pick, sys_wilson, loss_streak)
        action, reason = self.engine.decide(features, seq, self)
        self.last_reasoning = [reason]
        return action

    def record(self, ai_action, sys_pick, actual, seq_before, sys_wilson=None):
        for name in self.ai.ind.ind:
            pred = self.ai.ind.ind[name]['pred']
            if pred is not None:
                self.ai.ind.record(name, pred == actual)
        probR = self.ai.pat.get_prob(seq_before, 'R')
        self.ai.pat.record_prediction(probR, actual)
        if ai_action == 'GO' and sys_pick is not None:
            self.ai.self_hist.append(1 if sys_pick == actual else 0)
        if sys_pick is not None:
            self.ai.record_sys_result(sys_pick == actual)
        if ai_action == 'GO' and sys_pick != actual:
            for rule in self.ai.rule_engine.active_rules:
                if self.ai.rule_engine._check_rule_holds(rule, seq_before):
                    self.ai.rule_engine.on_rule_broken(rule, seq_before)

        if not (self.ai.champ_active and self.ai.champ_pred is not None):
            features = FeatureExtractorV2_56.extract(self, seq_before, sys_pick, sys_wilson, 0)
            go_success = 1.0 if (sys_pick == actual) else 0.0
            self.engine.update(features, actual, sys_pick)
            self.replay_buffer.push(features, go_success)
            self.shoe_decisions.append({
                'features': features,
                'ai_action': ai_action,
                'sys_pick': sys_pick,
                'actual': actual,
                'go_success': go_success
            })

            if len(self.engine.recent_successes) % 100 == 0:
                print(f"[턴 {len(self.engine.recent_successes)}] Replay Retraining...")
                self.replay_buffer.retrain(self.engine.success_predictor, epochs=20)
                print(f"재학습 완료 (버퍼 크기: {len(self.replay_buffer.buffer)})")

    def reflect_on_streak(self):
        if self.streak_analyzed:
            return
        self.streak_analyzed = True
        cs = pick_stats['cur_streak']
        if cs < 7:
            return
        recent_decisions = self.shoe_decisions[-cs:] if len(self.shoe_decisions) >= cs else self.shoe_decisions.copy()
        print("\n" + "="*60)
        print(f"🛑 {cs}연패 발생! 강력 반성 분석 시작")
        print(f"   마지막 연패 구간: {len(recent_decisions)}개 판단")
        punish_count = 0
        for i, d in enumerate(recent_decisions):
            if d['ai_action'] == 'GO' and d['go_success'] == 0:
                for _ in range(15):
                    self.engine.success_predictor.update(d['features'], 0.0)
                for _ in range(5):
                    self.replay_buffer.push(d['features'], 0.0)
                punish_count += 1
                if i == 2:
                    p_hat = self.engine.success_predictor.predict(d['features'])
                    print(f"   💡 5연패 직전 판단: 예측 확률 {p_hat:.3f} (PASS했더라면...)")

        print(f"   총 {punish_count}개 잘못된 GO를 발견하고 집중 학습 완료")
        print("   경험 재생 버퍼 재학습 시작...")
        self.replay_buffer.retrain(self.engine.success_predictor, epochs=10)
        print("   재학습 완료")

        self.paranoia_remaining = 10
        self.engine.threshold = min(0.80, self.engine.threshold + 0.10)
        print(f"   편집증 모드 발동! (10턴간 threshold +0.10, 현재 threshold={self.engine.threshold:.3f})")
        print("="*60 + "\n")

    def get_stats(self):
        return self.ai.get_stats()

    def get_last_reasoning(self):
        return self.last_reasoning

    def save(self, folder="ai_data"):
        self.ai.save(folder)
        os.makedirs(folder, exist_ok=True)
        data = {
            'success_w': self.engine.success_predictor.w,
            'success_z': self.engine.success_predictor.z,
            'success_n': self.engine.success_predictor.n,
            'env_w': self.engine.env_predictor.w,
            'env_z': self.engine.env_predictor.z,
            'env_n': self.engine.env_predictor.n,
            'threshold': self.engine.threshold,
            'recent_errors': list(self.engine.recent_errors),
            'recent_successes': list(self.engine.recent_successes),
            'consecutive_passes': self.engine.consecutive_passes,
            'replay_buffer': list(self.replay_buffer.buffer),
            'shoe_decisions': self.shoe_decisions
        }
        pickle.dump(data, open(os.path.join(folder, "upgraded_engine.pkl"), 'wb'))

    def load(self, folder="ai_data"):
        if not os.path.exists(folder):
            return False
        ok = self.ai.load(folder)
        try:
            data = pickle.load(open(os.path.join(folder, "upgraded_engine.pkl"), 'rb'))
            self.engine.success_predictor.w = data['success_w']
            self.engine.success_predictor.z = data['success_z']
            self.engine.success_predictor.n = data['success_n']
            self.engine.env_predictor.w = data['env_w']
            self.engine.env_predictor.z = data['env_z']
            self.engine.env_predictor.n = data['env_n']
            self.engine.threshold = data['threshold']
            self.engine.recent_errors = deque(data['recent_errors'], maxlen=50)
            self.engine.recent_successes = deque(data['recent_successes'], maxlen=50)
            self.engine.consecutive_passes = data['consecutive_passes']
            if 'replay_buffer' in data:
                self.replay_buffer.buffer = deque(data['replay_buffer'], maxlen=10000)
            if 'shoe_decisions' in data:
                self.shoe_decisions = data['shoe_decisions']
            return True
        except:
            return False

    def __getattr__(self, name):
        return getattr(self.ai, name)


# -------- 기존 전략 시스템 (원본 그대로) --------
def build_columns(seq):
    cols = []
    current = []
    for s in seq:
        if not current:
            current.append(s)
        elif s == current[-1]:
            current.append(s)
        else:
            cols.append(current)
            current = [s]
    if current:
        cols.append(current)
    return cols

def build_china_road(cols, gap):
    road_cols = []
    for cur_col in range(len(cols)):
        compare_col = cur_col - gap
        cur_height = len(cols[cur_col])
        road_col = []
        if compare_col < 0:
            road_cols.append(road_col)
            continue
        compare_height = len(cols[compare_col])
        for h in range(1, cur_height + 1):
            if h == 1:
                prev_height = len(cols[cur_col - 1])
                prev_compare_col = (cur_col - 1) - gap
                if prev_compare_col < 0:
                    continue
                prev_compare_height = len(cols[prev_compare_col])
                road_col.append("R" if prev_height == prev_compare_height else "B")
                continue
            if h < compare_height:
                road_col.append("R")
            elif h == compare_height:
                road_col.append("R")
            elif h == compare_height + 1:
                road_col.append("B")
            else:
                road_col.append("R")
        road_cols.append(road_col)
    return road_cols

def flatten_columns(cols):
    return [v for col in cols for v in col]

def get_input_for(target, pred1, pred2):
    candidates = []
    if pred1 == target:
        candidates.append("1")
    if pred2 == target:
        candidates.append("2")
    return ",".join(candidates) if candidates else "-"

def update_china_results():
    global china_results
    china_results = {}
    if not live: return
    cols = build_columns(live)
    for gap in range(1, 41):
        road = build_china_road(cols, gap)
        flat = flatten_columns(road)
        china_results[gap] = flat

def update_meta_china():
    global meta_china_results
    meta_china_results = {}
    for m in range(1, 41):
        meta_china_results[m] = {}
        if m in china_results and china_results[m]:
            seq = china_results[m]
            cols = build_columns(seq)
            for n in range(1, 41):
                road = build_china_road(cols, n)
                flat = flatten_columns(road)
                meta_china_results[m][n] = flat

def simulate_all():
    global predicted_1, predicted_2, meta_pred_1, meta_pred_2
    for key in (1, 2):
        for m in range(1, 41):
            if key == 1:
                meta_pred_1[m] = {}
            else:
                meta_pred_2[m] = {}
    if not live:
        for gap in range(1, 41):
            predicted_1[gap] = None
            predicted_2[gap] = None
            for m in range(1, 41):
                meta_pred_1[m][gap] = None
                meta_pred_2[m][gap] = None
        return
    temp_live_1 = live + ["1"]
    cols_1 = build_columns(temp_live_1)
    for gap in range(1, 41):
        flat = flatten_columns(build_china_road(cols_1, gap))
        predicted_1[gap] = flat[-1] if flat else None
    for m in range(1, 41):
        road_m = flatten_columns(build_china_road(cols_1, m))
        if not road_m:
            for n in range(1, 41):
                meta_pred_1[m][n] = None
            continue
        meta_cols = build_columns(road_m)
        for n in range(1, 41):
            meta_flat = flatten_columns(build_china_road(meta_cols, n))
            meta_pred_1[m][n] = meta_flat[-1] if meta_flat else None
    temp_live_2 = live + ["2"]
    cols_2 = build_columns(temp_live_2)
    for gap in range(1, 41):
        flat = flatten_columns(build_china_road(cols_2, gap))
        predicted_2[gap] = flat[-1] if flat else None
    for m in range(1, 41):
        road_m = flatten_columns(build_china_road(cols_2, m))
        if not road_m:
            for n in range(1, 41):
                meta_pred_2[m][n] = None
            continue
        meta_cols = build_columns(road_m)
        for n in range(1, 41):
            meta_flat = flatten_columns(build_china_road(meta_cols, n))
            meta_pred_2[m][n] = meta_flat[-1] if meta_flat else None

class BaseStrategy:
    def process_symbol(self, full_seq, new_symbol): raise NotImplementedError
    def get_state(self): raise NotImplementedError
    def get_display_prefix(self): raise NotImplementedError

class PatternA(BaseStrategy):
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        if len(cols) >= 5:
            last5 = cols[-5:]
            if all(len(c) <= 2 for c in last5):
                if not self.active: self.active = True; self.lives = 2; self.turns = 0; self.correct = 0
                self.direction = 'B' if full_seq[-1] == 'R' else 'R'
            elif self.active: self.reset_strategy()
        elif self.active: self.reset_strategy()
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "A"

class PatternB(BaseStrategy):
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = 'B'
        self.correct = 0; self.turns = 0; self.lives = 2; self.p_single_count = 0
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = 'B'; self.correct = 0; self.turns = 0
        self.lives = 2; self.p_single_count = 0
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        if not self.active:
            cols = self.build_columns(full_seq)
            if cols:
                last = cols[-1]; char = last[0]; h = len(last)
                if char == 'R' and h == 1:
                    cnt = 0
                    for c in reversed(cols):
                        if c[0] == 'R' and len(c) == 1:
                            cnt += 1
                        elif c[0] == 'R' and len(c) >= 2:
                            break
                    self.p_single_count = cnt
                elif char == 'R' and h >= 2:
                    self.p_single_count = 0
                if self.p_single_count >= 4:
                    self.active = True; self.direction = 'B'; self.lives = 2; self.turns = 0; self.correct = 0
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "B"

class PatternR(BaseStrategy):
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = 'R'
        self.correct = 0; self.turns = 0; self.lives = 2; self.b_single_count = 0
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = 'R'; self.correct = 0; self.turns = 0
        self.lives = 2; self.b_single_count = 0
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        if not self.active:
            cols = self.build_columns(full_seq)
            if cols:
                last = cols[-1]; char = last[0]; h = len(last)
                if char == 'B' and h == 1:
                    cnt = 0
                    for c in reversed(cols):
                        if c[0] == 'B' and len(c) == 1:
                            cnt += 1
                        elif c[0] == 'B' and len(c) >= 2:
                            break
                    self.b_single_count = cnt
                elif char == 'B' and h >= 2:
                    self.b_single_count = 0
                if self.b_single_count >= 4:
                    self.active = True; self.direction = 'R'; self.lives = 2; self.turns = 0; self.correct = 0
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "R"

class PatternD(BaseStrategy):
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2; self.buffer = []
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0
        self.lives = 2; self.buffer.clear()
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1; self.direction = 'B' if self.direction == 'R' else 'R'
                if self.lives <= 0: self.reset_strategy()
        if not self.active:
            cols = self.build_columns(full_seq)
            self.buffer = [(c[0], len(c)) for c in cols[-3:]]
            if len(self.buffer) == 3 and all(h >= 2 for _, h in self.buffer):
                self.active = True; self.lives = 2; self.turns = 0; self.correct = 0
                self.direction = self.buffer[-1][0]
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "D"

class Bollinger(BaseStrategy):
    PERIOD = 14; K = 2.0
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD: self.active = False; return
        ma = sum(heights[-self.PERIOD:]) / self.PERIOD
        variance = sum((h - ma) ** 2 for h in heights[-self.PERIOD:]) / self.PERIOD
        stddev = math.sqrt(variance)
        upper = ma + (self.K * stddev); lower = ma - (self.K * stddev)
        price = heights[-1]; last_dir = cols[-1][0]
        if price > upper: self.direction = last_dir; self.active = True
        elif price < lower: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "BOL"

class RSIStrategy(BaseStrategy):
    PERIOD = 14; OVERBOUGHT = 70; OVERSOLD = 30
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD + 1: self.active = False; return
        changes = [heights[i] - heights[i-1] for i in range(1, len(heights))]
        gains = [c if c > 0 else 0 for c in changes[-self.PERIOD:]]
        losses = [-c if c < 0 else 0 for c in changes[-self.PERIOD:]]
        avg_gain = sum(gains) / self.PERIOD; avg_loss = sum(losses) / self.PERIOD
        if avg_loss == 0: rsi = 100.0
        else: rs = avg_gain / avg_loss; rsi = 100.0 - (100.0 / (1.0 + rs))
        last_dir = cols[-1][0]
        if rsi > self.OVERBOUGHT: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        elif rsi < self.OVERSOLD: self.direction = last_dir; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "RSI"

class Stochastic(BaseStrategy):
    PERIOD = 14; OVERBOUGHT = 80; OVERSOLD = 20
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD: self.active = False; return
        recent = heights[-self.PERIOD:]; high, low = max(recent), min(recent)
        if high == low: k = 50.0
        else: k = ((heights[-1] - low) / (high - low)) * 100.0
        last_dir = cols[-1][0]
        if k > self.OVERBOUGHT: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        elif k < self.OVERSOLD: self.direction = last_dir; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "STOCH"

class CCI(BaseStrategy):
    PERIOD = 14; OVERBOUGHT = 100; OVERSOLD = -100
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD: self.active = False; return
        typical = heights[-1]
        sma = sum(heights[-self.PERIOD:]) / self.PERIOD
        mean_dev = sum(abs(h - sma) for h in heights[-self.PERIOD:]) / self.PERIOD
        if mean_dev == 0: cci = 0.0
        else: cci = (typical - sma) / (0.015 * mean_dev)
        last_dir = cols[-1][0]
        if cci > self.OVERBOUGHT: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        elif cci < self.OVERSOLD: self.direction = last_dir; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "CCI"

class MACD(BaseStrategy):
    SHORT = 5; LONG = 10; SIGNAL = 5
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def ema(self, data, period):
        if len(data) < period: return sum(data)/len(data)
        multiplier = 2/(period+1)
        ema = sum(data[:period])/period
        for price in data[period:]:
            ema = (price - ema) * multiplier + ema
        return ema
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.LONG: self.active = False; return
        ema_short = self.ema(heights, self.SHORT)
        ema_long = self.ema(heights, self.LONG)
        macd_line = ema_short - ema_long
        macd_hist = [self.ema(heights[:i+1], self.SHORT) - self.ema(heights[:i+1], self.LONG) for i in range(self.LONG, len(heights))]
        if len(macd_hist) < self.SIGNAL: signal = macd_line
        else: signal = sum(macd_hist[-self.SIGNAL:]) / self.SIGNAL
        last_dir = cols[-1][0]
        if macd_line > signal: self.direction = last_dir; self.active = True
        elif macd_line < signal: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "MACD"

class ADX(BaseStrategy):
    PERIOD = 14
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD + 1: self.active = False; return
        changes = [heights[i] - heights[i-1] for i in range(-self.PERIOD+1, 0)]
        pdm = sum(c for c in changes if c > 0)
        ndm = sum(-c for c in changes if c < 0)
        tr = pdm + ndm + abs(changes[-1])
        if tr == 0: self.active = False; return
        di_plus = (pdm / tr) * 100
        di_minus = (ndm / tr) * 100
        last_dir = cols[-1][0]
        if di_plus > di_minus: self.direction = last_dir; self.active = True
        elif di_minus > di_plus: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "ADX"

class ROC(BaseStrategy):
    PERIOD = 10
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD + 1: self.active = False; return
        old = heights[-self.PERIOD-1]
        new = heights[-1]
        if old == 0: roc = 0
        else: roc = ((new - old) / old) * 100
        last_dir = cols[-1][0]
        if roc > 0: self.direction = last_dir; self.active = True
        elif roc < 0: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "ROC"

class Donchian(BaseStrategy):
    PERIOD = 20
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD: self.active = False; return
        high = max(heights[-self.PERIOD:])
        low = min(heights[-self.PERIOD:])
        price = heights[-1]; last_dir = cols[-1][0]
        if price == high: self.direction = last_dir; self.active = True
        elif price == low: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "DON"

class ZScore(BaseStrategy):
    PERIOD = 14
    def __init__(self, road_key=None):
        self.road_key = road_key; self.active = False; self.direction = None
        self.correct = 0; self.turns = 0; self.lives = 2
    def set_road_key(self, key): self.road_key = key
    def reset_strategy(self):
        self.active = False; self.direction = None; self.correct = 0; self.turns = 0; self.lives = 2
    def build_columns(self, full_seq):
        if not full_seq: return []
        cols = []; cur = [full_seq[0]]
        for s in full_seq[1:]:
            if s == cur[-1]: cur.append(s)
            else: cols.append(cur); cur = [s]
        cols.append(cur); return cols
    def process_symbol(self, full_seq, new_symbol):
        if not full_seq: self.reset_strategy(); return
        if self.active and self.direction is not None:
            self.turns += 1
            if new_symbol == self.direction: self.correct += 1; self.lives = 2
            else:
                self.lives -= 1
                if self.lives <= 0: self.reset_strategy()
        cols = self.build_columns(full_seq)
        heights = [len(c) for c in cols]
        if len(heights) < self.PERIOD: self.active = False; return
        mean = sum(heights[-self.PERIOD:]) / self.PERIOD
        variance = sum((h - mean) ** 2 for h in heights[-self.PERIOD:]) / self.PERIOD
        stddev = math.sqrt(variance)
        if stddev == 0: self.active = False; return
        z = (heights[-1] - mean) / stddev
        last_dir = cols[-1][0]
        if z > 2: self.direction = 'B' if last_dir == 'R' else 'R'; self.active = True
        elif z < -2: self.direction = last_dir; self.active = True
        else: self.active = False; self.direction = None
    def get_state(self):
        return {'recommend': self.direction if self.active else None, 'active': self.active,
                'correct': self.correct, 'turns': self.turns}
    def get_display_prefix(self): return "ZSC"

class StrategyManager:
    def __init__(self):
        self.registry = defaultdict(list)
        self.prev_length = {}
    def register(self, road_key, strategy):
        strategy.set_road_key(road_key)
        self.registry[road_key].append(strategy)
        if road_key not in self.prev_length:
            self.prev_length[road_key] = 0
    def init_all_roads(self):
        tech_classes = (Bollinger, RSIStrategy, Stochastic, CCI, MACD, ADX, ROC, Donchian, ZScore)
        for strat_class in tech_classes:
            for gap in range(1, 41): self.register(("china", gap), strat_class())
            for m in range(1, 41):
                for n in range(1, 41): self.register(("meta", m, n), strat_class())
        pattern_classes = (PatternA, PatternB, PatternR, PatternD)
        for strat_class in pattern_classes:
            for gap in range(1, 41): self.register(("china", gap), strat_class())
            for m in range(1, 41):
                for n in range(1, 41): self.register(("meta", m, n), strat_class())
    def init_bonmae_roads(self):
        tech_classes = (Bollinger, RSIStrategy, Stochastic, CCI, MACD, ADX, ROC, Donchian, ZScore)
        for strat_class in tech_classes: self.register("live", strat_class())
        pattern_classes = (PatternA, PatternB, PatternR, PatternD)
        for strat_class in pattern_classes: self.register("live", strat_class())
    def feed_new_symbols(self):
        for gap in range(1, 41):
            self._feed_road(("china", gap), china_results.get(gap, []))
        for m in range(1, 41):
            for n in range(1, 41):
                seq = meta_china_results.get(m, {}).get(n, [])
                if seq is None: seq = []
                self._feed_road(("meta", m, n), seq)
    def _feed_road(self, road_key, seq):
        cur_len = len(seq)
        prev_len = self.prev_length.get(road_key, 0)
        if cur_len > prev_len:
            for i in range(prev_len, cur_len):
                full_seq = seq[:i+1]; sym = full_seq[-1]
                for strat in self.registry.get(road_key, []):
                    strat.process_symbol(full_seq, sym)
            self.prev_length[road_key] = cur_len
    def get_active_strategies(self):
        active = []
        for road_key, strats in self.registry.items():
            for strat in strats:
                state = strat.get_state()
                if state['active'] and state['recommend'] is not None:
                    prefix = strat.get_display_prefix()
                    raw = self._convert_to_input(road_key, state['recommend'])
                    if raw in ('-', '?'): conv = (raw,)
                    else: conv = tuple(raw.split(','))
                    if road_key == "live": road_name = f"{prefix}본매"
                    elif road_key[0] == "china": road_name = f"{prefix}{road_key[1]}-0"
                    else: road_name = f"{prefix}{road_key[1]}-{road_key[2]}"
                    active.append((road_name, prefix, conv, state['turns'], state['correct'], strat.lives, state['recommend']))
        return active
    def get_prefix_stats(self, prefix):
        turns = correct = 0
        for strats in self.registry.values():
            for s in strats:
                if s.get_display_prefix() == prefix:
                    turns += s.turns; correct += s.correct
        return turns, correct
    def _convert_to_input(self, road_key, direction):
        if direction in ('WAIT', '?'): return '-'
        if road_key == "live": return "1" if direction == 'R' else "2"
        if road_key[0] == "china":
            gap = road_key[1]; r1 = predicted_1.get(gap); r2 = predicted_2.get(gap)
            if r1 and r2:
                inp = get_input_for(direction, r1, r2)
                return inp if inp != "-" else "?"
            return "?"
        if road_key[0] == "meta":
            m, n = road_key[1], road_key[2]
            r1 = meta_pred_1.get(m, {}).get(n); r2 = meta_pred_2.get(m, {}).get(n)
            if r1 and r2:
                inp = get_input_for(direction, r1, r2)
                return inp if inp != "-" else "?"
            return "?"
        return "?"

strat_manager = StrategyManager(); strat_manager.init_all_roads()
bonmae_manager = StrategyManager(); bonmae_manager.init_bonmae_roads()

def wilson_score(hits, bets, z=1.96, prior_success=50, prior_total=100):
    hits += prior_success; bets += prior_total
    if bets == 0: return 0.5
    p = hits / bets; n = bets
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return center - margin

def get_best_indicator_with_wilson(min_wilson=0.75):
    best_score = -1
    best_dir = None
    for prefix in TECH_PREFIXES:
        for manager in (bonmae_manager, strat_manager):
            for road_name, p, conv, turns, correct, lives, direction in manager.get_active_strategies():
                if p == prefix and len(conv)==1 and conv[0] in ('1','2'):
                    w = wilson_score(correct, turns)
                    if w > best_score:
                        best_score = w
                        best_dir = conv[0]
    if best_score >= min_wilson:
        return best_dir
    return None

champion = {'name': None, 'direction': None, 'converted': None, 'lives': 0, 'road': None}
def clear_champion():
    champion['name'] = None; champion['direction'] = None; champion['converted'] = None
    champion['lives'] = 0; champion['road'] = None

TECH_PREFIXES = ["BOL","RSI","STOCH","CCI","MACD","ADX","ROC","DON","ZSC"]
ALL_PREFIXES = ["A","B","R","D"] + TECH_PREFIXES
indicator_active = {p: False for p in ALL_PREFIXES}
active_indicators = []

def evaluate_consensus(loss_streak=0):
    global indicator_active, active_indicators

    if loss_streak >= 2:
        indicator_best = {}
        for prefix in TECH_PREFIXES:
            candidates = []
            for road_name, p, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
                if p == prefix and len(conv)==1 and conv[0] in ('1','2'):
                    w = wilson_score(correct, turns)
                    candidates.append((conv[0], w))
            for road_name, p, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
                if p == prefix and len(conv)==1 and conv[0] in ('1','2'):
                    w = wilson_score(correct, turns)
                    candidates.append((conv[0], w))
            if candidates:
                best_dir = max(candidates, key=lambda x: x[1])[0]
                best_w = max(candidates, key=lambda x: x[1])[1]
                indicator_best[prefix] = (best_dir, best_w)

        top3 = sorted(indicator_best.items(), key=lambda x: x[1][1], reverse=True)[:3]
        dir_votes = {'1': 0, '2': 0}
        for _, (dir_, _) in top3:
            dir_votes[dir_] += 1

        if max(dir_votes.values()) >= 2:
            agreed_dir = max(dir_votes, key=dir_votes.get)
            for p in ALL_PREFIXES: indicator_active[p] = False
            active_indicators.clear()
            for prefix, _ in top3:
                indicator_active[prefix] = True
                active_indicators.append(prefix)
            return (agreed_dir, 1, "연패합의")
        else:
            return None

    if champion['name'] and champion['road']:
        for road_name, prefix, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
            if road_name == champion['name']:
                raw = conv[0] if conv else None
                if raw in ('1', '2'):
                    champion['direction'] = 'R' if raw == '1' else 'B'
                    champion['converted'] = raw
                    return (champion['converted'], 1, champion['name'])
        for road_name, prefix, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
            if road_name == champion['name']:
                raw = conv[0] if conv else None
                if raw in ('1', '2'):
                    champion['direction'] = 'R' if raw == '1' else 'B'
                    champion['converted'] = raw
                    return (champion['converted'], 1, champion['name'])
        if champion['converted'] is not None:
            return (champion['converted'], 1, champion['name'])
        clear_champion()

    best_overall = None; best_wilson = -1.0
    for prefix in TECH_PREFIXES:
        candidates = []
        for road_name, p, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
            if p == prefix and len(conv)==1 and conv[0] in ('1','2'):
                w = wilson_score(correct, turns); candidates.append((road_name, conv[0], w))
        for road_name, p, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
            if p == prefix and len(conv)==1 and conv[0] in ('1','2'):
                w = wilson_score(correct, turns); candidates.append((road_name, conv[0], w))
        if not candidates: continue
        best_local = max(candidates, key=lambda x: x[2])
        if best_local[2] > best_wilson: best_wilson = best_local[2]; best_overall = best_local

    for p in ALL_PREFIXES: indicator_active[p] = False
    active_indicators.clear()
    for road_name, prefix, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
        if prefix in TECH_PREFIXES: indicator_active[prefix] = True
    for road_name, prefix, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
        if prefix in TECH_PREFIXES: indicator_active[prefix] = True
    active_indicators = [p for p in TECH_PREFIXES if indicator_active[p]]

    if best_overall is None: return None
    return (best_overall[1], 1, best_overall[0])

pick_history = []
pick_stats = {'total': 0, 'hits': 0, 'cur_streak': 0, 'max_streak': 0}
prev_recommendation = None

prev_ai_action = None
prev_sys_pick = None
prev_sys_wilson = None
prev_rb_seq_before = []

stop_betting = False
STOP_ROUND = 58

recovery_mode = False
pending_exit = False
tested_at_3 = False
tested_at_5 = False

undo_snapshots = []

def take_snapshot():
    global ai
    return {
        'live': list(live),
        'pick_history': list(pick_history),
        'pick_stats': dict(pick_stats),
        'stop_betting': stop_betting,
        'recovery_mode': recovery_mode,
        'pending_exit': pending_exit,
        'tested_at_3': tested_at_3,
        'tested_at_5': tested_at_5,
        'champion': champion.copy(),
        'prev_recommendation': prev_recommendation,
        'prev_ai_action': prev_ai_action,
        'prev_sys_pick': prev_sys_pick,
        'prev_sys_wilson': prev_sys_wilson,
        'prev_rb_seq_before': list(prev_rb_seq_before),
        'ai_state': pickle.dumps(ai),
        'strat_manager': pickle.dumps(strat_manager),
        'bonmae_manager': pickle.dumps(bonmae_manager)
    }

def restore_snapshot(snap):
    global ai, live, pick_history, pick_stats, stop_betting, recovery_mode, pending_exit, tested_at_3, tested_at_5
    global champion, prev_recommendation, prev_ai_action, prev_sys_pick, prev_sys_wilson, prev_rb_seq_before
    global strat_manager, bonmae_manager

    live[:] = snap['live']
    pick_history[:] = snap['pick_history']
    pick_stats.clear(); pick_stats.update(snap['pick_stats'])
    stop_betting = snap['stop_betting']
    recovery_mode = snap['recovery_mode']
    pending_exit = snap['pending_exit']
    tested_at_3 = snap['tested_at_3']
    tested_at_5 = snap['tested_at_5']
    champion.clear(); champion.update(snap['champion'])
    prev_recommendation = snap['prev_recommendation']
    prev_ai_action = snap['prev_ai_action']
    prev_sys_pick = snap['prev_sys_pick']
    prev_sys_wilson = snap['prev_sys_wilson']
    prev_rb_seq_before[:] = snap['prev_rb_seq_before']
    ai = pickle.loads(snap['ai_state'])
    strat_manager = pickle.loads(snap['strat_manager'])
    bonmae_manager = pickle.loads(snap['bonmae_manager'])

def add_pick_record(actual_input):
    global pick_stats, tested_at_3, tested_at_5, recovery_mode, pending_exit
    if prev_recommendation is None: return
    rec_dir, rec_cnt, rec_road, was_champion = prev_recommendation
    if rec_dir == 'STOP':
        return
    if rec_dir == 'PASS' or rec_dir == 'RECOVER':
        pick_no = len(pick_history) + 1
        if was_champion:
            pick_history.append((pick_no, "‼️챔피언 패스(버그)", "PASS", "-", "PASS"))
        else:
            pick_history.append((pick_no, "AI 복구중", "PASS", "-", "PASS"))
        return
    pick_no = len(pick_history) + 1
    hit = (rec_dir == actual_input)
    result = "적중" if hit else "미스"
    if was_champion: label = f"챔피언픽 ({rec_road})"
    else: label = f"9지표전략 ({rec_road})"
    direction_str = "R방향" if rec_dir == "1" else "B방향"
    pick_history.append((pick_no, label, direction_str, rec_dir, result))
    pick_stats['total'] += 1
    if hit:
        pick_stats['hits'] += 1; pick_stats['cur_streak'] = 0
        ai.streak_analyzed = False
        tested_at_3 = False
        tested_at_5 = False
        recovery_mode = False
        pending_exit = False
    else:
        pick_stats['cur_streak'] += 1
        if pick_stats['cur_streak'] > pick_stats['max_streak']:
            pick_stats['max_streak'] = pick_stats['cur_streak']
        pending_exit = False

OBSERVE_TURNS = 15

def process_new_symbol(symbol):
    global prev_recommendation
    global prev_ai_action, prev_sys_pick, prev_sys_wilson, prev_rb_seq_before
    global stop_betting, recovery_mode, tested_at_3, tested_at_5, pending_exit

    # 1. 이전 턴 행동 기록
    if prev_ai_action is not None and len(live) >= OBSERVE_TURNS:
        ai.record(prev_ai_action, prev_sys_pick, symbol, prev_rb_seq_before, prev_sys_wilson)

    # 2. 현재 상태 스냅샷 저장
    undo_snapshots.append(take_snapshot())

    rb_seq_before = ['R' if x=='1' else 'B' for x in live]

    # 3. 이전 추천 기록 평가 및 복구 모드 처리
    if prev_recommendation is not None:
        rec_dir, rec_cnt, rec_road, was_champion = prev_recommendation
        
        # 복구 모드 결과 처리 (내부 테스트 → pending_exit 결정)
        if rec_dir == 'RECOVER':
            if prev_sys_pick is not None and prev_sys_pick == symbol:
                pending_exit = True   # 내부 테스트 성공 → 다음 턴 실제 베팅
            else:
                pending_exit = False
        # 일반 베팅 결과 처리
        elif rec_dir != 'PASS' and rec_dir != 'STOP':
            hit = (rec_dir == symbol)
            if was_champion and champion['name']:
                if hit: champion['lives'] = 2
                else:
                    champion['lives'] -= 1
                    if champion['lives'] <= 0:
                        clear_champion()
                        ai.engine.champion_just_died = True
            else:
                if hit and not champion['name']:
                    target_dir = rec_dir
                    best = None; best_turns = -1
                    pattern_prefixes = {"A","B","R","D"}
                    for road_name, prefix, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
                        if prefix in pattern_prefixes and conv and conv[0]==target_dir and turns>best_turns:
                            best_turns=turns; best_conv=conv[0]; best_dir=direction; best_road=road_name
                    for road_name, prefix, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
                        if prefix in pattern_prefixes and conv and conv[0]==target_dir and turns>best_turns:
                            best_turns=turns; best_conv=conv[0]; best_dir=direction; best_road=road_name
                    if best_road:
                        champion['name']=best_road; champion['direction']=best_dir
                        champion['converted']=best_conv; champion['lives']=2; champion['road']=best_road
        add_pick_record(symbol)

    # 4. 라이브 업데이트
    live.append(symbol)
    update_china_results()
    update_meta_china()
    simulate_all()

    live_rb = ['R' if x=='1' else 'B' for x in live]
    bonmae_manager._feed_road("live", live_rb)
    strat_manager.feed_new_symbols()

    ai.ai.update_seq(live_rb)

    # 5. 지표 예측 업데이트
    preds = {}
    for pfx in TECH_PREFIXES:
        for road_name, prefix, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
            if prefix == pfx and len(conv)==1 and conv[0] in ('1','2'):
                preds[pfx] = conv[0]; break
        if pfx not in preds:
            for road_name, prefix, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
                if prefix == pfx and len(conv)==1 and conv[0] in ('1','2'):
                    preds[pfx] = conv[0]; break
    ai.ai.ind.update_preds(preds)

    if champion['name'] and champion['converted']:
        ai.ai.set_champion(True, champion['converted'])
    else:
        ai.ai.set_champion(False)

    # 6. 베팅 로직
    if stop_betting:
        sys_pick = None; best_w = None
        force_go = False
        ai_action = None
        final_pick = None
    else:
        if (len(live) + 1) >= STOP_ROUND and pick_stats['cur_streak'] == 0 and len(live) >= OBSERVE_TURNS:
            stop_betting = True
            sys_pick = None; best_w = None
            force_go = False
            ai_action = None
            final_pick = None
        else:
            if len(live) >= OBSERVE_TURNS:
                sys_rec = evaluate_consensus(loss_streak=pick_stats['cur_streak'])
                sys_pick = sys_rec[0] if sys_rec else None
                best_w = 0.5
                if sys_rec:
                    for road_name, prefix, conv, turns, correct, lives, direction in bonmae_manager.get_active_strategies():
                        if prefix in TECH_PREFIXES and conv and conv[0]==sys_pick:
                            w = wilson_score(correct, turns); best_w = max(best_w, w)
                    for road_name, prefix, conv, turns, correct, lives, direction in strat_manager.get_active_strategies():
                        if prefix in TECH_PREFIXES and conv and conv[0]==sys_pick:
                            w = wilson_score(correct, turns); best_w = max(best_w, w)

                force_go = False
                if pick_stats['cur_streak'] >= 4 and not champion['name'] and not recovery_mode:
                    best_ind = get_best_indicator_with_wilson(min_wilson=0.75)
                    if best_ind is not None:
                        sys_pick = best_ind
                        best_w = 1.0
                        force_go = True

                # ----- 3·5연패 안전장치 -----
                if pick_stats['cur_streak'] == 3 and not tested_at_3:
                    tested_at_3 = True
                    recovery_mode = True
                elif pick_stats['cur_streak'] == 5 and not tested_at_5:
                    tested_at_5 = True
                    recovery_mode = True
                elif pick_stats['cur_streak'] == 0:
                    recovery_mode = False
                    tested_at_3 = False
                    tested_at_5 = False
                    pending_exit = False

                if recovery_mode:
                    current_loss_streak = pick_stats['cur_streak']
                    # sys_pick이 None이면 강제로 방향 배정
                    if sys_pick is None:
                        fallback = get_best_indicator_with_wilson(min_wilson=0.5)
                        if fallback is None:
                            # 최근 결과에 따라 방향 결정
                            fallback = '1' if (live_rb and live_rb[-1] == 'R') else '2'
                        sys_pick = fallback
                        best_w = 0.5

                    # pending_exit 시에는 force_go=True로 반드시 베팅 실행
                    ai_action = ai.make_decision(live_rb, sys_pick=sys_pick, sys_wilson=best_w,
                                                 loss_streak=current_loss_streak,
                                                 force_go=(pending_exit or force_go))

                    if pending_exit:
                        # 내부 테스트 통과 후 실제 베팅
                        final_pick = sys_pick if (ai_action == 'GO' and sys_pick is not None) else None
                        # 복구 모드 완전 종료
                        recovery_mode = False
                        tested_at_3 = False
                        tested_at_5 = False
                        pending_exit = False
                    else:
                        final_pick = None   # 내부 테스트 중

                    prev_ai_action = ai_action
                    prev_sys_pick = sys_pick
                    prev_sys_wilson = best_w
                    prev_rb_seq_before = rb_seq_before

                    if final_pick is not None:
                        is_champ = champion['name'] is not None
                        prev_recommendation = (final_pick, 1, 'System+AI' if ai_action=='GO' else 'System', is_champ)
                    else:
                        prev_recommendation = ('RECOVER', 0, 'AI_RECOVER', False)

                    update_gui_labels()
                    return
                # ----- 일반 진행 -----
                current_loss_streak = pick_stats['cur_streak']
                ai_action = ai.make_decision(live_rb, sys_pick=sys_pick, sys_wilson=best_w,
                                             loss_streak=current_loss_streak, force_go=force_go)
                if ai_action == 'GO' and sys_pick is not None:
                    final_pick = sys_pick
                else:
                    final_pick = None
            else:
                sys_pick = None; best_w = None
                force_go = False
                ai_action = None
                final_pick = None

    prev_ai_action = ai_action
    prev_sys_pick = sys_pick
    prev_sys_wilson = best_w
    prev_rb_seq_before = rb_seq_before

    if stop_betting:
        prev_recommendation = ('STOP', 0, '다음 방 이동', False)
    elif len(live) >= OBSERVE_TURNS:
        if final_pick is not None:
            is_champ = champion['name'] is not None
            prev_recommendation = (final_pick, 1, 'System+AI' if ai_action=='GO' else 'System', is_champ)
        else:
            prev_recommendation = ('PASS', 0, 'AI_PASS', False)
    else:
        prev_recommendation = None

    if pick_stats['cur_streak'] >= 7 and not stop_betting:
        ai.reflect_on_streak()

    update_gui_labels()

def update_gui_labels():
    global gui_state
    total_p = pick_stats['total']
    hits_p = pick_stats['hits']
    acc_p = (hits_p / total_p * 100) if total_p > 0 else 0.0
    gui_state['stat_text'] = f"픽 {total_p} | 맞춤 {hits_p} | 적중률 {acc_p:.0f}%\n최고연패 {pick_stats['max_streak']} | 현재연패 {pick_stats['cur_streak']}"
    live_text = "LIVE: " + "".join(live[-80:])
    gui_state['live_text'] = live_text
    if stop_betting:
        gui_state['pick_text'] = "다음 방"; gui_state['pick_bg'] = "green"; gui_state['pick_fg'] = "white"; gui_state['pick_font_size'] = 44
    elif prev_recommendation is not None:
        rec_dir = prev_recommendation[0]
        if rec_dir == 'RECOVER':
            gui_state['pick_text'] = "복구중"; gui_state['pick_bg'] = "yellow"; gui_state['pick_fg'] = "black"; gui_state['pick_font_size'] = 36
        elif rec_dir == 'PASS':
            gui_state['pick_text'] = "PASS"; gui_state['pick_bg'] = "black"; gui_state['pick_fg'] = "gold"; gui_state['pick_font_size'] = 64
        elif rec_dir == "1":
            gui_state['pick_text'] = "P"; gui_state['pick_bg'] = "#A9D6FF"; gui_state['pick_fg'] = "black"; gui_state['pick_font_size'] = 64
        elif rec_dir == "2":
            gui_state['pick_text'] = "B"; gui_state['pick_bg'] = "#FFB3B3"; gui_state['pick_fg'] = "black"; gui_state['pick_font_size'] = 64
        elif rec_dir == 'STOP':
            gui_state['pick_text'] = "다음 방"; gui_state['pick_bg'] = "green"; gui_state['pick_fg'] = "white"; gui_state['pick_font_size'] = 44
        else:
            gui_state['pick_text'] = "?"; gui_state['pick_bg'] = "black"; gui_state['pick_fg'] = "white"; gui_state['pick_font_size'] = 64
    else:
        gui_state['pick_text'] = ""; gui_state['pick_bg'] = "black"; gui_state['pick_fg'] = "white"; gui_state['pick_font_size'] = 64
def update_gui_labels():
    total_p = pick_stats['total']
    hits_p = pick_stats['hits']
    acc_p = (hits_p / total_p * 100) if total_p > 0 else 0.0
    stat_var.set(f"픽 {total_p} | 맞춤 {hits_p} | 적중률 {acc_p:.0f}%\n최고연패 {pick_stats['max_streak']} | 현재연패 {pick_stats['cur_streak']}")

    live_text = "LIVE: " + "".join(live[-80:])
    live_var.set(live_text)

    if stop_betting:
        pick_var.set("다음 방")
        pick_label.config(bg="green", fg="white", font=("Arial", 44, "bold"))
    elif prev_recommendation is not None:
        rec_dir = prev_recommendation[0]
        if rec_dir == 'RECOVER':
            pick_var.set("복구중")
            pick_label.config(bg="yellow", fg="black", font=("Arial", 36, "bold"))
        elif rec_dir == 'PASS':
            pick_var.set("PASS")
            pick_label.config(bg="black", fg="gold", font=("Arial", 64, "bold"))
        elif rec_dir == "1":
            pick_var.set("P")
            pick_label.config(bg="#A9D6FF", fg="black", font=("Arial", 64, "bold"))
        elif rec_dir == "2":
            pick_var.set("B")
            pick_label.config(bg="#FFB3B3", fg="black", font=("Arial", 64, "bold"))
        elif rec_dir == 'STOP':
            pick_var.set("다음 방")
            pick_label.config(bg="green", fg="white", font=("Arial", 44, "bold"))
        else:
            pick_var.set("?")
            pick_label.config(bg="black", fg="white", font=("Arial", 64, "bold"))
    else:
        pick_var.set("")
        pick_label.config(bg="black", fg="white", font=("Arial", 64, "bold"))

def press1():
    play_sound(SOUND1)
    process_new_symbol("1")
def press2():
    play_sound(SOUND2)
    process_new_symbol("2")

def undo():
    if undo_snapshots:
        snap = undo_snapshots.pop()
        restore_snapshot(snap)
        update_gui_labels()

def reset_all():
    global strat_manager, bonmae_manager, prev_recommendation, pick_history, pick_stats, indicator_active, active_indicators, stop_betting
    global recovery_mode, pending_exit, tested_at_3, tested_at_5, undo_snapshots
    ai.save("ai_data")
    live.clear(); china_results.clear(); predicted_1.clear(); predicted_2.clear()
    meta_china_results.clear(); meta_pred_1.clear(); meta_pred_2.clear()
    clear_champion()
    stop_betting = False
    recovery_mode = False
    pending_exit = False
    tested_at_3 = False
    tested_at_5 = False
    undo_snapshots.clear()
    ai.shoe_decisions.clear()
    ai.streak_analyzed = False
    ai.paranoia_remaining = 0
    strat_manager = StrategyManager(); strat_manager.init_all_roads()
    bonmae_manager = StrategyManager(); bonmae_manager.init_bonmae_roads()
    prev_recommendation = None
    pick_history.clear()
    pick_stats = {'total': 0, 'hits': 0, 'cur_streak': 0, 'max_streak': 0}
    for p in ALL_PREFIXES: indicator_active[p] = False
    active_indicators.clear()
    update_gui_labels()

def run_simulation_70():
    reset_all()
    for _ in range(70):
        pick = random.choice(["1", "2"])
        if pick == "1": press1()
        else: press2()
        root.update()

def on_closing():
    ai.save("ai_data")
    root.destroy()

# ============== GUI ==============
