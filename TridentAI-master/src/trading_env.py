import numpy as np
import pandas as pd
from gymnasium import Env, spaces
from typing import Tuple, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class TridentTradingEnv(Env):

    def __init__(
        self,
        stock_df: pd.DataFrame,
        benchmark_df: pd.DataFrame,
        signals: Tuple[np.ndarray, np.ndarray, np.ndarray],
        sentiment_score: float = 0.0,
        hyperparams: Optional[Dict[str, Any]] = None,
        training_mode: bool = True,
        initial_balance: float = 10000.0,
        transaction_cost_pct: float = 0.001
    ):
        super().__init__()

        # ✅ FIXED: clean 1D series
        self.stock_df = self._ensure_close_series(stock_df)
        self.benchmark_df = self._ensure_close_series(benchmark_df)

        self.gen_signal, self.spec_signal, self.prophet_signal = signals
        self.sentiment = float(sentiment_score)
        self.hyperparams = hyperparams or {}
        self.training_mode = training_mode
        self.initial_balance = float(initial_balance)
        self.transaction_cost_pct = float(transaction_cost_pct)

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.history = [self.initial_balance]
        self.prev_action = 0.0

    # =========================
    # 🔥 CRITICAL FIX FUNCTION
    # =========================
    def _ensure_close_series(self, df):
        """
        Converts any dataframe/array into clean 1D float series
        """

        if isinstance(df, pd.DataFrame):
            if isinstance(df.columns, pd.MultiIndex):
                try:
                    s = df.xs('Close', level=0, axis=1)
                except:
                    s = df.iloc[:, 0]
            else:
                s = df['Close'] if 'Close' in df.columns else df.iloc[:, 0]
        else:
            s = df

        # convert to numpy
        s = np.asarray(s)

        # 🔥 MOST IMPORTANT LINE
        s = s.reshape(-1)

        return pd.Series(s).astype(float).reset_index(drop=True)

    # =========================
    # HELPERS
    # =========================
    def _get_price(self, idx):
        idx = int(np.clip(idx, 0, len(self.stock_df) - 1))
        return float(self.stock_df.iloc[idx])

    def _safe_signal(self, sig, idx):
        if sig is None or len(sig) == 0:
            return 0.0
        idx = int(np.clip(idx, 0, len(sig) - 1))
        val = sig[idx]
        return float(np.asarray(val).reshape(-1)[0])

    def _safe_window(self, start, end):
        start = max(0, start)
        end = min(len(self.stock_df) - 1, end)

        if end < start:
            return np.array([], dtype=float)

        arr = self.stock_df.iloc[start:end+1]
        return np.asarray(arr).reshape(-1)

    # =========================
    # GYM METHODS
    # =========================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.history = [self.initial_balance]
        self.prev_action = 0.0

        return self._get_observation(), {}

    def step(self, action):

        target_alloc = float(np.clip(action[0], 0.0, 1.0))

        price_t = self._get_price(self.current_step)
        total_val = self.balance + (self.shares_held * price_t)

        target_value = total_val * target_alloc
        current_stock_value = self.shares_held * price_t

        shares_needed = (target_value - current_stock_value) / (price_t + 1e-9)
        trade_value = abs(shares_needed * price_t)
        transaction_cost = trade_value * self.transaction_cost_pct

        self.shares_held += shares_needed
        self.balance -= (shares_needed * price_t + transaction_cost)

        self.current_step += 1

        truncated = False
        if self.current_step >= len(self.stock_df) - 1:
            done = True
            price_next = price_t
        else:
            done = False
            price_next = self._get_price(self.current_step)

        if self.training_mode and self.current_step > 300:
            truncated = True

        new_val = self.balance + (self.shares_held * price_next)
        self.history.append(new_val)

        # ===== REWARD =====
        port_ret = np.log(new_val / (total_val + 1e-9)) if total_val > 0 else 0.0
        reward_scale = float(self.hyperparams.get('reward_scale', 100))
        base_reward = port_ret * reward_scale

        market_ret = (price_next - price_t) / (price_t + 1e-9)
        sizing_quality = target_alloc if market_ret > 0 else (1.0 - target_alloc)

        regime_bonus = 0.0
        if abs(market_ret) > self.hyperparams.get('reward_threshold', 0.002):
            regime_bonus = sizing_quality * 0.5

        base_penalty = -0.01
        if self.hyperparams.get('regime') in ["extreme_volatility", "very_high_volatility"]:
            base_penalty = -0.025

        churn_penalty = base_penalty * abs(target_alloc - self.prev_action)

        holding_bonus = 0.0
        if target_alloc > 0.1 and market_ret > 0:
            holding_bonus = 0.5 * reward_scale * market_ret

        wake_up_bonus = 0.05 if target_alloc > 0.05 else 0.0

        self.prev_action = target_alloc

        reward = base_reward + regime_bonus + churn_penalty + holding_bonus + wake_up_bonus

        return self._get_observation(), reward, done or truncated, truncated, {}

    def _get_observation(self):

        if self.current_step >= len(self.stock_df):
            self.current_step = len(self.stock_df) - 1

        current_price = self._get_price(self.current_step)

        if self.current_step > 0:
            prev_price = self._get_price(self.current_step - 1)
            price_return = (current_price - prev_price) / (prev_price + 1e-9)
        else:
            price_return = 0.0

        gen_sig = self._safe_signal(self.gen_signal, self.current_step)
        spec_sig = self._safe_signal(self.spec_signal, self.current_step)
        prophet_sig = self._safe_signal(self.prophet_signal, self.current_step)

        portfolio_value = self.balance + (self.shares_held * current_price)
        allocation = (self.shares_held * current_price) / max(portfolio_value, 1e-9)

        window = self._safe_window(self.current_step - 20, self.current_step)

        if len(window) > 1:
            returns = np.diff(window) / (window[:-1] + 1e-9)
            volatility = float(np.std(returns))
            drift = float((returns > 0).sum() / len(returns))
        else:
            volatility = 0.0
            drift = 0.5

        obs = np.array([
            current_price / 100.0,
            price_return,
            self.sentiment,
            gen_sig,
            spec_sig,
            prophet_sig,
            self.balance / self.initial_balance,
            self.shares_held,
            portfolio_value / self.initial_balance,
            allocation,
            volatility,
            drift
        ], dtype=np.float32)

        return obs

    def render(self, mode='human'):
        price = self._get_price(self.current_step)
        pv = self.balance + (self.shares_held * price)
        print(f"Step {self.current_step}: Price={price:.2f}, Portfolio={pv:.2f}")