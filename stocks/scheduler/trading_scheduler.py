"""Trading Scheduler / Session Controller (PRD §20).

Controls the trading day lifecycle:
1. Pre-market: analysis, watchlist building, strategy preparation
2. Market hours: data monitoring, signal generation, trade execution
3. Pre-close: close positions, cancel orders, generate reports

The scheduler runs the main loop and delegates to components.
"""

from __future__ import annotations

import logging
import random
import time as _time
from datetime import datetime, time, timedelta
from typing import Any

from stocks.core.enums import MarketRegime, OrderSide, OrderStatus, OrderType, Timeframe, TradingMode, TradingPhase
from stocks.core.event_bus import EventBus
from stocks.core.events import ScheduleEvent
from stocks.core.models import Order
from datetime import timedelta

logger = logging.getLogger(__name__)


def _expected_profit_pct(signal: Any) -> float:
    """Expected profit % of a signal (target vs entry), side-aware.

    Signals without a usable target sort last (0.0).
    """
    try:
        entry = float(getattr(signal, "entry_price", 0) or 0)
        target = float(getattr(signal, "target_price", 0) or 0)
        if entry <= 0 or target <= 0:
            return 0.0
        if getattr(signal.side, "name", "") == "SELL":
            return (entry - target) / entry * 100
        return (target - entry) / entry * 100
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


class TradingScheduler:
    """Manages the intraday trading session lifecycle."""

    def __init__(self, config: dict[str, Any], event_bus: EventBus) -> None:
        self.config = config
        self.event_bus = event_bus

        sched = config.get("schedule", {})
        self._pre_market_start = self._parse_time(sched.get("pre_market_start", "08:45"))
        self._market_open = self._parse_time(sched.get("market_open", "09:15"))
        self._pre_close_start = self._parse_time(sched.get("pre_close_start", "15:15"))
        self._market_close = self._parse_time(sched.get("market_close", "15:30"))
        self._post_market_end = self._parse_time(sched.get("post_market_end", "16:00"))

        self._update_interval = config.get("market_data", {}).get("update_interval_seconds", 5)
        self._current_phase = TradingPhase.MARKET_CLOSED
        self._running = False
        self._cycle_count = 0
        self._heartbeat_interval = 12  # Log status every 12 cycles (~60s at 5s interval)
        self._last_trading_date = None  # Track date for daily resets

        # Anti-churn / scheduler guards
        sched_config = config.get("scheduler", {})
        self._max_entries_per_cycle = sched_config.get("max_entries_per_cycle", 1)
        # Hard day budget: at most max_daily_entries fills per day (0 = unlimited).
        # Closed slots are NOT refilled — once the budget is spent, entries stop
        # for the day. Recounted from the journal at pre-market so restarts
        # can't reset it.
        self._max_daily_entries = sched_config.get("max_daily_entries", 0)
        # Per-date override, e.g. {"2026-11-30": 1} — one-off days (late start,
        # low conviction) without changing the normal day budget.
        day_overrides = sched_config.get("max_daily_entries_overrides") or {}
        today_key = datetime.now().date().isoformat()
        self._day_budget_overridden = today_key in day_overrides
        if self._day_budget_overridden:
            self._max_daily_entries = int(day_overrides[today_key])
        self._daily_entries = 0
        self._min_expected_profit_pct = sched_config.get("min_expected_profit_pct", 0.5)
        self._max_open_positions = config.get("risk", {}).get("max_open_positions", 3)
        # Order in which validated signals are attempted each cycle:
        # 'best_first' (default) = highest expected-profit % first,
        # 'random' = shuffled, 'fifo' = legacy watchlist order.
        self._signal_order = sched_config.get("signal_order", "best_first")
        # Timed slot release: before full_access_time only early_max_positions
        # fills (first seconds); at/after it, all max_open_positions slots
        # fill together (1/cycle ≈ all within ~20s).
        self._early_max_positions = sched_config.get("early_max_positions", 0)
        self._full_access_time = self._parse_time(
            sched_config.get("full_access_time", "09:30")
        )
        # Cumulative fills before gate time (closes don't refund them).
        self._early_fills = 0

        # Bullish-day-only gate (2026-10-13): when enabled, new entries are
        # taken only on bullish days — Nifty day-change vs prev close above
        # bullish_day_min_change_pct, plus intraday regime TRENDING_UP when
        # bullish_require_regime_up is set. On bullish days only BUY signals
        # are attempted (SELL blocked) when bullish_buy_only is set. Exits
        # always run; the gate only suppresses entries. Fail-open: missing
        # index data leaves entries allowed (with a warning).
        self._bullish_days_only = sched_config.get("bullish_days_only", False)
        self._bullish_day_min_change_pct = float(
            sched_config.get("bullish_day_min_change_pct", 0.2)
        )
        self._bullish_require_regime_up = sched_config.get("bullish_require_regime_up", True)
        self._bullish_buy_only = sched_config.get("bullish_buy_only", True)
        # When index data is missing we cannot verify the day is bullish.
        # Fail CLOSED by default: trading blind defeats the whole filter.
        self._bullish_fail_closed = sched_config.get("bullish_fail_closed", True)
        self._last_bull_gate: bool | None = None

        # No-entries-before cutoff: block new entries until this time each day
        # (exits still run). Avoids opening-volatility whipsaws where Nifty
        # looks bullish at 09:15 but reverses bearish by 09:30.
        self._no_entries_before = self._parse_time(
            sched_config.get("no_entries_before", "00:00")
        )

        # Position trading controls
        self._square_off_at_pre_close = sched_config.get("square_off_at_pre_close", True)
        self._reset_daily_state_on_new_day = sched_config.get("reset_daily_state_on_new_day", True)
        self._service_origin = sched_config.get("service_origin", "")  # Track which service this scheduler belongs to

        # Post-close cooldown: prevent re-entering a symbol for N minutes after close
        self._cooldown_minutes = sched_config.get("trade_cooldown_minutes", 15)
        self._symbol_cooldown: dict[str, datetime] = {}  # symbol -> cooldown_end

        # Cooldown (minutes) applied to a symbol blocked for insufficient capital,
        # so the bot avoids re-spamming unaffordable orders every cycle.
        self._insufficient_capital_cooldown_min = sched_config.get(
            "insufficient_capital_cooldown_minutes", 30
        )

        # Exit guard: prevent duplicate exit orders for the same symbol
        # within a single scheduler cycle (tracks symbols being exited NOW)
        self._pending_exits: set[str] = set()

        # Time-based cooldown: prevent re-exiting same symbol within N seconds
        self._last_exit_time: dict[str, datetime] = {}
        self._exit_cooldown_seconds = sched_config.get("exit_cooldown_seconds", 60)

        # Free-quantity-only exit guard: for the positional (delivery) service,
        # only allow an exit when the shares being sold have settled to the
        # freely sellable quantity at the broker. Selling T1/T0-unsettled
        # delivery shares risks an exchange auction penalty, so we hold instead.
        self._free_quantity_exit_only = sched_config.get("free_quantity_exit_only", False)

        # Startup hold: block entry signals for N minutes after scheduler start
        # so that the other trading service can open positions first,
        # preventing duplicate symbol trading at market open.
        self._startup_hold_minutes = sched_config.get("startup_hold_minutes", 10)
        self._startup_hold_until: Optional[datetime] = (
            datetime.now() + timedelta(minutes=self._startup_hold_minutes)
            if self._startup_hold_minutes > 0
            else None
        )

        logger.info(
            "Startup hold active: block entries for %d minutes (until %s)",
            self._startup_hold_minutes,
            self._startup_hold_until.strftime("%H:%M:%S") if self._startup_hold_until else "disabled",
        )
        
        # Cross-session cooldown: track last exit time per symbol ACROSS days
        # DISABLED: This was forcing the strategy to take inferior signals from less
        # optimal stocks because the best setups were on cooldown after day-1 losses.
        # self._symbol_last_exit: dict[str, datetime] = {}
        # self._cross_session_cooldown_hours = sched_config.get("cross_session_cooldown_hours", 4)

        logger.info("TradingScheduler initialized (open=%s, close=%s)",
                     self._market_open.strftime("%H:%M"), self._market_close.strftime("%H:%M"))

    @staticmethod
    def _parse_time(time_str: str) -> time:
        """Parse HH:MM string into a time object."""
        return datetime.strptime(time_str, "%H:%M").time()

    def _is_trading_day(self, today: datetime) -> bool:
        """Return True if NSE is open on `today` (weekday, not an exchange holiday).

        NSE is closed on Saturdays, Sundays, and public holidays. The clock-based
        phase logic alone would otherwise treat weekends as a normal trading day
        and run pre-market/reconciliation (which can falsely remove overnight
        delivery holdings when the broker's daily position book is empty before
        the next session).
        """
        if today.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        holidays = self.config.get("schedule", {}).get("nse_holidays", [])
        if today.date().isoformat() in holidays:
            return False
        return True

    def _get_current_phase(self) -> TradingPhase:
        """Determine the current trading phase based on clock time."""
        now = datetime.now()
        today = now.date()

        # NSE does not trade on weekends/holidays — stay closed regardless of clock.
        if not self._is_trading_day(now):
            self._last_trading_date = today
            return TradingPhase.MARKET_CLOSED

        # Reset daily flags when the date rolls over
        if self._last_trading_date != today:
            if self._last_trading_date is not None and self._reset_daily_state_on_new_day:
                logger.info("New trading day detected (%s -> %s), resetting daily state",
                            self._last_trading_date, today)
            elif self._last_trading_date is not None and not self._reset_daily_state_on_new_day:
                logger.info("New trading day detected (%s -> %s), carrying state across days",
                            self._last_trading_date, today)
            self._last_trading_date = today
            self._pre_market_done = False
            self._pre_close_done = False
            self._cycle_count = 0

        # Compare using today's date so boundaries are always current
        pre_market_start = datetime.combine(today, self._pre_market_start)
        market_open = datetime.combine(today, self._market_open)
        pre_close_start = datetime.combine(today, self._pre_close_start)
        market_close = datetime.combine(today, self._market_close)

        if now < pre_market_start:
            return TradingPhase.MARKET_CLOSED
        elif now < market_open:
            return TradingPhase.PRE_MARKET
        elif market_open <= now < market_open + timedelta(minutes=5):
            return TradingPhase.MARKET_OPEN
        elif now < pre_close_start:
            return TradingPhase.MARKET_HOURS
        elif now < market_close:
            return TradingPhase.PRE_CLOSE
        else:
            return TradingPhase.MARKET_CLOSED

    def set_trading_system(self, trading_system: Any) -> None:
        """Set reference to the parent TradingSystem for orchestration."""
        self._system = trading_system

    def run(self, components: list[Any]) -> None:
        """Main loop: runs the trading day from pre-market through close."""
        self._running = True
        self._pre_market_done = False
        self._pre_close_done = False
        logger.info("Scheduler starting main loop...")

        while self._running:
            try:
                new_phase = self._get_current_phase()

                # Handle phase transitions
                if new_phase != self._current_phase:
                    self._on_phase_transition(new_phase)

                # Execute phase logic
                self._execute_phase()

                # Sleep until next cycle
                _time.sleep(self._update_interval)

            except KeyboardInterrupt:
                logger.info("Scheduler interrupted")
                self._running = False
            except Exception:
                logger.exception("Error in scheduler main loop")
                _time.sleep(self._update_interval)

    def _on_phase_transition(self, new_phase: TradingPhase) -> None:
        """Handle transition from one phase to another."""
        old_phase = self._current_phase
        self._current_phase = new_phase
        logger.info("Phase transition: %s -> %s", old_phase.name, new_phase.name)
        self.event_bus.publish(ScheduleEvent(phase=new_phase))

    def _reconcile_positions(self, system: Any) -> None:
        """Compare internal positions with broker and remove ghosts.

        Detects when the user (or another system) manually closes a position
        that the bot still thinks is open. Without this, the bot would try to
        exit a non-existent position and then re-enter it.
        """
        # Only trust broker ghost-detection during an active market session.
        # Outside market hours (and especially on weekends) the broker's daily
        # position book can briefly report empty even though delivery holdings
        # are still validly held — treating that as a 'ghost' removes real
        # overnight positions and books a false P&L. We must not reconcile then.
        if self._current_phase not in (TradingPhase.MARKET_OPEN, TradingPhase.MARKET_HOURS, TradingPhase.PRE_CLOSE):
            logger.info(
                "Reconciliation skipped outside active market session (phase=%s) — "
                "keeping internal positions to avoid false ghost removal",
                self._current_phase.name,
            )
            return

        # Delivery (CNC) positions settle into HOLDINGS, not the daily position
        # book. Reconciling the positional service against the position book
        # would flag every genuinely-held delivery position as a 'ghost' and
        # drop it (booking false P&L). Use holdings for the position_trader
        # service and the position book for intraday.
        is_delivery = self._service_origin == "position_trader"
        if is_delivery:
            broker_positions = system.order_executor.get_broker_holdings()
            broker_source = "holdings"
        else:
            broker_positions = system.order_executor.get_broker_positions()
            broker_source = "position book"
        internal_positions = system.portfolio_manager.get_open_positions()

        if broker_positions is None:
            logger.warning(
                "Reconciliation skipped: broker %s query failed — keeping "
                "internal positions (avoiding false ghost removal / duplicate re-entry)",
                broker_source,
            )
            return

        ghost_count = 0
        for symbol, pos in list(internal_positions.items()):
            broker_qty = broker_positions.get(symbol, 0)
            
            if broker_qty == 0:
                # Broker has no position — user (or someone) closed it
                logger.warning(
                    "RECONCILIATION: Ghost position detected: %s %d shares "
                    "(broker shows 0) — removing from state",
                    symbol, pos.quantity,
                )
                # Record as a zero-P&L close (we don't know the actual exit price)
                system.portfolio_manager.close_position(symbol, pos.current_price, 0.0)
                system.order_executor.release_symbol(symbol)
                # Same post-close cooldown as a strategy exit: a manual close
                # must not re-arm the symbol 4 seconds later (HINDPETRO Sep-10:
                # ghost-removed 09:58:39, re-entered 09:58:43).
                if self._cooldown_minutes > 0:
                    self._symbol_cooldown[symbol] = (
                        datetime.now() + timedelta(minutes=self._cooldown_minutes)
                    )
                    logger.debug(
                        "Intra-day cooldown set for ghost-removed %s: %d min",
                        symbol, self._cooldown_minutes,
                    )
                ghost_count += 1
            elif abs(broker_qty) != abs(pos.quantity):
                # Quantity mismatch — user partially closed or added
                logger.warning(
                    "RECONCILIATION: Quantity mismatch for %s: internal=%d broker=%d",
                    symbol, pos.quantity, broker_qty,
                )
                # Update internal quantity to match broker
                pos.quantity = abs(broker_qty)
        
        if ghost_count > 0:
            logger.warning(
                "Reconciliation complete: removed %d ghost positions", ghost_count
            )
        else:
            logger.debug("Reconciliation complete: all positions match broker")

    def _execute_phase(self) -> None:
        """Delegate to the TradingSystem based on the current phase."""
        if not hasattr(self, '_system') or self._system is None:
            return

        system = self._system

        if self._current_phase == TradingPhase.PRE_MARKET:
            if not self._pre_market_done:
                self._run_pre_market(system)
                self._pre_market_done = True

        elif self._current_phase in (TradingPhase.MARKET_OPEN, TradingPhase.MARKET_HOURS):
            # If we joined mid-session, run pre-market setup first
            if not self._pre_market_done:
                logger.info("Late start detected — running pre-market setup before trading")
                self._run_pre_market(system)
                self._pre_market_done = True
                return  # Start trading on the next cycle
            self._run_market_hours(system)

        elif self._current_phase == TradingPhase.PRE_CLOSE:
            if not self._pre_close_done:
                self._run_pre_close(system)
                self._pre_close_done = True

    def _count_today_opens(self, before: str | None = None) -> int:
        """Count today's OPEN fills from the trade journal (restart-proof).

        If `before` ("HH:MM") is given, only count fills strictly earlier
        than that time. Returns 0 if the journal is missing/unreadable.
        """
        import csv
        from pathlib import Path

        data_dir = self.config.get("system", {}).get("data_dir", "data_store")
        path = Path(data_dir) / "trade_journal.csv"
        today = datetime.now().date().isoformat()
        try:
            with open(path, newline="") as f:
                count = 0
                for row in csv.DictReader(f):
                    if row.get("event") != "OPEN":
                        continue
                    ts = row.get("timestamp") or ""
                    if ts[:10] != today:
                        continue
                    if before is not None and ts[11:16] >= before:
                        continue
                    count += 1
                return count
        except (OSError, ValueError):
            logger.warning("Day-budget recount failed for %s — starting at 0", path)
            return 0

    def _bullish_day_status(self, system: Any) -> tuple[bool, float]:
        """Return (is_bullish_day, nifty_day_change_pct).

        Bullish = Nifty 50 current price vs previous daily close at or above
        bullish_day_min_change_pct. Fail-open (True, 0.0) when index data is
        unavailable so a Yahoo hiccup never silently halts all trading.
        """
        index_symbols = self.config.get("selection", {}).get("index_symbols", ["^NSEI"])
        index_symbol = (index_symbols or ["^NSEI"])[0]
        try:
            current = float(system.market_data_engine.get_current_price(index_symbol) or 0)
            daily = system.market_data_engine.get_dataframe(index_symbol, Timeframe.D1)
            if current <= 0 or daily is None or len(daily) < 2:
                raise ValueError("insufficient index data")
            today = datetime.now().date()
            last_day = daily.index[-1].date() if hasattr(daily.index[-1], "date") else today
            prev_close = float(
                daily["close"].iloc[-2] if last_day == today else daily["close"].iloc[-1]
            )
            if prev_close <= 0:
                raise ValueError("bad prev close")
            day_chg = (current - prev_close) / prev_close * 100
            return day_chg >= self._bullish_day_min_change_pct, day_chg
        except (TypeError, ValueError, IndexError, KeyError, AttributeError) as e:
            if self._bullish_fail_closed:
                logger.error(
                    "Bullish-day check: no usable index data for %s (%s) — FAIL-CLOSED (entries blocked)",
                    index_symbol, e,
                )
                return False, 0.0
            logger.warning(
                "Bullish-day check: no usable index data for %s (%s) — fail-open (entries allowed)",
                index_symbol, e,
            )
            return True, 0.0

    def _run_pre_market(self, system: Any) -> None:
        """Pre-market phase: load data, build watchlist, prepare strategies."""
        logger.info("--- PRE-MARKET PHASE ---")

        # Reset daily state.
        # daily_pnl and risk flags are ALWAYS daily metrics — reset them every day.
        # Peak capital and drawdown monitor only reset for intraday mode
        # (reset_daily_state_on_new_day=true). For positional mode, drawdown is
        # measured across the full multi-day hold.
        system.portfolio_manager.reset_daily_state()
        system.risk_manager.reset_daily_state()
        # Recount today's fills from the journal (restart-proof day budget).
        self._daily_entries = self._count_today_opens()
        self._early_fills = self._count_today_opens(
            before=self._full_access_time.strftime("%H:%M")
        )
        if self._max_daily_entries > 0:
            logger.info(
                "Day entry budget: %d/%d fills used%s",
                self._daily_entries, self._max_daily_entries,
                " (date override)" if self._day_budget_overridden else "",
            )
        if self._reset_daily_state_on_new_day:
            system.drawdown_monitor.reset_daily_state()
        else:
            logger.info(
                "Drawdown monitor carry-over (reset_daily_state_on_new_day=false) — "
                "peak/drawdown persist across session boundary"
            )

        # Check if positional service has its own symbol list
        selection_config = self.config.get("selection", {})
        positional_symbols = selection_config.get("positional_symbols", [])
        
        if self._service_origin == "position_trader" and positional_symbols:
            # Positional service uses its own symbol list
            watchlist = positional_symbols
            logger.info("Positional service using custom watchlist: %d symbols", len(watchlist))
            # Store watchlist for use in market hours
            system.stock_selector._watchlist = watchlist
        else:
            # Load daily data for stock selection scoring (static pool +
            # NSE movers so newcomers have D1 history to score on).
            from stocks.selection.stock_selector import NIFTY50_SYMBOLS
            candidates = list(NIFTY50_SYMBOLS)
            movers_cfg = selection_config.get("movers", {})
            if movers_cfg.get("enabled", False):
                try:
                    from stocks.selection.movers_feed import fetch_movers

                    mv = fetch_movers(
                        max_per_source=int(movers_cfg.get("max_per_source", 15)),
                        min_ltp=float(movers_cfg.get("min_ltp", 50.0)),
                        max_ltp=float(movers_cfg.get("max_ltp", 10000.0)),
                    )
                    extra = [s for lst in mv.values() for s in lst if s not in candidates]
                    candidates.extend(extra)
                    logger.info("Movers pre-load: +%d symbols for daily data", len(extra))
                except Exception:
                    logger.warning("Movers pre-load failed — static pool only", exc_info=True)
            # Include index symbols: the bullish-day gate needs ^NSEI D1 data
            # (previous close), and D1 is only ever loaded here.
            index_symbols_for_daily = self.config.get("selection", {}).get(
                "index_symbols", ["^NSEI"]
            )
            daily_symbols = list(dict.fromkeys(candidates + list(index_symbols_for_daily)))
            logger.info(
                "Loading daily data for %d symbols (%d candidates + %d index)...",
                len(daily_symbols), len(candidates), len(index_symbols_for_daily),
            )
            system.market_data_engine.load_daily_data(daily_symbols)

            # Build watchlist
            system.stock_selector.build_watchlist()
            watchlist = system.stock_selector.watchlist

        # Load intraday data for watchlist + index symbols for regime detection
        index_symbols = self.config.get("selection", {}).get("index_symbols", ["^NSEI"])
        system.market_data_engine.load_historical_data(watchlist + index_symbols)

        # Detect initial market regime
        system.regime_detector.set_market_data(system.market_data_engine)
        system.regime_detector.detect_regime()

        # Initialize analysis components
        system.ai_analysis.set_market_data(system.market_data_engine)
        system.multi_tf.set_market_data(system.market_data_engine)
        system.news_monitor.set_market_data(system.market_data_engine)

        # Load strategies
        system.strategy_engine.load_strategies(system.market_data_engine)

        # Wire report generator
        system.report_generator.set_dependencies(
            system.portfolio_manager, system.performance_monitor
        )

        # --- POSITION RECONCILIATION ---
        # Compare internal state with broker positions to detect manual closes
        # or other bots trading the same account.
        self._reconcile_positions(system)

        # Initial macro refresh at pre-market (non-blocking)
        if hasattr(system, "macro_analyst") and system.macro_analyst is not None:
            try:
                system.macro_analyst.refresh()
            except Exception:
                logger.exception("Pre-market macro refresh failed — continuing")

        logger.info("Pre-market complete. Watchlist: %d symbols", len(watchlist))

    def _run_market_hours(self, system: Any) -> None:
        """Market hours: update data, run strategies, execute trades."""
        self._cycle_count += 1

        # Check if trading should be paused
        if not system.news_monitor.check_conditions():
            return
        if system.drawdown_monitor.is_trading_paused:
            return
        if system.risk_manager.is_daily_loss_breached:
            return

        # Get watchlist - use positional symbols if available for positional service
        selection_config = self.config.get("selection", {})
        positional_symbols = selection_config.get("positional_symbols", [])
        
        if self._service_origin == "position_trader" and positional_symbols:
            watchlist = positional_symbols
        else:
            watchlist = system.stock_selector.watchlist
            
        if not watchlist:
            return

        # Update market data (include index symbols for regime detection)
        index_symbols = self.config.get("selection", {}).get("index_symbols", ["^NSEI"])
        all_symbols = list(set(watchlist + index_symbols))
        system.market_data_engine.update_data(all_symbols)

        # Periodic heartbeat
        if self._cycle_count % self._heartbeat_interval == 0:
            state = system.portfolio_manager.get_state()
            regime = system.regime_detector.current_regime
            logger.info(
                "[heartbeat] cycle=%d | regime=%s | positions=%d | capital=%.0f | daily_pnl=%.2f | scanning %d symbols",
                self._cycle_count, regime.name, state.open_position_count,
                state.total_capital, state.daily_pnl, len(watchlist),
            )

        # Periodic reconciliation with broker (every 50 cycles ≈ 4 min)
        # Catches manual closes and prevents ghost position re-entries
        if self._cycle_count % 50 == 0 and self._cycle_count > 0:
            self._reconcile_positions(system)

        # Update position prices
        for symbol, pos in system.portfolio_manager.get_open_positions().items():
            price = system.market_data_engine.get_current_price(symbol)
            if price > 0:
                system.portfolio_manager.update_position_price(symbol, price)

        # Check drawdown
        dd_level = system.drawdown_monitor.check_drawdown()
        if dd_level == "reduce_size":
            system.position_sizer.set_drawdown_factor(
                system.drawdown_monitor.size_reduction_factor
            )

        # Detect market regime
        system.regime_detector.detect_regime()

        # Periodic macro refresh during market hours
        if hasattr(system, "macro_analyst") and system.macro_analyst is not None:
            if system.macro_analyst.should_refresh():
                try:
                    system.macro_analyst.refresh()
                except Exception:
                    logger.exception("Intraday macro refresh failed — keeping previous context")

        # Run strategies to generate signals
        signals = system.strategy_engine.run_strategies(watchlist)

        # Bullish-day-only gate: entries only on bullish days, BUY side only.
        # Exits below still run; the gate only suppresses entries.
        if self._bullish_days_only:
            bullish_day, day_chg = self._bullish_day_status(system)
            regime = system.regime_detector.current_regime
            gate_open = bullish_day and (regime == MarketRegime.TRENDING_UP or not self._bullish_require_regime_up)
            if self._last_bull_gate is None or gate_open != self._last_bull_gate:
                logger.info(
                    "Bullish-day gate %s (nifty %+.2f%% vs prev close, regime=%s)",
                    "OPEN" if gate_open else "CLOSED", day_chg, regime.name,
                )
                self._last_bull_gate = gate_open
            if not gate_open:
                signals = []  # exits below still run; entries done for now
            elif self._bullish_buy_only:
                before = len(signals)
                signals = [s for s in signals if s.side == OrderSide.BUY]
                if len(signals) != before:
                    logger.debug(
                        "Bullish-day gate: blocked %d SELL signal(s), BUY only",
                        before - len(signals),
                    )

        # Execute signals (with per-entry position limit + throttle)
        # Track entries within this cycle to prevent duplicate signals for same symbol
        entries_this_cycle = 0
        cycle_entry_symbols: set[str] = set()
        commission_per_trade = system.order_executor.commission
        
        # Pre-open block: prevent orders before market open
        now = datetime.now()
        if now.time() < self._market_open:
            logger.debug("Pre-open: skipping signal processing (market opens at %s)", self._market_open)
            return

        # No-entries-before cutoff: block new entries until this time each day
        # (exits still run). Avoids opening-volatility whipsaws where Nifty
        # looks bullish at 09:15 but reverses bearish by 09:30.
        if self._no_entries_before and self._no_entries_before > time(0, 0) and now.time() < self._no_entries_before:
            if not getattr(self, "_no_entries_logged", False):
                logger.info(
                    "No-entries-before cutoff active: entries blocked until %s (exits still run)",
                    self._no_entries_before.strftime("%H:%M"),
                )
                self._no_entries_logged = True
            signals = []  # entries done for now; exits below still run

        # Timed slot release: before gate time, max early_max_positions FILLS
        # total (a fill that closes in seconds does NOT free room for another).
        if self._early_max_positions > 0 and now.time() < self._full_access_time:
            if self._early_fills >= self._early_max_positions:
                entry_cap = 0
            else:
                entry_cap = min(self._early_max_positions, self._max_open_positions)
        else:
            entry_cap = self._max_open_positions

        # Hard day budget: fills used up, including across restarts.
        day_budget_left = (
            max(self._max_daily_entries - self._daily_entries, 0)
            if self._max_daily_entries > 0
            else 1
        )
        if day_budget_left <= 0:
            signals = []  # exits below still run; entries done for the day

        # Signal pick order: 'best_first' sorts validated signals by expected
        # profit % (target vs entry) so the juiciest idea is attempted first
        # instead of watchlist order; 'random' shuffles for fair rotation;
        # 'fifo' keeps legacy order.
        if self._signal_order == "random":
            signals = random.sample(signals, len(signals))
        elif self._signal_order == "best_first":
            signals = sorted(signals, key=_expected_profit_pct, reverse=True)

        for signal in signals:
            # Hard limit: re-check position count before EACH entry
            # (timed gate: entry_cap is 3 before 09:30, full size after)
            open_count = len(system.portfolio_manager.get_open_positions())
            if open_count >= entry_cap:
                break

            # Throttle: max entries per cycle
            if entries_this_cycle >= self._max_entries_per_cycle:
                break

            # Skip duplicate signals for same symbol within this cycle
            if signal.symbol in cycle_entry_symbols:
                continue

            # Positional service: prevent new entries after cutoff hour to give time for positions to develop
            if self._service_origin == "position_trader":
                sched_config = self.config.get("scheduler", {})
                cutoff_hour = sched_config.get("positional_entry_cutoff_hour", 14)
                now = datetime.now()
                cutoff_time = now.replace(hour=cutoff_hour, minute=0, second=0, microsecond=0)
                if now > cutoff_time:
                    logger.debug(
                        "Signal blocked (positional late entry): %s — after %d:00 cutoff",
                        signal.symbol, cutoff_hour,
                    )
                    continue

            # Profitability filter: reject signals where target doesn't cover fees
            if signal.target_price and signal.entry_price > 0:
                if signal.side == OrderSide.BUY:
                    expected_pct = (signal.target_price - signal.entry_price) / signal.entry_price * 100
                else:
                    expected_pct = (signal.entry_price - signal.target_price) / signal.entry_price * 100
                if expected_pct < self._min_expected_profit_pct:
                    logger.debug(
                        "Signal filtered (low profit): %s %s expected=%.2f%% < %.2f%%",
                        signal.strategy_id, signal.symbol, expected_pct, self._min_expected_profit_pct,
                    )
                    continue

            # Commission-aware filter: expected gross profit must exceed 2× round-trip commission
            if signal.target_price and signal.entry_price > 0 and commission_per_trade > 0:
                quantity = system.position_sizer.calculate_quantity(signal)
                if quantity > 0:
                    if signal.side == OrderSide.BUY:
                        expected_gross = (signal.target_price - signal.entry_price) * quantity
                    else:
                        expected_gross = (signal.entry_price - signal.target_price) * quantity
                    round_trip_comm = commission_per_trade * 2
                    if expected_gross < round_trip_comm * 2:
                        logger.debug(
                            "Signal filtered (comm drag): %s %s expected_gross=%.2f < 2×comm=%.2f",
                            signal.strategy_id, signal.symbol, expected_gross, round_trip_comm * 2,
                        )
                        continue

            # Skip if symbol is in post-close cooldown (intra-day)
            cooldown_end = self._symbol_cooldown.get(signal.symbol)
            if cooldown_end is not None:
                if datetime.now() < cooldown_end:
                    logger.debug(
                        "Signal suppressed (intra-day cooldown): %s until %s",
                        signal.symbol, cooldown_end.strftime("%H:%M:%S"),
                    )
                    continue
                else:
                    del self._symbol_cooldown[signal.symbol]

            # STARTUP HOLD: block entry signals for first N minutes after scheduler
            # start so the other trading service can open positions first, preventing
            # duplicate symbol trading at market open.
            if self._startup_hold_until is not None and datetime.now() < self._startup_hold_until:
                remaining = (self._startup_hold_until - datetime.now()).seconds / 60
                logger.debug(
                    "Signal blocked (startup hold): %s — %.1f min remaining",
                    signal.symbol, remaining,
                )
                continue

            # Skip if already have a position in this symbol (from the same service)
            same_service_symbols = system.portfolio_manager.get_open_position_symbols_by_service(
                self._service_origin
            )
            if signal.symbol in same_service_symbols:
                continue

            # Skip if the OTHER service already has a position in this symbol
            # so both services don't trade the same symbol simultaneously
            all_services = system.portfolio_manager.get_open_position_symbols_by_service("")
            my_service_symbols = system.portfolio_manager.get_open_position_symbols_by_service(
                self._service_origin
            )
            other_service_symbols = all_services - my_service_symbols
            if signal.symbol in other_service_symbols:
                logger.debug(
                    "Skipping %s — other service (%s) already has position in this symbol",
                    signal.symbol, self._service_origin,
                )
                continue

            quantity = system.position_sizer.calculate_quantity(signal)
            if quantity <= 0:
                continue

            # HARD capital-availability guard. Each service tracks its own
            # available capital independently (intraday vs delivery). Before
            # placing a live order, verify the position is affordable; if not,
            # skip it AND cooldown the symbol so the bot stops re-arming a
            # rejected/insufficient-funds order every cycle (which previously
            # spammed the broker with rejected orders when balance was thin).
            state = system.portfolio_manager.get_state()
            notional = quantity * signal.entry_price
            need = notional + system.order_executor.commission
            if need > state.available_capital:
                cooldown_min = self._insufficient_capital_cooldown_min
                if cooldown_min > 0:
                    self._symbol_cooldown[signal.symbol] = (
                        datetime.now() + timedelta(minutes=cooldown_min)
                    )
                logger.warning(
                    "Entry skipped %s: need ₹%.2f (qty=%d @ %.2f + comm) "
                    "> available ₹%.2f — cooldown %s for %s min",
                    signal.symbol, need, quantity, signal.entry_price,
                    state.available_capital, signal.symbol, cooldown_min,
                )
                continue

            order = Order(
                symbol=signal.symbol,
                side=signal.side,
                order_type=OrderType.MARKET,
                quantity=quantity,
                price=signal.entry_price,
                stop_price=signal.stop_loss,
                strategy_id=signal.strategy_id,
                signal_id=signal.id,
                service_origin=self._service_origin,
            )

            current_price = system.market_data_engine.get_current_price(signal.symbol)
            filled_order = system.order_executor.execute_order(order, current_price)

            filled = filled_order.status.name == "FILLED"
            status = filled_order.status
            # Only fall back to broker-position probing when the broker did NOT
            # give a definitive answer (still pending/submitted). If the broker
            # explicitly rejected/cancelled/expired the order, that is
            # authoritative: the order did NOT fill, so we must not treat it as
            # filled just because the broker happens to hold shares in the
            # symbol (a rejected order + an unrelated existing position must
            # not be conflated into a fake fill at a made-up entry price).
            if (
                not filled
                and status in (OrderStatus.PENDING, OrderStatus.SUBMITTED)
                and system.order_executor.position_still_open(signal.symbol)
            ):
                logger.warning(
                    "Entry for %s not confirmed by poll but broker shows position — "
                    "treating as filled", signal.symbol,
                )
                filled = True
                if filled_order.filled_price <= 0:
                    filled_order.filled_price = current_price
                if filled_order.filled_quantity <= 0:
                    filled_order.filled_quantity = quantity
            elif not filled and status in (
                OrderStatus.REJECTED, OrderStatus.CANCELLED, OrderStatus.EXPIRED,
            ):
                logger.warning(
                    "Entry for %s %s by broker — NOT opened (not treating as filled)",
                    signal.symbol, status.name,
                )

            if filled:
                entry_comm = system.order_executor.commission
                max_hold = signal.metadata.get("max_hold_minutes", 0)
                strategy = system.strategy_engine.get_strategy(signal.strategy_id)
                min_stop_pct = getattr(strategy, "_min_stop_pct", 0.0) if strategy else 0.0
                pos = system.portfolio_manager.open_position(
                    filled_order, entry_commission=entry_comm,
                    target_price=signal.target_price, max_hold_minutes=max_hold,
                    min_stop_pct=min_stop_pct,
                )
                system.trade_journal.log_open(filled_order, pos)
                entries_this_cycle += 1
                cycle_entry_symbols.add(signal.symbol)
                self._daily_entries += 1
                if datetime.now().time() < self._full_access_time:
                    self._early_fills += 1

        # Check exit conditions for open positions
        # Only consider positions from this service
        if self._service_origin:
            open_positions = {
                s: p for s, p in system.portfolio_manager.get_open_positions().items()
                if p.service_origin == self._service_origin
            }
        else:
            open_positions = system.portfolio_manager.get_open_positions()
        for symbol, pos in list(open_positions.items()):
            # GUARD: Skip if this symbol is already being exited (prevents 3x duplicate orders)
            if symbol in self._pending_exits:
                continue
            self._pending_exits.add(symbol)

            # TIME-BASED COOLDOWN: prevent re-exiting same symbol within N seconds
            # This catches duplicates across multiple check_exits() calls (the real
            # root cause of the 3x duplicate order bug from Aug 24).
            last_exit = self._last_exit_time.get(symbol)
            if last_exit is not None:
                elapsed = (datetime.now() - last_exit).total_seconds()
                if elapsed < self._exit_cooldown_seconds:
                    logger.debug(
                        "Skipping exit for %s — cooldown %.0fs/%.0fs since last exit attempt",
                        symbol, elapsed, self._exit_cooldown_seconds,
                    )
                    continue

            current_price = system.market_data_engine.get_current_price(symbol)

            # Update position price extremes for trailing stops
            if current_price > 0:
                pos.update_extremes(current_price)

            exit_signals = system.strategy_engine.check_exits(
                [symbol],
                {symbol: {
                    "strategy_id": pos.strategy_id,
                    "entry_price": pos.entry_price,
                    "current_price": current_price,
                    "position": pos,  # Pass full Position for trailing/time exits
                }},
            )
            for exit_sig in exit_signals:
                exit_comm = system.order_executor.commission
                exit_reason = exit_sig.metadata.get("exit_reason", "strategy")

                # MINIMUM HOLD ENFORCEMENT:
                # For positional service, block ALL exits (except stop-loss) until
                # min_hold_minutes has elapsed. This prevents same-day exits.
                # For intraday service, only block strategy exits (allow trailing/time).
                min_hold_minutes = self.config.get("min_hold_minutes", 0)
                is_positional = self._service_origin == "position_trader"
                
                if min_hold_minutes > 0 and pos.hold_duration_minutes < min_hold_minutes:
                    # For positional: block ALL exits except stop-loss
                    # For intraday: block only strategy exits
                    if is_positional and exit_reason != "stop_loss":
                        logger.debug(
                            "Holding %s (positional) — minimum hold not yet elapsed: %.1f/%.1f min (reason=%s)",
                            symbol, pos.hold_duration_minutes, min_hold_minutes, exit_reason,
                        )
                        continue
                    elif not is_positional and exit_reason == "strategy":
                        logger.debug(
                            "Holding %s (intraday) — minimum hold not yet elapsed: %.1f/%.1f min",
                            symbol, pos.hold_duration_minutes, min_hold_minutes,
                        )
                        continue
                if exit_reason == "strategy" and exit_comm > 0:
                    round_trip_comm = exit_comm * 2
                    gross_pnl = pos.unrealized_pnl  # direction-aware
                    gross_pnl_pct = pos.unrealized_pnl_pct  # percentage
                    
                    # Calculate loss threshold: exit if loss > 5× round-trip commission
                    # This gives trades room to recover from temporary dips
                    loss_threshold = -round_trip_comm * 5.0  # CHANGED: 1.5→5.0
                    
                    # Hard bail-out: position has gone significantly negative
                    deeply_negative = gross_pnl < loss_threshold
                    
                    # Bail-out: nearly expired (>90% of max hold elapsed)
                    near_expiry = (
                        pos.max_hold_minutes > 0
                        and pos.hold_duration_minutes >= pos.max_hold_minutes * 0.90
                    )
                    
                    # Force exit if deeply negative OR near expiry, regardless of commission
                    if deeply_negative:
                        logger.info(
                            "Forcing exit %s — deep loss: gross %.2f < threshold %.2f "
                            "(held %.0f/%.0f min)",
                            symbol, gross_pnl, loss_threshold,
                            pos.hold_duration_minutes, pos.max_hold_minutes or 0,
                        )
                        # Proceed to exit (don't continue)
                    elif near_expiry:
                        logger.info(
                            "Forcing exit %s — near expiry: gross %.2f, held %.0f/%.0f min",
                            symbol, gross_pnl,
                            pos.hold_duration_minutes, pos.max_hold_minutes or 0,
                        )
                        # Proceed to exit
                    elif gross_pnl < round_trip_comm:
                        # Hold only if loss is small and not near expiry
                        logger.debug(
                            "Holding %s — gross %.2f < round-trip comm %.2f "
                            "(held %.0f/%.0f min, loss threshold=%.2f)",
                            symbol, gross_pnl, round_trip_comm,
                            pos.hold_duration_minutes, pos.max_hold_minutes or 0,
                            loss_threshold,
                        )
                        continue

                # FREE-QUANTITY-ONLY EXIT GUARD (delivery positions):
                # For the positional/delivery service, only sell shares that have
                # settled to the broker's freely sellable quantity. Selling
                # T1/T0-unsettled delivery shares risks an exchange auction
                # penalty, so we hold the position until the shares settle.
                if (
                    self._free_quantity_exit_only
                    and pos.side == OrderSide.BUY
                    and system.order_executor.mode == TradingMode.LIVE
                ):
                    free_qty = system.order_executor.get_broker_free_quantity(symbol)
                    if free_qty is not None and free_qty < pos.quantity:
                        logger.info(
                            "Holding %s [%s] — only %d/%d shares settled (free qty); "
                            "deferring exit (reason=%s) until shares settle",
                            symbol, pos.strategy_id, free_qty, pos.quantity, exit_reason,
                        )
                        continue
                    if free_qty is None:
                        logger.warning(
                            "Free-quantity query failed for %s — proceeding with exit "
                            "(reason=%s) to avoid being stuck in the position",
                            symbol, exit_reason,
                        )

                exit_price = current_price
                if system.order_executor.mode == TradingMode.LIVE:
                    # Release symbol lock so the exit order is accepted, place a
                    # real market exit order, then close with the actual fill.
                    system.order_executor.release_symbol(symbol)
                    exit_order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        quantity=pos.quantity,
                        price=current_price,
                        strategy_id=pos.strategy_id,
                        service_origin=pos.service_origin,
                    )
                    exit_order = system.order_executor.execute_order(exit_order, current_price)

                    filled = exit_order.status == OrderStatus.FILLED
                    if not filled and not system.order_executor.position_still_open(symbol):
                        # Broker no longer holds the position, so the exit did
                        # execute even though order-book confirmation was missed.
                        logger.warning(
                            "Exit for %s not confirmed by poll but broker shows no "
                            "open position (reason=%s) — treating as filled",
                            symbol, exit_reason,
                        )
                        filled = True

                    if not filled:
                        system.order_executor.register_active_symbol(symbol)
                        logger.error(
                            "EXIT ORDER FAILED for %s (reason=%s): status=%s — position kept open",
                            symbol, exit_reason, exit_order.status.name,
                        )
                        continue

                    if exit_order.filled_price > 0:
                        exit_price = exit_order.filled_price

                trade = system.portfolio_manager.close_position(
                    symbol, exit_price, exit_comm
                )
                if trade:
                    exit_reason = exit_sig.metadata.get("exit_reason", "strategy")
                    logger.info(
                        "Position closed [%s]: %s net=%.2f (reason=%s)",
                        pos.strategy_id, symbol, trade.pnl, exit_reason,
                    )
                    system.trade_journal.log_close(trade)
                    system.performance_monitor.record_trade(trade)
                    system.order_executor.release_symbol(symbol)

                    # Record exit time for cooldown guard
                    self._last_exit_time[symbol] = datetime.now()
                    
                    # Apply intra-day cooldown: prevent re-entering this symbol for N minutes
                    self._symbol_cooldown[symbol] = datetime.now() + timedelta(
                        minutes=self._cooldown_minutes
                    )
                    logger.debug(
                        "Intra-day cooldown set for %s: %d min", symbol, self._cooldown_minutes
                    )

        # Clear exit guard for next cycle
        self._pending_exits.clear()

        # Evaluate strategy performance periodically
        underperforming = system.performance_monitor.evaluate_strategies()
        for sid in underperforming:
            system.strategy_engine.disable_strategy(sid)

    def _run_pre_close(self, system: Any) -> None:
        """Pre-close phase: close positions, cancel orders, generate report."""
        logger.info("--- PRE-CLOSE PHASE ---")

        # Close all open positions (with commission) — only if square-off is enabled
        if self._square_off_at_pre_close:
            def _get_exit_comm(sym: str, notional: float) -> float:
                return system.order_executor.commission

            if system.order_executor.mode == TradingMode.LIVE:
                for symbol, pos in list(system.portfolio_manager.get_open_positions().items()):
                    price = system.market_data_engine.get_current_price(symbol)
                    if price <= 0:
                        logger.error("Pre-close: cannot get price for %s", symbol)
                        continue
                    system.order_executor.release_symbol(symbol)
                    exit_order = Order(
                        symbol=symbol,
                        side=OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        quantity=pos.quantity,
                        price=price,
                        strategy_id=pos.strategy_id,
                        service_origin=pos.service_origin,
                    )
                    exit_order = system.order_executor.execute_order(exit_order, price)
                    if exit_order.status != OrderStatus.FILLED:
                        system.order_executor.register_active_symbol(symbol)
                        logger.error(
                            "Pre-close exit FAILED for %s: status=%s — left for broker auto-square-off",
                            symbol, exit_order.status.name,
                        )
                        continue
                    if exit_order.filled_price > 0:
                        price = exit_order.filled_price
                    trade = system.portfolio_manager.close_position(
                        symbol, price, _get_exit_comm(symbol, price * pos.quantity)
                    )
                    if trade:
                        system.trade_journal.log_close(trade)
                        system.performance_monitor.record_trade(trade)
                        system.order_executor.release_symbol(symbol)
            else:
                system.portfolio_manager.close_all_positions(
                    lambda sym: system.market_data_engine.get_current_price(sym),
                    exit_commission_fn=_get_exit_comm,
                )
        else:
            logger.info("Pre-close square-off disabled — positions will remain open for overnight holds")

        # Cancel pending orders
        system.order_executor.cancel_all_pending()

        # Generate daily report
        system.report_generator.generate_daily_report()

        logger.info("Pre-close complete. System will idle until next session.")

    def stop(self) -> None:
        """Stop the scheduler loop."""
        self._running = False
        logger.info("Scheduler stopped")

    @property
    def current_phase(self) -> TradingPhase:
        return self._current_phase

    @property
    def is_market_hours(self) -> bool:
        return self._current_phase in (
            TradingPhase.MARKET_OPEN, TradingPhase.MARKET_HOURS
        )

    @property
    def is_running(self) -> bool:
        return self._running
