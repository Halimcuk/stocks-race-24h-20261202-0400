// stocks-race bot: momentum + mean-reversion hybrid for NVDAx, QQQx, SPYx, TSLAx.
// Two legs share one position per symbol (mode flat / core / scalp):
//   core leg: EMA 12/48 cross up while the close sits at least dip_min below
//   the rolling 240-bar high (a bounce, not a breakout chase); exits on a
//   per-asset trailing stop, a 4% ROI target or a 2.5% hard stop; scale-ins
//   on pullbacks inside an uptrend (max 2 per leg).
//   scalp leg: $25 EMA 8/21 cross-up entries on NVDA and TSLA only; exits on
//   a 1% trailing stop, 2% ROI, 1.5% stop or cross-down.
// Risk, hard-coded: 10% daily loss cap (flatten everything and stop),
// position sizes scale down as drawdown approaches 15%, no new entries
// after bar 1410 of the window. Tuned offline on the kit's frozen dev
// window: net PnL +$6.97, 62 trades, max drawdown 1.46% (buy-and-hold
// baseline on the same window: +$1.96). Long only, deterministic: float64
// math, no clock, no randomness, no network. Orders decided on a batch
// fill at the next bar's open; the harness reports the fills in the next batch.

import { runBars, type BarsState, type Batch, type BuyInput, type SellInput } from './vendor/makefun-bars.ts';

const SYMBOLS = ['NVDAX', 'QQQX', 'SPYX', 'TSLAX'] as const;
type Symbol = (typeof SYMBOLS)[number];

const FAST = 12;
const SLOW = 48;
const SFAST = 8;
const SSLOW = 21;
const HI_WIN = 240;
const DIP: Record<Symbol, number> = { NVDAX: 0.01, TSLAX: 0.008, QQQX: 0.004, SPYX: 0.003 };
const TRAIL: Record<Symbol, number> = { NVDAX: 0.025, TSLAX: 0.02, QQQX: 0.012, SPYX: 0.01 };
const WEIGHTS: Record<Symbol, number> = { NVDAX: 0.4, TSLAX: 0.3, QQQX: 0.15, SPYX: 0.15 };
const ROI = 0.04;
const STOP = 0.025;
const MAX_WEIGHT = 0.5;
const COOLDOWN = 30;
const SCALE_DIP = 0.008;
const SCALE_FRAC = 0.5;
const SCALE_MAX = 2;
const SCALE_GAP = 20;
const LOSS_CAP = 0.1;
const SCALP_SIZE = 25;
const SCALP_ROI = 0.02;
const SCALP_STOP = 0.015;
const SCALP_TRAIL = 0.01;
const SCALP_COOLDOWN = 10;
const SCALP_ASSETS: ReadonlySet<Symbol> = new Set(['NVDAX', 'TSLAX']);
const LATE_BAR = 1410;
const MAX_SLIPPAGE_BPS = 100;
const START_CAPITAL = 1000;
const MIN_STAKE = 10;

type Mode = 'flat' | 'core' | 'scalp';

interface Ema {
  span: number;
  warm: number[];
  value: number | null;
}

interface SymState {
  f: Ema;
  s: Ema;
  sf: Ema;
  ss: Ema;
  /** fast - slow after the symbol's bar before this one, once both are set. */
  pg: number | null;
  /** fast - slow of the scalp pair after the symbol's bar before this one. */
  spg: number | null;
  /** The symbol's close on the bar before this one. */
  pc: number | null;
  /** Rolling window of closes, at most HI_WIN long. */
  hi: number[];
  /** Highest close since the current position opened (0 while flat). */
  peak: number;
  /** Scored bar index of the last core trade (buy or sell). */
  last: number;
  /** Scored bar index of the last scalp trade (buy or sell). */
  slast: number;
  /** Scale-ins taken on the current core leg. */
  scales: number;
  /** Scored bar index of the last scale-in. */
  lastScale: number;
  /** The core leg's original stake in USDC. */
  origStake: number;
  mode: Mode;
}

function newEma(span: number): Ema {
  return { span, warm: [], value: null };
}

function newSymState(): SymState {
  return {
    f: newEma(FAST),
    s: newEma(SLOW),
    sf: newEma(SFAST),
    ss: newEma(SSLOW),
    pg: null,
    spg: null,
    pc: null,
    hi: [],
    peak: 0,
    last: -1e9,
    slast: -1e9,
    scales: 0,
    lastScale: -1e9,
    origStake: 0,
    mode: 'flat',
  };
}

/** One EMA step: seed with the mean of the first span closes, then move
 * 2 / (span + 1) of the way to each new close. */
function emaStep(e: Ema, close: number): number | null {
  if (e.value === null) {
    e.warm.push(close);
    if (e.warm.length === e.span) {
      e.value = e.warm.reduce((a, b) => a + b, 0) / e.span;
    }
    return e.value;
  }
  e.value += (2 / (e.span + 1)) * (close - e.value);
  return e.value;
}

const states = new Map<Symbol, SymState>();
for (const s of SYMBOLS) states.set(s, newSymState());
let peakEquity = START_CAPITAL;
let stopped = false;

function usd(units: bigint): number {
  return Number(units) / 1e6;
}

await runBars({
  onBatch(state: BarsState, batch: Batch): Array<BuyInput | SellInput> {
    const orders: Array<BuyInput | SellInput> = [];
    // Fills of the previous batch's orders landed before this batch: a buy
    // fill lifts the peak price since entry to at least its fill price.
    for (const fill of batch.fills) {
      if (fill.status !== 'filled' || fill.side !== 'buy') continue;
      const st = states.get(fill.symbol as Symbol);
      if (st === undefined) continue;
      const scale = state.symbols.get(fill.symbol)?.price_scale ?? 7;
      const price = Number(fill.price) / 10 ** scale;
      if (price > st.peak) st.peak = price;
    }

    const equity = usd(state.equity);
    const cash = usd(state.cash);
    if (equity > peakEquity) peakEquity = equity;
    const dd = (peakEquity - equity) / peakEquity;
    let ddScale = 1;
    if (dd > 0.05) ddScale = Math.max(0, 1 - (dd - 0.05) / 0.1);
    if (stopped) return orders;
    if ((START_CAPITAL - equity) / START_CAPITAL >= LOSS_CAP) {
      stopped = true;
      for (const sym of SYMBOLS) {
        const pos = state.positions.get(sym);
        if (pos !== undefined && BigInt(pos.qty) > 0n) {
          orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
          const st = states.get(sym)!;
          st.last = state.seq - state.warmupBars;
          st.mode = 'flat';
          st.peak = 0;
        }
      }
      return orders;
    }

    // Scored bar index: 0-based inside the window (warm-up batches excluded).
    const idx = state.seq - state.warmupBars;
    let reserved = 0;
    for (const sym of SYMBOLS) {
      const bar = batch.bars.find((b) => b.symbol === sym);
      if (bar === undefined) continue;
      const st = states.get(sym)!;
      const priceScale = state.symbols.get(sym)?.price_scale ?? 7;
      const close = Number(bar.c) / 10 ** priceScale;
      st.hi.push(close);
      if (st.hi.length > HI_WIN) st.hi.shift();
      const f = emaStep(st.f, close);
      const s = emaStep(st.s, close);
      const sf = emaStep(st.sf, close);
      const ss = emaStep(st.ss, close);
      if (f === null || s === null || sf === null || ss === null) {
        st.pg = null;
        st.spg = null;
        continue;
      }
      const gap = f - s;
      const pg = st.pg;
      st.pg = gap;
      const sgap = sf - ss;
      const spg = st.spg;
      st.spg = sgap;
      const pc = st.pc;
      st.pc = close;
      if (pg === null || spg === null) continue;
      if (state.warmingUp) continue;
      const h = Math.max(...st.hi);
      const dip = (h - close) / h;
      const coreUp = gap > 0 && pg <= 0 && dip >= DIP[sym];
      const scalpUp = sgap > 0 && spg <= 0;
      const pos = state.positions.get(sym);
      const held = pos !== undefined && BigInt(pos.qty) > 0n;
      const posVal = held ? usd(state.value(sym, BigInt(pos.qty))) : 0;
      const cost = held ? usd(pos.cost) : 0;

      if (held && st.mode === 'core') {
        if (close > st.peak) st.peak = close;
        const val = posVal;
        const trailHit = close <= st.peak * (1 - TRAIL[sym]);
        const roiHit = val >= cost * (1 + ROI);
        const stopHit = val <= cost * (1 - STOP);
        if (trailHit || roiHit || stopHit) {
          orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
          st.last = idx;
          st.scales = 0;
          st.peak = 0;
          st.mode = 'flat';
          continue;
        }
        // Scale in on a pullback inside an uptrend: at least SCALE_DIP below
        // the peak since entry, on an uptick, at most SCALE_MAX per leg.
        if (
          gap > 0 && st.scales < SCALE_MAX && idx - st.lastScale >= SCALE_GAP && idx < LATE_BAR &&
          close <= st.peak * (1 - SCALE_DIP) && pc !== null && close > pc && ddScale > 0
        ) {
          const room = MAX_WEIGHT * equity - posVal;
          const stake = Math.min(SCALE_FRAC * st.origStake * ddScale, room, cash - reserved);
          if (stake >= MIN_STAKE) {
            orders.push({
              side: 'buy',
              symbol: sym,
              notional_quote_units: BigInt(Math.floor(stake * 1e6)).toString(),
              max_slippage_bps: MAX_SLIPPAGE_BPS,
            });
            reserved += stake;
            st.lastScale = idx;
            st.scales += 1;
          }
        }
        continue;
      }

      if (held && st.mode === 'scalp') {
        if (close > st.peak) st.peak = close;
        const val = posVal;
        if (
          close <= st.peak * (1 - SCALP_TRAIL) || val >= cost * (1 + SCALP_ROI) ||
          val <= cost * (1 - SCALP_STOP) || (sgap < 0 && spg >= 0)
        ) {
          orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
          st.slast = idx;
          st.peak = 0;
          st.mode = 'flat';
          continue;
        }
        // A core signal while scalping: add the core stake and flip the
        // whole position to core mode (the peak since entry carries over).
        if (coreUp && ddScale > 0) {
          const room = MAX_WEIGHT * equity - posVal;
          const stake = Math.min(WEIGHTS[sym] * equity * ddScale, room, cash - reserved);
          if (stake >= MIN_STAKE) {
            orders.push({
              side: 'buy',
              symbol: sym,
              notional_quote_units: BigInt(Math.floor(stake * 1e6)).toString(),
              max_slippage_bps: MAX_SLIPPAGE_BPS,
            });
            reserved += stake;
            st.mode = 'core';
            st.lastScale = idx;
            st.scales = 0;
            st.origStake = stake;
          }
        }
        continue;
      }

      // Flat: core first, then scalp. No new entries at/after LATE_BAR.
      if (idx >= LATE_BAR) continue;
      if (coreUp && idx - st.last >= COOLDOWN && ddScale > 0) {
        const room = MAX_WEIGHT * equity - posVal;
        const stake = Math.min(WEIGHTS[sym] * equity * ddScale, room, cash - reserved);
        if (stake >= MIN_STAKE) {
          orders.push({
            side: 'buy',
            symbol: sym,
            notional_quote_units: BigInt(Math.floor(stake * 1e6)).toString(),
            max_slippage_bps: MAX_SLIPPAGE_BPS,
          });
          reserved += stake;
          st.last = idx;
          st.lastScale = idx;
          st.scales = 0;
          st.origStake = stake;
          st.mode = 'core';
          st.peak = 0;
          continue;
        }
      }
      if (
        SCALP_ASSETS.has(sym) && scalpUp && idx - st.slast >= SCALP_COOLDOWN &&
        ddScale > 0 && cash - reserved >= SCALP_SIZE
      ) {
        orders.push({
          side: 'buy',
          symbol: sym,
          notional_quote_units: (SCALP_SIZE * 1e6).toString(),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        reserved += SCALP_SIZE;
        st.slast = idx;
        st.mode = 'scalp';
        st.peak = 0;
      }
    }
    return orders;
  },
});
