import numpy as np
import pandas as pd
from datetime import time
from datetime import datetime, timedelta
from datetime import date
import pytz
# import pandas_ta as ta

from colog.colog import colog
c = colog()
warning = colog(TextColor='purple')
alarm = colog(TextColor='red')
blue = colog(TextColor='blue')
green = colog(TextColor='green')

# time retracmetns:
# for expected drop time: max(0.382 * retracment, 100 * ATP1, 100 * ATP2)
# for expected high time: mediane (100 * retracment, 100 * ATP1, 100 * ATP2) -> pertit to buy till 0.786 expected high
    
def zigzag_buy_permission_1m_old(
    zz: pd.Series,
    current_price: float,
    expected_high_coef = 0.5,
    verbose: bool = False
) -> bool:
    """
    Permission to buy based on ZigZag waves.

    Case 1 (p1 > p2):
        - last swing up is not excessively large
        - current price is still close to the last pivot
          (within 23.6% retracement)

    Case 2 (p1 < p2):
        - last swing down reached expected drop
          OR
        - current price already retraced more than 23.6%
          from the last downward move
    """

    pivots = zz[zz != 0]

    if len(pivots) < 3:
        if verbose:
            print(f"BUY DENIED: not enough pivots ({len(pivots)} < 3)")
        return False

    p1 = pivots.iloc[-1]
    p2 = pivots.iloc[-2]
    p3 = pivots.iloc[-3]

    if p1 == p2:
        if verbose:
            print("BUY DENIED: p1 == p2")
        return False

    waves_high = []
    waves_low = []

    # Собираем последние волны
    for i in range(len(pivots) - 1, 0, -1):

        curr = pivots.iloc[i]
        prev = pivots.iloc[i - 1]

        if curr > prev:
            waves_high.append(curr - prev)
        else:
            waves_low.append(prev - curr)

        if len(waves_high) >= 3 and len(waves_low) >= 3:
            break

    # --- expected upward wave ---
    if len(waves_high) >= 3:
        expected_high = np.mean(waves_high[:3])
        high_source = "avg(last 3 highs)"
    elif len(waves_high) == 2:
        expected_high = np.mean(waves_high)
        high_source = "avg(last 2 highs)"
    else:
        expected_high = abs(p3 - p2)
        high_source = "fallback: abs(p3-p2)"

    # --- expected downward wave ---
    if len(waves_low) >= 3:
        # expected_low = np.mean(waves_low[:3])
        expected_low = np.sum(waves_low[:3]) * 0.5
        low_source = "avg(last 3 lows)"
    elif len(waves_low) == 2:
        expected_low = np.mean(waves_low)
        low_source = "avg(last 2 lows)"
    else:
        expected_low = 0.786 * abs(p3 - p2)
        low_source = "fallback: 0.786 * abs(p3-p2)"
        

    if verbose:
        print(
            f"p1={p1:.4f}, p2={p2:.4f}, p3={p3:.4f}, "
            f"current={current_price:.4f}"
        )

        print(
            f"expected_high={expected_high:.4f} ({high_source}), "
            f"expected_low={expected_low:.4f} ({low_source})"
        )

    # =====================================================
    # CASE 1: Last pivot is higher than previous
    # =====================================================
    if p1 > p2:

        if verbose:
            print("CASE 1: Upward swing")

        # цена не должна быть выше последнего пивота
        if current_price > p1:

            if verbose:
                print(
                    f"BUY DENIED: current_price ({current_price:.4f}) "
                    f"> p1 ({p1:.4f})"
                )

            return False

        wave_ok = p1 <= p2 + expected_high * expected_high_coef

        current_pullback = p1 - current_price
        max_pullback = 0.236 * (p1 - p2)

        fib_ok = current_pullback <= max_pullback

        if verbose:
            print(
                f"wave_ok={wave_ok}: "
                f"p1={p1:.4f} <= "
                f"p2+expected_high={p2 + expected_high:.4f}"
            )

            print(
                f"fib_ok={fib_ok}: "
                f"pullback={current_pullback:.4f} <= "
                f"{max_pullback:.4f}"
            )

        result = wave_ok and fib_ok

        if verbose:
            print(
                f"BUY {'APPROVED' if result else 'DENIED'} "
                f"(wave_ok={wave_ok}, fib_ok={fib_ok})"
            )

        return result

    # =====================================================
    # CASE 2: Last pivot is lower than previous
    # =====================================================
    else:

        if verbose:
            print("CASE 2: Downward swing")

        expected_drop_reached = p1 <= (p2 - expected_low)

        bullish_recovery_started = (
            (current_price - p1) > 0.236 * (p2 - p1)
        )

        if verbose:
            print(
                f"expected_drop_reached={expected_drop_reached}: "
                f"p1={p1:.4f} <= "
                f"{p2 - expected_low:.4f}"
            )

            print(
                f"bullish_recovery_started={bullish_recovery_started}: "
                f"recovery={(current_price - p1):.4f} > "
                f"{0.236 * (p2 - p1):.4f}"
            )

        result = (
            expected_drop_reached
        )

        if verbose:
            print(
                f"BUY {'APPROVED' if result else 'DENIED'} "
                f"(drop={expected_drop_reached}, "
                f"recovery={bullish_recovery_started})"
            )

        return result


def zigzag_buy_permission_1m(
    zz: pd.Series,
    current_price: float,
    verbose: bool = False,
    up_swing_p2morep4_coef = 0.618,
    up_swing_p2lessp4_coef = 0.382,
    down_swing_p2morep4_coef = 0.236,
    down_swing_p2less4_coef = 0.618,    
    margin_high = 1,
    margin_drop = 1,
    expected_high_retracement_limitation = False
) -> bool:
    """
    Permission to buy based on ZigZag waves.

    Case 1 (p1 > p2):
        - last swing up is not excessively large
        - current price is still close to the last pivot
          (within 23.6% retracement)

    Case 2 (p1 < p2):
        - last swing down reached expected drop
          OR
        - current price already retraced more than 23.6%
          from the last downward move
    """

    pivots = zz[zz != 0]
    if verbose:
        text = ''
        for i in range(len(pivots)):
            text += f'p{len(pivots) - i}={pivots.iloc[i]:.2f} '
        print(text)

    if len(pivots) < 3:
        if verbose:
            print(f"BUY DENIED: not enough pivots ({len(pivots)} < 3)")
        return False

    p1 = pivots.iloc[-1]
    p2 = pivots.iloc[-2]
    p3 = pivots.iloc[-3]

    if p1 == p2:
        if verbose:
            print("BUY DENIED: p1 == p2")
        return False
    
    if len(pivots) >= 6:

        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = pivots.iloc[-5]
        p6 = pivots.iloc[-6]    
        
    elif len(pivots) >=4:
        
        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = p6 = p4  
    else:
        if verbose:
                print(
                    f"BUY DENIED: not enough pivots "
                    f"({len(pivots)} < 4)"
                )
        return False

    # -----------------------------
    # Historical wave rises and drops
    # -----------------------------

    retracement  = abs(p2 - p3)
        
    APP1 = abs(p4 - p3)
    APP2 = abs(p6 - p5)

    # -----------------------------
    # Expected highs and drops
    # -----------------------------

    if len(pivots) >= 6:
        
        if p2 > p4:
            coef = up_swing_p2morep4_coef
        else:
            coef = up_swing_p2lessp4_coef
        expected_high =  np.sum(
            [retracement,
            APP1,
            APP2]
        ) * coef
        
        if p2 > p4:
            coef = down_swing_p2morep4_coef
        else:
            coef = down_swing_p2less4_coef
        expected_drop = np.sum(
            [retracement,
            APP1,
            APP2]
        ) * coef

    else:
        expected_high =  np.sum(
            [retracement,
            APP1]
        ) * 0.5
        
        expected_drop = np.sum(
            [retracement,
            APP1]
        ) * 0.618
    
    if expected_high_retracement_limitation:
        expected_high = min(expected_high, retracement * 0.786)
      
    if verbose:

        print(
            f"expected_high={expected_high:.4f}"
            f"expected_drop={expected_drop:.4f}"
        )

    # =====================================================
    # CASE 1: Last pivot is higher than previous
    # =====================================================
    if p1 > p2:

        if verbose:
            print("CASE 1: Upward swing")

        # цена не должна быть выше последнего пивота
        if current_price > p1:

            if verbose:
                print(
                    f"BUY DENIED: current_price ({current_price:.4f}) "
                    f"> p1 ({p1:.4f})"
                )

            return False

        wave_ok = p1 <= p2 + expected_high * margin_high
        
        current_pullback = p1 - current_price
        max_pullback = 0.236 * (p1 - p2)

        fib_ok = current_pullback <= max_pullback

        if verbose:
            print(
                f"wave_ok={wave_ok}: "
                f"p1={p1:.4f} <= "
                f"p2+expected_high={p2 + expected_high:.4f}"
            )

            print(
                f"fib_ok={fib_ok}: "
                f"pullback={current_pullback:.4f} <= "
                f"{max_pullback:.4f}"
            )

        result = wave_ok and fib_ok

        if verbose:
            print(
                f"BUY {'APPROVED' if result else 'DENIED'} "
                f"(wave_ok={wave_ok}, fib_ok={fib_ok})"
            )

        return result

    # =====================================================
    # CASE 2: Last pivot is lower than previous
    # =====================================================
    else:

        if verbose:
            print("CASE 2: Downward swing")

        expected_drop_reached = p1 <= (p2 - expected_drop * margin_drop)

        bullish_recovery_started = (
            (current_price - p1) > 0.382 * (p2 - p1)
        )

        if verbose:
            print(
                f"expected_drop_reached={expected_drop_reached}: "
                f"p1={p1:.4f} <= "
                f"{p2 - expected_drop:.4f}"
            )

            print(
                f"bullish_recovery_started={bullish_recovery_started}: "
                f"recovery={(current_price - p1):.4f} > "
                f"{0.236 * (p2 - p1):.4f}"
            )

        result = (
            expected_drop_reached
        )

        if verbose:
            print(
                f"BUY {'APPROVED' if result else 'DENIED'} "
                f"(drop={expected_drop_reached}, "
                f"recovery={bullish_recovery_started})"
            )

        return result


def zigzag_sell_permission_1m(
    zz: pd.Series,
    current_price: float,
    verbose: bool = False,
) -> bool:
    """
    """

    pivots = zz[zz != 0]
    
    if len(pivots) >= 6:

        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = pivots.iloc[-5]
        p6 = pivots.iloc[-6]    
        
    elif len(pivots) >=4:
        
        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = p6 = p4  
    else:
        if verbose:
                print(
                    f"BUY Permitte: not enough pivots "
                    f"({len(pivots)} < 4)"
                )
        return True

    # -----------------------------
    # Historical wave rises and drops
    # -----------------------------

    retracement  = abs(p2 - p3)
        
    APP1 = abs(p4 - p3)
    APP2 = abs(p6 - p5)
    
    if p1 < p2: # we in fall
        return False # was True
    else: # p1 > p2
        expected_minimum_high = np.sum([
            retracement,
            APP1,
            APP2
        ]) / 3
        expected_minimum_high = max(expected_minimum_high, retracement * 0.786)
        if (p1 > p2 + expected_minimum_high
            or p1 > p2 + retracement * 1.618
            or current_price < p1 - retracement * 0.5):
            return True
        else:
            return False


def trading_minutes_between(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp
) -> int:
    """
    Minutes between timestamps counting only
    US regular session (09:30-16:00 New York).
    """

    if end_ts <= start_ts:
        return 0

    start_ts = pd.Timestamp(start_ts).tz_convert(
        "America/New_York"
    )

    end_ts = pd.Timestamp(end_ts).tz_convert(
        "America/New_York"
    )

    total = 0

    current_day = start_ts.normalize()
    last_day = end_ts.normalize()

    while current_day <= last_day:

        session_start = current_day + pd.Timedelta(
            hours=9,
            minutes=30
        )

        session_end = current_day + pd.Timedelta(
            hours=16
        )

        overlap_start = max(start_ts, session_start)
        overlap_end = min(end_ts, session_end)

        if overlap_end > overlap_start:
            total += int(
                (overlap_end - overlap_start)
                .total_seconds() / 60
            )

        current_day += pd.Timedelta(days=1)

    return total


def zigzag_time_buy_permission(
    zz: pd.Series,
    current_time: pd.Timestamp,
    verbose: bool = False
) -> bool:
    """
    Time-based ZigZag buy permission.

    CASE 1 (p1 > p2):
        Last pivot is HIGH.
        Permit buying until 78.6% of the expected
        rise duration is reached.

    CASE 2 (p1 < p2):
        Last pivot is LOW.
        Permit buying only after the expected
        drop time has elapsed.
    """

    pivots = zz[zz != 0]
    times = pivots.index
    if verbose:
        text = ''
        for i in range(len(pivots)):
            text += f'p{len(pivots) - i}={pivots.iloc[i]:.2f} '
        print(text)
        
    if len(pivots) >= 6:

        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = pivots.iloc[-5]
        p6 = pivots.iloc[-6]    
        
        t1 = times[-1]
        t2 = times[-2]
        t3 = times[-3]
        t4 = times[-4]
        t5 = times[-5]
        t6 = times[-6]
        
    elif len(pivots) >=4:
        
        p1 = pivots.iloc[-1]
        p2 = pivots.iloc[-2]
        p3 = pivots.iloc[-3]
        p4 = pivots.iloc[-4]
        p5 = p6 = p4
        t1 = times[-1]
        t2 = times[-2]
        t3 = times[-3]
        t4 = times[-4]
        t5 = t6  = t4
    else:
        if verbose:
                print(
                    f"BUY DENIED: not enough pivots "
                    f"({len(pivots)} < 4)"
                )
    
        return False

    
    # -----------------------------
    # Historical wave durations
    # -----------------------------

    retracement_time = trading_minutes_between(
        t3,
        t2
    )
        
    ATP1 = trading_minutes_between(t4, t3)
    ATP2 = trading_minutes_between(t6, t5)

    # -----------------------------
    # Expected timings
    # -----------------------------

    if len(pivots) >= 6:
        expected_drop_time = max(
            0.382 * retracement_time,
            ATP1,
            ATP2
        )

        expected_high_time = np.median([
            retracement_time,
            ATP1,
            ATP2
        ])
    else:
        expected_drop_time = max(
                retracement_time,
                ATP1,
                ATP2 
            )
    
        expected_high_time = max(
            retracement_time,
            ATP1,
            ATP2
        )

    buy_deadline = (
        expected_high_time
    )

    
    elapsed = trading_minutes_between(
        t2,
        current_time
    )
    
    

    if verbose:

        print(
            f"retracement_time={retracement_time:.1f}m"
        )

        print(
            f"ATP1={ATP1:.1f}m "
            f"ATP2={ATP2:.1f}m"
        )


        print(
            f"expected_drop_time="
            f"{expected_drop_time:.1f}m"
        )

        print(
            f"expected_high_time="
            f"{expected_high_time:.1f}m"
        )

        print(
            f"buy_deadline="
            f"{buy_deadline:.1f}m"
        )

        print(
            f"elapsed="
            f"{elapsed:.1f}m"
        )

    # =====================================
    # CASE 1: Last pivot is HIGH
    # =====================================

    if p1 > p2:

        permission = (
            elapsed < buy_deadline
        )

        if verbose:

            print("CASE 1: UP WAVE")

            print(
                f"elapsed={elapsed:.1f}m "
                f"< "
                f"buy_deadline="
                f"{buy_deadline:.1f}m "
                f"-> {permission}"
            )

            print(
                f"BUY "
                f"{'APPROVED' if permission else 'DENIED'}"
            )

        return permission
    
    # =====================================
    # CASE 2: Last pivot is LOW
    # =====================================

    permission = (
        elapsed > expected_drop_time
    )

    if verbose:

        print("CASE 2: DOWN WAVE")

        print(
            f"elapsed={elapsed:.1f}m "
            f"< "
            f"expected_drop_time="
            f"{expected_drop_time:.1f}m "
            f"-> {permission}"
        )

        print(
            f"BUY "
            f"{'APPROVED' if permission else 'DENIED'}"
        )

    return permission

def more_then_prt_minus(p1, p2, prt=0.001):
    """
    Return True if p1 > p2 - p1 * prt
    """
    return p1 > p2 - p1 * prt
    

def zigzag_buy_permission_0p2_1m(
    zz: pd.Series,
    verbose=False
) -> bool:
    """
    Permission to buy based on Pivots 1m 0.2%
    """

    pivots = zz[zz != 0]


    if len(pivots) < 5:
        if verbose:
            print(f"BUY DENIED: not enough pivots ({len(pivots)} < 3)")
        return False

    p1 = pivots.iloc[-1]
    p2 = pivots.iloc[-2]
    p3 = pivots.iloc[-3]
    p4 = pivots.iloc[-4]
    p5 = pivots.iloc[-5]
    retracement  = abs(p2 - p3)
    
    
    trend_up = more_then_prt_minus(p2, p4, prt=0.001) and more_then_prt_minus(p3, p5, prt=0.001)
    p1_more_p2_case = (p1 > p2
        and p1 < p3 - retracement * 0.5
    ) and trend_up
     
    
    p1_less_p2_case = (p1 < p2 and p1 > p5) and trend_up # add p1 > p3 ???
    
    return p1_more_p2_case or p1_less_p2_case             
                        
    
    # if (p1 > p2
    #     and ((p2 > p4 and p3 > p5)
    #          or (p1 > p3 and p1 > p5))
    # ):
    #     return True
    # else:
    #     return False
 

def zigzag_buy_permission_0p2_1m_v2(
    zz: pd.Series,
    verbose=False
) -> bool:
    """
    Permission to buy based on Pivots 1m 0.2%
    """

    pivots = zz[zz != 0]


    if len(pivots) < 5:
        if verbose:
            print(f"BUY DENIED: not enough pivots ({len(pivots)} < 3)")
        return False

    p1 = pivots.iloc[-1]
    p2 = pivots.iloc[-2]
    p3 = pivots.iloc[-3]
    p4 = pivots.iloc[-4]
    p5 = pivots.iloc[-5]
    retracement  = abs(p2 - p3)
    retracement_pct = retracement / max(p2, p3) 
    
    if (p1 > p2
        and p1 < p3 - retracement * 0.5
        and retracement_pct > 0.0049
        and retracement_pct <= 0.012
    ):
        return True
    else:
        return False
            

def zigzag_sell_permission_0p2_1m(
    zz: pd.Series,
    current_price: float,
    verbose=False
) -> bool:
    """
    enable sell:
    drop more than 0.5% from last high
    or drop below last 2 filtered low with delta 0.1%
    """

    pivots = zz[zz != 0]

    pivots_filtered = pivots[abs(pivots.diff()) > 0.001 * pivots.shift()] 
    
    if len(pivots_filtered) < 5:
        if verbose:
            print(f"SELL DENIED: not enough pivots ({len(pivots_filtered)} < 3)")
        return False
    
    p1 = pivots_filtered.iloc[-1]
    p2 = pivots_filtered.iloc[-2]
    p3 = pivots_filtered.iloc[-3]
    p4 = pivots_filtered.iloc[-4]
    p5 = pivots_filtered.iloc[-5]
    
    last_low = min(p2, p3, p4, p5)
    firtst_condition = p1 < last_low
    last_high = max(p2, p3, p4, p5)
    second_condition = current_price < last_high * 0.995
    
    return firtst_condition or second_condition

def zigzag_sell_permission_0p2_1m_old(
    zz: pd.Series,
    verbose=False
) -> bool:
    """
    Permission to buy based on P1>P2 and P2>P4 for pivots 1m 0.2%
    """

    pivots = zz[zz != 0]


    if len(pivots) < 5:
        if verbose:
            print(f"SELL DENIED: not enough pivots ({len(pivots)} < 3)")
        return False

    p1 = pivots.iloc[-1]
    p2 = pivots.iloc[-2]
    p3 = pivots.iloc[-3]
    p4 = pivots.iloc[-4]
    p5 = pivots.iloc[-5]
    
    if ((p1 < p2 and p1 < p3)
        or (p2 < p4 and p3 < p5)
        ):
        return True
    else:
        return False

def calc_heikin_ashi_intervals_v1(
    df: pd.DataFrame,
    last_n: int = 50,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Подсчет серий подряд идущих Heikin Ashi свечей одного цвета.

    Требуемые поля:
        ha_colour
        pct
    """

    work_df = df.copy()

    # Новый интервал при смене цвета
    work_df["interval_id"] = (
        work_df["ha_colour"] != work_df["ha_colour"].shift()
    ).cumsum()

    result = (
        work_df.groupby("interval_id")
        .agg(
            ha_colour=("ha_colour", "first"),
            candle_count=("ha_colour", "size"),
            total_pct=("pct", "sum"),
            start_idx=("ha_colour", lambda x: x.index[0]),
            end_idx=("ha_colour", lambda x: x.index[-1]),
        )
        .reset_index(drop=True)
        .tail(last_n)
        .reset_index(drop=True)
    )

    if verbose:
        print("\nHeikin Ashi intervals")
        print("=" * 80)

        for i, row in result.iterrows():
            color = row["ha_colour"]

            # эмодзи можно убрать при желании
            if str(color).lower() in ["green", "g", "bull", "1"]:
                icon = "🟢"
            elif str(color).lower() in ["red", "r", "bear", "-1"]:
                icon = "🔴"
            else:
                icon = "⚪"

            print(
                f"{i+1:>3}. {icon} {color:<8} | "
                f"candles={row['candle_count']:>3} | "
                f"total_pct={row['total_pct']:>8.2f}% | "
                f"idx=[{row['start_idx']} → {row['end_idx']}]"
            )

        print("=" * 80)
        print(f"Total intervals: {len(result)}\n")

    return result


def calc_heikin_ashi_intervals_v2(
    df: pd.DataFrame,
    last_n: int = 50,
    colour=None,
    min_candles: int = 0,
    min_pct: float = 0.0,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Подсчет серий подряд идущих Heikin Ashi свечей одного цвета.

    Требуемые поля:
        ha_colour
        pct

    Parameters
    ----------
    colour : str | int | None
        Фильтр по цвету серии.
        Например: 'green', 'red', 1, -1.
        None = все цвета.

    min_candles : int
        Минимальное количество свечей в серии.
        Проверка: candle_count > min_candles

    min_pct : float
        Минимальное абсолютное суммарное изменение серии (%).
        Проверка: abs(total_pct) > min_pct
    """

    work_df = df.copy()

    # Новый интервал при смене цвета
    work_df["interval_id"] = (
        work_df["ha_colour"] != work_df["ha_colour"].shift()
    ).cumsum()

    result = (
        work_df.groupby("interval_id")
        .agg(
            ha_colour=("ha_colour", "first"),
            candle_count=("ha_colour", "size"),
            total_pct=("pct", "sum"),
            start_idx=("ha_colour", lambda x: x.index[0]),
            end_idx=("ha_colour", lambda x: x.index[-1]),
        )
        .reset_index(drop=True)
    )

    # фильтр по цвету
    if colour is not None:
        result = result[result["ha_colour"] == colour]

    # фильтр по количеству свечей
    if min_candles > 0:
        result = result[result["candle_count"] > min_candles]

    # фильтр по абсолютному изменению
    if min_pct > 0:
        result = result[result["total_pct"].abs() > min_pct]

    result = (
        result.tail(last_n)
        .reset_index(drop=True)
    )

    if verbose:
        print("\nHeikin Ashi intervals")
        print("=" * 80)

        if colour is not None:
            print(f"Colour filter      : {colour}")

        if min_candles > 0:
            print(f"Min candles        : > {min_candles}")

        if min_pct > 0:
            print(f"Min abs total pct  : > {min_pct:.2f}%")

        print("-" * 80)

        for i, row in result.iterrows():

            color = row["ha_colour"]

            if str(color).lower() in ["green", "g", "bull", "1"]:
                icon = "🟢"
            elif str(color).lower() in ["red", "r", "bear", "-1"]:
                icon = "🔴"
            else:
                icon = "⚪"

            print(
                f"{i+1:>3}. {icon} {str(color):<8} | "
                f"candles={row['candle_count']:>3} | "
                f"total_pct={row['total_pct']:>8.2f}% | "
                f"idx=[{row['start_idx']} → {row['end_idx']}]"
            )

        print("=" * 80)
        print(f"Total intervals: {len(result)}\n")

    return result


def merge_same_color_intervals(df_intervals, min_candles, min_pct):
    merged = []

    for _, row in df_intervals.iterrows():

        if not merged:
            merged.append(row.to_dict())
            continue

        last = merged[-1]

        if row["ha_colour"] == last["ha_colour"]:

            # накапливаем
            last["candle_count"] += row["candle_count"]
            last["total_pct"] += row["total_pct"]

            # расширяем диапазон
            last["end_idx"] = row["end_idx"]

        else:
            merged.append(row.to_dict())

    return pd.DataFrame(merged)

def calc_heikin_ashi_intervals(
    df: pd.DataFrame,
    last_n: int = 50,
    colour=None,
    min_candles: int = 0,
    min_pct: float = 0.0,
    verbose: bool = False
) -> pd.DataFrame:
    """
    Подсчет серий подряд идущих Heikin Ashi свечей одного цвета.

    Требуемые поля:
        ha_colour
        pct

    Parameters
    ----------
    colour : str | int | None
        Фильтр по цвету серии.
        Например: 'green', 'red', 1, -1.
        None = все цвета.

    min_candles : int
        Минимальное количество свечей в серии.
        Проверка: candle_count > min_candles

    min_pct : float
        Минимальное абсолютное суммарное изменение серии (%).
        Проверка: abs(total_pct) > min_pct
    """

    work_df = df.copy()

    # Новый интервал при смене цвета
    work_df["interval_id"] = (
        work_df["ha_colour"] != work_df["ha_colour"].shift()
    ).cumsum()

    result = (
        work_df.groupby("interval_id")
        .agg(
            ha_colour=("ha_colour", "first"),
            candle_count=("ha_colour", "size"),
            total_pct=("pct", "sum"),
            start_idx=("ha_colour", lambda x: x.index[0]),
            end_idx=("ha_colour", lambda x: x.index[-1]),
        )
        .reset_index(drop=True)
    )

    # filtered = []

    # for _, item in result.iterrows():

    #     # первый интервал
    #     if not filtered:
    #         filtered.append(item.to_dict())
    #         continue

    #     # слабый интервал -> присоединяем к предыдущему 
    #     if (
    #         abs(item["total_pct"]) < min_pct
    #         or item["candle_count"] < min_candles
    #     ):

    #         filtered[-1]["total_pct"] += item["total_pct"]
    #         filtered[-1]["end_idx"] = item["end_idx"]
    #         filtered[-1]["candle_count"] += item["candle_count"]

    #     elif item["ha_colour"] == filtered[-1]["ha_colour"]:
    #         filtered[-1]["total_pct"] += item["total_pct"]
    #         filtered[-1]["end_idx"] = item["end_idx"]
    #         filtered[-1]["candle_count"] += item["candle_count"]
    #     else:
    #         filtered.append(item.to_dict())

    # result = pd.DataFrame(filtered)

    result = (
        result.tail(last_n)
        .reset_index(drop=True)
    )

    if verbose:
        print("\nHeikin Ashi intervals")
        print("=" * 80)

        if colour is not None:
            print(f"Colour filter      : {colour}")

        if min_candles > 0:
            print(f"Min candles        : > {min_candles}")

        if min_pct > 0:
            print(f"Min abs total pct  : > {min_pct:.2f}%")

        print("-" * 80)

        for i, row in result.iterrows():

            color = row["ha_colour"]

            if str(color).lower() in ["green", "g", "bull", "1"]:
                icon = "🟢"
            elif str(color).lower() in ["red", "r", "bear", "-1"]:
                icon = "🔴"
            else:
                icon = "⚪"

            print(
                f"{i+1:>3}. {icon} {str(color):<8} | "
                f"candles={row['candle_count']:>3} | "
                f"total_pct={row['total_pct']:>8.2f}% | "
                f"idx=[{row['start_idx']} → {row['end_idx']}]"
            )

        print("=" * 80)
        print(f"Total intervals: {len(result)}\n")

    return result

def get_first_hour_candle_change(df):
    """
    """ 
    change = 1
    for i in range(len(df) -1, 0, -1):
        if df.index[i].hour == 9 and df.index[i].minute == 30:
            previous_close = df['close'].iloc[i-1]
            first_candle_low = df['low'].iloc[i]
            first_candle_high = df['high'].iloc[i]
            first_candle_sign  = df['close'].iloc[i] > df['open'].iloc[i]
            
            if previous_close > first_candle_high:
                if first_candle_sign:
                    change =  first_candle_high / first_candle_low
                else:
                    change = first_candle_low / previous_close
            elif previous_close > first_candle_low:
                if first_candle_sign:
                    change = first_candle_high / first_candle_low
                else:
                    change = first_candle_low / first_candle_high
            else:
                if first_candle_sign:
                    change  = first_candle_high / previous_close
                else:
                    change = first_candle_low / first_candle_high
                
            open_price = df['open'].iloc[i]
            break
    return change, open_price


def first_hour_candle_sell_condition(df, up_sell_limit = 1.025, down_sell_limit = 0.98):
    """_summary_
    Sell at the end of market if time more then 15:45 and
    first hour candle change more then 2.5% 
    or less then -2%    
    Args:
        df (_type_): _description_
    """
    tzinfo_ny = pytz.timezone('America/New_York')
    new_york_time = datetime.now().astimezone(tzinfo_ny)
    new_york_hour = new_york_time.hour
    new_york_minute = new_york_time.minute
    new_york_week = new_york_time.weekday()
    
    first_candle_change, open_price= get_first_hour_candle_change(df)
    market_time_15min_before_closing = (new_york_hour == 15 and new_york_minute >= 45) and new_york_week in [0, 1, 2 ,3, 4] 
    
    if (market_time_15min_before_closing
        and (first_candle_change >= up_sell_limit
                or first_candle_change <= down_sell_limit
                or open_price > df['close'].iloc[-1]
            )
        ):
        return True
    else:
        return False


def first_hour_candle_buy_permisson(df, up_sell_limit = 1.02, down_sell_limit = 0.98):
    """_summary_
    Do not buy:
     1. After 15:20 if change < - 1.5%
    Args:
        df (_type_): _description_
    """
    tzinfo_ny = pytz.timezone('America/New_York')
    new_york_time = datetime.now().astimezone(tzinfo_ny)
    new_york_hour = new_york_time.hour
    new_york_minute = new_york_time.minute
    new_york_week = new_york_time.weekday()
    
    first_candle_change = get_first_hour_candle_change(df)
    market_time_40min_before_closing = (new_york_hour == 15 and new_york_minute >= 20) and new_york_week in [0, 1, 2 ,3, 4]
    market_time_25min_before_closing = (new_york_hour == 15 and new_york_minute >= 35) and new_york_week in [0, 1, 2 ,3, 4]
        #  and first_candle_change <= 0.988):
    if (market_time_25min_before_closing
        and (first_candle_change >= up_sell_limit
            or first_candle_change <= down_sell_limit)
        ):
        return False
    else:
        return True
    

def market_direction_permission(market_direction_dict):
    total = 0
    positive_count = 0
    negative_count = 0

    for value in market_direction_dict.values():
        total += value

        if value == 1:
            positive_count += 1
        elif value == -1:
            negative_count += 1
    if negative_count + positive_count > 0:
        ratio = (negative_count - positive_count) / (negative_count + positive_count)
    else:
        ratio = 1
    if (negative_count - positive_count > 10
        and ratio > 0.6
        ):
        return False
    else:
        return True