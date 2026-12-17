# 当前数据标注字段目录与完整样例（v4）

数据源：`data/processed/full_a_share_v4_annotated`（全量 10,517,986 行，5,475 只证券，2,428 个交易日，2016-12-16 至 2026-12-16）。

## 1. 标注总量

| 类别 | 列数 | 说明 |
|---|---:|---|
| `features` | 113 | 输入特征；其中 57 列同时是 `annotation_columns`（113 包含标注，不是另加） |
| `annotation_columns` | 57 | 指标状态/事件/位置/量能/有效性/生命周期标注 |
| `label_columns` | 55 | 未来 1/2/5/20 日收益、方向、路径、触阈、涨跌停等标签 |
| `aux_columns` | 4 | `total_shares`、`float_shares_eq`、`industry1_code`、`industry2_code` |

另有 v4 新增的 15 个输入特征（不是未来标签）：`log_total_mcap`、`log_float_mcap_eq`、`ind_ret5`、`ind_ret20`、`is_st`、`st_known`、`turnover_ma20`、`turnover_ratio20`、`log_amihud20`、`consec_up_days`、`consec_dn_days`、`rally_from_low20`、`dd_from_high20`、`rally_from_low60`、`dd_from_high60`。

## 2. 57 个 annotation 列

### 趋势与动量（16）

| 列 | 含义 |
|---|---|
| `rsi14` | 14 日 RSI |
| `rsi14_state` | -1 超卖(<30)；0 中性[30,70]；1 超买(>70) |
| `macd_dif_norm` | MACD DIF 归一值 |
| `macd_dea_norm` | MACD DEA 归一值 |
| `macd_hist_x2_norm` | MACD 柱（×2）归一值 |
| `macd_state` | 0 双负且 DIF<DEA；1 双负且 DIF≥DEA；2 DIF≥0 且 <DEA；3 双正且 DIF≥DEA |
| `macd_cross_event` | +1 金叉；-1 死叉；0 无 |
| `kdj_k` / `kdj_d` / `kdj_j` | KDJ 数值 |
| `kdj_reversal_event` | +1 低位金叉 K≤30；-1 高位死叉 K≥70；0 其余 |
| `ma5_ratio_v` | 5 日均线比值 |
| `ma20_dev_v` | 20 日均线偏离 |
| `ma60_dev` | 60 日均线偏离 |
| `ma_stack_state` | 2 强多；1 弱多；0 交织；-1 弱空；-2 强空 |
| `ma_align` | 均线排列 +1 / 0 / -1 |

### 波动与通道（7）

| 列 | 含义 |
|---|---|
| `boll_pctb` | BOLL %B |
| `boll_width` | BOLL 带宽 |
| `boll_state` | 0 C<L；1 L≤C<MID；2 MID≤C≤U；3 C>U |
| `boll_breakout_event` | +1 上破；-1 下破；0 无 |
| `atr14_norm` | 14 日 ATR 归一 |
| `atr_pct60` | 60 日 ATR 分位 |
| `atr_regime_state` | 0 低波动 p≤0.2；1 中性；2 高波动 p≥0.8 |

### 位置、回撤与速度（14）

| 列 | 含义 |
|---|---|
| `pos20` / `pos60` | 20 / 60 日区间位置 |
| `dd60` | 距 60 日高点回撤 |
| `price_pos250` | 250 日区间位置 |
| `pos250_state` | 250 日位置状态（低/中/高） |
| `hist_days` | 历史交易天数 |
| `hist_tier` | 历史长度分层 |
| `speed5_z` | 5 日速度 z 值 |
| `accel5_z` | 5 日加速度 z 值 |
| `trend_speed_state` | 0 快速下跌；1 下跌；2 横盘；3 上涨；4 快速上涨 |
| `acceleration_state` | 0 加速下跌；1 跌势放缓；2 平稳；3 涨势放缓；4 加速上涨 |
| `ev_turn5` | 5 日换手事件 |
| `ev_ma20_cross` | 均线交叉事件 |
| `ev_breakout20` | +2 放量突破；+1 突破；-1 跌破；-2 放量跌破；0 其余 |

### 有效性（4）

`ret1_valid`、`ret5_valid`、`ret20_valid`、`vol20_valid`：对应指标/收益的有效性标志。

### 量能与量价（15）

| 列 | 含义 |
|---|---|
| `vol_ratio20_ex` | 20 日量比（扩展版） |
| `amt_ratio20_ex` | 20 日成交额比（扩展版） |
| `vol_z60_ex` | 60 日量能 z 值 |
| `vol_pct250_ex` | 250 日量能分位 |
| `vol_chg_1` | 单日量能变化 |
| `vol_state` | 0 极度缩量；1 缩量；2 常态；3 温和放量；4 显著放量；5 极端放量 |
| `pv_state` | 1 涨增；2 涨平；3 涨缩；4 平增；5 平平；6 平缩；7 跌增；8 跌平；9 跌缩 |
| `pv_lim_state` | 0 非涨跌停；1 一字涨停；2 非一字涨停放量；3 非一字涨停缩/平量；4 一字跌停；5 非一字跌停放量；6 非一字跌停缩/平量 |
| `vol_breakout` / `vol_breakdown` / `vol_shrink_stabilize` | 放量突破 / 破位 / 缩量企稳事件 |
| `pv_top_diverge` / `pv_bottom_diverge` | 量价顶 / 底背离 |
| `vol_extreme_high` / `vol_extreme_low` | 量能极端高 / 低 |

### 生命周期（1）

- `resumption_day`：复牌日标志/天数。

> 枚举与阈值来自 `data/processed/full_a_share_v4_annotated/annotation_config.json`；所有状态/事件只使用 t 日及以前数据。

## 3. 55 个 label 列（未来标签）

| 组 | 列 |
|---|---|
| 收益与方向（6） | `fwd_ret_1/5/20`、`y_up_1/5/20` |
| 涨跌分类（4） | `y_class_1/2/5/20`（-1 缺失，0 跌，1 平，2 涨） |
| 连续涨跌停/一字板天数（4） | `k_limup_after`、`k_onedn_after`、`k_oneup_after`、`k_limdn_after` |
| 未来窗口涨跌停计数与首次（6） | `limit_up_count_next5/20`、`limit_dn_count_next5/20`、`first_limup_day_next20`、`first_limdn_day_next20` |
| 次日涨跌停/一字（4） | `next_lim_up`、`next_lim_dn`、`next_one_up`、`next_one_dn` |
| 路径极值（6） | `fwd_mfe_1/5/20`、`fwd_mae_1/5/20` |
| 截面排名（3） | `fwd_rank_1/5/20` |
| 触阈事件（18） | `fwd_touch_up5/10/20_{1,5,20}`、`fwd_touch_dn5/10/20_{1,5,20}` |
| 最大连涨/连跌（4） | `fwd_maxrunup_5/20`、`fwd_maxrundn_5/20` |

说明：`fwd_ret_h` 为 `close_forward[t+h]/close_forward[t]-1`；`y_up_h` 缺失为 -1，不能当 0；MFE/MAE 等路径标签要求未来 h 日窗口完整，否则缺失。

## 4. 一条完整真实样例

- 证券：**000001.SZ 平安银行**（sid=0，深市主板）
- 日期：**2023-01-03**
- 该行 197 列全部导出，134 个浮点列全部有限，55 个标签列全部非缺失
- 完整 197 列：`research/v5.2/sample-annotated-record.json`

关键值：

| 字段 | 值 | 字段 | 值 |
|---|---:|---|---:|
| close | 13.77 | volume | 219,412,800 |
| rsi14 | 65.0061 | rsi14_state | 0（中性） |
| macd_state | 2 | macd_cross_event | 0 |
| kdj_k / d / j | 65.663 / 50.312 / 96.363 | kdj_reversal_event | 0 |
| ma_stack_state | 1（弱多） | ma_align | 1 |
| boll_pctb | 1.0902 | boll_state | 3（C>U） |
| boll_breakout_event | 1（上破） | atr_regime_state | 1（中性） |
| pos20 | 0.9322 | pos60 | 0.9780 |
| dd60 | -0.0058 | price_pos250 | 0.5070 |
| hist_days | 1,721 | hist_tier | 3 |
| trend_speed_state | 4（快速上涨） | acceleration_state | 4（加速上涨） |
| ev_breakout20 | 2（放量突破） | vol_state | 4（显著放量） |
| pv_state | 1（涨增） | pv_lim_state | 0 |
| vol_ratio20_ex | 2.43996 | amt_ratio20_ex | 2.52428 |
| vol_pct250_ex | 0.96 | resumption_day | 0 |
| fwd_ret_1 | 0.039942（+3.99%） | y_up_1 / y_class_1 | 1 / 2 |
| fwd_ret_5 | 0.048656（+4.87%） | y_up_5 / y_class_5 | 1 / 2 |
| fwd_ret_20 | 0.031953（+3.20%） | y_up_20 / y_class_20 | 1 / 2 |
| fwd_mfe_1 / fwd_mae_1 | 0.047204 / -0.010167 | fwd_mfe_20 / fwd_mae_20 | 0.143065 / -0.010167 |
| fwd_rank_1 / 5 / 20 | 0.9477 / 0.8282 / 0.2687 | k_limup_after / k_onedn_after | 0 / 0 |
| next_lim_up / next_lim_dn | 0 / 0 | next_one_up / next_one_dn | 0 / 0 |

> 字段目录（机器可读）：`research/v5.2/annotation-catalog.json`；字段定义/阈值：`data/processed/full_a_share_v4_annotated/annotation_config.json` 与 `manifest.json`。
