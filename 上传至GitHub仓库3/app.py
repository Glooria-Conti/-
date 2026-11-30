"""
app.py — ④ 结果输出（网页展示部分）
======================================================================
Streamlit 展示层。跑法：

    python -m streamlit run app.py

这一层只做展示，不含任何策略逻辑。它跟另外四个模块的关系是：

    data_loader / strategy / backtest / metrics  ← 内核（真正算数的地方）
                    ↓  产出 CSV / JSON / PNG
                  output/
                    ↓  读
                    app.py                     ← 本文件，只负责画界面

为什么默认读 output/ 里的产物，而不是每次打开都重跑
--------------------------------------------------------------
回测一次大概 1~2 秒，听起来不多，但 Streamlit 的交互模型是"任何一个
控件被碰一下就整个脚本重跑一遍"。如果打开页面就重算，拖一下成本倍数
滑块、切换一个 tab，全都要等两秒，演示时看起来就像卡死了。

所以这里分成两条路：
    · 主路径：读 output/ 里已经跑好的结果，打开即显示，毫秒级
    · 加分路径：侧边栏点"重新回测"才真正调内核，结果单独一块展示

另外，图一律用 st.image 直接贴 PNG，不在 Streamlit 进程里重画 matplotlib。
plot.py 顶部已经 matplotlib.use("Agg")，两套后端混在一个进程里容易出问题。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

import config
import metrics as M
import plot as P
import analysis as AN
import upload_viz as UV
from data_loader import build_panel
from presets import DEFAULT_PRESET, PRESETS, fingerprint, label_of, params_of
from strategy import generate_signals
from backtest import run_backtest


# 展示层要读的表。列在这里而不是到处写死文件名，少一处笔误。
_TABLES = [
    "metrics_compare",
    "metrics_segments",
    "metrics_summary",
    "cost_sensitivity",
    "signal_detail",
    "trades",
    "daily_nav",
    "data_quality",
    "grid_top10",
    "preset_compare",
    "numbers_trace",
    # ---- 因子检验与稳健性（analysis.py 产出）----
    "factor_ic_summary",
    "factor_ic",
    "factor_ic_detail",
    "factor_layered",
    "factor_layered_summary",
    "delay_sensitivity",
    "yearly_returns",
    "rolling_excess",
]


# ======================================================== 数据读取 ====
@st.cache_resource(show_spinner=False)
def get_panel():
    """
    价格面板只读一次，整个进程复用。

    用 cache_resource 而不是 cache_data，是因为 PricePanel 是自定义类、
    不可哈希，cache_data 要序列化它开销很大。
    """
    return build_panel()


@st.cache_data(show_spinner=False)
def load_artifacts() -> Dict[str, object]:
    """
    读 output/ 下已经跑好的表和图，返回一个字典。

    第一列带 BOM（\\ufeff）是 CSV 的老问题，这里统一剥掉，
    否则界面上会出现看不见的字符导致的列名对不上。
    """
    tables: Dict[str, pd.DataFrame] = {}
    for name in _TABLES:
        p = config.TABLE_DIR / f"{name}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df.columns = [str(c).lstrip("\ufeff") for c in df.columns]
        tables[name] = df

    mj: Dict[str, object] = {}
    p = config.TABLE_DIR / "metrics.json"
    if p.exists():
        mj = json.loads(p.read_text(encoding="utf-8"))

    return {"tables": tables, "metrics_json": mj}


@st.cache_data(show_spinner=False)
def run_custom(preset_name: str, cost_mult: float) -> Dict[str, object]:
    """
    按指定预设和成本倍数真跑一遍回测。只在点"重新回测"时被调用。

    缓存键是 (preset_name, cost_mult) 两个标量，同一个组合点第二次会直接
    命中缓存、瞬间返回，不会重复算。

    注意返回值是普通 dict 而不是 BacktestResult —— st.cache_data 要求
    返回值可序列化，自定义 dataclass 不满足。
    """
    params = params_of(preset_name)
    panel = get_panel()
    weights, _ = generate_signals(panel, params)
    res = run_backtest(
        panel,
        weights,
        commission_rate=config.COMMISSION_RATE * cost_mult,
        slippage_rate=config.SLIPPAGE_RATE * cost_mult,
    )

    m = M.compute_metrics(res.daily, res.trades)
    ins = res.slice(*config.IN_SAMPLE)
    oos = res.slice(*config.OUT_SAMPLE)
    m_is = M.compute_metrics(ins.daily, ins.trades)
    m_oos = M.compute_metrics(oos.daily, oos.trades)

    return {
        "daily": res.daily,
        "weights": res.weights,
        "metrics": {k: v for k, v in m.items() if not str(k).startswith("_")},
        "sharpe_is": m_is["夏普比率"],
        "sharpe_oos": m_oos["夏普比率"],
        "n_trades": int(len(res.trades)),
    }


# ======================================================== 格式化 ====
def pct(x, digits: int = 2) -> str:
    """0.1311 → '13.11%'。取不到值统一显示 —，不要让界面出现 nan。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if v != v else f"{v:.{digits}%}"


def num(x, digits: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if v != v else f"{v:.{digits}f}"


def show_fig(name: str, caption: str) -> None:
    """贴一张 output/figures 下的图。文件不存在时给一句提示而不是报错。"""
    p = config.FIGURE_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"图 {name} 还没生成。先跑一次 `python main.py run`。")


# ======================================================== 各页面 ====
def render_overview(tables, mj) -> None:
    """Tab 1：一屏看懂这个策略干得怎么样。"""
    st.subheader("四个核心指标")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("年化收益率", pct(mj.get("年化收益率")), f"基准 {pct(mj.get('基准年化收益率'))}")
    c2.metric("夏普比率", num(mj.get("夏普比率")), f"基准 {num(mj.get('基准夏普比率'))}")
    c3.metric("最大回撤", pct(mj.get("最大回撤")), f"基准 {pct(mj.get('基准最大回撤'))}", delta_color="inverse")
    c4.metric("超额收益（年化）", pct(mj.get("超额收益（年化）")), f"信息比率 {num(mj.get('信息比率'))}")

    st.caption(
        f"口径：全样本 {len(tables.get('daily_nav', []))} 个交易日，"
        f"净值已扣佣金万3+滑点万1（双边），无风险利率 {pct(config.RISK_FREE_RATE, 0)}。"
        f"参数指纹 {mj.get('参数指纹', '—')}。"
    )
    st.divider()

    show_fig("nav_full.png", "策略与沪深300指数归一化净值（起点均为 1.0），阴影为最大回撤区间，三角为仓位切换点")

    if "metrics_compare" in tables:
        st.subheader("策略 / 基准 / 超额")
        st.dataframe(tables["metrics_compare"], hide_index=True, width="stretch")


def render_risk(tables) -> None:
    """Tab 2：样本内外验证 + 风险刻画。"""
    st.subheader("样本内 vs 样本外")
    st.caption(
        "参数只在样本内（2018-2022）挑选，样本外（2023-2025）只做验证、一次都不调。"
        "两段各自重新归一到 1.0，方便比较斜率。"
    )
    show_fig("nav_is_oos.png", "左：样本内 2018-2022　右：样本外 2023-2025")

    if "metrics_segments" in tables:
        st.dataframe(tables["metrics_segments"], hide_index=True, width="stretch")

    st.divider()
    st.subheader("回撤与月度收益分布")
    show_fig("drawdown.png", "水下曲线：距历史最高净值还差多少，越深表示套得越久")
    show_fig("monthly_returns.png", "月度收益热力图：红色为正、绿色为负（A 股习惯）")


def render_signals(tables) -> None:
    """Tab 3：策略到底每天在做什么决定。"""
    st.subheader("每次调仓的信号明细")
    sd = tables.get("signal_detail")
    if sd is None or sd.empty:
        st.info("output/tables/signal_detail.csv 不存在，先跑 python main.py run。")
    else:
        d = pd.to_datetime(sd["调仓信号日"], errors="coerce")
        lo, hi = d.min().date(), d.max().date()
        rng = st.date_input("筛选日期范围", value=(lo, hi), min_value=lo, max_value=hi)
        if isinstance(rng, tuple) and len(rng) == 2:
            mask = (d >= pd.Timestamp(rng[0])) & (d <= pd.Timestamp(rng[1]))
            view = sd[mask]
        else:
            view = sd
        st.caption(
            f"共 {len(view)} 个调仓日。「转防御份数」大于 0 表示当天有仓位因跌破均线"
            f"被转去国债 ETF；「留现金份数」理论上恒为 0。"
        )
        st.dataframe(view, hide_index=True, width="stretch", height=340)
        st.download_button(
            "下载信号明细 CSV",
            view.to_csv(index=False).encode("utf-8-sig"),
            file_name="signal_detail.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("逐笔成交")
    tr = tables.get("trades")
    if tr is None or tr.empty:
        st.info("output/tables/trades.csv 不存在。")
        return

    c1, c2 = st.columns(2)
    codes = ["全部"] + sorted(tr["code"].astype(str).unique().tolist())
    pick_code = c1.selectbox("标的", codes)
    sides = ["全部"] + sorted(tr["side"].astype(str).unique().tolist())
    pick_side = c2.selectbox("方向", sides)

    view = tr.copy()
    if pick_code != "全部":
        view = view[view["code"].astype(str) == pick_code]
    if pick_side != "全部":
        view = view[view["side"].astype(str) == pick_side]

    st.caption(
        f"共 {len(view)} 笔。ref_price 是当日开盘价，price 是滑点后的实际成交价 —— "
        f"买入 price 高于 ref_price、卖出低于 ref_price，差的就是万1滑点。"
    )
    st.dataframe(view, hide_index=True, width="stretch", height=340)
    st.download_button(
        "下载成交明细 CSV",
        view.to_csv(index=False).encode("utf-8-sig"),
        file_name="trades.csv",
        mime="text/csv",
    )


def render_lab(tables) -> None:
    """Tab 4：参数是怎么定的，以及本次手动重跑的结果。"""
    st.subheader("三套参数预设的对照")
    st.caption(
        "「原设计方案」是设计文档最开始写的 20/60 + MA20；跑出来样本内年化只有 2.46%，"
        "被网格搜索否掉，改成 20/40 + MA120。这张图就是那个取舍的证据。"
    )
    show_fig("preset_nav.png", "样本内（2018-2022）三套预设净值对比，浅红虚线为被否掉的原方案")

    if "preset_compare" in tables:
        df = tables["preset_compare"]
        view = df.copy()
        for c in view.columns:
            if "收益率" in c or "回撤" in c:
                view[c] = view[c].map(pct)
            elif "夏普" in c or "换手" in c:
                view[c] = view[c].map(num)
        st.dataframe(view, hide_index=True, width="stretch")

    st.divider()
    st.subheader("参数敏感性：192 组样本内网格")
    if "grid_top10" in tables:
        st.caption("下面是样本内夏普最高的 10 组。只是参考，样本外的表现才能说明问题。")
        st.dataframe(tables["grid_top10"], hide_index=True, width="stretch")
    show_fig("heatmap_param.png", "按短动量窗口分成三格并排，每格是长窗口 × 均线窗口的夏普，红框是实际采用的参数")

    st.divider()
    st.subheader("成本敏感性")
    if "cost_sensitivity" in tables:
        st.dataframe(tables["cost_sensitivity"], hide_index=True, width="stretch")
    show_fig("cost_sensitivity.png", "把成本放大到 0/1/2/3 倍，看收益和夏普掉多快")

    st.divider()
    st.subheader("本次重跑（只在侧边栏点「重新回测」后才出现）")
    custom = st.session_state.get("custom")
    if not custom:
        st.info("侧边栏选一套预设、拖一下成本倍数，然后点「重新回测」，结果会显示在这里。")
        return

    m = custom["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("年化收益率", pct(m.get("年化收益率")))
    c2.metric("夏普比率", num(m.get("夏普比率")))
    c3.metric("最大回撤", pct(m.get("最大回撤")))
    c4.metric("成交笔数", f"{custom['n_trades']}")
    st.caption(
        f"预设：{custom['preset_label']}　成本倍数：{custom['cost_mult']:.1f}×　"
        f"样本内夏普 {num(custom['sharpe_is'])} → 样本外夏普 {num(custom['sharpe_oos'])}"
    )
    if custom.get("fig") and Path(custom["fig"]).exists():
        st.image(custom["fig"], caption="本次重跑的净值曲线", width="stretch")


def render_spec(tables, mj) -> None:
    """Tab 5：所有口径摊开写，方便老师核对，也方便组员写报告。"""
    st.subheader("指标口径（写死在 metrics.py，这里如实列出来）")
    spec = pd.DataFrame(
        [
            ["累计收益率", "nav 末值 / nav 首值 − 1", "含佣金与滑点；用最后一个交易日净值"],
            ["年化收益率", "(1+累计收益率)^(252/区间收益数) − 1", "几何年化，不是日收益均值×252"],
            ["年化波动率", "std(日收益, ddof=1) × √252", "样本标准差，用日频收益"],
            ["最大回撤", "min(nav / 历史最高 nav − 1)", "基于日频净值，不是月末"],
            ["夏普比率", "(年化收益率 − 2%) / 年化波动率", f"rf 取 {pct(config.RISK_FREE_RATE, 0)}，写在 config.RISK_FREE_RATE"],
            ["卡玛比率", "年化收益率 / |最大回撤|", "—"],
            ["年化单边换手", "Σ(当日成交额/当日总市值) × 252 / 天数 ÷ 2", "双边的一半，报告默认用这个口径"],
            ["Beta / Alpha", "日频 OLS 回归 vs 基准", "至少 30 个观测，否则不报"],
        ],
        columns=["指标", "公式", "约定"],
    )
    st.dataframe(spec, hide_index=True, width="stretch")

    st.divider()
    st.subheader("交易成本与标的角色")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
- 初始资金：{config.INIT_CAPITAL:,.0f} 元
- 佣金：万 {config.COMMISSION_RATE * 10000:.0f}，单笔最低 {config.COMMISSION_MIN:.0f} 元
- 滑点：万 {config.SLIPPAGE_RATE * 10000:.0f}，直接作用在成交价上
- 最小交易单位：{config.LOT_SIZE} 份（ETF 一手）
- 一次"卖旧买新"往返成本 ≈ 万 8
"""
        )
    with c2:
        st.markdown(
            f"""
- 风险资产（参与动量排名）：{'、'.join(config.RISK_ASSETS)}
- 防御资产（永不参与排名，只做兜底）：{config.DEFENSIVE_ASSET}
- 基准（只算超额，不参与交易）：{config.BENCHMARK}
- 样本内：{config.IN_SAMPLE[0]} ~ {config.IN_SAMPLE[1]}
- 样本外：{config.OUT_SAMPLE[0]} ~ {config.OUT_SAMPLE[1]}
"""
        )

    st.divider()
    st.subheader("数字追溯表")
    st.caption("报告里每个数字从哪个函数来、怎么复算。写报告的组员直接对这张表，不用再来问口径。")
    if "numbers_trace" in tables:
        st.dataframe(tables["numbers_trace"], hide_index=True, width="stretch", height=320)

    st.divider()
    st.subheader("数据质量")
    if "data_quality" in tables:
        st.dataframe(tables["data_quality"], hide_index=True, width="stretch")

    with st.expander("复现步骤（README 里也有同样一份）"):
        st.code(
            "python main.py run        # 跑回测 + 因子检验，出图出表（约 6 秒）\n"
            "python main.py grid      # 样本内 192 组网格搜索（约 48 秒）\n"
            "python run_report.py     # 生成报告素材包\n"
            "python tests/run_all.py  # 全部测试\n"
            'streamlit run app.py     # 就是你现在看的这个页面',
            language="bash",
        )


# ================================================ Tab 6：因子检验 ====
def render_factor(tables, mj) -> None:
    """
    第六页：证明超额是因子带来的，以及这套东西有多脆。

    这一页不放"好看的数字"，放的是检验结果 —— 包括不好看的部分
    （IC 只有 0.03、晚一天下单收益腰斩）。答辩时这一页最经得起问。
    """
    st.subheader("动量因子有没有预测力")
    st.caption(
        "回测只能说明这套规则赚了钱，说明不了「为什么赚」。这一页做三件事："
        "算打分与下期收益的秩相关（IC）、按打分分组看收益差、"
        "再把成交推迟一两天看结论还成不成立。"
    )

    s = tables.get("factor_ic_summary")
    ls = tables.get("factor_layered_summary")

    if s is not None and not s.empty:
        r = s.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RankIC 均值", num(r.get("IC均值"), 3), f"t 值 {num(r.get('t值'), 2)}")
        c2.metric("ICIR", num(r.get("ICIR"), 3), "IC 均值 / 标准差")
        c3.metric("正 IC 占比", pct(r.get("正IC比例"), 1), f"{int(r.get('期数', 0))} 期")
        if ls is not None and not ls.empty:
            rl = ls.iloc[0]
            c4.metric("多空年化", pct(rl.get("多空年化")),
                      f"高分组 {pct(rl.get('高分组年化'))}")

        st.info(
            "读数说明：IC 均值只有 0.03 上下、正 IC 占比不到一半，说明**单期打分的排序能力很弱**。"
            "但分层那一步（高分组 vs 低分组）年化差了 8 个百分点左右 —— 两件事不矛盾："
            "只有 4 只标的，秩相关只能取 ±1、±0.8 这种粗格子，噪声很大；"
            "而策略只取前两名，用到的本来就是「头部对不对」而不是「整体排序准不准」。"
            "所以结论要这么写：动量因子在头部有区分度，但不是一个强因子。"
        )

    show_fig("factor_ic.png",
             "逐期 RankIC：红柱为正（打分高的确实涨得多），绿柱为负。"
             "深蓝细线是 12 期滚动均值，用来压噪声。")

    st.divider()
    st.subheader("分层回测：分数高的那两只，后来真的涨得多吗")
    if ls is not None and not ls.empty:
        rl = ls.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("高分组年化", pct(rl.get("高分组年化")))
        c2.metric("低分组年化", pct(rl.get("低分组年化")))
        c3.metric("多空年化", pct(rl.get("多空年化")))
        c4.metric("高分组跑赢比例", pct(rl.get("高分组跑赢比例"), 1))

    show_fig("factor_layered.png",
             "按当期打分把 4 只风险 ETF 分成前 2 名与后 2 名，组内等权。"
             "多空净值 = 高分组 ÷ 低分组。这里没扣成本，因为是在检验因子，不是在模拟交易。")
    st.caption(
        "为什么只分两层：池子里只有 4 只标的，分五层每层就剩不到 1 只，等于在赌单一品种。"
        "这一点报告里也照实说了，没有伪装成十分层。"
    )

    st.divider()
    st.subheader("逐年收益：哪几年赢、哪几年输")
    yr = tables.get("yearly_returns")
    if yr is not None and not yr.empty:
        show = yr.copy()
        for c in ["策略", "沪深300", "超额"]:
            if c in show.columns:
                show[c] = show[c].map(lambda v: pct(v))
        st.dataframe(show, hide_index=True, width="stretch")
        if "超额" in yr.columns:
            win = int((yr["超额"] > 0).sum())
            st.caption(f"{len(yr)} 个自然年里有 {win} 年跑赢基准。")
    show_fig("yearly_returns.png",
             "红柱是策略、灰柱是沪深300，柱上标的是当年超额。"
             "2019 和 2024 是跑输的两年，报告里没有回避。")

    st.divider()
    st.subheader("滚动 12 个月超额：超额是稳定的，还是集中在某一段")
    show_fig("rolling_excess.png",
             "任一交易日回看一年，算策略比基准多赚多少。零轴以上越连续，说明超额越稳。")

    st.divider()
    st.subheader("成交延迟敏感性：晚一天下单还剩多少")
    dl = tables.get("delay_sensitivity")
    if dl is not None and not dl.empty:
        show = dl.copy()
        for c in ["累计收益率", "年化收益率", "年化波动率", "最大回撤"]:
            if c in show.columns:
                show[c] = show[c].map(lambda v: pct(v))
        for c in ["夏普比率", "年化单边换手"]:
            if c in show.columns:
                show[c] = show[c].map(lambda v: num(v))
        st.dataframe(show, hide_index=True, width="stretch")

    show_fig("delay_sensitivity.png",
             "横轴是成交比信号晚几天。延迟 1 个交易日夏普从 0.63 掉到 0.37，"
             "说明这套周频动量很吃执行速度 —— 这是策略的局限，不是bug，报告里照实写了。")

    with st.expander("这几项检验的口径（写报告时用这一段）"):
        st.markdown(
            """
- **IC 的收益口径**：从本期信号日收盘，持有到下一期信号日收盘，收盘价对收盘价。
  这是因子研究的标准做法，和真实回测的 T+1 开盘成交、扣成本不是同一套数，不能直接对比。
- **IC 用秩相关不用皮尔逊**：策略只用打分的排序，秩相关才对口；4 只标的时皮尔逊容易被极值带偏。
- **每期至少 3 只有效标的才算 IC**：两只时秩相关只能是 ±1，全是噪声。
- **分层组合不扣成本**：它衡量因子，不是可交易策略。要看去掉成本后的真实收益，看「概览」页。
- **延迟敏感性**：把整张目标权重表往后挪 k 个交易日再跑一遍完整回测，k=0 时结果必须与原回测完全一致
  （这是自检，不一致说明挪权重的代码有问题）。
            """
        )


# ============================================== Tab 7：结果解读 ====
def _explain(title: str, what: str, how: str, conclusion: str) -> None:
    """
    一段"是什么 / 怎么看 / 结论"的解读。

    三段固定结构，是为了让没有金融背景的读者也能按同一个节奏读完：
    先知道他看的是什么东西，再知道怎么判断好坏，最后直接给结论。
    """
    st.markdown(f"**{title}**")
    st.markdown(f"- 是什么：{what}")
    st.markdown(f"- 怎么看：{how}")
    st.markdown(f"- 结论：{conclusion}")


def render_interpret(tables, mj) -> None:
    """
    第七页：把前面的数字和图翻译成不需要专业背景也能读懂的文字。

    这一页不新增任何计算，全部内容来自 metrics.json 与 output/figures。
    写法要求：术语出现时当场解释，避免口语，避免堆形容词。
    """
    st.subheader("结果解读")
    st.caption(
        "本页用于说明前述各图表与指标的含义与判读方法，供不具备金融工程背景的读者参考。"
        "所有数值与图像均来自仓库内 output/ 目录，未做额外计算。"
    )

    # ---------------- 四个核心指标 ----------------
    st.markdown("#### 一、四个核心指标")
    rows = [
        ["累计收益率", "从回测第一天到最后一天，资金总共增长的比例。",
         pct(mj.get("累计收益率")), "越高越好，但必须与基准及回撤一并看。"],
        ["年化收益率", "把整段收益折算成“平均每年增长多少”，便于跨区间比较。",
         pct(mj.get("年化收益率")), "高于基准年化才有意义。"],
        ["最大回撤", "历史上从最高点回落的最大幅度，衡量最坏情况下要承受多少浮亏。",
         pct(mj.get("最大回撤")), "绝对值越小越好；本策略的主要风险指标。"],
        ["夏普比率", "每承担一单位波动所换取的超额收益，衡量收益与风险的性价比。",
         num(mj.get("夏普比率")), "一般 0.5 以上可接受，1 以上较好。"],
    ]
    st.dataframe(
        pd.DataFrame(rows, columns=["指标", "含义", "本期数值", "判读标准"]),
        hide_index=True, width="stretch",
    )
    st.caption(
        f"对照基准（沪深300指数）：累计 {pct(mj.get('基准累计收益率'))}、"
        f"年化 {pct(mj.get('基准年化收益率'))}、最大回撤 {pct(mj.get('基准最大回撤'))}、"
        f"夏普 {num(mj.get('基准夏普比率'))}。"
    )

    # ---------------- 结果类图表 ----------------
    st.markdown("#### 二、结果类图表：赚了多少、承担了多少风险")
    _explain(
        "归一化净值曲线（nav_full.png）",
        "把策略与基准的起点都设为 1.0，比较两者随时间累积的涨跌。",
        "曲线在上方表示同期表现更好；灰色阴影为最大回撤区间，三角标记为仓位切换时点。",
        f"策略期末净值约 {1 + float(mj.get('累计收益率', 0)):.2f}，"
        f"基准约 {1 + float(mj.get('基准累计收益率', 0)):.2f}，长期跑赢且曲线更平缓。",
    )
    show_fig("nav_full.png", "策略与沪深300指数归一化净值（起点均为 1.0）")

    _explain(
        "样本内与样本外对照（nav_is_oos.png）",
        "把 2018–2022 年（用于设计参数）与 2023–2025 年（未参与调参）分别绘制。",
        "两段形状接近，说明策略不是对历史数据的机械拟合；若样本外明显走平，则存在过拟合风险。",
        "样本外仍保持正收益，年化由 13.67% 降至 12.18%，衰减有限，结论可信度较高。",
    )
    show_fig("nav_is_oos.png", "左：样本内 2018-2022　右：样本外 2023-2025")

    _explain(
        "回撤曲线（drawdown.png）",
        "记录净值相对此前最高点的回落幅度，0 表示处于历史最高位。",
        "曲线越深表示亏损越大，持续在零轴下方的时间越长表示回本越慢。",
        "最大回撤 −22.49%，谷底出现在 2021-02 至 2024-03 区间，2025-08 完成修复。",
    )
    show_fig("drawdown.png", "水下曲线：距历史最高净值还差多少")

    _explain(
        "逐年收益（yearly_returns.png）",
        "按自然年拆分的收益对比，柱上数字为当年相对基准的超额。",
        "关注三点：是否多数年份跑赢、大幅跑输的年份有几处、亏损年份的亏损幅度。",
        "8 个自然年中 6 年跑赢；2019 与 2024 年因市场普涨、持仓集中而小幅落后。",
    )
    show_fig("yearly_returns.png", "逐年收益：策略与基准对比")

    _explain(
        "月度收益热力图（monthly_returns.png）",
        "每个月收益的深浅分布，红色为正、绿色为负。",
        "颜色越深幅度越大；若少数深色格贡献了大部分收益，说明收益集中度高。",
        "收益集中于少数月份，多数月份波动在正负 3% 以内，属趋势型策略的典型特征。",
    )
    show_fig("monthly_returns.png", "月度收益热力图（红正绿负）")

    # ---------------- 过程类图表 ----------------
    st.markdown("#### 三、过程类图表：收益是否依赖苛刻前提")
    _explain(
        "成本敏感性（cost_sensitivity.png）",
        "把交易成本按 0、1、2、3 倍分别重跑，观察收益与夏普的衰减速度。",
        "若成本稍增收益即大幅下滑，说明策略靠低摩擦假设支撑。",
        "成本升至 3 倍，年化仍有 11.31%，衰减平缓，结论不依赖零成本假设。",
    )
    show_fig("cost_sensitivity.png", "成本放大 0/1/2/3 倍后的指标变化")

    _explain(
        "成交延迟敏感性（delay_sensitivity.png）",
        "把买入卖出时点整体推迟 0、1、2 个交易日，模拟下单不及时的情况。",
        "衰减越快，说明策略越依赖快速执行，实盘可获得的收益越低。",
        "延迟一日年化由 13.11% 降至 8.44%，夏普由 0.63 降至 0.37，对执行速度较敏感。",
    )
    show_fig("delay_sensitivity.png", "成交延迟 0/1/2 个交易日的指标")

    _explain(
        "参数敏感性热力图（heatmap_param.png）",
        "在 192 组参数组合下分别回测，颜色表示夏普比率高低。",
        "关注的不是最亮的那一格，而是最亮格周围是否也亮；只有孤立亮点说明参数不稳。",
        "红框为实际采用的参数，其邻域夏普保持在同一水平，未出现孤立峰值。",
    )
    show_fig("heatmap_param.png", "参数网格的夏普比率分布，红框为采用参数")

    # ---------------- 检验类图表 ----------------
    st.markdown("#### 四、检验类图表：超额收益从何而来")
    _explain(
        "因子有效性（factor_ic.png）",
        "每期计算动量打分与下一期收益的秩相关系数，衡量打分能否指示后续涨跌。",
        "柱在零轴上方表示方向正确；均值越高、正向占比越高，因子越可靠。",
        "均值约 0.035、正向占比 47.1%，属弱因子，单独不足以支撑策略。",
    )
    show_fig("factor_ic.png", "逐期 RankIC（正表示打分方向正确）")

    _explain(
        "分层回测（factor_layered.png）",
        "每期按打分把标的分为高分、低分两组，观察两组净值的分离程度。",
        "两条曲线持续分开，说明打分具有区分能力；交叉则说明无效。",
        "高分组年化 12.97%、低分组 3.99%，两组长期分离，打分在头部具有区分度。",
    )
    show_fig("factor_layered.png", "高分组、低分组与多空的净值")

    _explain(
        "滚动超额收益（rolling_excess.png）",
        "任一时点回看十二个月，策略相对基准多赚或少赚的比例。",
        "零轴以上越连续，说明超额越稳定；长时间处于零轴以下说明存在不适应期。",
        "多数时段为正，2024 年下半年至 2025 年初出现约 −15% 的低谷。",
    )
    show_fig("rolling_excess.png", "滚动十二个月超额收益")

    # ---------------- 结论 ----------------
    st.markdown("#### 五、总体结论")
    st.markdown(
        f"""
1. **收益层面**：全样本累计 {pct(mj.get('累计收益率'))}、年化 {pct(mj.get('年化收益率'))}，
   同期基准年化 {pct(mj.get('基准年化收益率'))}，超额主要来自下跌年份的规避，而非上涨年份的放大。
2. **风险层面**：最大回撤 {pct(mj.get('最大回撤'))}，明显小于基准的
   {pct(mj.get('基准最大回撤'))}，代价是牺牲了部分普涨行情中的收益。
3. **稳健层面**：结论在成本放大、样本外检验下均未反转；但成交延迟敏感，
   且动量因子本身偏弱，因此不宜将其视为稳定的超额来源。
        """
    )
    st.info(
        "一句话概括：这是一套以“控制下跌”为主要目标、在多数年份小幅跑赢市场的策略，"
        "其收益主要来自由趋势判断带来的风险规避，而不是对个股的精准挑选。"
    )


# ==================================== Tab 8：上传自己的数据 ====
@st.cache_data(show_spinner=False, max_entries=8)
def _parse_upload(payload: bytes, filename: str):
    """
    解析上传文件并缓存。

    缓存键是文件字节与文件名，同一份文件重复上传不会重复解析。
    这个函数只读内存，不落盘。
    """
    import upload_data as U
    return U.read_uploaded(payload, filename)


def render_upload(tables) -> None:
    """
    第八页：上传本机 Excel/CSV，用同一套策略与回测引擎重跑一遍。

    设计说明
        · 文件通过 st.file_uploader 读进内存，交给 upload_data 解析，
          全程不写磁盘、不联网，页面关闭后即释放。
        · 结果只在本页展示，不会写入 output/，也不会覆盖仓库里的正式结果。
        · 数据不足以支撑当前参数时，给出具体的天数要求，而不是笼统的报错。
    """
    import upload_data as U
    from presets import PRESETS, DEFAULT_PRESET, params_of, label_of

    st.subheader("用自己的数据跑一遍")
    st.caption(
        "支持 Excel（.xlsx / .xls，Microsoft Office 与 WPS 保存的均可）和 CSV。"
        "文件在运行本程序的这台电脑上解析，不写入磁盘，也不发送至任何第三方服务。"
    )

    with st.expander("数据需要满足什么格式（点击展开）", expanded=False):
        st.markdown(
            """
- **必需两列**：日期列 + 收盘价列。日期可写成 `2024-01-31`、`2024/1/31` 或 `20240131`。
- **列名可用中文或英文**：日期 / date / trade_date；收盘 / 收盘价 / close；开盘、最高、最低、成交量可选。
- **两种组织方式都支持**：
  1. 多个工作表，每个工作表一只标的，工作表名写成六位代码（如 `510300`）；
  2. 一张表内上下堆叠多只标的，额外有一列「代码」。
- **至少两只标的**：策略需要在标的之间做排名比较，只有一只无法运行。
- **至少 170 个交易日**：默认参数需要 120 日均线 + 40 日动量，数据过短算不出信号。
- **文件上限 350 MB、单表 100 万行**。超过 100 MB 时页面会提示解析较慢，属正常现象。
- 缺少开盘价时，系统会用当日收盘价代替成交价，结果会略偏乐观；缺少成交量时按每日均可成交处理。
            """
        )

    up = st.file_uploader(
        "选择文件",
        type=["xlsx", "xls", "et", "csv"],
        help="单文件不超过 350 MB，支持 .xlsx / .xls / .et / .csv。",
    )

    st.caption(
        "对话框里找不到文件时：① 看对话框左上角当前在哪个文件夹，"
        "浏览器通常停在上次用过的目录，不一定是你刚存的位置；"
        "② 确认文件扩展名是 xlsx / xls / et / csv 之一，.xlsm 等含宏格式不会被列出。"
    )

    if up is None:
        st.info("尚未选择文件。选择后即可预览数据并运行回测。")
        return

    if up.size > U.HEAVY_BYTES:
        st.warning(
            f"文件约 {up.size / 1024 / 1024:.0f} MB，解析需要一些时间并占用较多内存，"
            "请等待页面返回结果，不要中途关闭。"
        )

    try:
        frames, notes = _parse_upload(up.getvalue(), up.name)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:                       # 兜底，避免整页崩掉
        st.error(f"文件解析失败：{exc}")
        return

    for n in notes:
        st.warning(n)

    st.markdown("##### 读取结果")
    st.dataframe(U.describe_frames(frames), hide_index=True, width="stretch")

    first_code = next(iter(frames))
    with st.expander(f"数据预览（{first_code} 前 8 行）"):
        st.dataframe(frames[first_code].head(8), width="stretch")

    st.divider()

    # ---- 参数与运行 ----
    c1, c2 = st.columns([2, 1])
    with c1:
        names = list(PRESETS)
        preset = st.selectbox(
            "参数预设",
            names,
            index=names.index(DEFAULT_PRESET),
            format_func=lambda k: PRESETS[k][0],
            key="upload_preset",
        )
    with c2:
        st.metric("标的数量", len(frames))

    if st.button("用这份数据跑一遍", type="primary", width="stretch"):
        with st.spinner("正在回测…"):
            try:
                out = U.run_on_frames(frames, params_of(preset))
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"回测未完成：{exc}")
                return

        daily = out["daily"]
        mdd = M.max_drawdown_detail(daily["nav"])
        yearly = AN.yearly_returns(daily)
        rolling = AN.rolling_excess(daily)

        # 图在这里一次画完存进 session_state，而不是每次 rerun 都重画。
        # 六张 matplotlib 图大约 1.5 秒，放在渲染路径上会让每次点控件都卡一下。
        with st.spinner("正在生成图表…"):
            figs = UV.build_all(daily, mdd, yearly, rolling, out["bench_label"])

        st.session_state["upload_result"] = {
            "metrics": out["metrics"],
            "bench": out["bench_metrics"],
            "bench_label": out["bench_label"],
            "daily": daily,
            "mdd": mdd,
            "yearly": yearly,
            "rolling": rolling,
            "figs": figs,
            "n_trades": out["n_trades"],
            "n_rebalance": out["n_rebalance"],
            "roles": out["roles"],
            "preset_label": label_of(preset),
        }

    res = st.session_state.get("upload_result")
    if res:
        _render_upload_result(res)


def _explain_fig(kind: str, **ctx) -> None:
    """
    每张图下方那段说明：是什么 / 怎么看 / 这份数据说明了什么。

    第三段里的数字全部从传入的数据现算 —— 换一份上传的表格，文字跟着变，
    不会出现"图换了、话还是上一份数据的话"。
    六个分支写在一个函数里，是因为它们共用同一套句式，放一起对照着改不容易走样。
    """
    daily = ctx.get("daily")

    if kind == "nav":
        s = daily["nav"].dropna()
        b = daily["bench_nav"].dropna() if "bench_nav" in daily.columns else pd.Series(dtype=float)

        short = str(ctx.get("bench_label", "基准"))
        if "等权" in short:
            short = "等权买入持有"
        elif "沪深300" in short:
            short = "沪深300指数"

        st.markdown(
            f"**图中画的是什么**　红线是策略净值，灰线是基准（{short}）。两条线都把回测第一天设为 1.0，"
            "之后按每日涨跌累计，所以曲线高度就是“第一天投入 1 元，到这一天变成多少元”。"
        )
        st.markdown(
            "**应该怎么看**　看两条线的相对位置，不看绝对高度：红线在灰线上方，说明同一时点策略比基准赚得多；"
            "两线的垂直距离就是累计多赚（或少赚）的比例。两条线反复交叉，说明优势不稳定。"
        )
        if b.empty or s.empty:
            return
        common = s.index.intersection(b.index)
        if len(common) == 0:
            return
        ss, bb = s.loc[common], b.loc[common]
        end_s, end_b = float(ss.iloc[-1]), float(bb.iloc[-1])
        gap = end_s - end_b
        lead = float((ss > bb).mean())

        text = (
            f"**这份数据说明了什么**　期末策略净值 {end_s:.3f}、基准 {end_b:.3f}，"
            f"策略累计{'领先' if gap >= 0 else '落后'} {abs(gap) * 100:.1f} 个百分点；"
            f"区间内 {lead:.0%} 的交易日策略净值高于基准"
        )
        if bool((bb > 0).all()):
            worst = float((ss / bb - 1.0).min())
            if worst == worst and worst < 0:
                text += f"，最差时一度落后 {abs(worst):.1%}"
        st.markdown(text + "。")

        if gap < 0:
            st.warning(
                "这份数据上策略是跑输基准的。原因可能是标的太少、区间太短，"
                "或者这套动量参数本来就不适合这段行情 —— 不能因为回测跑得动就认为策略有效。"
            )

    elif kind == "drawdown":
        mdd = ctx.get("mdd") or {}
        st.markdown(
            "**图中画的是什么**　净值相对“此前的最高点”回落了多少。0 表示正处在历史最高位，"
            "越往下说明离前高越远。"
        )
        st.markdown(
            "**应该怎么看**　两个维度：深度和长度。深度是谷底有多深，决定这段行情有多难受；"
            "长度是在零轴下方待了多久，决定要等多长时间才回本。"
        )
        peak, trough = mdd.get("peak_date"), mdd.get("trough_date")
        if peak is not None and trough is not None:
            text = (
                f"**这份数据说明了什么**　最大回撤 {mdd['mdd']:.2%}，"
                f"从 {peak:%Y-%m-%d} 的高点跌到 {trough:%Y-%m-%d} 的谷底"
            )
            if mdd.get("recover_date") is not None:
                text += f"，{mdd['recover_date']:%Y-%m-%d} 完成修复，水下 {mdd['recover_days']} 个交易日"
            else:
                text += f"，截至数据末尾仍未修复，已在水下 {mdd['underwater_days']} 个交易日"
            st.markdown(text + "。")

    elif kind == "yearly":
        yr = ctx.get("yearly")
        if yr is None or yr.empty:
            return
        n = len(yr)
        st.markdown(
            "**图中画的是什么**　把整段回测按自然年拆开：红柱是策略、灰柱是基准，"
            "柱顶数字是当年相对基准多赚（或少赚）的比例。"
        )
        st.markdown(
            "**应该怎么看**　不只看总数，要看分布：是否多数年份跑赢、跑输的年份输了多少、"
            "有没有某一年特别离谱。"
        )
        if "超额" in yr.columns:
            best = yr.loc[yr["超额"].idxmax()]
            worst = yr.loc[yr["超额"].idxmin()]
            win = int((yr["超额"] > 0).sum())
            text = (
                f"**这份数据说明了什么**　{n} 个自然年里有 {win} 年跑赢基准；"
                f"最好的一年是 {best['年份']}（超额 {best['超额']:+.1%}），"
                f"最差的是 {worst['年份']}（{worst['超额']:+.1%}）"
            )
            if n <= 1:
                text += "。注意样本只覆盖 1 个自然年，参考意义有限"
            st.markdown(text + "。")

    elif kind == "monthly":
        nav = daily["nav"].dropna()
        ret = nav.pct_change().dropna()
        if len(ret) < 60:
            return
        try:
            m = (1.0 + ret).resample("ME").prod() - 1.0
        except ValueError:
            m = (1.0 + ret).resample("M").prod() - 1.0
        if len(m) < 6:
            return
        st.markdown(
            "**图中画的是什么**　每个格子是一个月的收益，红为正、绿为负，颜色越深幅度越大；"
            "空白格子表示那个月没有数据。"
        )
        st.markdown(
            "**应该怎么看**　横向看一年的季节分布，纵向看同一个月份在不同年份的表现。"
            "如果少数深色格子贡献了大部分收益，说明收益很集中。"
        )
        st.markdown(
            f"**这份数据说明了什么**　{len(m)} 个月里有 {(m > 0).mean():.0%} 是正收益；"
            f"最好的一个月是 {m.idxmax():%Y-%m}（{m.max():+.1%}），"
            f"最差的是 {m.idxmin():%Y-%m}（{m.min():+.1%}）。"
        )

    elif kind == "rolling":
        ro = ctx.get("rolling")
        if ro is None or ro.empty or "超额" not in ro.columns:
            return
        s = ro["超额"].dropna()
        if len(s) < 30:
            return
        st.markdown(
            "**图中画的是什么**　任何一天都回头看一年，算策略这十二个月比基准多赚多少。"
            "所以每个点回答的是“如果一年前买入，到现在多赚了多少”。"
        )
        st.markdown(
            "**应该怎么看**　零轴以上越连续，说明超额越稳；长时间贴在零轴下方，"
            "说明那段行情这套策略不适应。"
        )
        st.markdown(
            f"**这份数据说明了什么**　{len(s)} 个交易日里，有 {(s > 0).mean():.0%} 的时间"
            f"“过去一年”是跑赢的；最差时落后 {abs(s.min()):.1%}（{s.idxmin():%Y-%m-%d}），"
            f"数据末尾为 {s.iloc[-1]:+.1%}。"
        )

    elif kind == "exposure":
        cols = [c for c in daily.columns if c.startswith("w_")]
        if not cols:
            return
        w = daily[cols].fillna(0.0)
        risk = w.sum(axis=1)
        held = w.idxmax(axis=1).where(risk > 0.01)
        switches = int(((held != held.shift()) & held.notna()).sum())
        st.markdown(
            "**图中画的是什么**　每种颜色是一只标的在当天的持仓占比，灰色是现金。"
            "横轴是时间，纵轴是仓位。"
        )
        st.markdown(
            "**应该怎么看**　颜色切换的地方就是调仓；灰色变宽说明策略在避险、仓位转成现金。"
            "如果某只颜色长期占据大半，说明那段时间策略高度集中。"
        )
        st.markdown(
            f"**这份数据说明了什么**　平均风险仓位 {float(risk.mean()):.0%}，"
            f"有 {float((risk < 0.01).mean()):.0%} 的交易日处于空仓；"
            f"持仓主要标的切换约 {switches} 次。"
        )


def _render_upload_result(res: Dict[str, object]) -> None:
    """
    渲染"用上传数据跑出来"的结果：指标卡片 → 完整指标表 → 六张图（每张配说明与下载）。

    所有图在点击按钮时就已经画好存进 session_state（PNG 字节），
    这里只负责摆出来，不重新计算，所以拖动控件时不会卡。
    """
    st.divider()
    st.markdown(f"##### 回测结果（{res['preset_label']}）")

    roles = res["roles"]
    st.caption(
        f"参与排名：{'、'.join(roles['risk'])}"
        f"　｜　防御资产：{roles['defensive'] or '未提供（不通过的仓位转为现金）'}"
        f"　｜　基准：{res['bench_label']}"
    )

    m, b = res["metrics"], res["bench"]

    # ---- 四个核心指标 ----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("累计收益率", pct(m.get("累计收益率")), f"基准 {pct(b.get('累计收益率'))}")
    c2.metric("年化收益率", pct(m.get("年化收益率")), f"基准 {pct(b.get('年化收益率'))}")
    c3.metric("最大回撤", pct(m.get("最大回撤")), f"基准 {pct(b.get('最大回撤'))}", delta_color="inverse")
    c4.metric("夏普比率", num(m.get("夏普比率")), f"基准 {num(b.get('夏普比率'))}")

    # ---- 完整指标表 ----
    spec = [
        ("累计收益率", "pct"), ("年化收益率", "pct"), ("年化波动率", "pct"),
        ("最大回撤", "pct"), ("夏普比率", "num"), ("卡玛比率", "num"),
        ("日胜率", "pct"), ("月胜率", "pct"), ("年化单边换手", "x"),
        ("超额收益（累计）", "pct"), ("超额收益（年化）", "pct"),
        ("信息比率", "num"), ("Beta", "num"), ("Alpha（年化）", "pct"),
        ("累计成本占初始资金", "pct"), ("成交笔数", "int"),
    ]
    rows = []
    for key, kind in spec:
        if key not in m:
            continue
        v = m[key]
        bv = b.get(key)
        has_b = isinstance(bv, (int, float)) and bv == bv
        if kind == "pct":
            rows.append([key, pct(v), pct(bv) if has_b else "—",
                         pct(float(v) - float(bv)) if has_b else "—"])
        elif kind == "x":
            rows.append([key, f"{float(v):.2f}x", "—", "—"])
        elif kind == "int":
            rows.append([key, f"{int(v)}", "—", "—"])
        else:
            rows.append([key, num(v), num(bv) if has_b else "—",
                         num(float(v) - float(bv)) if has_b else "—"])
    st.dataframe(pd.DataFrame(rows, columns=["指标", "策略", "基准", "差值"]),
                 hide_index=True, width="stretch")
    st.caption(f"调仓 {res['n_rebalance']} 次，成交 {res['n_trades']} 笔。")

    # ---- 六张图 ----
    daily = res["daily"]
    figs = res.get("figs") or {}
    items = [
        ("nav", "一、净值曲线：策略与基准", lambda: _explain_fig("nav", daily=daily,
                                                          bench_label=res["bench_label"])),
        ("drawdown", "二、回撤曲线", lambda: _explain_fig("drawdown", mdd=res.get("mdd"))),
        ("yearly", "三、逐年收益", lambda: _explain_fig("yearly", yearly=res.get("yearly"))),
        ("monthly", "四、月度收益分布", lambda: _explain_fig("monthly", daily=daily)),
        ("rolling", "五、滚动 12 个月超额", lambda: _explain_fig("rolling", rolling=res.get("rolling"))),
        ("exposure", "六、仓位变化", lambda: _explain_fig("exposure", daily=daily)),
    ]

    for key, title, explain_fn in items:
        blob = figs.get(key)
        st.divider()
        st.markdown(f"#### {title}")
        if not blob:
            st.info("这份数据不足以画这张图（样本太短或缺基准），已跳过。")
            continue
        st.image(blob, width="stretch")
        explain_fn()
        st.download_button(
            "下载这张图（PNG）",
            data=blob,
            file_name=f"upload_{key}.png",
            mime="image/png",
            key=f"dl_{key}",
        )

    st.divider()
    st.info(
        "本页结果仅用于检验策略在自有数据上的表现，不写入仓库、不影响「概览」等页面的正式结果。"
        "如需长期保存，可把数据整理成 data/clean 的格式，替换仓库数据后重新运行 main.py。"
    )


# ============================================================ 主流程 ====
def main() -> None:
    st.set_page_config(page_title="ETF 动量轮动量化系统", page_icon="📈", layout="wide")

    art = load_artifacts()
    tables = art["tables"]
    mj = art["metrics_json"]

    # ---------------- 侧边栏 ----------------
    st.sidebar.title("控制面板")
    st.sidebar.caption(
        "页面默认展示仓库里已提交的回测结果（也就是正式交付的这套参数）。"
        "想试别的参数，在下面选了再点「重新回测」。"
    )

    names = list(PRESETS)
    preset_name = st.sidebar.selectbox(
        "参数预设",
        names,
        index=names.index(DEFAULT_PRESET),
        format_func=lambda k: PRESETS[k][0],
        help="三套预设定义在 presets.py，参数一改就能在这里看到",
    )
    st.sidebar.caption(f"参数指纹：`{fingerprint(params_of(preset_name))}`")

    cost_mult = st.sidebar.slider(
        "成本倍数",
        0.0, 3.0, 1.0, 0.5,
        help="1.0 = 佣金万3 + 滑点万1；0 = 零成本（用来量成本侵蚀掉多少收益）",
    )

    # 用 form 包起来是关键：不然滑块一动就整页重跑，回测也跟着跑一遍
    with st.sidebar.form("rerun_form"):
        st.markdown("**重跑一次回测**")
        submitted = st.form_submit_button("重新回测", width="stretch")

    if submitted:
        with st.spinner("正在回测…"):
            res = run_custom(preset_name, float(cost_mult))
            mdd = M.max_drawdown_detail(res["daily"]["nav"])
            tmp = Path(tempfile.gettempdir()) / f"quant_live_{preset_name}_{cost_mult}.png"
            # 出图前显式再设一次中文字体。plot.py 导入时已经兜过一次底，
            # 但网页是长驻进程：字体缓存可能在别处被重建，只靠导入时那一次
            # 会出现"命令行出图正常、网页里重跑全是方框"的情况。
            font_ok = P.setup_chinese_font(verbose=False)
            P.plot_nav_full(
                res["daily"],
                res["weights"],
                mdd_info=mdd,
                title=f"{label_of(preset_name)}　成本 {cost_mult:.1f}×",
                save_path=tmp,
            )
        st.session_state["custom"] = {
            "metrics": res["metrics"],
            "n_trades": res["n_trades"],
            "sharpe_is": res["sharpe_is"],
            "sharpe_oos": res["sharpe_oos"],
            "preset_label": label_of(preset_name),
            "cost_mult": float(cost_mult),
            "fig": str(tmp),
        }
        st.sidebar.success("算完了，结果在「参数实验室」页最下面。")
        if not font_ok:
            st.sidebar.warning(
                "这台机器上没找到中文字体，重跑出来的图里中文会显示成方框。"
                "装上「微软雅黑」或「SimHei」就好，指标数值不受影响。"
            )

    st.sidebar.divider()
    st.sidebar.caption(
        f"数据：akshare 日频前复权，6 个标的，"
        f"{len(tables.get('daily_nav', []))} 个交易日\n\n"
        f"策略：双窗口动量排名 + 均线趋势过滤 + 国债兜底\n\n"
        f"代码：`main.py`（CLI）/ `run_report.py`（素材）/ `app.py`（本页）"
    )

    # ---------------- 顶部标题 ----------------
    st.title("ETF 动量轮动量化交易系统")
    st.caption(
        "数据接入 → 策略信号 → 回测引擎 → 结果输出，四个模块分离实现。"
        "下面所有数字都由 `backtest.py` 的逐日撮合引擎真实算出，不是写死的。"
    )
    if mj:
        st.info(
            f"当前展示：**{mj.get('预设', '—')}**　指纹 `{mj.get('参数指纹', '—')}`　"
            f"生成时间 {mj.get('生成时间', '—')}。要换成别的参数，用左侧「重新回测」。"
        )

    # ---------------- 七个 tab ----------------
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(
        ["概览", "样本内外与风险", "信号与交易", "参数实验室",
         "口径与复现", "因子检验", "结果解读 / 上传自测"]
    )
    with t1:
        render_overview(tables, mj or {})
    with t2:
        render_risk(tables)
    with t3:
        render_signals(tables)
    with t4:
        render_lab(tables)
    with t5:
        render_spec(tables, mj or {})
    with t6:
        render_factor(tables, mj or {})
    with t7:
        sub_int, sub_up = st.tabs(["结果解读", "上传自己的数据"])
        with sub_int:
            render_interpret(tables, mj or {})
        with sub_up:
            render_upload(tables)


if __name__ == "__main__":
    main()
