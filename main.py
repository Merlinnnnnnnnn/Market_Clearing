import os
import pandas as pd
import pyomo.environ as pe
from pyomo.opt import SolverStatus, TerminationCondition

# 确保所有类的引用正确
from src.Bus import Bus
from src.GeneratorConv import GeneratorConv
from src.GeneratorRe import GeneratorRe
from src.Line import Line
from src.Interconnector import Interconnector
from src.Unit_Commitment import UnitCommitment
from src.DeterministicProfiles import DeterministicProfiles
from src.DynamicProfiles import DynamicProfiles
from src.Market_Clearing import market_clearing_model
from src.Load import Load

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, 'data')

    # ---------------- 1. 加载数据 (修改此处) ----------------
    file_path = os.path.join(data_dir, 'caseAll.xlsx')
    if not os.path.exists(file_path): exit(f"文件不存在: {file_path}")

    uc = UnitCommitment()
    uc.time_steps = range(96)
    results_dir = os.path.join(current_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # ！！！关键修改：所有读取的 DataFrame 加上 .fillna(0) 强制将空缺值填为 0 ！！！
    df_bus = pd.read_excel(file_path, sheet_name="Buses").fillna(0)
    df_line = pd.read_excel(file_path, sheet_name="Lines").fillna(0)
    df_genconv = pd.read_excel(file_path, sheet_name="GeneratorsConv").fillna(0)
    df_genre = pd.read_excel(file_path, sheet_name="GeneratorsRe").fillna(0)
    df_load = pd.read_excel(file_path, sheet_name="Loads").fillna(0)
    df_dynamic_profile = pd.read_excel(file_path, sheet_name="DynamicProfiles").fillna(0)

    # ！！！关键修改：防止电抗为 0 导致除以 0 的数学崩溃 (将0替换为极小值 0.0001) ！！！
    df_line['Reactance'] = df_line['Reactance'].replace(0, 0.0001)

    # 实例化对象
    for _, row in df_bus.iterrows(): uc.add_bus(Bus(row))
    for _, row in df_line.iterrows(): uc.add_line(Line(row))
    for row_idx, row in df_genconv.iterrows(): uc.add_generatorsconv(GeneratorConv(row_idx, row))
    for row_idx, row in df_genre.iterrows(): uc.add_generatorsre(GeneratorRe(row_idx, row))
    for _, row in df_load.iterrows(): uc.add_load(Load(row))
    for _, row in df_dynamic_profile.iterrows(): uc.add_dynamic_profile(DynamicProfiles(row))

    # 处理 DeterministicProfiles.csv，同样清空 NaN
    df_det_profile = pd.read_csv(os.path.join(data_dir, 'DeterministicProfiles.csv'), index_col=0).fillna(0)
    uc.add_deterministic_profile(DeterministicProfiles(df_det_profile))

    # 处理 Interconnector，同样清空 NaN
    df_inter = pd.read_excel(os.path.join(data_dir, 'Setting.xlsx'), sheet_name="Interconnector").fillna(0)
    for _, row in df_inter.iterrows(): uc.add_interconnector(Interconnector(row))



    print(
        f"数据加载完成: 节点 {len(uc.buses)} | 线路 {len(uc.lines)} | 常规机组 {len(uc.generatorsconv)} | 新能源 {len(uc.generatorsre)} | 负荷 {len(uc.loads)}")

    # ---------------- 2. 建模与求解 ----------------
    print("\n创建市场出清模型...")
    m = market_clearing_model(uc)
    m.is_unified = 1

    print("\n求解模型...")
    solver = pe.SolverFactory('gurobi')

    # 【新增】：Gurobi 高级参数设置，专治大模型卡死
    solver.options['Method'] = 2  # 强制使用 Barrier (内点法) 求解 LP 松弛，对电力网络问题极快
    solver.options['Crossover'] = 0  # 禁用从内点法到单纯形法的交叉（节省大量时间）
    solver.options['NumericFocus'] = 1  # 开启数值稳定性保护，防止 Dual Inf
    solver.options['MIPGap'] = 0.01  # 容差设为 1% (电力大系统通常无需精确到 0.0001%，1%即可接受)
    solver.options['TimeLimit'] = 3600  # 设定最大求解时间为 1 小时 (3600秒)

    # # ---------------- 3. 开始遍历电价 ----------------
    # target_cost = 67326936.03
    # best_tariff = 30
    # min_diff = float('inf')
    # best_cost = 0
    #
    # print(f"\n开始遍历电价，寻找使得跨区总成本最接近 {target_cost} 的解...")
    #
    # # 新增：创建一个列表用于存储遍历的结果
    # search_history = []
    #
    # for i in range(4934,4935,1):  # 生成 30, 35, 40, 45
    #     current_tariff = i/100
    #     # 实时修改模型中的电价参数
    #     m.intertariff = current_tariff
    #
    #
    #     # 求解模型 (关闭 tee 避免控制台刷屏)
    #     results = solver.solve(m, tee=False)
    #
    #     # 统计当前电价下的各项成本
    #     # current_inter_cost = sum(
    #     #     pe.value(m.interconnector_cost[inter, t]) for inter in m.interconnector for t in m.time_steps)
    #     #     pe.value(m.interconnector_cost[inter, t]) for inter in m.interconnector)
    #     current_inter_cost = sum(
    #         pe.value(m.interconnector_cost[inter,t]) for inter in m.interconnector for t in m.time_steps_half )
    #     current_prod_cost = sum(pe.value(m.production_cost[g, t]) for g in m.generatorsconv for t in m.time_steps)
    #     current_start_cost = sum(pe.value(m.startup_cost[g, t]) for g in m.generatorsconv for t in m.time_steps)
    #
    #     # 计算与目标值的差距
    #     diff = abs(current_inter_cost - target_cost)
    #
    #     print(
    #         f"尝试电价: {current_tariff:.3f} 元/MWh | 总生产成本: {current_prod_cost:.2f} | 总启动成本: {current_start_cost:.2f} | 当前跨区成本: {current_inter_cost:12.2f} | 差距: {diff:.2f}")
    #
    #     # 新增：将当前迭代的结果记录到列表
    #     search_history.append({
    #         'Tariff (RMB/MWh)': current_tariff,
    #         'Production_Cost (RMB)': current_prod_cost,
    #         'Startup_Cost (RMB)': current_start_cost,
    #         'Interconnector_Cost (RMB)': current_inter_cost,
    #         'Target_Cost (RMB)': target_cost,
    #         'Difference (RMB)': diff
    #     })
    #
    #     # 记录最优解
    #     if diff < min_diff:
    #         min_diff = diff
    #         best_tariff = current_tariff
    #         best_cost = current_inter_cost
    #
    # # 新增：将遍历结果保存为 CSV 文件
    # df_search_history = pd.DataFrame(search_history)
    # search_file_path = os.path.join(results_dir, 'tariff_search_history.csv')
    # df_search_history.to_csv(search_file_path, index=False, float_format='%.4f')
    # print(f"\n👉 遍历搜索结果已成功保存至: {search_file_path}")
    #
    # # # ---------------- 4. 按最优电价最终求解并输出 ----------------
    # print(f"\n✅ 遍历结束！最优电价设定为: {best_tariff} 元，对应成本: {best_cost:.4f} 元 (误差 {min_diff:.2f})")

    print("使用最优电价重新提取最终结果...")
    m.intertariff = 49.34
    solver.solve(m, tee=True)

    print("\n锁定整数状态，进行第二次线性求解以获取节点边际电价 (LMP)...")
    # 开始求解
    results = solver.solve(m, tee=True)

    # # # ---------------- 3. 结果分析与输出 ----------------
    # #
    # #
    # # status_ok = (
    # #             results.solver.status == SolverStatus.ok and results.solver.termination_condition == TerminationCondition.optimal)
    # #
    # # if not status_ok:
    # #     print(f"模型未达到完美最优！状态: {results.solver.status}, 终止条件: {results.solver.termination_condition}")
    # #     # 只要不是严重 Infeasible，Gurobi 仍然可能提取结果
    # # else:
    # #     print(f"模型求解成功！目标函数值: {pe.value(m.objective):.2f}")
    #
    #
    # # ---------------------------------------------------------
    # # 【新增极其关键的一步】：获取节点电价必须解纯线性规划 (LP)
    # # 将模型中的整数变量（电价等）固定为第一次求解出的最优值
    # # ---------------------------------------------------------
    # # # 1. 固定电价相关的整数变量
    if hasattr(m, 'intertariff') and m.intertariff.is_variable_type():
        for t in m.time_steps:
            m.intertariff[t].fix(round(pe.value(m.intertariff[t])))

    if hasattr(m, 'tariff_multiplier') and m.tariff_multiplier.is_variable_type():
        for t in m.time_steps:
            m.tariff_multiplier[t].fix(round(pe.value(m.tariff_multiplier[t])))

    # 2. 如果你的机组状态(u, v, z)也改回了Binary，也需要固定它们
    print("\n锁定整数状态，进行第二次线性求解以获取节点边际电价 (LMP)...")


    for g in m.generatorsconv:
        for t in m.time_steps:
            if m.u[g, t].is_integer(): m.u[g, t].fix(round(pe.value(m.u[g, t])))
            if m.v[g, t].is_integer(): m.v[g, t].fix(round(pe.value(m.v[g, t])))
            if m.z[g, t].is_integer(): m.z[g, t].fix(round(pe.value(m.z[g, t])))

    # 3. 此时模型已变为纯 LP，关闭 NonConvex 设置，闪电求解并获取 Dual
    solver.options['NonConvex'] = 0
    results_lp = solver.solve(m, tee=False)  # tee=False 不打印多余日志

    print("\n========== 结果输出 ==========")

    # 计算总成本
    cost_prod = sum(pe.value(m.production_cost[g, t]) for g in m.generatorsconv for t in m.time_steps)
    cost_start = sum(pe.value(m.startup_cost[g, t]) for g in m.generatorsconv for t in m.time_steps)
    cost_inter = sum(pe.value(m.interconnector_cost[inter,t]) for inter in m.interconnector for t in m.time_steps_charge )
    # cost_inter = sum(pe.value(m.interconnector_cost[inter, t]) for inter in m.interconnector for t in m.time_steps)
    # cost_inter = sum(pe.value(m.interconnector_cost[inter, t]) for inter in m.interconnector
    print(f"   总生产成本: {cost_prod:.2f}元")
    print(f"   总启动成本: {cost_start:.2f}元")
    print(f"   跨区输电费: {cost_inter:.2f}元")

    # node_df = pd.DataFrame([...])
    # price_dict = {
    #     (row['Bus'], row['Time']): row['Price']
    #     for _, row in node_df.iterrows()
    # }

    # ---------------- 准备字典映射 (解决 KeyError 核心) ----------------
    bus_map = {b.BUS_NAME: b for b in m.buses}


    def get_active_segment(g, P, C, u):
        if u < 0.5:
            return 0  # 关机
        # 计算每段成本函数的理论值
        c1 = g.hr1 * P * g.FuelCost + g.f1
        c2 = g.hr2 * P * g.FuelCost + g.f2
        c3 = g.hr3 * P * g.FuelCost + g.f3
        c4 = g.hr4 * P * g.FuelCost + g.f4

        # 因为 Gurobi 的浮点数截断，直接用 abs() < eps 容易漏掉
        # 更好的方法是找到差距最小的那一段
        diffs = [abs(C - c1), abs(C - c2), abs(C - c3), abs(C - c4)]
        min_diff = min(diffs)

        if min_diff < 1e-1:  # 放宽一点容差，防止因求解器精度问题导致判定为 -1
            return diffs.index(min_diff) + 1
        return -1


    def get_marginal_cost(g, segment):
        # 极其注意：你的 Market_Clearing.py 成本约束里如果没有乘 FuelCost
        # 这里的 MC 也绝对不能乘，否则 MC 和 Price 永远不可能相等，is_marginal 永远是 0！
        # 如果你的约束修改过且包含了 FuelCost，请自行在下方乘上 * g.FuelCost
        if segment == 1:
            return g.hr1 * g.FuelCost
        elif segment == 2:
            return g.hr2 * g.FuelCost
        elif segment == 3:
            return g.hr3 * g.FuelCost
        elif segment == 4:
            return g.hr4 * g.FuelCost
        else:
            return 0


    gen_data = []

    # ---------------- 提取数据并判断边际机组 ----------------
    for g in m.generatorsconv:
        for t in m.time_steps:
            P = pe.value(m.pgconv[g, t])
            C = pe.value(m.production_cost[g, t])
            u_val = pe.value(m.u[g, t])

            seg = get_active_segment(g, P, C, u_val)
            mc = get_marginal_cost(g, seg)

            # 【修复点】：通过 bus_map 把字符串转换成 Bus 对象，解决 KeyError
            bus_obj = bus_map[g.GENCONV_BUS]

            # 同样引入 max(0, x) 防止求解器数值负电价误差
            price = max(0, m.dual[m.power_balance[bus_obj, t]])

            # 判断边际机组的严谨逻辑：
            # 1. 开机状态 (u_val > 0.5)
            # 2. 边际成本约等于节点电价 (容差放宽到 0.5 元)
            # 3. 出力不在最小技术出力死区
            # 4. 出力不在最大出力死区 (未满载)
            is_marginal = 1 if (
                    u_val > 0.5 and
                    abs(mc - price) < 0.1 and
                    P > g.MinRunCapacity + 1e-3 and
                    P < g.MaxRunCapacity - 1e-3
            ) else 0

            gen_data.append({
                'Generator': g.GENCONV_ID,
                'Bus': g.GENCONV_BUS,
                'Time': t,
                'Status': round(u_val),
                'Startup': round(pe.value(m.v[g, t])),
                'Power_MW': P,
                'Production_Cost': C,
                'StartUp_Cost': pe.value(m.startup_cost[g, t]),
                'Segment': seg,
                'MC': round(mc, 2),
                'Price': round(price, 2),
                'Is_Marginal': is_marginal,
                'FuelGenerator':g.FuelGenerator,
                'Zone':g.Zone
            })

    gen_df = pd.DataFrame(gen_data)
    gen_df.to_csv(os.path.join(results_dir, 'generatorconv_output.csv'), index=False,float_format='%.2f')



    # (2) 节点平衡结果 (直接提取 Expression 和 Slack 变量，极大提升速度且绝对不会算错)
    node_df = pd.DataFrame([{
        'Bus': bus.BUS_NAME,
        'Time': t,
        'Total_Generation_MW': pe.value(m.expr_total_gen[bus, t]),
        'Total_Load_MW': pe.value(m.expr_total_load[bus, t]),
        'Phase_Angle': pe.value(m.theta[bus, t]),
        'Load_Shed_MW': pe.value(m.load_shed[bus, t]),  # 如果这个大于0，说明这个节点缺电
        'Over_Gen_MW': pe.value(m.over_gen[bus, t]),  # 如果大于0，说明风光过剩不得不弃电
        'Price':round(max(0,m.dual[m.power_balance[bus, t]]),2),
        'Zone':bus.BUS_ZONE
    } for bus in m.buses for t in m.time_steps])
    node_df.to_csv(os.path.join(results_dir, 'node_balance.csv'), index=False,float_format='%.2f')

    #区域内线路阻塞情况
    line_df = pd.DataFrame([{
        'Line': line.Lines_id,
        'Time': t,
        'FromBus': line.F_BUS,
        'ToBus': line.T_BUS,
        'FORW_Block_Price': round( -m.dual[m.line_ub[line, t]], 2),
        'BACK_Block_Price': round( m.dual[m.line_lb[line, t]], 2),
        'FLOW':pe.value(m.flow[line, t])
    } for line in m.lines for t in m.time_steps])
    line_df.to_csv(os.path.join(results_dir, 'line.csv'), index=False,float_format='%.2f')


    # 统计全网跨区直流线路总损耗 (MWh)
    total_inter_loss = 0
    for inter in m.interconnector:
        for t in m.time_steps:
            # 无论正反向，损耗率都是 (1 - Efficiency)
            pos_val = pe.value(m.flowdc_pos[inter, t])
            neg_val = pe.value(m.flowdc_neg[inter, t])
            loss = (pos_val + neg_val) * (1 - inter.Efficiency)
            total_inter_loss += loss

    print(f"   跨区线路总物理损耗: {total_inter_loss:.2f} MWh")

    # （3）跨区域输电线路结果
    interconnect_df = pd.DataFrame([{
        'Lines':inter.Lines_id,
        'Time': t,
        'FromBus':inter.F_BUS,
        'ToBus':inter.T_BUS,
        'Powerflow': pe.value(m.flowdc_pos[inter, t])-pe.value(m.flowdc_neg[inter, t]),
        'flow_pos':pe.value(m.flowdc_pos[inter, t]),
        'flow_neg':pe.value(m.flowdc_neg[inter, t]),
        'Loss':(pe.value(m.flowdc_pos[inter, t])+pe.value(m.flowdc_neg[inter, t]))* (1 - inter.Efficiency),
        'Cost': pe.value(m.interconnector_cost[inter, t]) if t in m.time_steps_charge else 0,
        'Tariff':inter.Tariff,
        'Efficiency':inter.Efficiency,
        'Block_Price': round(-m.dual[m.inter_ub[inter, t]], 2),
        'max_flow':pe.value(m.max_flowdc[inter])

        # 'Flow_Limit':inter.FlowLimitForw
    }for inter in m.interconnector for t in m.time_steps
    ])
    interconnect_df.to_csv(os.path.join(results_dir, 'interconnecor.csv'), index=False,float_format='%.2f')

    # 检查系统中是否有严重失负荷情况
    total_load_shed = node_df['Load_Shed_MW'].sum()
    if total_load_shed > 0.1:
        print(f"⚠️ 警告: 系统在部分时段发生失负荷，累计失负荷量: {total_load_shed:.2f} MW")
        print("建议查看 node_balance.csv 中的 Load_Shed_MW 列定位具体时间与节点。")

    print("\n========== 所有结果已保存 ==========")