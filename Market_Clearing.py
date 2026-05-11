import pyomo.environ as pe


def time_cycling(t: int, t_start: int, t_end: int):
    if t < t_start:
        t = (t - t_start) % (t_end - t_start + 1)
    elif t > t_end:
        t = t_start + (t - t_start) % (t_end - t_start + 1)
    return t


def market_clearing_model(UnitCommitment):
    t_start = UnitCommitment.time_steps[0]
    t_end = UnitCommitment.time_steps[-1]
    time_steps_energy = [t for t in UnitCommitment.time_steps if 1 <= t <= 40 or 85 <= t <= 95]
    time_steps_cap    = [t for t in UnitCommitment.time_steps if 41 <= t <= 85]
    time_steps_charge = time_steps_energy + time_steps_cap

    m = pe.ConcreteModel()
    m.dual = pe.Suffix(direction=pe.Suffix.IMPORT)

    # 集合定义
    m.time_steps = pe.Set(initialize=UnitCommitment.time_steps, dimen=1)
    m.generatorsconv = pe.Set(initialize=UnitCommitment.generatorsconv, dimen=1)
    m.generatorsre = pe.Set(initialize=UnitCommitment.generatorsre, dimen=1)
    m.interconnector = pe.Set(initialize=UnitCommitment.interconnector, dimen=1)
    m.lines = pe.Set(initialize=UnitCommitment.lines, dimen=1)
    m.buses = pe.Set(initialize=UnitCommitment.buses, dimen=1)
    m.loads = pe.Set(initialize=UnitCommitment.loads, dimen=1)
    m.time_steps_energy = pe.Set(initialize=time_steps_energy, dimen=1)
    m.time_steps_cap    = pe.Set(initialize=time_steps_cap,    dimen=1)
    m.time_steps_charge = pe.Set(initialize=time_steps_charge, dimen=1)

    # 提取 DeterministicProfiles 实例
    depro_obj = UnitCommitment.deterministic_profiles[0]

    # --- 预处理：建立拓扑映射字典 ---
    bus_to_genconv = {b.BUS_NAME: [] for b in m.buses}
    bus_to_genre = {b.BUS_NAME: [] for b in m.buses}
    bus_to_load = {b.BUS_NAME: [] for b in m.buses}
    bus_to_lines_from = {b.BUS_NAME: [] for b in m.buses}
    bus_to_lines_to = {b.BUS_NAME: [] for b in m.buses}
    bus_to_inter_from = {b.BUS_NAME: [] for b in m.buses}
    bus_to_inter_to = {b.BUS_NAME: [] for b in m.buses}
    bus_dict = {b.BUS_NAME: b for b in m.buses}

    for g in m.generatorsconv: bus_to_genconv.get(g.GENCONV_BUS, []).append(g)
    for g in m.generatorsre: bus_to_genre.get(g.GENRE_BUS, []).append(g)
    for lo in m.loads: bus_to_load.get(lo.BusLoad, []).append(lo)
    for l in m.lines:
        bus_to_lines_from.get(l.F_BUS, []).append(l)
        bus_to_lines_to.get(l.T_BUS, []).append(l)
    for inter in m.interconnector:
        bus_to_inter_from.get(inter.F_BUS, []).append(inter)
        bus_to_inter_to.get(inter.T_BUS, []).append(inter)

    refer_sum_by_profile = {}
    for refer in UnitCommitment.dynamic_profiles:
        refer_sum_by_profile[refer.Profile] = refer_sum_by_profile.get(refer.Profile, 0) + refer.ReferenceValue

    # --- 变量与参数定义 ---
    # 【新增】：统一电价参数，以及控制切换的0-1参数
    # bounds = (0, 1), domain = pe.NonNegativeReals
    # domain = pe.Binary
    m.intertariff = pe.Param(mutable=True, default=0.0)
    m.is_unified = pe.Param(mutable=True, default=0)  # 0代表一线一价，1代表统一电价

    m.u = pe.Var(m.generatorsconv, m.time_steps, domain = pe.Binary)
    m.v = pe.Var(m.generatorsconv, m.time_steps, domain = pe.Binary)
    m.z = pe.Var(m.generatorsconv, m.time_steps, domain = pe.Binary)

    m.pgconv = pe.Var(m.generatorsconv, m.time_steps, domain=pe.NonNegativeReals)
    m.flow = pe.Var(m.lines, m.time_steps)

    m.flowdc_pos = pe.Var(m.interconnector, m.time_steps, domain=pe.NonNegativeReals)
    m.flowdc_neg = pe.Var(m.interconnector, m.time_steps, domain=pe.NonNegativeReals)

    # 【新增】：跨区通道容量收费专用的日最大传输量变量
    m.max_flowdc = pe.Var(m.interconnector, domain=pe.NonNegativeReals)
    m.max_flowdc_cap = pe.Var(m.interconnector, domain=pe.NonNegativeReals)

    m.theta = pe.Var(m.buses, m.time_steps)

    m.flowdc = pe.Expression(m.interconnector, m.time_steps,
                             rule=lambda m, inter, t: m.flowdc_pos[inter, t] - m.flowdc_neg[inter, t])

    m.load_shed = pe.Var(m.buses, m.time_steps, domain=pe.NonNegativeReals)
    m.over_gen = pe.Var(m.buses, m.time_steps, domain=pe.NonNegativeReals)

    m.production_cost = pe.Var(m.generatorsconv, m.time_steps, domain=pe.NonNegativeReals)
    m.startup_cost = pe.Var(m.generatorsconv, m.time_steps, domain=pe.NonNegativeReals)
    m.shutdown_cost = pe.Var(m.generatorsconv, m.time_steps, domain=pe.NonNegativeReals)
    m.interconnector_cost = pe.Var(m.interconnector, m.time_steps_charge, domain=pe.NonNegativeReals)

    # --- 目标函数 ---
    def total_costs_rule(m):
        penalty = 10000 * sum(m.load_shed[b, t] for b in m.buses for t in m.time_steps)
        cost = (sum(m.production_cost[g, t] + m.startup_cost[g, t] + m.shutdown_cost[g, t]
                    for g in m.generatorsconv for t in m.time_steps) +
                sum(m.interconnector_cost[inter, t] for inter in m.interconnector for t in m.time_steps_charge))
        return cost + penalty

    m.objective = pe.Objective(rule=total_costs_rule, sense=pe.minimize)

    # --- 成本约束 ---
    def prod_cost_rule1(m, g, t):
        return m.production_cost[g, t] >= (g.hr1 * m.pgconv[g, t] * g.FuelCost + g.f1 * m.u[g, t])

    def prod_cost_rule2(m, g, t):
        return m.production_cost[g, t] >= (g.hr2 * m.pgconv[g, t] * g.FuelCost + g.f2 * m.u[g, t])

    def prod_cost_rule3(m, g, t):
        return m.production_cost[g, t] >= (g.hr3 * m.pgconv[g, t] * g.FuelCost + g.f3 * m.u[g, t])

    def prod_cost_rule4(m, g, t):
        return m.production_cost[g, t] >= (g.hr4 * m.pgconv[g, t] * g.FuelCost + g.f4 * m.u[g, t])

    m.pc1 = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_cost_rule1)
    m.pc2 = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_cost_rule2)
    m.pc3 = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_cost_rule3)
    m.pc4 = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_cost_rule4)

    # 【最大传输量约束】：每条通道当天的最大容量 >= 任意时刻的实际物理传输量 (绝对值)
    def max_flowdc_rule(m, inter, t):
        return m.max_flowdc[inter] >= m.flowdc_pos[inter, t] + m.flowdc_neg[inter, t]

    m.max_flowdc_calc = pe.Constraint(m.interconnector, m.time_steps, rule=max_flowdc_rule)

    def max_flowdc_cap_rule(m, inter, t):
        return m.max_flowdc_cap[inter] >= m.flowdc_pos[inter, t] + m.flowdc_neg[inter, t]

    m.max_flowdc_cap_calc = pe.Constraint(m.interconnector, m.time_steps_cap, rule=max_flowdc_cap_rule)

    # 【容量收费核心修正】：使用纯代数公式，避免了 Expr_if 引起的崩溃。
    # 当 m.is_unified = 0 时，使用 inter.Tariff 一线一价。
    # 当 m.is_unified = 1 时，使用 m.intertariff 统一电价。
    def inter_cost_energy_rule(m, inter, t):
        tariff = (1 - m.is_unified) * inter.Tariff + m.is_unified * m.intertariff
        return m.interconnector_cost[inter, t] == tariff * (m.flowdc_pos[inter, t] + m.flowdc_neg[inter, t])

    m.inter_cost_energy = pe.Constraint(m.interconnector, m.time_steps_energy, rule=inter_cost_energy_rule)

    def inter_cost_cap_rule(m, inter, t):
        tariff = (1 - m.is_unified) * inter.Tariff + m.is_unified * m.intertariff
        return m.interconnector_cost[inter, t] == tariff * m.max_flowdc_cap[inter]

    m.inter_cost_cap = pe.Constraint(m.interconnector, m.time_steps_cap, rule=inter_cost_cap_rule)

    def startup_cost_rule(m, g, t):
        return m.startup_cost[g, t] == g.STARTUP_COST * m.v[g, t]

    m.startup_cost_calc = pe.Constraint(m.generatorsconv, m.time_steps, rule=startup_cost_rule)

    def shutdown_cost_rule(m, g, t):
        return m.shutdown_cost[g, t] == g.SHUTDOWN_COST * m.z[g, t]

    m.shutdown_cost_calc = pe.Constraint(m.generatorsconv, m.time_steps, rule=shutdown_cost_rule)

    # --- 启停机状态及时间约束 ---
    def unit_commitment_rule(m, g, t):
        t_prev = time_cycling(t - 1, t_start, t_end)
        return m.u[g, t_prev] + m.v[g, t] - m.z[g, t] == m.u[g, t]

    m.unit_commitment = pe.Constraint(m.generatorsconv, m.time_steps, rule=unit_commitment_rule)

    def uptimes_rule(m, g, t):
        return sum(m.v[g, time_cycling(tau, t_start, t_end)] for tau in range(t - g.UT + 1, t + 1)) <= m.u[g, t]

    m.uptimes = pe.Constraint(m.generatorsconv, m.time_steps, rule=uptimes_rule)

    def downtimes_rule(m, g, t):
        return sum(m.z[g, time_cycling(tau, t_start, t_end)] for tau in range(t - g.DT + 1, t + 1)) <= 1 - m.u[g, t]

    m.downtimes = pe.Constraint(m.generatorsconv, m.time_steps, rule=downtimes_rule)

    # --- 发电机物理约束 ---
    def ramp_up_rule(m, g, t):
        t_prev = time_cycling(t - 1, t_start, t_end)
        return m.pgconv[g, t] - m.pgconv[g, t_prev] <= g.RAMP_UP * 15 * m.u[g, t_prev] + g.MaxTransitionLevel * m.v[
            g, t]

    m.ramp_up = pe.Constraint(m.generatorsconv, m.time_steps, rule=ramp_up_rule)

    def ramp_down_rule(m, g, t):
        t_prev = time_cycling(t - 1, t_start, t_end)
        return m.pgconv[g, t_prev] - m.pgconv[g, t] <= g.RAMP_DOWN * 15 * m.u[g, t] + g.MaxTransitionLevel * m.z[g, t]

    m.ramp_down = pe.Constraint(m.generatorsconv, m.time_steps, rule=ramp_down_rule)

    def prod_ub_rule(m, g, t):
        return m.pgconv[g, t] <= g.MaxRunCapacity * m.u[g, t]

    m.prod_ub = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_ub_rule)

    def prod_lb_rule(m, g, t):
        return m.pgconv[g, t] >= g.MinRunCapacity * m.u[g, t]

    m.prod_lb = pe.Constraint(m.generatorsconv, m.time_steps, rule=prod_lb_rule)

    # --- 网络与潮流约束 ---
    def theta_flow_rule(m, l, t):
        bus_f = bus_dict[l.F_BUS]
        bus_t = bus_dict[l.T_BUS]
        x_val = l.Lines_X if abs(l.Lines_X) > 1e-6 else 0.0001
        return m.flow[l, t] * x_val == 100 * (m.theta[bus_f, t] - m.theta[bus_t, t])

    m.theta_constraint = pe.Constraint(m.lines, m.time_steps, rule=theta_flow_rule)

    def theta_reference_rule(m, b, t):
        return m.theta[b, t] == 0 if b.BUS_HUB == 1 else pe.Constraint.Skip

    m.theta_reference = pe.Constraint(m.buses, m.time_steps, rule=theta_reference_rule)

    def line_ub_rule(m, line, t):
        return m.flow[line, t] <= line.FlowLimitForw

    m.line_ub = pe.Constraint(m.lines, m.time_steps, rule=line_ub_rule)

    def line_lb_rule(m, line, t):
        return m.flow[line, t] >= -line.FlowLimitBack

    m.line_lb = pe.Constraint(m.lines, m.time_steps, rule=line_lb_rule)

    def inter_ub_rule(m, inter, t):
        return m.flowdc_pos[inter, t] <= inter.FlowLimitForw

    m.inter_ub = pe.Constraint(m.interconnector, m.time_steps, rule=inter_ub_rule)

    def inter_lb_rule(m, inter, t):
        return m.flowdc_neg[inter, t] <= inter.FlowLimitBack

    m.inter_lb = pe.Constraint(m.interconnector, m.time_steps, rule=inter_lb_rule)

    # --- 功率平衡 ---
    m.expr_total_gen = pe.Expression(m.buses, m.time_steps)
    m.expr_total_load = pe.Expression(m.buses, m.time_steps)

    def power_balance_rule(m, bus, t):
        gen_conv = sum(m.pgconv[g, t] for g in bus_to_genconv[bus.BUS_NAME])
        gen_re = sum(
            gre.GENRE_ParticipationFactor * refer_sum_by_profile.get(gre.GENRE_DynamicProfile, 0) * depro_obj.get_value(
                gre.GENRE_DynamicProfile, t)
            for gre in bus_to_genre[bus.BUS_NAME])
        m.expr_total_gen[bus, t] = gen_conv + gen_re

        m.expr_total_load[bus, t] = sum(
            lo.ParticipationFactor * refer_sum_by_profile.get(lo.DynamicProfile, 0) * depro_obj.get_value(
                lo.DynamicProfile, t)
            for lo in bus_to_load[bus.BUS_NAME])

        ac_flow_out = sum(m.flow[l, t] for l in bus_to_lines_from[bus.BUS_NAME])
        ac_flow_in = sum(m.flow[l, t] for l in bus_to_lines_to[bus.BUS_NAME])

        dc_flow_out = (sum(m.flowdc_pos[inter, t] for inter in bus_to_inter_from[bus.BUS_NAME]) +
                       sum(m.flowdc_neg[inter, t] for inter in bus_to_inter_to[bus.BUS_NAME]))

        dc_flow_in = (sum(m.flowdc_neg[inter, t] * inter.Efficiency for inter in bus_to_inter_from[bus.BUS_NAME]) +
                      sum(m.flowdc_pos[inter, t] * inter.Efficiency for inter in bus_to_inter_to[bus.BUS_NAME]))

        return m.expr_total_gen[bus, t] - m.expr_total_load[bus, t] + (ac_flow_in + dc_flow_in) - (
                ac_flow_out + dc_flow_out) + m.load_shed[bus, t] - m.over_gen[bus, t] == 0

    m.power_balance = pe.Constraint(m.buses, m.time_steps, rule=power_balance_rule)

    return m