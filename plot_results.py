import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 读取数据
df = pd.read_csv('simulation_emergence_log.csv')

# 计算衍生指标
# 1. 有效工作时间 (Active Hours) = 总时长 - 等待时长
df['active_hours'] = df['avg_total_hours'] - df['avg_wait_hours']

# 2. 单位派单时间收益 (Income per Active Hour)
# 这是用户请求的“单位派单时间的收益”
df['income_per_active'] = df['avg_income'] / df['active_hours']

# 3. 单位总在线时间收益 (Income per Total Hour)
# 这是实际的时薪，更能反映恶性竞争
df['income_per_total'] = df['avg_income'] / df['avg_total_hours']

# 设置绘图风格
plt.style.use('bmh')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# 图表 1: 平均收益变化
color = 'tab:blue'
ax1.set_title('Average Income & Total Working Hours Trend', fontsize=14)
ax1.set_xlabel('Day')
ax1.set_ylabel('Average Income', color=color, fontsize=12)
line1 = ax1.plot(df['day'], df['avg_income'], color=color, marker='o', label='Avg Income')
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle='--', alpha=0.7)

# 双轴显示总工时，以展示投入产出比的恶化
ax1_right = ax1.twinx()
color = 'tab:red'
ax1_right.set_ylabel('Avg Total Hours', color=color, fontsize=12)
line2 = ax1_right.plot(df['day'], df['avg_total_hours'], color=color, linestyle='--', marker='x', label='Avg Total Hours')
ax1_right.tick_params(axis='y', labelcolor=color)

# 合并图例
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='center right')


# 图表 2: 单位时间收益变化
ax2.set_title('Income Efficiency: Unit Price vs Effective Hourly Rate', fontsize=14)
ax2.set_xlabel('Day')
ax2.set_ylabel('Income / Hour', fontsize=12)

# 绘制两条线进行对比
ax2.plot(df['day'], df['income_per_active'], label='Income per Active Hour (Unit Price)', 
         color='green', marker='s', linestyle='-')
ax2.plot(df['day'], df['income_per_total'], label='Income per Total Hour (Effective Hourly Rate)', 
         color='orange', marker='^', linestyle='--')

ax2.legend(fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.7)

# 保存图片
plt.tight_layout()
plt.savefig('simulation_results_plot.png', dpi=300)
print("图表已生成并保存为 simulation_results_plot.png")

# 打印最后一天的数据用于验证
last_day = df.iloc[-1]
print(f"\nLast Day Stats:")
print(f"Income: {last_day['avg_income']:.2f}")
print(f"Total Hours: {last_day['avg_total_hours']:.2f}")
print(f"Income per Active Hour: {last_day['income_per_active']:.2f}")
print(f"Income per Total Hour: {last_day['income_per_total']:.2f}")

pos_df = pd.read_csv('simulation_positions_log.csv')
zones = {'Hot': (0.0, 0.0), 'Cold': (12.0, 0.0)}
zone_sizes = {'Hot': 900, 'Cold': 300}
days = sorted(pos_df['day'].unique())
total_days = len(days)

def stage_label(d):
    if d <= max(1, int(total_days * 0.2)):
        return "Stage 1: Info Perception"
    if d <= max(2, int(total_days * 0.4)):
        return "Stage 2: Migration to High Yield"
    if d <= max(3, int(total_days * 0.7)):
        return "Stage 3: Crowding & Income Drop"
    return "Stage 4: Rebalancing"

fig2, ax = plt.subplots(figsize=(8, 6))
ax.set_title("Rider Evolution by Zone", fontsize=14)
ax.set_xlim(-6, 18)
ax.set_ylim(-6, 6)
ax.set_xlabel("X")
ax.set_ylabel("Y")

zone_scatter = ax.scatter(
    [zones[z][0] for z in zones],
    [zones[z][1] for z in zones],
    s=[zone_sizes[z] for z in zones],
    c=['red', 'blue'],
    alpha=0.15
)

day0 = pos_df[pos_df['day'] == days[0]]
scatter = ax.scatter(day0['x'], day0['y'], c=day0['income'], cmap='viridis', s=30, alpha=0.8)
stage_text = ax.text(-5.5, 5.3, stage_label(days[0]), fontsize=12)
day_text = ax.text(10.0, 5.3, f"Day {days[0]}", fontsize=12)

def update(frame_idx):
    d = days[frame_idx]
    frame = pos_df[pos_df['day'] == d]
    scatter.set_offsets(frame[['x', 'y']].values)
    scatter.set_array(frame['income'].values)
    stage_text.set_text(stage_label(d))
    day_text.set_text(f"Day {d}")
    return scatter, stage_text, day_text

anim = FuncAnimation(fig2, update, frames=len(days), interval=400, blit=False)
anim.save('simulation_evolution.gif', writer='pillow', fps=2)
print("动态图已生成并保存为 simulation_evolution.gif")
