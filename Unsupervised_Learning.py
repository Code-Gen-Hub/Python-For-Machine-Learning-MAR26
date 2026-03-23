import pandas as pd
from sklearn.cluster import KMeans
# 它的目标不是预测 pass/fail，
# 而是把相似的学生自动分成几组

# Step 1: Read Excel file from GitHub
url = "https://raw.githubusercontent.com/VincentYiiCodeGen/Python-for-Machine-Learning-Workshop/728297cfa40ae9ccfbebb47329f39735d156b77a/unsupervised_data_only.xlsx"
df = pd.read_excel(url)

print("Student Data:")
print(df)

# Step 2: Select the data we want to group
x = df[['study_hours', 'attendance_pct']]
# x 代表 input data，也就是模型用来分析的内容
# 这里模型会根据学生的 study_hours 和 attendance_pct 来自动分组

# 为什么只有 X，没有 y？
# unsupervised 的特点就是：
# 没有标准答案
# 没有 pass 这种结果栏位给模型学
# 模型只能自己观察资料之间的相似度

# Step 3: Create KMeans tree_model
tree_model = KMeans(n_clusters=2, n_init=10)
# n_clusters=2 = 分成两组

# n_init=10 = KMeans 会用 10 次不同的起点 去尝试分群，
# 然后选一个比较好的结果。
# 因为 KMeans 一开始的中心点会影响最后结果，
# 它会先试几次，再选比较好的分组方式

# Step 4: Let the tree_model find patterns / groups
df['group'] = tree_model.fit_predict(x)
# fit = 先观察资料，找出分组规律
# predict = 再告诉你每一笔资料属于哪一组

print("\nStudent Groups:")
print(df)

# Step 5: Show group centers
print("\nGroup centers:")
print(tree_model.cluster_centers_)
# 中心点 = 这一组学生的“代表位置”
# 学生大致上都接近这个范围

# Output means:
# 第一组的中位数[[study_hours, attendance_pct]
# 第二组的中心数[study_hours, attendance_pct]]

# 第一组 = 读书少、出席率较低的学生
# 第二组 = 读书多、出席率较高的学生
