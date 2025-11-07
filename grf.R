# 安装并加载包
#install.packages("grf")
library(grf)
library(ggplot2)
library(pacman)
library(ggplot2)
library(readxl)
p_load(tidyverse)
train <- read_excel("C:/Users/25908/file/study/开题-高尿酸血症/xy/因果推断/data3.xlsx",sheet=1)




###########1. 数据预处理与模型构建（增强注释）############
########## 数据预处理 ##########
# 转换分类变量（若存在）
# 注：grf不支持数值型输入

# 提取核心变量
Y <- train$y                  # 结局变量（如尿酸水平）
W <- train$WatchTV              # 处理变量（运动干预）
X <- train[, 3:4]            # 协变量矩阵（年龄、性别、生化指标等）

# 检查缺失值（grf支持含缺失值的协变量分裂[1](@ref)）
missing_rate <- sum(!complete.cases(X)) / nrow(X)
message(paste("协变量缺失率:", round(missing_rate*100, 1), "%"))

########## 因果森林建模 ##########
set.seed(112)
cf <- causal_forest(
  X = X,                      # 协变量矩阵
  Y = Y,                      # 结局变量
  W = W,                      # 处理变量（需为二元或连续型）
  num.trees = 2000,           # 树数量（建议≥2000）
  honesty = TRUE,             # 启用Honest算法防止过拟合[4](@ref)
  tune.parameters = "all"     # 自动优化超参数
)






#################2. 处理效应分析与可视化（多维展示）##################
######双重稳健的平均处理效应估计值ATE######
ate <- average_treatment_effect(cf)
ate


########## 个体处理效应（CATE）分布 ##########
tau.hat <- predict(cf)$predictions
train$cate <- tau.hat  # 将CATE合并至原始数据

# 动态分布图（密度曲线+箱线图）
library(ggdist)
cate_plot <- ggplot(train, aes(x = cate)) +
  stat_halfeye(
    aes(y = 0.5), 
    fill = "#e48070", 
    adjust = 0.5, 
    alpha = 0.7,
    slab_color = "grey30"
  ) +
  geom_boxplot(
    aes(y = 0.3), 
    width = 0.1, 
    outlier.shape = NA,
    fill = "#acd2e5"
  ) +
  labs(
    title = "The heterogeneous distribution of ITE",
    x = "Treatment Effect", 
    y = ""
  ) +
  theme_minimal(base_size = 12) +
  theme(axis.text.y = element_blank())

cate_plot

##新罗马+居中
library(ggdist)
library(ggplot2)

cate_plot <- ggplot(train, aes(x = cate)) +
  stat_halfeye(
    aes(y = 0.5), 
    fill = "#fbb475", 
    adjust = 0.5, 
    alpha = 0.7,
    slab_color = "grey30"
  ) +
  geom_boxplot(
    aes(y = 0.3), 
    width = 0.1, 
    outlier.shape = NA,
    fill = "#7dacd1"
  ) +
  labs(
    title = "The heterogeneous distribution of ITE",
    x = "Treatment Effect", 
    y = ""
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.y = element_blank(),
    plot.title = element_text(hjust = 0.5, family = "serif", size = 14),  # 标题居中+新罗马
    text = element_text(family = "serif"),                                # 全局字体新罗马
    axis.title = element_text(family = "serif", size = 12),               # 坐标轴标题新罗马
    axis.text = element_text(family = "serif", size = 10)                  # 坐标轴标签新罗马
  )

cate_plot

########## 变量重要性排序 ##########
varimp_df <- data.frame(
  variable = colnames(X),
  importance = variable_importance(cf)
) %>% 
  arrange(desc(importance))

varimp_df

# 交互式条形图（Top10变量）
library(plotly)
varimp_plot <- ggplot(varimp_df[1:15,], 
                      aes(x = reorder(variable, importance), y = importance)) +
  geom_col(fill = "#e48070", alpha = 0.8) +
  coord_flip() +
  labs(
    title = "Ranking of covariate importance",
    x = "", 
    y = "Division contribution degree",
    caption = "The contribution degree reflects the information gain of the variable in tree splitting"
  ) 
ggplotly(varimp_plot)  # 转换为交互式图表



# ITE分布直方图
ggplot(train, aes(x = cate)) +
  geom_histogram(fill = "#7dacd1", bins = 100) +
  labs(title = "ITE distribution", 
       x = "Treatment Effect", y = "frequency distribution") +
  theme_minimal()

# 提取处理效应预测值
tau.hat <- predict(cf)$predictions

# 绘制处理效应分布
library(ggplot2)
ggplot(data.frame(tau = tau.hat), aes(x = tau)) +
  geom_density(fill = "#fbb475", alpha = 0.6) +
  labs(title = "ITE distribution", x = "Treatment Effect", y = "density")



############3. 异质性深度解析（亚组效应与动态关系）##########
########## 亚组效应分析（自动化分组） ##########
# 基于重要性最高的连续变量动态分组
top_var <- varimp_df$variable[1]
train$dynamic_group <- cut(
  X[[top_var]],
  breaks = quantile(X[[top_var]], probs = seq(0, 1, 0.20)),
  labels = c("extremely low", "relatively low", "medium", "relatively high", "extremely high"),
  include.lowest = TRUE
)

# 亚组效应森林图（带置信区间）
subgroup_analysis <- train %>%
  group_by(dynamic_group) %>%
  summarise(
    mean_cate = mean(cate),
    se = sd(cate) / sqrt(n()),
    lower = mean_cate - 1.96 * se,
    upper = mean_cate + 1.96 * se
  )

ggplot(subgroup_analysis, aes(x = dynamic_group, y = mean_cate)) +
  geom_pointrange(
    aes(ymin = lower, ymax = upper),
    color = "#7DACD1",
    size = 0.8
  ) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  labs(
    #title = paste("处理效应异质性分析：按", top_var, "分组"),
    title = paste("CATE: classification of age"),
    x = top_var, 
    y = "Treatment Effect"
  )



#2.1 按协变量分组（示例：按年龄中位数分组）
# 创建年龄分组变量
train$age_group <- cut(train$AGE, 
                       breaks = quantile(train$AGE, probs = seq(0,1,0.25)),#分位数
                       labels = c("低龄组", "中低组", "中高组", "高龄组"),
                       include.lowest = TRUE)

#也可手动分组
train$age_group <- cut(train$AGE, 
                       breaks = c(0, 18, 35, 65, Inf),
                       labels = c("未成年组", "青年组", "中年组", "老年组"),
                       include.lowest = TRUE)



# 计算各亚组ATE
subgroup_ate <- train %>%
  group_by(age_group) %>%
  summarise(
    ate = mean(cate),
    se = sd(cate)/sqrt(n()),
    lower = ate - 1.96*se,
    upper = ate + 1.96*se
  )

# 亚组森林图
ggplot(subgroup_ate, aes(x = age_group, y = ate)) +
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  labs(title = "年龄亚组处理效应分析", 
       x = "年龄分组", y = "平均处理效应(ATE)") +
  theme_minimal()

###性别
# 计算各亚组ATE
subgroup_ate <- train %>%
  group_by(Sex) %>%
  summarise(
    ate = mean(cate),
    se = sd(cate)/sqrt(n()),
    lower = ate - 1.96*se,
    upper = ate + 1.96*se
  )

# 亚组森林图
ggplot(subgroup_ate, aes(x = as.factor(Sex), y = ate)) +  # 转换为临时因子
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  scale_x_discrete(labels = c("1" = "man", "0" = "woman")) +  # 直接映射标签
  labs(title = "CATE: classification of age", 
       x = "Sex", y = "ATE") +
  theme_minimal()
subgroup_ate$Sex
#新罗马+居中
ggplot(subgroup_ate, aes(x = as.factor(Sex), y = ate)) +  
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  scale_x_discrete(labels = c("1" = "man", "0" = "woman")) +  
  labs(title = "CATE: classification of age", 
       x = "Sex", y = "ATE") +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, family = "serif", size = 14), # 标题居中+serif
    text = element_text(family = "serif", size = 12),                   # 全局字体serif
    axis.title = element_text(family = "serif", size = 12),             # 坐标轴标题
    axis.text = element_text(family = "serif", size = 10)               # 坐标轴标签
  )
###文化
# 计算各亚组ATE
subgroup_ate <- train %>%
  group_by(CULTURE) %>%
  summarise(
    ate = mean(cate),
    se = sd(cate)/sqrt(n()),
    lower = ate - 1.96*se,
    upper = ate + 1.96*se
  )

# 亚组森林图
ggplot(subgroup_ate, aes(x = as.factor(CULTURE), y = ate)) +  # 转换为临时因子
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  scale_x_discrete(labels = c("1" = "初中及以下", "2" = "高中或中专", "3" = "大专及以上")) +  # 直接映射标签
  labs(title = "学历亚组处理效应分析", 
       x = "学历分组", y = "平均处理效应(ATE)") +
  theme_minimal()

###超重
# 计算各亚组ATE
subgroup_ate <- train %>%
  group_by(Overweight) %>%
  summarise(
    ate = mean(cate),
    se = sd(cate)/sqrt(n()),
    lower = ate - 1.96*se,
    upper = ate + 1.96*se
  )

# 亚组森林图
ggplot(subgroup_ate, aes(x = as.factor(Overweight), y = ate)) +  # 转换为临时因子
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  scale_x_discrete(labels = c("0" = "No", "1" = "Yes")) +  # 直接映射标签
  labs(title = "CATE: classifican of Overweight", 
       x = "Overweight", y = "ATE") +
  theme_minimal()
subgroup_ate
#新罗马+居中
# 亚组森林图
p <- ggplot(subgroup_ate, aes(x = as.factor(Overweight), y = ate)) +  
  geom_point(size = 3, color = "#7DACD1") +
  geom_errorbar(aes(ymin = lower, ymax = upper), 
                width = 0.2, color = "#7DACD1") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#FBB475") +
  scale_x_discrete(labels = c("0" = "No", "1" = "Yes")) +  
  labs(title = "CATE: classification of Overweight",  # 修正拼写错误
       x = "Overweight", y = "ATE") +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, family = "serif", size = 14), # 标题居中+字体
    text = element_text(family = "serif", size = 12),                   # 全局字体
    axis.title = element_text(family = "serif", size = 12),             # 坐标轴标题
    axis.text = element_text(family = "serif", size = 10)               # 坐标轴标签
  )

# 打印图形
print(p)


# 绘制处理效应与关键协变量的关系（示例：年龄）
ggplot(train, aes(x = Age, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  labs(title = "The changing trend of the TE with age", x = "Age", y = "Treatment Effect")

#新罗马+居中+年龄
# 绘制处理效应与关键协变量的关系（示例：年龄）
ggplot(train, aes(x = Age, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  labs(title = "The changing trend of the TE with age", 
       x = "Age", y = "Treatment Effect") +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, family = "serif", size = 14), # 标题居中+字体
    text = element_text(family = "serif", size = 12),                   # 全局字体
    axis.title = element_text(family = "serif", size = 12),             # 坐标轴标题
    axis.text = element_text(family = "serif", size = 10)               # 坐标轴标签
  )
# 绘制处理效应与关键协变量的关系（示例：碳水化合物摄入）
ggplot(train, aes(x = CHO, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  labs(title = "处理效应随碳水化合物摄入的变化趋势", 
       x = "碳水化合物摄入", y = "CATE")
#去除极大值
ggplot(train, aes(x = CHO, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 1000)) +  # 强制删除超限数据
  labs(title = "处理效应随碳水化合物摄入的变化趋势", 
       x = "碳水化合物摄入", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = WC, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  labs(title = "处理效应随腰围的变化趋势", 
       x = "腰围", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = GGT, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  #scale_x_continuous(limits = c(0, 250)) +  # 强制删除超限数据
  labs(title = "处理效应随γ-谷氨酰转移酶的变化趋势", 
       x = "γ-谷氨酰转移酶", y = "CATE")


# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = KCAL, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  #scale_x_continuous(limits = c(0, 7000)) +  # 强制删除超限数据
  labs(title = "处理效应随能量摄入的变化趋势", 
       x = "能量摄入", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = HDLC, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  #scale_x_continuous(limits = c(0, 4)) +  # 强制删除超限数据
  labs(title = "处理效应随高密度脂蛋白胆固醇变化趋势", 
       x = "高密度脂蛋白胆固醇", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = CR, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 500)) +  # 强制删除超限数据
  labs(title = "处理效应随肌酐变化趋势", 
       x = "肌酐", y = "CATE")


# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = TG, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 20)) +  # 强制删除超限数据
  labs(title = "处理效应随甘油三酯变化趋势", 
       x = "甘油三酯", y = "CATE")


# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = STB, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 60)) +  # 强制删除超限数据
  labs(title = "处理效应随总胆红素变化趋势", 
       x = "总胆红素", y = "CATE")



# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = HBA1C, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 15)) +  # 强制删除超限数据
  labs(title = "处理效应随糖化血红蛋白变化趋势", 
       x = "糖化血红蛋白", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = PIR, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  labs(title = "处理效应随贫困比变化趋势", 
       x = "贫困比", y = "CATE")

# 绘制处理效应与关键协变量的关系
ggplot(train, aes(x = BUN, y = tau.hat)) +
  geom_point(alpha = 0.5, color = "#7DACD1") +
  geom_smooth(method = "loess", color = "#FBB475") +
  scale_x_continuous(limits = c(0, 20)) +  # 强制删除超限数据
  labs(title = "处理效应随血尿素氮变化趋势", 
       x = "血尿素氮", y = "CATE")




########## 处理效应与关键变量关系##########
# 动态散点图（按分类变量着色）
train$HTN  <- as.factor(train$HTN)#因子化分组color
ggplot(train, aes(x = AGE, y = cate)) +
  geom_point(
    aes(color = HTN), 
    alpha = 0.6, 
    size = 2.5,
    position = position_jitter(width = 0.3)
  ) +
  geom_smooth(
    method = "gam", 
    formula = y ~ s(x, bs = "cs"),
    color = "#e74c3c"
  ) +
  scale_color_manual(
    values = c("#3498db", "#e67e22"),
    name = "高血压病史"
  ) +
  labs(
    title = "处理效应随年龄的异质性变化",
    subtitle = "颜色区分高血压病史状态，曲线为GAM拟合趋势"
  )



# 变量重要性可视化
varimp_df <- data.frame(
  variable = colnames(X),
  importance = variable_importance(cf)
) %>% 
  arrange(desc(importance))
varimp_df
# 条形图展示
ggplot(varimp_df[1:15,], aes(x = reorder(variable, importance), y = importance)) +
  geom_bar(stat = "identity", fill = "#69b3a2") +
  coord_flip() +
  labs(title = "协变量重要性Top10", 
       x = "变量", y = "重要性得分") +
  theme_minimal()

##############4. 模型诊断与高级验证##########
########## 模型校准检验 ##########
calibration <- test_calibration(cf)
calibration
# 输出解读：斜率接近1表示无偏，截距接近0表示无过拟合[4](@ref)
message(paste(
  "校准检验：斜率=", round(calibration[1], 3),
  "(理想值1)，截距=", round(calibration[2], 3), "(理想值0)"
))

########## 最佳线性投影（BLP） ##########
blp <- best_linear_projection(cf, X)
print(blp)
# 解读：系数绝对值越大，变量对处理效应异质性解释力越强[1](@ref)

########## 处理效应排序曲线（RATE） ##########
rate <- rank_average_treatment_effect(cf, tau.hat, target = "QINI")
print(rate)
plot(rate)  # 曲线下面积越大，个性化干预效果越显著[4](@ref)

###3.1 异质性检验 与前面相同
# 最佳线性投影（评估协变量对处理效应的解释能力）
blp <- best_linear_projection(cf, X)
print(blp)

# 获取个体处理效应预测值
tau.hat <- predict(cf)$predictions

# 正确调用RATE函数
rate <- rank_average_treatment_effect(
  forest = cf,
  priorities = tau.hat,  # 必须指定优先级
  target = "QINI"        # 可选：评估QINI系数或平均精度（AP）
)

# 输出结果及绘图
print(rate)
plot(rate)


# 处理效应排序（Rank-Weighted Average Treatment Effect）
plot(rate)

# 导出train
library(openxlsx) #调用包

write.xlsx(train, "C:/Users/25908/file/study/开题-高尿酸血症/大论文/data/建模/grf/直接因果/train.xlsx")


#导出为xlsx格式发储存在桌面

###########5. 树结构可视化（基于igraph增强版）############
########## 单棵树结构解析 ##########
########### 5. 树结构可视化（基于igraph增强版） ############
########## 单棵树结构解析 ##########
library(grf)
library(dplyr)
library(ggraph)
library(igraph)
library(plotly)
library(raster)
# 获取首棵树结构
single_tree <- get_tree(cf, 1)

# 查看第一个节点的结构
str(single_tree$nodes[[1]])

# 确认字段存在性
sample_node <- single_tree$nodes[[1]]
print(c(has_split_var = "split_var" %in% names(sample_node),
        has_split_value = "split_value" %in% names(sample_node))
      
safe_extract <- function(lst, field, default = NA) {
        sapply(lst, function(x) {
          if (field %in% names(x)) x[[field]] else default
        })
      }
      
# 修正节点数据转换逻辑
nodes <- data.frame(
  node_id = seq_along(single_tree$nodes),
  split_var = safe_extract(single_tree$nodes, "split_var"),
  split_value = safe_extract(single_tree$nodes, "split_value"),
  prediction = safe_extract(single_tree$nodes, "prediction"),
  left_child = safe_extract(single_tree$nodes, "left_child", default = -1) + 1,
  right_child = safe_extract(single_tree$nodes, "right_child", default = -1) + 1
) %>% 
  mutate(
    # 将无效子节点设为NA
    left_child = ifelse(left_child == 0, NA, left_child),
    right_child = ifelse(right_child == 0, NA, right_child),
    # 修正节点类型判断逻辑
    node_type = ifelse(is.na(left_child) & is.na(right_child), "Leaf", "Internal"),
    prediction = round(prediction, 3)
  )

# 生成边数据时添加有效性验证
edges <- do.call(rbind, lapply(which(nodes$node_type == "Internal"), function(i) {
  current_node <- nodes[i, ]
  
  # 提取有效子节点
  valid_children <- c(current_node$left_child, current_node$right_child) %>% 
    na.omit() %>% 
    as.integer()
  
  # 验证子节点存在性
  if(all(valid_children %in% nodes$node_id)) {
    data.frame(
      from = current_node$node_id,
      to = valid_children,
      split_var = current_node$split_var,
      split_value = current_node$split_value
    )
  } else {
    warning(paste("节点", current_node$node_id, "包含无效子节点:", 
                  paste(setdiff(valid_children, nodes$node_id), collapse = ",")))
    NULL
  }
}))

# 创建图形对象前进行最终校验
missing_nodes <- setdiff(c(edges$from, edges$to), nodes$node_id)
if(length(missing_nodes) > 0) {
  stop(paste("以下节点缺失:", paste(missing_nodes, collapse = ",")))
}

tree_graph <- graph_from_data_frame(
  edges,
  vertices = nodes,
  directed = TRUE
)



# 修正后的静态版可视化
ggraph(tree_graph, layout = "dendrogram") +
  geom_edge_diagonal(
    aes(label = ifelse(is.na(split_var), 
                       "", 
                       paste0("X", split_var + 1, " < ", round(split_value, 2)))),
    angle_calc = "along",
    label_dodge = unit(2.5, "mm"),
    arrow = arrow(length = unit(2, "mm"))
  ) +
  geom_node_point(aes(color = node_type), size = 5) +
  geom_node_label(aes(label = prediction), 
                  fill = "white", 
                  size = 3,
                  label.padding = unit(0.15, "lines")) +
  scale_color_manual(values = c(Internal = "#4E79A7", Leaf = "#F28E2B")) +
  theme_graph(base_family = "sans") +
  labs(title = "因果树可视化") +
  theme(plot.title = element_text(hjust = 0.5))

