
###### 多模型ROC曲线对比（英文）#####
# 包含：RF / NaiveBayes / 单隐藏层NN / BRT / KNN / LightGBM / Logistic / SVM / DecisionTree / XGBoost

# 1. 安装并加载所需包
if (!requireNamespace("pacman")) install.packages("pacman")
pacman::p_load(
  readxl, caret, pROC, ggplot2, randomForest, nnet, klaR, gbm, e1071,
  rpart, xgboost, lightgbm, grid
)

# 2. 读取数据（请修改为你的实际路径）
traindata <- read_excel("C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/train.xlsx", sheet = 1)
testdata  <- read_excel("C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/test.xlsx", sheet = 1)

# 3. 数据预处理（统一处理，方便各模型调用）
# 3.1 y转换为No/Yes因子（caret要求）
traindata$y <- factor(ifelse(traindata$y == 1, "Yes", "No"), levels = c("No", "Yes"))
testdata$y  <- factor(ifelse(testdata$y == 1,  "Yes", "No"), levels = c("No", "Yes"))

# 3.2 分类变量因子化
cat_cols <- c("Overweight", "Sex", "WatchTV")
for (col in cat_cols) {
  traindata[[col]] <- factor(traindata[[col]])
  testdata[[col]]  <- factor(testdata[[col]])
}

# 3.3 有序变量处理（WatchTV 1-5）
traindata$WatchTV <- ordered(traindata$WatchTV, levels = c(0,1,2,3,4,5))
testdata$WatchTV  <- ordered(testdata$WatchTV,  levels = c(0,1,2,3,4,5))

# 3.4 分离X和y
x_train <- traindata[, -1]
y_train <- traindata$y
x_test  <- testdata[, -1]
y_test  <- testdata$y

# 3.5 转为0/1用于某些模型（LightGBM / XGBoost / BRT）
y_train_01 <- as.numeric(y_train) - 1
y_test_01  <- as.numeric(y_test)  - 1


##### 4. 模型训练与ROC计算#####


# 交叉验证通用设置
cv5 <- trainControl(
  method = "cv", number = 5, classProbs = TRUE,
  summaryFunction = twoClassSummary, verboseIter = FALSE
)

# 存储ROC对象
roc_list <- list()

##### 4.1 随机森林####

set.seed(123)
rf_model <- train(
  x = x_train, y = y_train, method = "rf",
  trControl = cv5, tuneGrid = expand.grid(mtry = c(2,3,5,8,10)),
  metric = "ROC", ntree = 500, nodesize = 10, importance = TRUE
)

# 预测概率
rf_prob <- predict(rf_model, x_test, type = "prob")[, "Yes"]

# 计算ROC
roc_list[["Random Forest"]] <- roc(
  response = y_test,
  predictor = rf_prob,
  levels = levels(y_test)
)


# 1. AUC 和 95% 置信区间
rf_roc <- roc_list[["Random Forest"]]
rf_auc <- auc(rf_roc)
rf_auc_ci <- ci.auc(rf_roc)  # 95%CI

# 2. 最佳阈值（约登指数最大）
rf_coords <- coords(
  rf_roc,
  x = "best",
  input = "threshold",
  ret = c("threshold", "sensitivity", "specificity")
)
best_threshold <- as.numeric(rf_coords["threshold"])

# 3. 预测标签
pred_label <- factor(
  ifelse(rf_prob >= best_threshold, "Yes", "No"),
  levels = levels(y_test)
)

# 4. 混淆矩阵
cm <- caret::confusionMatrix(
  data = pred_label,
  reference = y_test,
  positive = "Yes"
)

# 5. 提取指标
accuracy <- cm$overall["Accuracy"]
sensitivity <- cm$byClass["Sensitivity"]
specificity <- cm$byClass["Specificity"]
precision <- cm$byClass["Precision"]
f1 <- cm$byClass["F1"]

# 6. 输出结果
cat("\n=== 随机森林模型评价指标 ===\n")
cat("AUC: ", round(rf_auc, 3), "\n")
cat("AUC 95% CI: [", round(rf_auc_ci[1], 3), ", ", round(rf_auc_ci[3], 3), "]\n", sep = "")
cat("最佳阈值: ", round(best_threshold, 3), "\n")
cat("准确率 (Accuracy): ", round(accuracy, 3), "\n")
cat("灵敏度 (Sensitivity): ", round(sensitivity, 3), "\n")
cat("特异度 (Specificity): ", round(specificity, 3), "\n")
cat("精确率 (Precision): ", round(precision, 3), "\n")
cat("F1 分数: ", round(f1, 3), "\n")
cm$table
cm$byClass
# 7. 保存成数据框（方便后续多模型合并）
rf_metrics <- data.frame(
  Model = "Random Forest",
  AUC = round(rf_auc, 3),
  AUC_95CI_Lower = round(rf_auc_ci[1], 3),
  AUC_95CI_Upper = round(rf_auc_ci[3], 3),
  Best_Cutoff = round(best_threshold, 3),
  Accuracy = round(accuracy, 3),
  Sensitivity = round(sensitivity, 3),
  Specificity = round(specificity, 3),
  Precision = round(precision, 3),
  F1 = round(f1, 3),
  stringsAsFactors = FALSE
)

print(rf_metrics)

##### 4.2 朴素贝叶斯#####
set.seed(123)
nb_model <- train(x = x_train, y = y_train, method = "naive_bayes",
                  trControl = cv5, tuneGrid = expand.grid(laplace = seq(0,1.5,0.3),
                                                          usekernel = c(TRUE,FALSE),
                                                          adjust = c(0.8,1,1.2)),
                  metric = "ROC")
nb_prob <- predict(nb_model, x_test, type = "prob")[, "Yes"]
roc_list[["Naive Bayes"]] <- roc(response = y_test, predictor = nb_prob, levels = levels(y_test))

#### 4.3 单隐藏层神经网络####
set.seed(123)
nnet_model <- train(x = x_train, y = y_train, method = "nnet",
                    trControl = cv5, tuneGrid = expand.grid(size = c(3,5,7,10), decay = c(0,0.01,0.1)),
                    metric = "ROC", preProcess = c("center","scale"), maxit = 1000, trace = FALSE)
nnet_prob <- predict(nnet_model, x_test, type = "prob")[, "Yes"]
roc_list[["Single-layer NN"]] <- roc(response = y_test, predictor = nnet_prob, levels = levels(y_test))

# 1. AUC 及 95% 置信区间
nnet_roc <- roc_list[["SLFN"]]
nnet_auc <- auc(nnet_roc)
nnet_auc_ci <- ci.auc(nnet_roc)  # 自动计算95%置信区间

# 2. 最佳阈值（约登指数最大化：灵敏度+特异度-1）
nnet_coords <- coords(
  nnet_roc,
  x = "best",
  input = "threshold",
  ret = c("threshold", "sensitivity", "specificity")
)
nnet_best_thr <- as.numeric(nnet_coords["threshold"])

# 3. 生成预测标签（严格匹配y_test的No/Yes水平，避免维度错误）
nnet_pred_label <- factor(
  ifelse(nnet_prob >= nnet_best_thr, "Yes", "No"),
  levels = levels(y_test)  # 确保与真实标签水平完全一致
)

# 4. 混淆矩阵（指定阳性类别为"Yes"，与其他模型逻辑统一）
nnet_cm <- caret::confusionMatrix(
  data = nnet_pred_label,
  reference = y_test,
  positive = "Yes"
)

# 5. 提取核心评价指标
nnet_acc <- nnet_cm$overall["Accuracy"]          # 准确率
nnet_sens <- nnet_cm$byClass["Sensitivity"]      # 灵敏度（召回率）
nnet_spec <- nnet_cm$byClass["Specificity"]      # 特异度
nnet_prec <- nnet_cm$byClass["Precision"]        # 精确率
nnet_f1 <- nnet_cm$byClass["F1"]                  # F1分数（综合评价）

# 6. 控制台输出（文字描述、小数位数与其他模型完全对齐）
cat("\n=== 单隐藏层神经网络（ANNs）评价指标 ===\n")
cat("AUC: ", round(nnet_auc, 3), "\n")
cat("AUC 95% CI: [", round(nnet_auc_ci[1], 3), ", ", round(nnet_auc_ci[3], 3), "]\n", sep = "")
cat("最佳阈值: ", round(nnet_best_thr, 3), "\n")
cat("准确率 (Accuracy): ", round(nnet_acc, 3), "\n")
cat("灵敏度 (Sensitivity): ", round(nnet_sens, 3), "\n")
cat("特异度 (Specificity): ", round(nnet_spec, 3), "\n")
cat("精确率 (Precision): ", round(nnet_prec, 3), "\n")
cat("F1 分数: ", round(nnet_f1, 3), "\n")
nnet_cm$table
nnet_cm$byClass
# 7. 保存为数据框（列名与其他模型一致，方便后续多模型汇总）
nnet_metrics <- data.frame(
  Model = "Single-layer NN",
  AUC = round(nnet_auc, 3),
  AUC_95CI_Lower = round(nnet_auc_ci[1], 3),
  AUC_95CI_Upper = round(nnet_auc_ci[3], 3),
  Best_Cutoff = round(nnet_best_thr, 3),
  Accuracy = round(nnet_acc, 3),
  Sensitivity = round(nnet_sens, 3),
  Specificity = round(nnet_spec, 3),
  Precision = round(nnet_prec, 3),
  F1 = round(nnet_f1, 3),
  stringsAsFactors = FALSE
)

print(nnet_metrics)
###### 4.4 BRT (gbm)#####
set.seed(123)
brt_model <- gbm(y ~ ., data = data.frame(y = y_train_01, x_train),
                 distribution = "bernoulli", n.trees = 5000, interaction.depth = 3,
                 shrinkage = 0.01, cv.folds = 5, verbose = FALSE)
best_iter <- gbm.perf(brt_model, method = "cv")
brt_prob <- predict(brt_model, newdata = x_test, n.trees = best_iter, type = "response")
roc_list[["BRT"]] <- roc(response = factor(y_test_01, levels = c(0,1)), predictor = brt_prob)

###### 4.5 KNN#####
set.seed(123)
knn_model <- train(x = x_train, y = y_train, method = "knn",
                   trControl = cv5, tuneGrid = expand.grid(k = c(3,5,7,9,11,13)),
                   metric = "ROC", preProcess = c("center","scale"))
knn_prob <- predict(knn_model, x_test, type = "prob")[, "Yes"]
roc_list[["KNN"]] <- roc(response = y_test, predictor = knn_prob, levels = levels(y_test))

# 1. AUC 及 95% 置信区间
knn_roc <- roc_list[["KNN"]]
knn_auc <- auc(knn_roc)
knn_auc_ci <- ci.auc(knn_roc)  # 自动计算95%置信区间

# 2. 最佳阈值（约登指数最大化：灵敏度+特异度-1）
knn_coords <- coords(
  knn_roc,
  x = "best",
  input = "threshold",
  ret = c("threshold", "sensitivity", "specificity")
)
knn_best_thr <- as.numeric(knn_coords["threshold"])

# 3. 生成预测标签（匹配y_test的No/Yes水平）
knn_pred_label <- factor(
  ifelse(knn_prob >= knn_best_thr, "Yes", "No"),
  levels = levels(y_test)  # 确保与真实标签水平一致
)

# 4. 混淆矩阵（指定阳性类别为"Yes"）
knn_cm <- caret::confusionMatrix(
  data = knn_pred_label,
  reference = y_test,
  positive = "Yes"
)

# 5. 提取核心评价指标
knn_acc <- knn_cm$overall["Accuracy"]          # 准确率
knn_sens <- knn_cm$byClass["Sensitivity"]      # 灵敏度
knn_spec <- knn_cm$byClass["Specificity"]      # 特异度
knn_prec <- knn_cm$byClass["Precision"]        # 精确率
knn_f1 <- knn_cm$byClass["F1"]                  # F1分数

# 6. 控制台输出（格式与其他模型统一）
cat("\n=== KNN模型评价指标 ===\n")
cat("AUC: ", round(knn_auc, 3), "\n")
cat("AUC 95% CI: [", round(knn_auc_ci[1], 3), ", ", round(knn_auc_ci[3], 3), "]\n", sep = "")
cat("最佳阈值: ", round(knn_best_thr, 3), "\n")
cat("准确率 (Accuracy): ", round(knn_acc, 3), "\n")
cat("灵敏度 (Sensitivity): ", round(knn_sens, 3), "\n")
cat("特异度 (Specificity): ", round(knn_spec, 3), "\n")
cat("精确率 (Precision): ", round(knn_prec, 3), "\n")
cat("F1 分数: ", round(knn_f1, 3), "\n")
knn_cm$table
knn_cm$byClass
# 7. 保存为数据框（方便后续多模型汇总）
knn_metrics <- data.frame(
  Model = "KNN",
  AUC = round(knn_auc, 3),
  AUC_95CI_Lower = round(knn_auc_ci[1], 3),
  AUC_95CI_Upper = round(knn_auc_ci[3], 3),
  Best_Cutoff = round(knn_best_thr, 3),
  Accuracy = round(knn_acc, 3),
  Sensitivity = round(knn_sens, 3),
  Specificity = round(knn_spec, 3),
  Precision = round(knn_prec, 3),
  F1 = round(knn_f1, 3),
  stringsAsFactors = FALSE
)

print(knn_metrics)
###### 4.6 LightGBM#####
lgb_train <- lgb.Dataset(data = as.matrix(x_train), label = y_train_01)
lgb_model <- lgb.train(params = list(objective = "binary", metric = "auc",
                                     num_leaves = 15, learning_rate = 0.05,
                                     min_child_samples = 5, subsample = 0.8,
                                     colsample_bytree = 0.8),
                       data = lgb_train, nrounds = 200, verbose = -1)
lgb_prob <- predict(lgb_model, newdata = as.matrix(x_test))
roc_list[["LightGBM"]] <- roc(response = factor(y_test_01, levels = c(0,1)), predictor = lgb_prob)

###### 4.7 Logistic Regression#####
glm_model <- glm(y ~ ., data = data.frame(y = y_train, x_train), family = binomial())
glm_prob <- predict(glm_model, newdata = x_test, type = "response")
roc_list[["Logistic Regression"]] <- roc(response = y_test, predictor = glm_prob, levels = levels(y_test))

###### 4.8 SVM (radial) 最后跑#####
# 1. 加载必需包（SVM核心包+评价工具）
library(e1071)        # SVM核心包（caret依赖此包实现SVM）
library(caret)        # 参数调优与混淆矩阵
library(pROC)         # ROC/AUC计算
library(ggplot2)      # 绘图
library(readxl)       # 读取Excel
library(varImp)       # 提取SVM变量重要性

# 2. 读取数据（与之前保持一致，确保数据路径正确）
traindata <- read_excel("C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/train.xlsx", sheet = 1)
testdata  <- read_excel("C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/test.xlsx", sheet = 1)

# 3. 数据预处理（关键：SVM对数据尺度敏感，需先标准化；y水平保持合法名）
# 3.1 分类变量因子化（y用No/Yes避免caret报错，其他分类变量正常转换）
# 训练集
traindata$y <- factor(ifelse(traindata$y == 1, "Yes", "No"), levels = c("No", "Yes"))
#traindata$Overweight <- factor(traindata$Overweight)
#traindata$Sex <- factor(traindata$Sex)
#traindata$WatchTV <- factor(traindata$WatchTV)

# 测试集（与训练集完全一致，保证因子水平匹配）
testdata$y <- factor(ifelse(testdata$y == 1, "Yes", "No"), levels = c("No", "Yes"))
#testdata$Overweight <- factor(testdata$Overweight)
#testdata$Sex <- factor(testdata$Sex)
#testdata$WatchTV <- factor(testdata$WatchTV)

# 3.2 分离y（响应变量）与x（预测变量）
y_train <- traindata$y
x_train <- traindata[, 2:11]  # 2-11列为预测变量（如Age、BMI、SBP等）
y_test  <- testdata$y
x_test  <- testdata[, 2:11]

# 4. SVM参数调优设置（核心：径向基核（svmRadial），调sigma和C）
# 4.1 调优参数网格（caret的svmRadial需指定sigma和C，而非cost/gamma）
# sigma：径向基核的宽度参数（控制模型复杂度，小值=复杂）
# C：惩罚系数（控制误分类惩罚，大值=对误分类更敏感）
param_grid <- expand.grid(
  sigma = c(0.01, 0.05, 0.1, 0.2),  # sigma梯度（覆盖小-中等范围，避免过拟合）
  C = c(1, 5, 10, 20)               # C梯度（覆盖1-20，平衡复杂度与惩罚）
)

# 4.2 交叉验证规则（5折交叉验证，与随机森林一致，保证评价公平）
train_control <- trainControl(
  method = "cv",                # 5折交叉验证
  number = 5,                   # 5个折数（稳定且高效）
  classProbs = TRUE,            # 输出类别概率（用于计算ROC）
  summaryFunction = twoClassSummary,  # 二分类评价指标（以ROC为优化目标）
  savePredictions = "final",    # 保存最终预测结果
  verboseIter = TRUE            # 显示调优进度（方便查看每轮参数效果）
)

# 5. 训练SVM模型（关键：添加标准化预处理，SVM必须步骤！）
set.seed(123)  # 固定随机种子，结果可重复
svm_tune <- train(
  x = x_train,
  y = y_train,
  method = "svmRadial",         # 模型类型：径向基核SVM（适合非线性数据，效果最优）
  trControl = train_control,    # 交叉验证规则
  tuneGrid = param_grid,        # 调优参数网格（sigma+C）
  metric = "ROC",               # 优化目标：ROC（AUC最大化，选最优模型）
  preProcess = c("center", "scale"),  # SVM核心：对x标准化（中心化+缩放，消除量纲影响）
  prob.model = TRUE             # 允许输出类别概率（用于后续AUC计算）
)

# 6. 输出最优参数与交叉验证结果
cat("\n=== SVM最优模型参数 ===\n")
print(svm_tune$bestTune)  # 输出最优sigma和C（如sigma=0.05, C=10）
cat("最优交叉验证AUC：", round(max(svm_tune$results$ROC), 3), "\n")
svm_tune$finalModel
# 7. 最优SVM模型预测（测试集）
best_svm <- svm_tune$finalModel  # 提取调优后的最优SVM模型
# 预测测试集Yes类概率（对应高尿酸血症阳性，需用predict.train避免格式问题）
y_prob_test <- predict(svm_tune, newdata = x_test, type = "prob")[, "Yes"]

# 8. 测试集性能评价（AUC + 95%置信区间）
roc_test <- roc(
  response = y_test, 
  predictor = y_prob_test, 
  levels = levels(y_test)  # 明确No=阴性，Yes=阳性，避免ROC方向错误
)
cat("\n=== 测试集最终性能 ===\n")
cat("测试集AUC：", round(auc(roc_test), 3), "\n")
cat("AUC 95%置信区间：", round(ci(roc_test)[1], 3), "-", round(ci(roc_test)[3], 3), "\n")
roc_list[["SVM"]] <- roc_test
# 9. 绘制ROC曲线（显示在plot窗口，支持保存）
# 直接绘图（确保在plot窗口显示）
plot(
  roc_test,
  main = "SVM最优模型 ROC 曲线",
  col = "#3498DB",  # 蓝色（区分随机森林的绿色）
  lwd = 3,          # 线宽加粗，清晰易读
  print.auc = TRUE, # 图上直接显示AUC值
  print.auc.x = 0.6, # AUC标注x坐标（避免遮挡曲线）
  print.auc.y = 0.2, # AUC标注y坐标
  auc.polygon = TRUE, # 填充AUC下方区域，增强可视化效果
  auc.polygon.col = adjustcolor("#3498DB", alpha.f = 0.2),
  xlab = "1 - 特异度（假阳性率）",
  ylab = "灵敏度（真阳性率）"
)
abline(a = 0, b = 1, lty = 2, col = "gray50")  # 添加随机猜测基准线（虚线）

# （可选）保存ROC曲线到工作目录（取消注释即可）
# png("SVM最优模型ROC曲线.png", width = 800, height = 600, res = 150)
# plot(roc_test, main = "高尿酸血症SVM最优模型 ROC 曲线", col = "#3498DB", lwd = 3, print.auc = TRUE, print.auc.x = 0.6, print.auc.y = 0.2, auc.polygon = TRUE, auc.polygon.col = adjustcolor("#3498DB", alpha.f = 0.2), xlab = "1 - 特异度（假阳性率）", ylab = "灵敏度（真阳性率）")
# abline(a = 0, b = 1, lty = 2, col = "gray50")
# dev.off()
# cat("SVM ROC曲线已保存为PNG文件\n")

# 10. 最佳阈值与混淆矩阵（按约登指数最大化选择阈值）
best_coords <- coords(
  roc_test,
  x = "best",                # 约登指数（灵敏度+特异度-1）最大化
  input = "threshold",
  ret = c("threshold", "sensitivity", "specificity")
)
# 处理极端情况（避免list转数值错误）
best_thr <- as.numeric(ifelse(is.list(best_coords), best_coords$threshold[1], best_coords["threshold"]))

# 按最佳阈值生成分类标签（Yes=阳性，No=阴性）
y_pred_test <- factor(
  ifelse(y_prob_test >= best_thr, "Yes", "No"), 
  levels = levels(y_test)  # 与真实标签水平一致，避免混淆矩阵报错
)

# 计算混淆矩阵（阳性定义为"Yes"）
cm_test <- confusionMatrix(
  data = y_pred_test, 
  reference = y_test, 
  positive = "Yes"
)

# 输出分类性能指标
cat("\n=== 最佳阈值与分类性能 ===\n")
cat("最佳阈值：", round(best_thr, 3), "\n")
cat("灵敏度（真阳性率）：", round(cm_test$byClass["Sensitivity"], 3), "\n")
cat("特异度（真阴性率）：", round(cm_test$byClass["Specificity"], 3), "\n")
cat("精确率（阳性预测值）：", round(cm_test$byClass["Precision"], 3), "\n")
cat("F1分数（综合评价）：", round(cm_test$byClass["F1"], 3), "\n")

# 输出混淆矩阵详情
cat("\n=== 测试集混淆矩阵 ===\n")
print(cm_test$table)  # 显示真阴性、假阳性、假阴性、真阳性
print(cm_test)        # 显示完整混淆矩阵报告（含准确率、Kappa等）
cm_test$byClass       # 查看所有分类指标（如召回率、F1等）


##### 4.9 Decision Tree####
dt_model <- rpart(y ~ ., data = data.frame(y = y_train, x_train), method = "class",
                  control = rpart.control(cp = 0.001, maxdepth = 10, minsplit = 20, minbucket = 10))
dt_prob <- predict(dt_model, newdata = x_test, type = "prob")[, "Yes"]
roc_list[["Decision Tree"]] <- roc(response = y_test, predictor = dt_prob, levels = levels(y_test))

##### 4.10 XGBoost######
set.seed(2345)
library(xgboost)
library(caret)

# 先对训练集和测试集做独热编码（把因子变成0/1数值）
dummy <- dummyVars(~ ., data = x_train, fullRank = TRUE)
x_train_onehot <- predict(dummy, newdata = x_train)
x_test_onehot  <- predict(dummy, newdata = x_test)

# 转换成数值矩阵
x_train_matrix <- as.matrix(x_train_onehot)
x_test_matrix  <- as.matrix(x_test_onehot)

# 创建 xgb.DMatrix
xgb_train <- xgb.DMatrix(data = x_train_matrix, label = y_train_01)

# 训练 XGBoost 模型
xgb_model <- xgb.train(
  params = list(
    objective = "binary:logistic",
    booster = "gbtree",
    eval_metric = "error",
    eta = 0.1,
    max_depth = 3,
    subsample = 0.8,
    colsample_bytree = 0.6,
    gamma = 0.25,
    min_child_weight = 3
  ),
  data = xgb_train,
  nrounds = 100
)

# 预测
xgb_prob <- predict(xgb_model, newdata = x_test_matrix)

# 计算 ROC
roc_list[["XGBoost"]] <- roc(
  response = factor(y_test_01, levels = c(0,1)),
  predictor = xgb_prob
)


# 1. AUC 和 95% 置信区间
xgb_roc <- roc_list[["XGBoost"]]
xgb_auc <- auc(xgb_roc)
xgb_auc_ci <- ci.auc(xgb_roc)  # 95%CI

# 2. 最佳阈值（约登指数最大）
xgb_coords <- coords(
  xgb_roc,
  x = "best",
  input = "threshold",
  ret = c("threshold", "sensitivity", "specificity")
)
best_threshold <- as.numeric(xgb_coords["threshold"])

# 3. 预测标签
pred_label <- factor(
  ifelse(xgb_prob >= best_threshold, 1, 0),
  levels = c(0, 1)
)
true_label <- factor(y_test_01, levels = c(0, 1))

# 4. 混淆矩阵
cm <- caret::confusionMatrix(
  data = pred_label,
  reference = true_label,
  positive = "1"
)

# 5. 提取指标
accuracy <- cm$overall["Accuracy"]
sensitivity <- cm$byClass["Sensitivity"]
specificity <- cm$byClass["Specificity"]
precision <- cm$byClass["Precision"]
f1 <- cm$byClass["F1"]

# 6. 输出结果
cat("\n=== XGBoost 模型评价指标 ===\n")
cat("AUC: ", round(xgb_auc, 3), "\n")
cat("AUC 95% CI: [", round(xgb_auc_ci[1], 3), ", ", round(xgb_auc_ci[3], 3), "]\n", sep = "")
cat("最佳阈值: ", round(best_threshold, 3), "\n")
cat("准确率 (Accuracy): ", round(accuracy, 3), "\n")
cat("灵敏度 (Sensitivity): ", round(sensitivity, 3), "\n")
cat("特异度 (Specificity): ", round(specificity, 3), "\n")
cat("精确率 (Precision): ", round(precision, 3), "\n")
cat("F1 分数: ", round(f1, 3), "\n")
cm$byClass
cm$table
# 7. 保存成数据框（方便后续多模型合并）
xgb_metrics <- data.frame(
  Model = "XGBoost",
  AUC = round(xgb_auc, 3),
  AUC_95CI_Lower = round(xgb_auc_ci[1], 3),
  AUC_95CI_Upper = round(xgb_auc_ci[3], 3),
  Best_Cutoff = round(best_threshold, 3),
  Accuracy = round(accuracy, 3),
  Sensitivity = round(sensitivity, 3),
  Specificity = round(specificity, 3),
  Precision = round(precision, 3),
  F1 = round(f1, 3),
  stringsAsFactors = FALSE
)

print(xgb_metrics)

##### 4.10.1 xgb shap#####
# ==============================================================================================================
# XGBoost + SHAP 分析（合并 WatchTV 所有 dummy，Force Plot 按预测概率排序）
# =================================================================

library(xgboost)
library(caret)
library(SHAPforxgboost)
library(shapviz)
library(ggplot2)
library(patchwork)
library(tidyr)
library(dplyr)
library(tibble)

# ----------------------------
# 1. 变量重要性（合并 WatchTV）
# ----------------------------
importance_matrix <- xgb.importance(
  feature_names = colnames(x_train_matrix),  # 独热编码后的特征名
  model = xgb_model
)

# 合并 WatchTV 等 dummy
importance_matrix$RawFeature <- sub("\\W.*", "", importance_matrix$Feature)

# 按原始变量名聚合（求和）
importance_agg <- aggregate(
  cbind(Gain, Cover, Frequency) ~ RawFeature,
  data = importance_matrix,
  FUN = sum
)

# 按 Gain 排序
importance_agg <- importance_agg[order(-importance_agg$Gain), ]

cat("\n=== 合并后的变量重要性（Top 15）===\n")
print(head(importance_agg, 15))

# 绘制合并后的重要性图（浅黄到深橙渐变）
importance_agg$RawFeature <- factor(importance_agg$RawFeature,
                                    levels = rev(importance_agg$RawFeature))

ggplot(head(importance_agg, 15), aes(x = Gain, y = RawFeature, fill = Gain)) +
  geom_col() +
  scale_fill_gradient(low = "#FFFACD", high = "#FF7F50", name = "Importance (Gain)") +
  labs(x = "Importance (Gain)", y = "Feature",
       title = "XGBoost Variable Importance (Merged)") +
  theme_bw() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom"
  )


# ----------------------------
# 2. SHAP 分析（合并 WatchTV + 转 factor）
# ----------------------------

# 计算 SHAP 值（含 BIAS）
shap_values <- predict(xgb_model, x_train_matrix, predcontrib = TRUE)
shap_values <- shap_values[, -ncol(shap_values)]  # 去掉 BIAS

# 生成 feature_map（合并规则）
feature_map <- data.frame(
  dummy_feature = colnames(shap_values),
  raw_feature   = sub("\\W.*", "", colnames(shap_values))
)

# 转长格式 + 合并
shap_long <- shap_values %>%
  as.data.frame() %>%
  mutate(sample_id = row_number()) %>%
  pivot_longer(cols = -sample_id, names_to = "dummy_feature", values_to = "shap_value") %>%
  left_join(feature_map, by = "dummy_feature")

# 按样本 & 原始特征 合并
shap_agg_sample <- shap_long %>%
  group_by(sample_id, raw_feature) %>%
  summarise(shap_value = sum(shap_value), .groups = "drop")

# 转成矩阵（特征 × 样本）
shap_agg_matrix <- shap_agg_sample %>%
  pivot_wider(id_cols = raw_feature, names_from = sample_id, values_from = shap_value) %>%
  column_to_rownames("raw_feature") %>%
  as.matrix()

# 原始特征矩阵（未独热编码）转成 data.frame
X_original <- as.data.frame(traindata[, -1])

# 将 Overweight、Sex、WatchTV 转成 factor
factor_cols <- c("Overweight", "Sex", "WatchTV")
for (col in factor_cols) {
  if (col %in% colnames(X_original)) {
    X_original[[col]] <- as.factor(X_original[[col]])
  }
}

# 对齐特征名
common_feats <- intersect(rownames(shap_agg_matrix), colnames(X_original))
shap_agg_matrix <- shap_agg_matrix[common_feats, , drop = FALSE]
X_original <- X_original[, common_feats, drop = FALSE]

# 转 SHAP 矩阵为 样本 × 特征
S_matrix <- t(shap_agg_matrix)

# 手动构造 shapviz 对象（兼容旧版）
sv <- list(
  S = S_matrix,
  X = X_original,
  feature_names = colnames(X_original)
)
class(sv) <- "shapviz"


# ----------------------------
# 3. SHAP 概要图（保留 factor 信息，分类变量显示标签）
# ----------------------------
shap_long_summary <- X_original %>%
  mutate(sample_id = row_number()) %>%
  pivot_longer(cols = -sample_id, names_to = "feature", values_to = "feature_value") %>%
  mutate(shap_value = as.vector(t(S_matrix)))

ggplot(shap_long_summary, aes(x = feature_value, y = shap_value, color = feature_value)) +
  geom_point(alpha = 0.6, size = 1.5) +
  facet_wrap(~feature, scales = "free_x") +
  labs(x = "Feature Value", y = "SHAP Value",
       title = "SHAP Summary Plot (Merged Features)") +
  theme_bw() +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom"
  )


# ----------------------------
# 4. SHAP 依赖图（手动指定 color_var，避免图例错位）
# ----------------------------
p_list <- lapply(colnames(X_original), function(feat) {
  if (feat %in% factor_cols) {
    # 分类变量用自身作为 color_var
    sv_dependence(sv, v = feat, color_var = feat) +
      ggtitle(feat) +
      theme(plot.title = element_text(hjust = 0.5, size = 10))
  } else {
    # 连续变量自动选择交互变量
    sv_dependence(sv, v = feat, color_var = "auto") +
      ggtitle(feat) +
      theme(plot.title = element_text(hjust = 0.5, size = 10))
  }
})

wrap_plots(p_list, ncol = 3) +
  plot_annotation(title = "SHAP Dependence Plots (All Features, Merged)")


# ----------------------------
# 5. 瀑布图（示例两个样本）
# ----------------------------
sv_waterfall(sv, row_id = 2, fill_colors = c("#663399", "gold")) +
  ggtitle("SHAP Waterfall (Sample 2)")

sv_waterfall(sv, row_id = 14, fill_colors = c("#663399", "gold")) +
  ggtitle("SHAP Waterfall (Sample 14)")


# ----------------------------
# 6. 多样本 Force Plot（合并版 + 按预测概率排序）
# ----------------------------
pred_prob <- predict(xgb_model, newdata = x_train_matrix)  # 预测概率
sorted_idx <- order(pred_prob)

shap_merged_matrix_sorted <- S_matrix[sorted_idx, , drop = FALSE]
feature_values_merged_sorted <- as.matrix(X_original)[sorted_idx, , drop = FALSE]

force_plot_data <- shap.prep.stack.data(
  shap_contrib = shap_merged_matrix_sorted,
  top_n = 8,
  n_groups = 4
)

shap.plot.force_plot(force_plot_data)
shap.plot.force_plot(force_plot_data, zoom_in_group = 4)


# ----------------------------
# 7. SHAP 交互图（示例：WatchTV & BMI）
# ----------------------------
sv_interact <- list(
  S = S_matrix,
  X = X_original,
  feature_names = colnames(X_original)
)
class(sv_interact) <- "shapviz"

sv_interaction(sv_interact, v1 = "WatchTV", v2 = "BMI") +
  ggtitle("SHAP Interaction (WatchTV & BMI)") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))


#### 5. 绘制多模型ROC曲线（英文）####


# 颜色与线型
model_colors <- c(
  "Random Forest"        = "#ACD2E5",
  "Naive Bayes"          = "#FEE395",
  "SLFN"                 = "#F2724D",
  "BRT"                  = "#F39C12",
  "KNN"                  = "#6090C1",
  "LightGBM"             = "#3498DB",
  "Logistic Regression"  = "#E67E22",
  "SVM"                  = "#95A5A6",
  "Decision Tree"        = "#F1C40F",
  "XGBoost"              = "red"
)

model_lty <- setNames(rep(c(1,2), length.out = length(roc_list)), names(roc_list))

# 初始化绘图
p <- ggplot() +
  theme_bw() +
  theme(
    plot.title = element_text(size = 14, hjust = 0.5, face = "bold"),
    axis.title = element_text(size = 12),
    legend.position = "none",   # 去掉图例
    text = element_text(family = "serif")  # 设置字体为新罗马（serif）
  ) +
  labs(
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    title = "ROC Curves of Machine Learning Models"
  ) +
  geom_abline(slope = 1, intercept = 0, color = "gray50", linetype = 3)

# 添加各模型ROC曲线（颜色区分）
for (model_name in names(roc_list)) {
  roc_obj <- roc_list[[model_name]]
  roc_df <- data.frame(
    x = 1 - roc_obj$specificities,
    y = roc_obj$sensitivities,
    model = model_name
  )
  p <- p + geom_line(
    data = roc_df,
    aes(x = x, y = y, color = model, linetype = model),
    linewidth = 1
  )
}

# 添加AUC标注（右下角）
auc_df <- data.frame(
  model = names(roc_list),
  auc = sapply(roc_list, function(x) as.numeric(auc(x))),
  x = 0.7,  # 固定x位置
  y = 0.15  # 固定y位置（右下角）
)

# 让标注错开一点，避免重叠
auc_df$y_pos <- auc_df$y + seq(0, 0.25, length.out = nrow(auc_df))

p <- p + geom_text(
  data = auc_df,
  aes(x = x, y = y_pos, label = sprintf("%s (AUC=%.3f)", model, auc), color = model),
  hjust = 0, size = 5
)

# 应用颜色和线型
p <- p +
  scale_color_manual(values = model_colors) +
  scale_linetype_manual(values = model_lty)

# 显示图形
print(p)

# 保存图形
ggsave("ROC_Curves_Comparison_NoLegend.png", p, width = 12, height = 8, dpi = 300)

roc_list

save(roc_list, file = "C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/roc_list.RData")
saveRDS(roc_list, file = "C:/Users/25908/file/study/开题-高尿酸血症/xy/建模/roc_list.rds")
