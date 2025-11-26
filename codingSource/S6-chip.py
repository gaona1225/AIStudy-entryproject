#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 芯片好坏质检分类实战task
# 1、基于 S6-chip-raw.csv 数据，根据高斯分布概率密度函数，寻找异常点并剔除:剔除方法上excel删除标记为X的点，此c处s是x1=3.8,x2=8.8,y=0(bad)
# 2、基于 S6-chip-processed.csv 数据（S6-chip-raw.csv手动删除异常点得到的数据），进行PCA处理，确定重要数据维度及成分
# 3、完成数据分离，数据分离参数：random_state = 4, test_size = 0.4
# 4、建立KNN模型完成分类，n_neighbors取10，计算准确率，可视化分类边界
# 5、计算测试数据集对应的混淆矩阵，计算准确率、召回率、特异度、精确率、F1分数
# 6、尝试不同的n_neighbors（1-20），计算其在训练数据集、测试数据集熵的准确率并作图


# In[11]:


# load the data
import pandas as pd
import numpy as np
data = pd.read_csv('S6-class-raw.csv')
data.head()


# In[12]:


# define x and y
x = data.drop(['y'], axis = 1)
y = data.loc[:, 'y']
# x.shape


# In[14]:


# visualize the data
from matplotlib import pyplot as plt
fig1 = plt.figure(figsize = (5, 5))
bad = plt.scatter(x.loc[:, 'x1'][y == 0], x.loc[:, 'x2'][y == 0])
good = plt.scatter(x.loc[:, 'x1'][y == 1], x.loc[:, 'x2'][y == 1])
plt.legend((good, bad), ('good', 'bad'))
plt.title('raw data')
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()


# In[23]:


# anomay detection 方差
from sklearn.covariance import EllipticEnvelope
ad_model = EllipticEnvelope(contamination = 0.02)
ad_model.fit(x[y == 0])
y_predict_bad = ad_model.predict(x[y == 0])
print(y_predict_bad)


# In[24]:


fig2 = plt.figure(figsize = (5, 5))
bad = plt.scatter(x.loc[:, 'x1'][y == 0], x.loc[:, 'x2'][y == 0])
good = plt.scatter(x.loc[:, 'x1'][y == 1], x.loc[:, 'x2'][y == 1])
plt.scatter(x.loc[:, 'x1'][y == 0][y_predict_bad == -1], x.loc[:, 'x1'][y == 0][y_predict_bad == -1], marker = 'x', s = 150)
plt.legend((good, bad), ('good', 'bad'))
plt.title('raw data')
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()


# In[25]:


# load the data S6-class-processed.csv
data = pd.read_csv('S6-class-processed.csv')
data.head()
# define x and y
x = data.drop(['y'], axis = 1)
y = data.loc[:, 'y']


# In[31]:


# pca
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
x_norm = StandardScaler().fit_transform(x)
pca = PCA(n_components = 2)
x_reduced = pca.fit_transform(x_norm)
var_ratio = pca.explained_variance_ratio_
print(var_ratio)
fig4 = plt.figure(figsize = (5, 5))
plt.bar([1,2], var_ratio)
# 根据var_ratio图显示得知两个成分占比差不多，且都比较高，可知无需降维
plt.show()


# In[32]:


# train and test split 数据分离，数据分离参数：random_state = 4, test_size = 0.4
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state = 4, test_size = 0.4)
print(x_train.shape, x_test.shape, x.shape)


# In[33]:


# establish the knn model 建立KNN模型完成分类，n_neighbors取10，计算准确率，可视化分类边界
from sklearn.neighbors import KNeighborsClassifier
knn_10 = KNeighborsClassifier(n_neighbors = 10)
knn_10.fit(x_train, y_train)
y_train_predict = knn_10.predict(x_train)
y_test_predict = knn_10.predict(x_test)

# calculate the accuracy
from sklearn.metrics import accuracy_score
train_accuracy = accuracy_score(y_train, y_train_predict)
test_accuracy = accuracy_score(y_test, y_test_predict)
print(train_accuracy, test_accuracy)


# In[37]:


# visualize the knn result and boundary
xx, yy = np.meshgrid(np.arange(0, 10, 0.05), np.arange(0, 10, 0.05))
print(yy.shape)


# In[38]:


x_range = np.c_[xx.ravel(), yy.ravel()]
print(x_range.shape)


# In[39]:


y_range_predict = knn_10.predict(x_range)


# In[40]:


fig4 = plt.figure(figsize = (5, 5))
knn_bad = plt.scatter(x_range[:, 0][y_range_predict == 0], x_range[:, 1][y_range_predict == 0])
knn_good = plt.scatter(x_range[:, 0][y_range_predict == 1], x_range[:, 1][y_range_predict == 1])

bad = plt.scatter(x.loc[:, 'x1'][y == 0], x.loc[:, 'x2'][y == 0])
good = plt.scatter(x.loc[:, 'x1'][y == 1], x.loc[:, 'x2'][y == 1])

plt.legend((good, bad, knn_good, knn_bad), ('good', 'bad', 'knn_good', 'knn_bad'))
plt.title('prediction result')
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()


# In[41]:


# 计算测试数据集对应的混淆矩阵，计算准确率、召回率、特异度、精确率、F1分数
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_test_predict)
print(cm)


# In[42]:


TP = cm[1, 1]
TN = cm[0, 0]
FP = cm[0, 1]
FN = cm[1, 0]
print(TP, TN, FP, FN)


# In[43]:


# 准确率：整体样本中，预测正确样本数的比例
# Accuracy = (TP + TN)/(TP + TN + FP + FN)
accuracy = (TP + TN)/(TP + TN + FP + FN)
print(accuracy)


# In[44]:


# 灵敏度（召回率）：正样本中，预测正确的比例
# Sensitivity = Recall = TP/(TP + FN)
recall = TP/(TP + FN)
print(recall)


# In[45]:


# 特异度：负样本中，预测正确的比例
# Specificity = TN/(TN + FP)
specificity = TN/(TN + FP)
print(specificity)


# In[46]:


# 精确率：预测结果为正的样本中，预测正确的比例
# Precision = TP/(TP + FP)
precision = TP/(TP + FP)
print(precision)


# In[47]:


# F1分数：综合Precision和Recall的一个判断指标
# F1 Score = 2 * Precision * Recall / (Precision + Recall)
f1 = 2 * precision * recall / (precision + recall)
print(f1)


# In[55]:


# try different k and calculate accuracy for each
n = [i for i in range(1, 18)]
accuracy_train = []
accuracy_test = []
for i in n:
    knn = KNeighborsClassifier(n_neighbors = i)
    knn.fit(x_train, y_train)
    y_train_predict = knn.predict(x_train)
    y_test_predict = knn.predict(x_test)
    accuracy_train_i = accuracy_score(y_train, y_train_predict)
    accuracy_test_i = accuracy_score(y_test, y_test_predict)
    accuracy_train.append(accuracy_train_i)
    accuracy_test.append(accuracy_test_i)
print(accuracy_train, accuracy_test)


# In[57]:


fig5 = plt.figure(figsize = (12, 5))
plt.subplot(121)
plt.plot(n, accuracy_train, marker = 'o')
plt.title('training accuracy vs n_neighbors')
plt.xlabel('n_neighbors')
plt.ylabel('accuracy')
plt.subplot(122)
plt.plot(n, accuracy_test, marker = 'o')
plt.title('testing accuracy vs n_neighbors')
plt.xlabel('n_neighbors')
plt.ylabel('accuracy')
plt.show()


# In[ ]:




