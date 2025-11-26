#!/usr/bin/env python
# coding: utf-8

# In[1]:


# PCA实战task
# 1、基于 S5-iris-pca.csv 数据，建立KNN模型实现数据分类(n_neighbors = 3)
# 2、对数据进行标准化处理，选取一个维度可视化处理后的效果
# 3、进行与原数据等维度PCA，查看各主成分的方差比例
# 4、保留合适的主成分，可视化降维后的数据
# 5、基于降维后数据建立KNN模型，与原数据表现进行对比


# In[39]:


# load the data
import pandas as pd
import numpy as np
pca_data = pd.read_csv('S5-iris-pca.csv')
pca_data.head()


# In[40]:


# define x and y
x_flower = pca_data.drop(['Species', 'Label'], axis = 1)
y_flower = pca_data.loc[:, 'Label']
# y_flower.head()


# In[41]:


# establish the KNN model and make a prediction
from sklearn.neighbors import KNeighborsClassifier
knn_model = KNeighborsClassifier(n_neighbors = 3)
knn_model.fit(x_flower, y_flower)
y_flower_predict = knn_model.predict(x_flower)
# y_flower_predict


# In[42]:


# calculate the accuracy
from sklearn.metrics import accuracy_score
y_flower_accuracy = accuracy_score(y_flower, y_flower_predict)
y_flower_accuracy


# In[43]:


# 数据预处理 data preprocessing
from sklearn.preprocessing import StandardScaler
x_flower_norm = StandardScaler().fit_transform(x_flower)
# x_flower_norm


# In[44]:


# 数据标准化
x_flower_mean_1 = x_flower.loc[:, 'SepalLengthCm'].mean()
x_flower_norm_mean_1 = x_flower_norm[:, 0].mean()
x_flower_sigma_1 = x_flower.loc[:, 'SepalLengthCm'].std()
x_flower_norm_sigma_1 = x_flower_norm[:, 0].std()
print(x_flower_mean_1, x_flower_norm_mean_1, x_flower_sigma_1, x_flower_norm_sigma_1)


# In[45]:


# visualize and compare the data
from matplotlib import pyplot as plt
fig_knn = plt.figure(figsize = (20, 5))
# 使用 SepalLengthCm 进行测试
plt.subplot(121)
plt.hist(x_flower.loc[:, 'SepalLengthCm'], bins = 100)
# 所有输入数据（4D，4维）
plt.subplot(122)
plt.hist(x_flower_norm[:, 0], bins = 100)
plt.show()


# In[46]:


print(x_flower.shape)


# In[47]:


# pca analysis
from sklearn.decomposition import PCA
# 一般首次降维，维度设置为和原来维度一致
pca_model = PCA(n_components = 4)
x_flower_pca = pca_model.fit_transform(x_flower_norm)
# calculate the variance ration of each principle components (计算每个factor的方差比例，分析保留最合理的主成分)
var_pca_ratio = pca_model.explained_variance_ratio_
print(var_pca_ratio)
fit_pca = plt.figure(figsize = (20, 10))
plt.bar([1, 2, 3, 4], var_pca_ratio)
plt.xticks([1, 2, 3, 4], ['PC1', 'PC2', 'PC3', 'PC4'])
plt.ylabel('variance ratio of each PC')
plt.show()


# In[60]:


# 分析可知，前两个成分影响比较大，作为主成分保留，降维其他两项,故降维之后只有2维
pca_model_2d = PCA(n_components = 2)
x_flower_pca_2d = pca_model_2d.fit_transform(x_flower_norm)
# 由原来的4D降维到2D
print(x_flower_pca.shape, x_flower_pca_2d.shape)


# In[56]:


# visualize the PCA result
fig_pca_reduce = plt.figure(figsize = (20, 10))
setosa = plt.scatter(x_flower_pca_2d[:, 0][y_flower == 0], x_flower_pca_2d[:, 1][y_flower == 0])
versicolor = plt.scatter(x_flower_pca_2d[:, 0][y_flower == 1], x_flower_pca_2d[:, 1][y_flower == 1])
virginica = plt.scatter(x_flower_pca_2d[:, 0][y_flower == 2], x_flower_pca_2d[:, 1][y_flower == 2])
plt.legend((setosa, versicolor, virginica), ('setosa', 'versicolor', 'virginica'))
plt.show()


# In[65]:


knn_model_reduce = KNeighborsClassifier(n_neighbors = 3)
knn_model_reduce.fit(x_flower_pca_2d, y_flower)
# x_flower_pca_2d.shape
y_flower_reduce_predict = knn_model_reduce.predict(x_flower_pca_2d)
y_flower_reduce_accuracy = accuracy_score(y_flower, y_flower_reduce_predict)
y_flower_reduce_accuracy

