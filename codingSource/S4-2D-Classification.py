#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 1、Kmeans算法实现2D数据自动聚类，预测V1=80，V2=60数据类别
# 2、计算预测准确率，完成结果矫正
# 3、采用KNN、Meanshift算法，重复步骤1-2


# In[1]:


# load the data 
import pandas as pd
import numpy as np
data = pd.read_csv('S4-2D.csv')
data.head()


# In[38]:


# define x and y
x = data.drop(['label'], axis=1)
y = data.loc[:, 'label']
# print(x, y)
print(x.shape, y.shape)


# In[39]:


# 计算label的种类
# pd.value_counts(y) 已经废弃使用pd.Series(y).value_counts()替代
pd.Series(y).value_counts()


# In[40]:


# visualize the data
from matplotlib import pyplot as plt
fig1 = plt.figure()
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('un-label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
plt.show()


# In[41]:


# setup the model
from sklearn.cluster import KMeans
KM = KMeans(n_clusters=3, random_state=0)
KM.fit(x)


# In[42]:


# 找中心点
centers = KM.cluster_centers_
centers


# In[43]:


fig_center = plt.figure()
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])
plt.show()


# In[44]:


# 预测V1=80，V2=60数据类别
y_predict_test = KM.predict([[80, 60]]) 
y_predict_test


# In[47]:


# predict based on training data
y_predict = KM.predict(x)
print(pd.Series(y_predict).value_counts(), pd.Series(y).value_counts())


# In[48]:


# 计算准确率
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y, y_predict)
accuracy


# In[50]:


# visualize compare the data
figPredict = plt.subplot(121)
label0 = plt.scatter(x.loc[:, 'V1'][y_predict==0], x.loc[:, 'V2'][y_predict==0])
label1 = plt.scatter(x.loc[:, 'V1'][y_predict==1], x.loc[:, 'V2'][y_predict==1])
label2 = plt.scatter(x.loc[:, 'V1'][y_predict==2], x.loc[:, 'V2'][y_predict==2])
plt.title('predict label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])

figOrigin = plt.subplot(122)
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('origin label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])
plt.show()


# In[53]:


# establish a KNN model
from sklearn.neighbors import KNeighborsClassifier
KNN_model = KNeighborsClassifier(n_neighbors = 3)
KNN_model.fit(x, y)


# In[54]:


# 预测V1=80，V2=60数据类别
y_knn_predict_test = KNN_model.predict([[80, 60]])
print(y_knn_predict_test)


# In[59]:


# accuracy
y_knn_predict = KNN_model.predict(x)
# y_knn_predict
accuracy_knn = accuracy_score(y, y_knn_predict)
# accuracy_knn


# In[60]:


# visualize compare the data
figKnn = plt.subplot(121)
label0 = plt.scatter(x.loc[:, 'V1'][y_knn_predict==0], x.loc[:, 'V2'][y_knn_predict==0])
label1 = plt.scatter(x.loc[:, 'V1'][y_knn_predict==1], x.loc[:, 'V2'][y_knn_predict==1])
label2 = plt.scatter(x.loc[:, 'V1'][y_knn_predict==2], x.loc[:, 'V2'][y_knn_predict==2])
plt.title('knn predict label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])

figOrigin = plt.subplot(122)
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('origin label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])
plt.show()


# In[69]:


# 根据现有数据估算区域半径（带宽）
from sklearn.cluster import MeanShift, estimate_bandwidth
# obtain the bandwidth
bw = estimate_bandwidth(x, n_samples=10)
print(bw)


# In[71]:


# establish a Meanshift model
MS_model = MeanShift(bandwidth=bw)
MS_model.fit(x)


# In[74]:


y_ms_predict = MS_model.predict(x)
print(pd.Series(y_ms_predict).value_counts(), pd.Series(y).value_counts())


# In[80]:


# visualize compare the data
figMS = plt.subplot(121)
label0 = plt.scatter(x.loc[:, 'V1'][y_ms_predict==0], x.loc[:, 'V2'][y_ms_predict==0])
label1 = plt.scatter(x.loc[:, 'V1'][y_ms_predict==1], x.loc[:, 'V2'][y_ms_predict==1])
label2 = plt.scatter(x.loc[:, 'V1'][y_ms_predict==2], x.loc[:, 'V2'][y_ms_predict==2])
plt.title('Meanshift predict label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])

figOrigin = plt.subplot(122)
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('origin label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])
plt.show()


# In[96]:


# 对比发现数据类别对应需要进行矫正.预期蓝色即label0应该是在左下角位置即绿色label2所在区域。。。
y_ms_corrected = []
for i in y_ms_predict:
    if i == 0:
        y_ms_corrected.append(1)
    elif i == 1:
        y_ms_corrected.append(2)
    else:
        y_ms_corrected.append(0)


# In[97]:


# convert the results to numpy array
y_ms_corrected = np.array(y_ms_corrected)
print(type(y_ms_corrected))


# In[98]:


# visualize compare the data
figMSCorrected = plt.subplot(121)
label0 = plt.scatter(x.loc[:, 'V1'][y_ms_corrected==0], x.loc[:, 'V2'][y_ms_corrected==0])
label1 = plt.scatter(x.loc[:, 'V1'][y_ms_corrected==1], x.loc[:, 'V2'][y_ms_corrected==1])
label2 = plt.scatter(x.loc[:, 'V1'][y_ms_corrected==2], x.loc[:, 'V2'][y_ms_corrected==2])
plt.title('Meanshift predict label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])

figOrigin = plt.subplot(122)
label0 = plt.scatter(x.loc[:, 'V1'][y==0], x.loc[:, 'V2'][y==0])
label1 = plt.scatter(x.loc[:, 'V1'][y==1], x.loc[:, 'V2'][y==1])
label2 = plt.scatter(x.loc[:, 'V1'][y==2], x.loc[:, 'V2'][y==2])
plt.title('origin label data')
plt.xlabel('v1')
plt.ylabel('v2')
plt.legend((label0, label1, label2), ('label0', 'label1', 'label2'))
# 显示中心点并且观察中心点是否合理
plt.scatter(centers[:, 0], centers[:, 1])
plt.show()


# In[ ]:





# In[ ]:




