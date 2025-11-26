#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 决策树实战task
# 1、基于iris_tree.csv数据，建立决策树模型，评估模型表现
# 2、可视化决策树结构
# 3、修改min_samples_leaf参数，对比模型结果


# In[23]:


# load the data
import pandas as pd
import numpy as py
tree_data = pd.read_csv('S5-iris-tree.csv')
tree_data.head()


# In[24]:


# define x and y
x_flower = tree_data.drop(['Species', 'Label'], axis=1)
y_flower = tree_data.loc[:, 'Label']
# x_flower.head()
# y_flower.head()
print(x_flower.shape, y_flower.shape)


# In[35]:


# establish the decision tree model
from sklearn import tree
dc_tree_model = tree.DecisionTreeClassifier(criterion = 'entropy', min_samples_leaf = 5)
dc_tree_model.fit(x_flower, y_flower)


# In[36]:


# evaluate the model
from sklearn.metrics import accuracy_score
y_flower_predict = dc_tree_model.predict(x_flower)
dc_tree_accuracy = accuracy_score(y_flower, y_flower_predict)
dc_tree_accuracy


# In[40]:


# visualize the tree model
from matplotlib import pyplot as plt
fig_tree = plt.figure(figsize = (10, 10))
tree.plot_tree(dc_tree_model, filled = True, feature_names = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'], class_names = ['setosa', 'versicolor', 'virginica'])


# In[38]:


# update min_samples_leaf对比效果
dc_tree_model_samples1 = tree.DecisionTreeClassifier(criterion = 'entropy', min_samples_leaf = 1)
dc_tree_model_samples1.fit(x_flower, y_flower)


# In[39]:


# visualize min_samples_leaf
fig_tree_samples1 = plt.figure(figsize = (10, 10))
tree.plot_tree(dc_tree_model_samples1, filled = True, feature_names = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'], class_names = ['setosa', 'versicolor', 'virginica'])


# In[ ]:




