#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 基于chip.csv数据，建立逻辑回归模型（二阶边界），评估模型表现
# 以函数的方式求解边界曲线
# 描绘出完整的决策边界曲线

# 加载数据并可视化数据 load the data and visualize data
# 生成新数据 generate new data
# 建立新模型并且训练模型 establish new model and train model
# 进行预测以及计算准确率评估模型表现 make prediction and show its accuracy
# 显示决策边界 show boundary
# 定义决策边界函数 define f(x)


# In[120]:


# load the data
import pandas as pd
import numpy as np
chip_data = pd.read_csv('S3-chip.csv')
chip_data.head()


# In[121]:


# visualize data
from matplotlib import pyplot as plt
mask = chip_data.loc[:, 'pass'] == 1
fig2 = plt.figure()
passed = plt.scatter(chip_data.loc[:, 'test1'][mask], chip_data.loc[:, 'test2'][mask])
failed = plt.scatter(chip_data.loc[:, 'test1'][~mask], chip_data.loc[:, 'test2'][~mask])
plt.title('test1-test2')
plt.xlabel('test1')
plt.ylabel('test2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[122]:


# generate new data
x = chip_data.drop(['pass'], axis=1)
x1 = chip_data.loc[:, 'test1']
x2 = chip_data.loc[:, 'test2']
y = chip_data.loc[:, 'pass']
# create new data
x1_2 = x1 * x1
# print(x1_2)
x2_2 = x2 * x2
x1_x2 = x1 * x2
x_new = {'x1': x1, 'x2': x2, 'x1_2': x1_2, 'x2_2': x2_2, 'x1_x2': x1_x2}
x_new = pd.DataFrame(x_new)
# print(x_new)


# In[123]:


# establish new model and train
from sklearn.linear_model import LogisticRegression
LR2_model = LogisticRegression()
print(x_new.shape, y.shape)
LR2_model.fit(x_new, y)


# In[124]:


# show the predicted result and its accuracy
from sklearn.metrics import accuracy_score
y_predict_new = LR2_model.predict(x_new)
print(y_predict_new)
accuracy_new = accuracy_score(y, y_predict_new)
accuracy_new


# In[125]:


# 对数据进行排序，这样绘图就x就按照顺序挨个点绘制，防止画图来回交叉
x1 = x1.sort_values()
# print(x1)
theta0 = LR2_model.intercept_
theta1, theta2, theta3, theta4, theta5 = LR2_model.coef_[0][0], LR2_model.coef_[0][1], LR2_model.coef_[0][2], LR2_model.coef_[0][3], LR2_model.coef_[0][4]
print(theta0, theta1, theta2, theta3, theta4, theta5)
a = theta4
b = theta5 * x1  + theta2
c =  (theta0 + theta1 * x1 + theta3 * x1 * x1)
x_new_boundary = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
print(x_new_boundary)


# In[126]:


fig = plt.figure()
passed = plt.scatter(chip_data.loc[:, 'test1'][mask], chip_data.loc[:, 'test2'][mask])
failed = plt.scatter(chip_data.loc[:, 'test1'][~mask], chip_data.loc[:, 'test2'][~mask])
plt.plot(x1, x_new_boundary)
plt.title('test1-test2')
plt.xlabel('test1')
plt.ylabel('test2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[127]:


# define f(x) 以函数形式求解决策边界
def f(x):
    a = theta4
    b = theta5 * x  + theta2
    c =  (theta0 + theta1 * x + theta3 * x * x)
    x_new_boundary1 = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    x_new_boundary2 = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return x_new_boundary1, x_new_boundary2


# In[128]:


x_new_boundary1 = []
x_new_boundary2 = []
for x in x1:
    x_new_boundary1.append(f(x)[0])
    x_new_boundary2.append(f(x)[1])
# print(x_new_boundary1, x_new_boundary2)


# In[129]:


fig2 = plt.figure()
passed = plt.scatter(chip_data.loc[:, 'test1'][mask], chip_data.loc[:, 'test2'][mask])
failed = plt.scatter(chip_data.loc[:, 'test1'][~mask], chip_data.loc[:, 'test2'][~mask])
plt.plot(x1, x_new_boundary1)
plt.plot(x1, x_new_boundary2)
plt.title('test1-test2')
plt.xlabel('test1')
plt.ylabel('test2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[134]:


# generate new data 随机生成一些密集型数据
x1_range = [-0.9 + x/12000 for x in range(0, 20000)]
x1_range = np.array(x1_range)
x_new_boundary1 = []
x_new_boundary2 = []
for x in x1_range:
    x_new_boundary1.append(f(x)[0])
    x_new_boundary2.append(f(x)[1])


# In[136]:


fig3 = plt.figure()
passed = plt.scatter(chip_data.loc[:, 'test1'][mask], chip_data.loc[:, 'test2'][mask])
failed = plt.scatter(chip_data.loc[:, 'test1'][~mask], chip_data.loc[:, 'test2'][~mask])
plt.plot(x1_range, x_new_boundary1)
plt.plot(x1_range, x_new_boundary2)
plt.title('test1-test2')
plt.xlabel('test1')
plt.ylabel('test2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[ ]:




