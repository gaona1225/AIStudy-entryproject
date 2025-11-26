#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# 1、基于exam.csv数据，建立逻辑回归模型，评估模型表现
# 2、预测Exam1=70，Exam2=65时，该同学能否通过Exam3
# 3、建立二阶边界函数，重复任务1、2


# In[163]:


# load the data
import pandas as pd
import numpy as np
exam_data = pd.read_csv('S3-exam.csv')
exam_data.head()


# In[164]:


# visualize the data
from matplotlib import pyplot as plt
fig1 = plt.figure()
plt.scatter(exam_data.loc[:, 'Exam1'], exam_data.loc[:, 'Exam2'])
plt.title('Exam1-Exam2')
plt.xlabel('Exam1')
plt.ylabel('Exam2')
plt.show()


# In[165]:


# add label mask方便在图形上区分
mask = exam_data.loc[:, 'Pass'] == 1
fig2 = plt.figure()
passed = plt.scatter(exam_data.loc[:, 'Exam1'][mask], exam_data.loc[:, 'Exam2'][mask])
failed = plt.scatter(exam_data.loc[:, 'Exam1'][~mask], exam_data.loc[:, 'Exam2'][~mask])
plt.title('Exam1-Exam2')
plt.xlabel('Exam1')
plt.ylabel('Exam2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[166]:


# define x and y
import numpy as py
x = exam_data.drop(['Pass'], axis=1)
x1 = exam_data.loc[:, 'Exam1']
x2 = exam_data.loc[:, 'Exam2']
y = exam_data.loc[:, 'Pass']
print(x.shape, y.shape)


# In[167]:


# establish the model and train it
from sklearn.linear_model import LogisticRegression
LR = LogisticRegression()
LR.fit(x, y)


# In[168]:


# show the predicted result and its accuracy
from sklearn.metrics import accuracy_score
y_predict = LR.predict(x)
print(y_predict)
accuracy = accuracy_score(y, y_predict)
accuracy


# In[169]:


# predict the test 预测Exam1=70，Exam2=65时，该同学能否通过Exam3
y_test = LR.predict([[70, 65]])
print('passed' if y_test==1 else 'failed')


# In[170]:


# 获取决策边界函数的factors,决策边界曲线：theta0 + theta1 * x1 + theta2 * x2 = 0
theta0 = LR.intercept_
theta1, theta2 = LR.coef_[0][0], LR.coef_[0][1]
print(theta0,theta1,theta2)


# In[171]:


# 通过分布图进行模型表现评估,画出决策边界以及所有散点图
x2_new = -(theta0 + theta1 * x1) / theta2
print(x2_new.shape)
fig3 = plt.figure()
passed = plt.scatter(exam_data.loc[:, 'Exam1'][mask], exam_data.loc[:, 'Exam2'][mask])
failed = plt.scatter(exam_data.loc[:, 'Exam1'][~mask], exam_data.loc[:, 'Exam2'][~mask])
plt.plot(x1, x2_new)
plt.title('Exam1-Exam2')
plt.xlabel('Exam1')
plt.ylabel('Exam2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[172]:


# 建立二阶的边界。创建新的数据集 
# 二阶边界函数：theta0 + theta1 * x1 + theta2 * x2 + theta3 * x1的平方 + theta4 * x2的平方 + theta5 * x1 * x2 = 0
# create new data
x1_2 = x1 * x1
# print(x1_2)
x2_2 = x2 * x2
x1_x2 = x1 * x2
x_new = {'x1': x1, 'x2': x2, 'x1_2': x1_2, 'x2_2': x2_2, 'x1_x2': x1_x2}
x_new = pd.DataFrame(x_new)
print(x_new)
# print(x_new.shape)


# In[173]:


# establish new model and train
LR2_model = LogisticRegression()
print(x_new.shape, y.shape)
LR2_model.fit(x_new, y)


# In[174]:


y_predict_new = LR2_model.predict(x_new)
print(y_predict_new)
accuracy_new = accuracy_score(y, y_predict_new)
accuracy_new


# In[177]:


# 对数据进行排序，这样绘图就x就按照顺序挨个点绘制，防止画图来回交叉
x1 = x1.sort_values()
print(x1)


# In[178]:


# 边界函数1 theta0 + theta1 * x1 + theta2 * x2 = 0
# 二阶边界函数2：theta0 + theta1 * x1 + theta2 * x2 + theta3 * x1的平方 + theta
# 求解公式 a * x平方 + b * x + c = 0
# x1 = (-b + 根号(b的平方 - 4 * a * c)) / 2 * a; 
# x2 = (-b - 根号(b的平方 - 4 * a * c)) / 2 * a;

# 化简二阶边界函数2：以x1为参数，x2为未知数，合并得：
# theta4 * x2的平方 + (theta5 * x1 + theta2) * x2 + (theta0 + theta1 * x1 + theta3 * x1的平方) = 0
# 根据二次函数求根公式得到x2
# print(LR2_model.coef_, LR2_model.intercept_)
theta0 = LR2_model.intercept_
theta1, theta2, theta3, theta4, theta5 = LR2_model.coef_[0][0], LR2_model.coef_[0][1], LR2_model.coef_[0][2], LR2_model.coef_[0][3], LR2_model.coef_[0][4]
print(theta0, theta1, theta2, theta3, theta4, theta5)
a = theta4
b = theta5 * x1  + theta2
c =  (theta0 + theta1 * x1 + theta3 * x1 * x1)
x_new_boundary = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
print(x_new_boundary)


# In[179]:


fig4 = plt.figure()
passed = plt.scatter(exam_data.loc[:, 'Exam1'][mask], exam_data.loc[:, 'Exam2'][mask])
failed = plt.scatter(exam_data.loc[:, 'Exam1'][~mask], exam_data.loc[:, 'Exam2'][~mask])
plt.plot(x1, x_new_boundary)
plt.title('Exam1-Exam2')
plt.xlabel('Exam1')
plt.ylabel('Exam2')
plt.legend((passed, failed), ('passed', 'failed'))
plt.show()


# In[ ]:





# In[ ]:




