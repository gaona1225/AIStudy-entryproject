#!/usr/bin/env python
# coding: utf-8

# In[4]:


# 下载kagglehub上的数据集，执行并运行下面代码，执行结果处有个下载链接，直接点击下载，数据集会在download文件夹中找打
# 代码来自https://www.kaggle.com/datasets/karakaggle/kaggle-cat-vs-dog-dataset
# 点击Download，黏贴下载代码执行即可
# 注：需要安装kagglehub pip install kagglehub
# import kagglehub

# # Download latest version
# path = kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")

# print("Path to dataset files:", path)


# In[ ]:


# 基于 S8-pet/traing 数据，根据提供的结构，建立了CNN模型，识别图片中的猫/够，计算预测准确率
# 1、识别图中俄猫/狗，计算 S8-pet/test 测试数据预测准确率
# 2、从网站下载猫/狗图片，对其进行预测


# In[1]:


# load the data
from keras.preprocessing.image import ImageDataGenerator
# 图片增强 已下载的数据集已经够多了，无需扩充，此处单纯对图片缩放处理，进行归一化
# binary 二分类
train_datagen = ImageDataGenerator(rescale =1./255 )
train_set = train_datagen.flow_from_directory('S8-pet/training', target_size = (50, 50), batch_size = 32, class_mode = 'binary')


# In[2]:


# set up the CNN model
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten, Dense

model = Sequential()
# input_shape(50, 50, 3)输入图片尺寸为50 * 50，3个channels即RGB，activation激活函数
# 卷积层
model.add(Conv2D(32, (3, 3), input_shape = (50, 50, 3), activation = 'relu'))
# 池化层
model.add(MaxPool2D(pool_size = (2, 2)))
# 卷积层,无需在传入input_shape因为此处是第二次加入卷积层，输入即为上一层的输出结果
model.add(Conv2D(32, (3, 3), activation = 'relu'))
# 池化层
model.add(MaxPool2D(pool_size = (2, 2)))
# flattening layer: 展开，全连路层
model.add(Flatten())
# FC layer
model.add(Dense(units = 128, activation = 'relu'))
# 最后一层输出神经元为1个，激活函数为sigmoid即二分类，cat or dog
model.add(Dense(units = 1, activation = 'sigmoid'))


# In[3]:


# configure the model
# binary_crossentropy二分类熵
# metrics = ['accuracy']可以在训练的过程中直接看到accuracy的变化
model.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
# 查看模型结构
model.summary()


# In[13]:


# train the model
# 因为数据经过ImageDataGenerator进行增强，所以此次使用model.fit_generator进行训练
# model.fit_generator(train_set, epochs = 25)
model.fit(train_set, epochs = 10)


# In[14]:


# evualate the accuracy on the training data
# accuracy_train = model.evaluate_generator(train_set)
accuracy_train = model.evaluate(train_set)
print(accuracy_train)


# In[16]:


# evualate the accuracy on the test data
test_set = train_datagen.flow_from_directory('S8-pet/test', target_size = (50, 50), batch_size = 32, class_mode = 'binary')
# accuracy_test = model.evaluate_generator(test_set)
accuracy_test = model.evaluate(test_set)
print(accuracy_test)


# In[30]:


# load single image from website
# 报错cannot import name 'load_img' from 'keras.preprocessing.image,因为最新的 Keras 和 TensorFlow API 已经移除了 keras.preprocessing.image 里的 load_img，现在应该改为
# from keras.preprocessing.image import load_img, img_to_array
from keras.utils import load_img, img_to_array
import numpy as np
pic = 'S8-pet/7.jpg'
pic = load_img(pic, target_size = (50, 50))
pic = img_to_array(pic)
pic = pic / 255
pic = pic.reshape(1, 50, 50, 3)
# 1是狗，0是猫
print(train_set.class_indices)
# result = model.predict_classes(pic)
result = model.predict(pic)
print('result1:', result)
result = (result > 0.5).astype("int32")
print('result2:', result)


# In[ ]:





# In[ ]:




