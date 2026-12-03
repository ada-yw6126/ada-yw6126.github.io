---
tag:
 - PyTorch

describe: 'according to the Tudui:https://www.bilibili.com/video/BV1hE411t7RN/?spm_id_from=333.337.search-card.all.click'

sticky: 1
top: 1
---

# PyTorch for DeepLearning

**We can use `Command` + click function to see usage.**


## 1 Download dataset from ourself
**1.1 parameter description**

| parameter | meaning | examples |
|------|------|------|
| `root_dir` | root_direction | `.../train` |
| `label_dir` | label_direction | `'ants'` |

**1.2 usage description**
- The function can structure the train dataset
- The suitable form of dataset is that a file contain all the
samples and the name of file is the label of samples.
- **If we use our Dataset instead of torchvision's dataset, we should write a MyData Function.**

**1.3 Implementation**

::: tip Core idea
One class, three methods. DataLoader only relies on `__len__` and `__getitem__`; once both are implemented, it can batch and shuffle the data automatically.
:::

```
MyData(Dataset)
├── __init__     Called on creation: store raw data and transform
├── __len__      Called by len(data): return the number of samples
└── __getitem__  Called by data[i]: get sample i → to tensor → apply transform → return
```

#### Template

```python
from torch.utils.data import Dataset

class MyData(Dataset):
  def __init__(self, raw_data, transform=None):
    self.data = raw_data              # ① Store raw data
    self.transform = transform        #    Store transform (optional)

  def __len__(self):
    return len(self.data)             # ② Return number of samples

  def __getitem__(self, i):
    sample = self.data[int(i)]        # ③ Get sample i
    x = torch.as_tensor(sample['input_col'], dtype=torch.float32)   # To tensor
    y = torch.as_tensor(sample['target_col'], dtype=torch.float32)
    if self.transform is not None:    # ④ Apply transform if given
      x = self.transform(x)
      y = self.transform(y)
    return x, y                       # ⑤ Return (input, target)
```
#### Example
```python
from torch.utils.data import Dataset, dataloader
import os

Class MyData(Dataset):
    def __init__(self,root_dir,label_dir):
        self.root_dir=root_dir
        self.label_dir=label_dir

        #splice the direction
        
        self.path=os.path.join(self.root_dir,self.label_dir)
        self.img_path=os.listdir(self.path)
    
    def __getitem__(self,index):
        img_name=self.img_path[index]
        img_item_path=os.path=os.path.join(self.root_dir,self.label_dir,img_name)
        img=Image.open(img_item_path)
        label=self.label_dir
        return img,label
        
    def __len__(self):
        return len(self.img_path)

root_dir='.../train'
ants_dir='ants'
bees_dir='bees'
ants_dataset=Mydata(root_dir,ants_dir)
bees_dataset=Mydata(root_dir,bees_dir)

train_dataset=ants_dataset+bees_dataset
```

## 2 TensorBoard

**2.1 parameter description**

| parameter | meaning | examples |
|------|------|------|
| `writer = SummaryWriter('log')` | save the plots in file named 'log' | - |
| `label_dir` | label_direction | `'ants'` |


**2.2 usage description**

The function can help us record the process of training the models.
We can use it to create loss-plot

**2.3 Implementation**

**Description:** A simple example showing how to plot a scalar curve with TensorBoard.

```python
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('log')
for i in range(100):
    # (title, y-axis, x-axis)
    writer.add_scalar('y=x',2*i,i)
writer.close()
```

```bash
tensorboard --logdir=log --port=4080
```

**We can also add images in the TensorBoard**

*parameter description*

| parameter | meaning |
|-----------|------ |
| `img=Image.open(img_path)` | the Pycharm opens the image|
| `img_array` | use numpy save images |
| `writer.add_image` | dataformats='HWC' due to the different between numpy and tensorboard |

```python
import numpy as np
from PIL import Image
img_path='.../0013035.jpg'
img=Image.open(img_path)
img_array=np.array(img)
writer.add_image('test',img_array,1,dataformats='HWC')
```

## 3 Transforms

**3.1 parameter description**

| parameter | meaning |
|------|------|
| `transforms.ToTensor()` | save the plots in file named 'log' |
| `transforms.Normalize([0.5, 0.5, 0.5],[0.5, 0.5, 0.5])` | normalize images |
| `transforms.Resize((512,258))` | resize images |
| `transforms.Compose([train_resize_2,tensor_train])` | compose functions |
| `train_random=transforms.RandomCrop((512,512))` | randomly tailor |

**3.2 usage description**

- The function helps us process images to `tensor` type 
and also normalizes and standards them.
- In order to train deeplearning models, we should transfer the type of images to tensor!

**3.3 Implementation**

```python
img_path= '.../0013035.jpg'
img=Image.open(img_path)
writer=SummaryWriter('log')

# ToTensor
tensor_train=transforms.ToTensor()
img=tensor_train(img)

# Normalization
img_norm = transforms.Normalize([0.5, 0.5, 0.5],[0.5, 0.5, 0.5])
img=img_norm(img)

# Resize
img_resize = transforms.Resize((512,258))
img=train_resize(img)

# Compose functions called before: resize->totensor
train_resize_2=transforms.Resize(512)
tensor_train=transforms.ToTensor()
train_compose=transforms.Compose([train_resize_2,tensor_train])

# RandomCrop
train_random=transforms.RandomCrop((512,512))
img=train_random(img)

writer.add_image('tensor_type_img',img)
writer.close()
```

## 4 Torchvision and DataLoarder

**4.1 parameter description**

| parameter | meaning |
|------|------|
| `torchvision.datasets.CIFAR10()` | `train=False` dataset is test|
| `transform=dataset_transform` | process images personnaly|
| `DataLoader()` `batch_size=64` | Everytime choose 64 sampels each steps|
| `epoch` | At the end of a epoch, all data has just passed once|


**4.2 usage description**

- `Torchvison` contains different types of dataset which can be downloaded. We can see more detailed information using `command`
- `DataLoader` provide samples each steps and what's the number of steps is decided by total number of sample $/$ number of sampls each steps

**4.3 Implementation**

```python
import torchvision

from torch.utils.data import DataLoader

dataset_transform = transforms.Compose([torchvision.transforms.ToTensor()])

train_data = torchvision.datasets.CIFAR10('./data_torchvision',train=True,download=True,transform=dataset_transform)
test_data= torchvision.datasets.CIFAR10('./data_torchvision',train=False,download=True,transform=dataset_transform)

test_loader = DataLoader(dataset=test_data,batch_size=64,shuffle=True,num_workers=0,drop_last=False)

# writer = SummaryWriter('p')
# for i in range(10):
#     img,target = test_data[i]
#     writer.add_image('test_data',img,i)
# writer.close()

step=0
for epoch in range(2):
    for data in test_loader:
        # for DataLoader, it can give 64 images each steps.
        imgs,target=data
        writer.add_image('epoch:{}'.format(epoch),imgs,step)
        step+=1
writer.close()

```

## 5 Neural Network

**5.1 parameter description**

*Convolution parameter*

| Parameter | Meaning |
|---|---|
| `in_channels=3` | Number of channels of the input image. An RGB image has 3 channels (R, G, B) |
| `out_channels=3` | Number of channels of the output, i.e. the number of convolution kernels. Each kernel produces one output channel (feature map) |
| `kernel_size=3` | Size of each kernel: 3 means a 3×3 window |
| `stride=1` | How many pixels the kernel moves each step |
| `padding=0` | Number of zero-pixels added around the input border. 0 means no padding |

*MaxPool parameter*

| Parameter | Meaning |
|---|---|
| `kernel_size=3` | Size of the pooling window: 3 means a 3×3 window, which takes the maximum value inside it |
| `stride` | How many pixels the window moves each step. **Defaults to `kernel_size`**, so windows don't overlap |
| `padding=0` | Number of pixels padded around the border |
| `ceil_mode=False` | `False`: drop the incomplete window (floor). `True`: keep it and take the max of what's inside (ceil) |

*Linear parameter*

| Parameter | Meaning |
|---|---|
| `in_features` | Size of each input sample, i.e. length of the last dimension of the input |
| `out_features` | Size of each output sample |
| `bias=True` | Whether to add a learnable bias. `False`: no bias term |

**5.2 usage description**

structure a easy neural network
  - Convolution, MaxPool
  - Activation
    - ReLU
      $$
      \text{ReLU}(x) = \max(0, x)
      $$
      ![ReLU](./assets/relu.png)
    - Sigmoid
      $$
      \text{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
      $$
      ![Sigmoid](./assets/sigmoid.png)
  - Linear

**5.3 Implementation**

```python
from torch import nn
import torch

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.conv1=nn.Conv2d(in_channels=3,out_channels=3,kernel_size=3,stride=1,padding=0)
        self.maxpool=nn.MaxPool2d(kernel_size=3,ceil_mode=True)
        
        self.relu=nn.ReLU()
        self.sigmoid=nn.Sigmoid()
        
        self.linear1=nn.Linear(in_features=1024,out_features=64,bias=True)
    def forward(self,x):
        x=self.conv1(x)
        return x

model=MyModel()
writer=SummaryWriter('log')
step=0
for data in dataloader:
    imgs,targets=data
    output=model(imgs)
    writer.add_images('input',imgs,step)
    writer.add_images('output',output,step)
    step+=1
```

## 6 Sequential for Neural Network

**6.1 description**

`Sequential` function can help us structure models more conveniently.

**6.2 Implementation**

```python
from torch import nn

class Mymodel(nn.model):
    def __init__(self):
        super().__init__()
        # self.conv1=nn.Conv2d(3,32,5,1,2)
        # self.maxpool1=nn.MaxPool2d(2)
        # self.conv2=nn.Conv2d(32,32,5,1,2)
        # self.maxpool2=nn.MaxPool2d(2)
        
        self.model=nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10)
        )
    def forward(self,x):
        # x=self.conv1(x)
        # x=self.maxpool1(x)
        x=self.model(x)
        return x
```

## 7 Loss function and BackForward

**L1Loss**

**Description:** Mean absolute error between output and target.

$$
\text{L1Loss} = \frac{1}{n}\sum_{i=1}^{n} |x_i - y_i|
$$

**MSELoss**

**Description:** Mean squared error. Squaring punishes large errors more heavily than L1Loss.

$$
\text{MSELoss} = \frac{1}{n}\sum_{i=1}^{n} (x_i - y_i)^2
$$

**CrossEntropyLoss**

**Description:** The standard loss for **classification**. 

$$
L=-\sum_{j=1}^{M}y_j\log(p_j)
$$
- $y_j$：label of sample
- $p_j$：the probability of sample

**7.1 Implementation**

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.model1=nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10)
        )
    def forward(self,x):
        x=self.model1(x)
        return x

loss=nn.CrossEntropyLoss()

model=MyModel()
for data in dataloader:
    imgs,targets=data
    outputs=model(imgs)
    result_loss=loss(outputs,targets)
    result_loss.backward() 
```

## 8 Optimiser

::: tip The whole process of training a model
1. **Forward:** compute the output — `outputs = model(imgs)`
2. **Loss:** compare the output with the target — `loss = loss_fn(outputs, targets)`
3. **Zero gradients:** clear the gradients from the last step — `optimizer.zero_grad()`
4. **Backward:** compute the gradient and error of every parameter — `loss.backward()`
5. **Update:** update the parameters with the gradients — `optimizer.step()`
:::


```python
class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1=nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10)
        )
    def forward(self,x):
        x=self.model1(x)
        return x

loss=nn.CrossEntropyLoss()
tudui=Tudui()
optimizer=torch.optim.SGD(tudui.parameters(),lr=0.01) 
for epoc in range(20):
    running_loss=0
    for data in dataloader:
        imgs,targets=data
        outputs=tudui(imgs)
        result_loss=loss(outputs,targets)
        optimizer.zero_grad()
        result_loss.backward() 
        optimizer.step() 
        running_loss=running_loss+result_loss
    print(running_loss)
```

## 9 Complete Framework

### 9.1 Loading Model

*We can use other people's models and add some method in it*
```python
import torchvision

vgg_true=torchvision.models.vgg16(pretrained=True)
vgg_true.classifier.add_module('add_linear',nn.Linear(1000,10))
print(vgg_true)
```

*Save and load models*

**Method1**
```python
import torch
import torchvision
vgg16=torchvision.models.vgg16(pretrained=True)

torch.save(vgg16,'./vgg16.pth')

model = torch.load('/Users/wuyujia/Documents/吴昱稼的学习之路/大模型算法工程师实习/Study material/1 Second Teacher Better!/Lesson 2/Part1/vgg16.pth', weights_only=False)
print(model)
```
**Method2**
```python
torch.save(vgg16.state_dict(), './vgg16_state_dict.pth')

vgg16 = torchvision.models.vgg16(weights=None)  # 1. create model
state_dict = torch.load('./vgg16_state_dict.pth') # 2. read dictionary
vgg16.load_state_dict(state_dict)  # 3. put parameter into model
```

### 9.2 The complete framework
```python
#搭建神经网络
import torch
from torch import nn


class Tudui(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1=nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10)
        )
    def forward(self,x):
        x=self.model1(x)
        return x

#验证模型的正确性
if __name__=="__main__":
    tudui=Tudui()
    input=torch.randn(64,3,32,32)
    output=tudui(input)
    print(output.shape)

```

```python
# 准备数据集
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from model import Tudui
from torch.utils.tensorboard import SummaryWriter

train_data=torchvision.datasets.CIFAR10('./data_torchvision',train=True,download=True,transform=torchvision.transforms.ToTensor())
test_data=torchvision.datasets.CIFAR10('./data_torchvision',train=False,download=True,transform=torchvision.transforms.ToTensor())

# length长度
train_data_size=len(train_data)
test_data_size=len(test_data)
print('训练长度:{}'.format(train_data_size))
print('测试长度:{}'.format(test_data_size))

#利用Dataloader加载数据集
train_dataloader=DataLoader(train_data,batch_size=64,shuffle=True,num_workers=2)   
test_dataloader=DataLoader(test_data,batch_size=64,num_workers=2)

#搭建神经网络
tudui=Tudui()
if torch.cuda.is_available():
    tudui=tudui.cuda()
#创建损失函数
loss_function=nn.CrossEntropyLoss()
if torch.cuda.is_available():
    loss_function=loss_function.cuda()
#优化器
lr=0.01
# 1e-2=1*10*(-2)
optimizer=torch.optim.SGD(tudui.parameters(),lr=lr)

#设置训练网络的参数
#记录训练次数
total_train_step=0
#记录测试次数
total_test_step=0
#训练的轮数
epoch=10

#添加tensorboard
writer=SummaryWriter('./logs_train')

for i in range(epoch):
    print('-----------轮数：{}----------'.format(i+1))

    tudui.trian()
    for data in train_dataloader:
        imgs,targets=data
        if torch.cuda.is_available():
            imgs=imgs.cuda()
        targets=targets.cuda()
        outputs=tudui(imgs)
        loss=loss_function(outputs,targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_step=total_train_step+1
        # if total_train_step%100==0:
        #     print('训练次数：{},Loss:{}'.format(total_train_step,loss.item()))
        #     writer.add_scalar('train_loss',loss.item(),total_train_step)

    #测试步骤开始
    tudui.eval()
    total_test_loss=0
    total_accuracy=0
    with torch.no_grad():
        for data in test_dataloader:
            imgs, targets = data
            if torch.cuda.is_available():
                imgs=imgs.cuda()
            targets=targets.cuda()
            outputs=tudui(imgs)
            loss=loss_function(outputs,targets)
            total_test_loss=total_test_loss+loss.item()
            accuracy=(outputs.argmax(1) == targets).sum()
            total_accuracy=total_accuracy+accuracy
    print('整体测试集的loss:{}'.format(total_test_loss))
    print('整体正确率:{}'.format(total_accuracy/test_data_size))
    writer.add_scalar('test_loss',total_test_loss,total_test_step)
    writer.add_scalar('test_accuracy',total_accuracy/test_data_size,total_test_step)
    total_test_step+=1

    torch.save(tudui, './tudui{}.pth'.format(i+1))
    print('模型已保存')
writer.close()
```

## 10 Complement

### 10.1 The usage of Matplotlib

::: tip Plotting workflow
Prepare data → Split the figure into a grid of subplots → Plot in each subplot → Add titles and labels
:::

#### 10.1.1 Template

```python
import numpy as np
import matplotlib.pyplot as plt

# ① Prepare DataSet
dataset = ...
group_col = dataset.select_columns(["columns_name"]).to_pandas()["columns_name"].to_numpy()
rng = np.random.default_rng(42)  # random seed

for group in ["column1", "column2", "column3"]:
    idx = np.where(group_col == group)[0]
    chosen = rng.choice(idx, size=N, replace=False)

    # ② Split paper into grids
    fig, axes = plt.subplots(rows, N, figsize=(width, height))

    # ③ Plot in each grids, We often use 'for' to plot
    for j, i in enumerate(chosen):
        sample = dataset[int(i)]
        img_a = np.array(sample["ColumnA"]).squeeze()  # (1, H, W) -> (H, W)
        img_b = np.array(sample["ColumnB"]).squeeze()

        axes[0, j].imshow(img_a, cmap="gray")
        axes[0, j].set_title(f"A #{j+1}", fontsize=8)

        axes[1, j].imshow(img_b, cmap="gray")
        axes[1, j].set_title(f"B #{j+1}", fontsize=8)

        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([])
            ax.set_yticks([])

    # ④ Set titles or labels
    axes[0, 0].set_ylabel("...")
    axes[1, 0].set_ylabel("...")
    fig.suptitle(f"{group} 's title'")

    # ⑤ show plot
    plt.tight_layout()
    plt.show()
```

| Function | Purpose |
|---|---|
| `plt.subplots(rows, cols, figsize=(w, h))` | Create a figure and a grid of subplots |
| `axes[i, j]` | Select a subplot (single row/column: `axes[j]`) |
| `ax.imshow(img, cmap="gray")` | Show a 2D array as an image |
| `ax.set_title()` | Subplot title |
| `ax.set_xlabel()` / `ax.set_ylabel()` | Axis labels |
| `ax.set_xticks([])` / `ax.set_yticks([])` | Hide ticks |
| `fig.suptitle()` | Figure title |
| `plt.tight_layout()` | Auto-adjust spacing |
| `plt.show()` | Display the figure |

#### 10.1.3 `rng.choice()` parameters

```python
chosen = rng.choice(idx, size=N, replace=False)
```

| Parameter | Meaning |
|---|---|
| `idx` | Pool of row indices to sample from |
| `size=N` | Number of samples (one per column) |
| `replace=False` | No repeated indices |

#### 10.1.4 `ax.hist()` parameters

```python
ax.hist(x, bins=100, range=(0, hi), density=True, alpha=0.5, label="Train")
```

| Parameter | Meaning | Example |
|---|---|---|
| `x` | Data to count; must be 1D (flatten with `.ravel()`) | `ax.hist(train_t1_nz)` |
| `bins` | Number of bins, or bin edges | `bins=100`, `bins=[0, 0.25, 0.5, 1.0]` |
| `range` | Only count values in `(min, max)` | `range=(0, np.percentile(x, 99.5))` |
| `density` | `False`: counts; `True`: density (total area = 1) | `density=True` |
| `log` | Log-scale y-axis | `log=True` |
| `alpha` | Opacity (0–1) | `alpha=0.5` |
| `color` | Bar colour | `color="steelblue"` |
| `edgecolor` | Bar edge colour | `edgecolor="black"` |
| `histtype` | `"bar"`: filled (default); `"step"`: outline only | `histtype="step"` |
| `label` | Legend name; needs `ax.legend()` | `label="Train"` |


