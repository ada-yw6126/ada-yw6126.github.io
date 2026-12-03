---
tag:
 - DeepLearning
sticky: 2
top: 2
description: Core deep learning architectures — FFN, CNN, RNN and Transformer — with formulas and PyTorch code.
---

# DeepLearning

## 1. Linear Model

**Description:** Linear Model is basic in Machine Learning, which is vital for us to 
understand DeepLearning

Given an input vector $\mathbf{x} = [x_1, \cdots, x_D]^\top$, the linear combination function is

$$
\begin{aligned}
f(\mathbf{x}; \mathbf{w}) &= w_1 x_1 + w_2 x_2 + \cdots + w_D x_D + b \\
&= \mathbf{w}^\top \mathbf{x} + b
\end{aligned}
$$

For classification, the target of $y$ is discrete, but $f(\mathbf{x}; \mathbf{w})$ is real number. So we should 
introduce **Non-linear Decision Function $g(·)$** .

$$
y=g(f(\mathbf{x}; \mathbf{w}))
$$

For binary classification, $g(\cdot)$ can be the **sign function**, defined as

$$
g(f(\mathbf{x}; \mathbf{w})) = \operatorname{sgn}(f(\mathbf{x}; \mathbf{w})) 
$$

$$
\triangleq
\begin{cases}
+1 & \text{if } f(\mathbf{x}; \mathbf{w}) > 0, \\
0 & \text{if } f(\mathbf{x}; \mathbf{w}) = 0, \\
-1 & \text{if } f(\mathbf{x}; \mathbf{w}) < 0.
\end{cases} 
$$

### 1.1 Logistic Regression

**Problem Description:** In order to solve the problem that Linear regression is not suitable for Classification,
We introduce Non-Linear Function $g(·)$ called Activation Function.
$$
p(y = 1 \mid \mathbf{x}) = g(f(\mathbf{x}; \mathbf{w}))
$$

Stack all labels and predictions into column vectors:

$$
\mathbf{y} = \left[y^{(1)}, \cdots, y^{(N)}\right]^\top
$$

$$
\hat{\mathbf{y}} = \left[\hat{y}^{(1)}, \cdots, \hat{y}^{(N)}\right]^\top = \sigma(\mathbf{X}^\top \mathbf{w}) \in \mathbb{R}^N
$$

For a sample $(\mathbf{x}^{(n)}, y^{(n)})$, the true conditional probabilities are

$$
\begin{aligned}
p_r(y^{(n)} = 1 \mid \mathbf{x}^{(n)}) &= y^{(n)}, \\
p_r(y^{(n)} = 0 \mid \mathbf{x}^{(n)}) &= 1 - y^{(n)}.
\end{aligned}
$$

Using the cross-entropy loss, the risk function is

$$
\begin{aligned}
\mathcal{R}(\mathbf{w}) &= -\frac{1}{N}\sum_{n=1}^{N}\left(p_r(y^{(n)} = 1 \mid \mathbf{x}^{(n)})\log \hat{y}^{(n)} + p_r(y^{(n)} = 0 \mid \mathbf{x}^{(n)})\log\left(1 - \hat{y}^{(n)}\right)\right) \\
&= -\frac{1}{N}\sum_{n=1}^{N}\left(y^{(n)}\log \hat{y}^{(n)} + \left(1 - y^{(n)}\right)\log\left(1 - \hat{y}^{(n)}\right)\right).
\end{aligned} 
$$

Equivalently, it can be written in matrix form:

$$
\mathcal{R}(\mathbf{w}) = -\frac{1}{N}\left(\mathbf{y}^\top \log \hat{\mathbf{y}} + (\mathbf{1} - \mathbf{y})^\top \log(\mathbf{1} - \hat{\mathbf{y}})\right)
$$

**According to the risk function, we can apply gradient descent to train logistic regression:**

initialise $\mathbf{w}_0 \leftarrow 0$, then iteratively update the parameters by

$$
\mathbf{w}_{t+1} \leftarrow \mathbf{w}_t - \alpha \frac{\partial \mathcal{R}(\mathbf{w}_t)}{\partial \mathbf{w}_t}
$$
$$
\mathbf{w}_{t+1} \leftarrow \mathbf{w}_t + \alpha \frac{1}{N}\sum_{n=1}^{N} \mathbf{x}^{(n)}\left(y^{(n)} - \hat{y}^{(n)}_{\mathbf{w}_t}\right) 
$$


### 1.2 Softmax Regression


**Softmax regression**, also known as multinomial or multi-class logistic regression, is the generalisation of logistic regression to multi-class classification.

For a multi-class problem, the class label $y \in \{1, 2, \cdots, C\}$ can take $C$ values. Given a sample $\mathbf{x}$, let

$$
\hat{\mathbf{y}} = \operatorname{softmax}(\mathbf{W}^\top \mathbf{x}),
$$

where $\hat{\mathbf{y}} \in \mathbb{R}^C$ is the vector of predicted conditional probabilities of all classes. The conditional probability that $\mathbf{x}$ belongs to class $c$ is

$$
\begin{aligned}
p(y = c \mid \mathbf{x}) &= [\hat{\mathbf{y}}]_c \\
&= \frac{\exp(\mathbf{w}_c^\top \mathbf{x})}{\sum_{c'=1}^{C} \exp(\mathbf{w}_{c'}^\top \mathbf{x})},
\end{aligned}
$$

where $\mathbf{w}_c$ is the weight vector of class $c$.

The decision function of softmax regression is

$$
\begin{aligned}
\hat{y} &= \operatorname*{arg\,max}_{c=1}^{C} \, p(y = c \mid \mathbf{x}) \\
&= \operatorname*{arg\,max}_{c=1}^{C} \, \mathbf{w}_c^\top \mathbf{x}.
\end{aligned}
$$



## 2. Feedforward Neural Network (FFN)

**Description:** FFN is also called Multi-Layer Perceptron(MLP), Which contains multi-layered continuous non-linear transformations.

### 2.1 Basic Structure

A feed-forward network is built from **neurons**, so we start with a single neuron.

Suppose a neuron receives $D$ inputs $x_1, x_2, \cdots, x_D$, and let the vector $\mathbf{x} = [x_1; x_2; \cdots; x_D]$ denote these inputs. The **net input** $z \in \mathbb{R}$ is the weighted sum of the input signal $\mathbf{x}$:

$$
\begin{aligned}
z &= \sum_{d=1}^{D} w_d x_d + b \\
&= \mathbf{w}^\top \mathbf{x} + b,
\end{aligned}
$$

where $\mathbf{w} = [w_1; w_2; \cdots; w_D] \in \mathbb{R}^D$ is the $D$-dimensional weight vector and $b \in \mathbb{R}$ is the bias.

After passing through a nonlinear function, the net input $z$ gives the **activation** $a$ of the neuron:

$$
a = f(z),
$$

where the nonlinear function $f(\cdot)$ is called the **activation function**. It can be chosen for different needs, for example the logistic (sigmoid) function.

The figure below shows a typical neuron structure.

![Neuron structure](./assets/neuron.png)

### 2.2 The architecture of FFN

Layer 0 is called the **input layer**, the last layer is called the **output layer**, and the layers in between are called **hidden layers**.

![Feed-forward neural network](./assets/ffn.png)

Let $\mathbf{a}^{(0)} = \mathbf{x}$. A feed-forward neural network propagates information by iterating the following equations:

$$
\begin{aligned}
\mathbf{z}^{(l)} &= \mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}, \\
\mathbf{a}^{(l)} &= f_l\left(\mathbf{z}^{(l)}\right).
\end{aligned}
$$

The whole network can therefore be seen as a composite function $\phi(\mathbf{x}; \mathbf{W}, \mathbf{b})$: the vector $\mathbf{x}$ is taken as the input $\mathbf{a}^{(0)}$ of layer 1, and the output $\mathbf{a}^{(L)}$ of layer $L$ is the output of the whole function.

$$
\mathbf{x} = \mathbf{a}^{(0)} \rightarrow \mathbf{z}^{(1)} \rightarrow \mathbf{a}^{(1)} \rightarrow \mathbf{z}^{(2)} \rightarrow \cdots \rightarrow \mathbf{a}^{(L-1)} \rightarrow \mathbf{z}^{(L)} \rightarrow \mathbf{a}^{(L)} = \phi(\mathbf{x}; \mathbf{W}, \mathbf{b}),
$$

:::tip **Conclusion**
- firstly, compute the linear transformation $\mathbf{W}\mathbf{x} + \mathbf{b}$, then the output is passed through the activation function $f(\cdot)$.
- By introducing activation functions, the representational power of an FFN is greatly improved; otherwise, it would be nothing more than a simple linear model.
::: 


### 2.3 FFN in Machine Learning

Given a training sample $(\mathbf{x}, y)$, a multi-layer feed-forward network first maps $\mathbf{x}$ to $\phi(\mathbf{x})$, and then $\phi(\mathbf{x})$ is fed into a classifier $g(\cdot)$:

$$
\hat{y} = g\left(\phi(\mathbf{x}); \theta\right),
$$

where $g(\cdot)$ is a linear or nonlinear classifier, $\theta$ denotes the parameters of $g(\cdot)$, and $\hat{y}$ is the output of the classifier.

In particular, if $g(\cdot)$ is a logistic regression or softmax regression classifier, $g(\cdot)$ can also be regarded as the **last layer** of the network. 

For a binary classification problem $y \in \{0, 1\}$ with logistic regression, the logistic regression classifier can be regarded as the last layer of the network:

$$
p(y = 1 \mid \mathbf{x}) = \hat{y} = a^{(L)},
$$

For a multi-class classification problem $y \in \{1, \cdots, C\}$, using a softmax regression classifier is equivalent to setting $C$ neurons in the last layer of the network, with softmax as the activation function:

$$
\hat{\mathbf{y}} = \mathbf{a}^{(L)} = \operatorname{softmax}\left(\mathbf{z}^{(L)}\right),
$$

### 2.4 How to Train an FFN <Badge type="danger" text="Important" />

**Loss function.** For a sample $(\mathbf{x}, \mathbf{y})$, use the cross-entropy loss:

$$
\mathcal{L}(\mathbf{y}, \hat{\mathbf{y}}) = -\mathbf{y}^\top \log \hat{\mathbf{y}}
$$

where $\mathbf{y}$ is the one-hot label vector and $\hat{\mathbf{y}}$ is the predicted probability vector.

**Regularised empirical risk.** Over $N$ training samples, the objective is

$$
\mathcal{R}(\mathbf{W}, \mathbf{b}) = \frac{1}{N}\sum_{n=1}^{N} \mathcal{L}\left(\mathbf{y}^{(n)}, \hat{\mathbf{y}}^{(n)}\right) + \frac{1}{2}\lambda \|\mathbf{W}\|_F^2
$$

where

- The first term is the average loss over all samples
- $\frac{1}{2}\lambda \|\mathbf{W}\|_F^2$: the **regularisation term**, used to **prevent overfitting**
- $\lambda$: a hyperparameter controlling the strength of regularisation. The larger $\lambda$ is, the closer $\mathbf{W}$ is pushed towards $0$
- $\|\mathbf{W}\|_F^2$: the squared Frobenius norm, i.e. the sum of squares of all weights in all layers: $\|\mathbf{W}\|_F^2 = \sum_{l=1}^{L}\sum_{i}\sum_{j}\left(w_{ij}^{(l)}\right)^2$

**Goal.** Update the parameters of every layer $l$ by gradient descent:

$$
\begin{aligned}
\mathbf{W}^{(l)} &\leftarrow \mathbf{W}^{(l)} - \alpha \frac{\partial \mathcal{R}(\mathbf{W}, \mathbf{b})}{\partial \mathbf{W}^{(l)}}, \\
\mathbf{b}^{(l)} &\leftarrow \mathbf{b}^{(l)} - \alpha \frac{\partial \mathcal{R}(\mathbf{W}, \mathbf{b})}{\partial \mathbf{b}^{(l)}},
\end{aligned}
$$

where $\alpha$ is the learning rate.

> [!IMPORTANT]
> - The gradient points in the direction in which the risk **increases** fastest, so moving in the **opposite** direction (the minus sign) makes the risk decrease fastest.
> - **We should pay attention to the goal which we mentioned before: if we get every $\frac{\partial \mathcal{R}(\mathbf{W}, \mathbf{b})}{\partial \mathbf{W}^{(l)}}$ and $\frac{\partial \mathcal{R}(\mathbf{W}, \mathbf{b})}{\partial \mathbf{b}^{(l)}}$
, it means we can use it to update every layers' parameters.**

#### 2.4.1 Derivation<Badge type="danger" text="Important" />
Currently, we'll calculate how to get the parameters.

Let's first focus on a single parameter. By the chain rule, the gradients of a weight $w_{ij}^{(l)}$ and the bias $\mathbf{b}^{(l)}$ can be split as

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial w_{ij}^{(l)}} &= \underbrace{\frac{\partial \mathbf{z}^{(l)}}{\partial w_{ij}^{(l)}}}_{(1)} \; \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}}_{(3)}, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} &= \underbrace{\frac{\partial \mathbf{z}^{(l)}}{\partial \mathbf{b}^{(l)}}}_{(2)} \; \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}}_{(3)}.
\end{aligned}
$$

::: tip **Conclusion**
Term (3) is shared by both, so we only need to compute **three terms**.
:::

---

##### Term (1): $\dfrac{\partial \mathbf{z}^{(l)}}{\partial w_{ij}^{(l)}}$

This term measures how much $\mathbf{z}^{(l)}$ changes when $w_{ij}^{(l)}$ changes.
Recall that

$$
\mathbf{z}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}.
$$

The weight $w_{ij}^{(l)}$ connects neuron $j$ in layer $l-1$ to neuron $i$ in layer $l$, so it only affects $z_i^{(l)}$. All the other elements of $\mathbf{z}^{(l)}$ do not depend on it:

$$
\begin{aligned}
\frac{\partial \mathbf{z}^{(l)}}{\partial w_{ij}^{(l)}}
&= \left[\frac{\partial z_1^{(l)}}{\partial w_{ij}^{(l)}}, \cdots, \frac{\partial z_i^{(l)}}{\partial w_{ij}^{(l)}}, \cdots\right] \\
&= \left[0, \cdots, \frac{\partial z_i^{(l)}}{\partial w_{ij}^{(l)}}, \cdots, 0\right] \\
&= \left[0, \cdots, a_j^{(l-1)}, \cdots, 0\right] \\
&\triangleq \mathbb{I}_i\left(a_j^{(l-1)}\right),
\end{aligned}
$$

where

- $w_{ij}$: $i$ is the **end** node (in layer $l$), $j$ is the **start** node (in layer $l-1$)
- $a_j^{(l-1)}$: the output of neuron $j$ in layer $l-1$
- $\mathbb{I}_i(x)$: a row vector whose $i$-th element is $x$ and all other elements are $0$

**Example.** Take a layer with 3 inputs and 2 outputs:

![Index of w_ij](./assets/wij.png)

$$
\begin{aligned}
z_1 &= w_{11}a_1 + w_{12}a_2 + w_{13}a_3 + b_1, \\
z_2 &= w_{21}a_1 + w_{22}a_2 + w_{23}a_3 + b_2.
\end{aligned}
$$

The weight $w_{21}$ (in red) connects $a_1$ to $z_2$. It only appears in $z_2$, with coefficient $a_1$:

$$
\frac{\partial \mathbf{z}}{\partial w_{21}} = \left[\frac{\partial z_1}{\partial w_{21}}, \frac{\partial z_2}{\partial w_{21}}\right] = [0, \ a_1].
$$

This matches the general result: $i = 2$, $j = 1$, so the 2nd element is $a_1$ and the rest are $0$.

---

##### **Term (2):** $\dfrac{\partial \mathbf{z}^{(l)}}{\partial \mathbf{b}^{(l)}}$

This term measures how much $\mathbf{z}^{(l)}$ changes when $\mathbf{b}^{(l)}$ changes. From

$$
\mathbf{z}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)},
$$

each bias $b_i^{(l)}$ is added only to $z_i^{(l)}$, with coefficient $1$. Therefore

$$
\frac{\partial \mathbf{z}^{(l)}}{\partial \mathbf{b}^{(l)}} = \mathbf{I}_{M_l},
$$

where

- $M_l$: the number of neurons in layer $l$
- $\mathbf{I}_{M_l}$: the $M_l \times M_l$ **identity matrix**, with $1$ on the diagonal and $0$ elsewhere

**Example.** In the same layer with 2 outputs:

$$
\begin{aligned}
z_1 &= w_{11}a_1 + w_{12}a_2 + w_{13}a_3 + b_1, \\
z_2 &= w_{21}a_1 + w_{22}a_2 + w_{23}a_3 + b_2.
\end{aligned}
$$

$b_1$ only appears in $z_1$ and $b_2$ only appears in $z_2$, both with coefficient $1$:

$$
\frac{\partial \mathbf{z}}{\partial \mathbf{b}} =
\begin{bmatrix}
\dfrac{\partial z_1}{\partial b_1} & \dfrac{\partial z_2}{\partial b_1} \\[2ex]
\dfrac{\partial z_1}{\partial b_2} & \dfrac{\partial z_2}{\partial b_2}
\end{bmatrix}
=
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
= \mathbf{I}_2.
$$


---

##### **Term (3):** $\dfrac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial \mathbf{z}^{(l)}}$

This term measures how much each neuron in layer $l$ affects the final loss $\mathcal{L}$. It is called the **error term** of layer $l$ and is written as

$$
\boldsymbol{\delta}^{(l)} \triangleq \frac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial \mathbf{z}^{(l)}} \in \mathbb{R}^{M_l}.
$$

Unlike terms (1) and (2), $\mathbf{z}^{(l)}$ does not affect the loss directly. It passes through $\mathbf{a}^{(l)}$ and then $\mathbf{z}^{(l+1)}$ before reaching the loss:

$$
\mathbf{z}^{(l)} \rightarrow \mathbf{a}^{(l)} \rightarrow \mathbf{z}^{(l+1)} \rightarrow \cdots \rightarrow \mathcal{L}
$$

So we need the derivatives of these two steps.

**Step 1: $\mathbf{a}^{(l)} \rightarrow \mathbf{z}^{(l+1)}$.** From $\mathbf{z}^{(l+1)} = \mathbf{W}^{(l+1)}\mathbf{a}^{(l)} + \mathbf{b}^{(l+1)}$,

$$
\frac{\partial \mathbf{z}^{(l+1)}}{\partial \mathbf{a}^{(l)}} = \left(\mathbf{W}^{(l+1)}\right)^\top.
$$

**Step 2: $\mathbf{z}^{(l)} \rightarrow \mathbf{a}^{(l)}$.** From $\mathbf{a}^{(l)} = f_l\left(\mathbf{z}^{(l)}\right)$, where $f_l$ is applied element-wise,

$$
\frac{\partial \mathbf{a}^{(l)}}{\partial \mathbf{z}^{(l)}} = \operatorname{diag}\left(f_l'\left(\mathbf{z}^{(l)}\right)\right),
$$

where $\operatorname{diag}(\cdot)$ is a diagonal matrix with the vector on its diagonal. Each $a_i^{(l)}$ only depends on its own $z_i^{(l)}$, so all off-diagonal elements are $0$.

**Chain rule.** Combining the two steps:

$$
\begin{aligned}
\boldsymbol{\delta}^{(l)} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}
&= \frac{\partial \mathbf{a}^{(l)}}{\partial \mathbf{z}^{(l)}} \cdot \frac{\partial \mathbf{z}^{(l+1)}}{\partial \mathbf{a}^{(l)}} \cdot \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l+1)}} \\
&= \operatorname{diag}\left(f_l'\left(\mathbf{z}^{(l)}\right)\right) \cdot \left(\mathbf{W}^{(l+1)}\right)^\top \cdot \boldsymbol{\delta}^{(l+1)} \\
&= f_l'\left(\mathbf{z}^{(l)}\right) \odot \left(\left(\mathbf{W}^{(l+1)}\right)^\top \boldsymbol{\delta}^{(l+1)}\right),
\end{aligned}
$$

where $\odot$ is element-wise multiplication. Multiplying by a diagonal matrix is the same as multiplying element-wise by its diagonal.

> [!IMPORTANT]
> **Backpropagation of error.** The error term of a neuron in layer $l$ is the **weighted sum of the error terms** of the neurons in layer $l+1$ connected to it, multiplied by the **derivative of its activation function**. Errors are passed backwards from the output layer, one layer at a time.

---

##### **Putting It Together:** $\dfrac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}}$ and $\dfrac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}}$

**Error term of the output layer.** Backpropagation starts from the last layer $L$. When the classifier uses **cross-entropy loss**, the output-layer error term $\boldsymbol{\delta}^{(L)}$ has the same simple form as the gradient we derived in Logistic and Softmax regression:

- Binary classification (Sigmoid + cross-entropy): $\delta^{(L)} = \hat{y} - y$, where $\hat{y}$ is the predicted probability of class 1 and $y \in \{0, 1\}$ is the true label
- Multi-class classification (Softmax + cross-entropy): $\boldsymbol{\delta}^{(L)} = \hat{\mathbf{y}} - \mathbf{y}$, where $\hat{\mathbf{y}}$ is the predicted probability vector and $\mathbf{y}$ is the one-hot true label

Every earlier $\boldsymbol{\delta}^{(l)}$ is then obtained layer by layer with Term (3).

**Gradient of a single weight.** Substitute Term (1) and Term (3) into the chain rule:

$$
\frac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial w_{ij}^{(l)}}
= \frac{\partial \mathbf{z}^{(l)}}{\partial w_{ij}^{(l)}} \cdot \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}}
= \mathbb{I}_i\left(a_j^{(l-1)}\right) \cdot \boldsymbol{\delta}^{(l)}
= \left[0, \cdots, \underbrace{a_j^{(l-1)}}_{i\text{-th position}}, \cdots, 0\right]
\begin{bmatrix} \delta_1^{(l)} \\ \vdots \\ \delta_i^{(l)} \\ \vdots \\ \delta_{M_l}^{(l)} \end{bmatrix}
= a_j^{(l-1)} \, \delta_i^{(l)}
$$

Only the $i$-th position of $\mathbb{I}_i(a_j^{(l-1)})$ is non-zero, so the product only picks out $\delta_i^{(l)}$.

**Matrix form.** The $(i, j)$ element of the gradient is $\delta_i^{(l)} a_j^{(l-1)}$, which is exactly the $(i, j)$ element of the outer product $\boldsymbol{\delta}^{(l)} \left(\mathbf{a}^{(l-1)}\right)^\top$:

$$
\left[\frac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial \mathbf{W}^{(l)}}\right]_{ij}
= \left[\boldsymbol{\delta}^{(l)} \left(\mathbf{a}^{(l-1)}\right)^\top\right]_{ij}
$$

> [!IMPORTANT]
> **Gradients of layer $l$:**
> $$
> \frac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} \left(\mathbf{a}^{(l-1)}\right)^\top \in \mathbb{R}^{M_l \times M_{l-1}},
> \qquad
> \frac{\partial \mathcal{L}(\mathbf{y}, \hat{\mathbf{y}})}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)} \in \mathbb{R}^{M_l}
> $$
> The bias gradient comes from Term (2): $\mathbf{I}_{M_l} \cdot \boldsymbol{\delta}^{(l)} = \boldsymbol{\delta}^{(l)}$.

---

:::danger **The Backpropagation Algorithm**

For each training sample $(\mathbf{x}, \mathbf{y})$:

1. **Forward pass:** starting from $\mathbf{a}^{(0)} = \mathbf{x}$, compute the net input $\mathbf{z}^{(l)}$ and activation $\mathbf{a}^{(l)}$ of every layer, $l = 1, \dots, L$, and keep them for the backward pass
2. **Backward pass:** compute the output error $\boldsymbol{\delta}^{(L)} = \hat{\mathbf{y}} - \mathbf{y}$, then propagate it backwards with $\boldsymbol{\delta}^{(l)} = f_l'\left(\mathbf{z}^{(l)}\right) \odot \left(\left(\mathbf{W}^{(l+1)}\right)^\top \boldsymbol{\delta}^{(l+1)}\right)$ for $l = L-1, \dots, 1$
3. **Gradients of every layer:** $\dfrac{\partial \mathcal{L}}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)} \left(\mathbf{a}^{(l-1)}\right)^\top$ and $\dfrac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}$

The gradients are then used in the gradient descent update from Section 2.4.
:::

---

##### **Vanishing and Exploding Gradients**

The iterative formula of error backpropagation is

$$
\boldsymbol{\delta}^{(l)} = f_l'\left(\mathbf{z}^{(l)}\right) \odot \left(\mathbf{W}^{(l+1)}\right)^\top \boldsymbol{\delta}^{(l+1)}.
$$

As the error propagates backwards from the output layer, it is **multiplied by the derivative of the activation function at every layer**. Unrolling the formula from layer $L$ down to layer $l$ gives a product of $L - l$ such factors:

$$
\boldsymbol{\delta}^{(l)} = f_l' \odot \left(\mathbf{W}^{(l+1)}\right)^\top \left( f_{l+1}' \odot \left(\mathbf{W}^{(l+2)}\right)^\top \left( \cdots \left( f_{L-1}' \odot \left(\mathbf{W}^{(L)}\right)^\top \boldsymbol{\delta}^{(L)} \right) \right) \right)
$$

So the size of $\boldsymbol{\delta}^{(l)}$ depends on whether each factor $f'$ and $\mathbf{W}$ is smaller or larger than $1$.

**Vanishing gradients.** When we use a Sigmoid-type function, the Logistic function $\sigma(x)$ or the Tanh function, their derivatives are

$$
\sigma'(x) = \sigma(x)\left(1 - \sigma(x)\right) \in [0, 0.25],
$$

$$
\tanh'(x) = 1 - \left(\tanh(x)\right)^2 \in [0, 1].
$$


**Exploding gradients.** Besides vanishing gradients, deep networks may also suffer from **gradient explosion**: when the norm of the weight matrices is greater than $1$, the error signal grows exponentially during backpropagation, causing parameter updates that are too large, or even numerical overflow (NaN).

*Example.* If each layer amplifies the error by a factor of $2$, after $10$ layers the error is scaled by $2^{10} = 1024$.

**Gradient clipping.** A common remedy is **gradient clipping**: when the gradient norm exceeds a preset threshold, the gradient is scaled down proportionally:

$$
\mathbf{g} \leftarrow
\begin{cases}
\mathbf{g}, & \|\mathbf{g}\| \le \theta \\[4pt]
\dfrac{\theta}{\|\mathbf{g}\|}\,\mathbf{g}, & \|\mathbf{g}\| > \theta
\end{cases}
$$

where $\mathbf{g}$ is the gradient of all parameters, $\|\mathbf{g}\|$ is its $L_2$ norm, and $\theta$ is the threshold. The direction of $\mathbf{g}$ is unchanged; only its length is limited to $\theta$.



::: tip
In PyTorch, gradient clipping is one line between `loss.backward()` and `optimizer.step()`:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
:::


## 3 Convolutional Neural Network (CNN)

Convolution has two key properties:

- **Local connectivity:** each output only looks at a small window of $K$ inputs
- **Weight sharing:** every window uses the same kernel

### 3.1 Convolution

**1D:** each output is a local weighted sum of $K$ inputs

$$
y_t = \sum_{k=1}^{K} w_k \, x_{t-k+1}
$$

where $w_k$ is the $k$-th weight of the kernel and $K$ is the kernel size.

**2D:** the kernel $\mathbf{W}$ slides over the image $\mathbf{X}$ and computes a weighted sum at each position. The output $\mathbf{Y} = \mathbf{W} * \mathbf{X}$ is called a **feature map**.

![conv](./assets/conv.png)

### 3.2 Size of the Feature Map

$$
M' = \left\lfloor \frac{M - K + 2P}{S} \right\rfloor + 1
$$

where $M$ is the input size, $K$ is the kernel size, $P$ is the padding, $S$ is the stride, and $\lfloor \cdot \rfloor$ rounds down.

*Example:* a $32 \times 32$ image with $K = 3, P = 1, S = 2$ gives $M' = \lfloor (32 - 3 + 2)/2 \rfloor + 1 = 16$.

### 3.3 Convolutional Layer

A convolutional layer works on a 3D structure: **height $M$ × width $N$ × depth $D$**. The input is a group of $D$ feature maps $\mathbf{X}^1, \dots, \mathbf{X}^D$, and the output is a group of $P$ feature maps $\mathbf{Y}^1, \dots, \mathbf{Y}^P$.

In the input layer, the feature map is the image itself. A grayscale image has only one feature map, so $D = 1$; a color image has three feature maps for the RGB channels, so $D = 3$.

Each output feature map $\mathbf{Y}^p$ uses its own kernel $\mathbf{W}^{p}$, which convolves with **all** $D$ input feature maps and sums the results:

$$
\mathbf{Y}^p = f\left( \sum_{d=1}^{D} \mathbf{W}^{p,d} * \mathbf{X}^d + b^p \right)
$$

where $\mathbf{W}^{p,d}$ is the part of kernel $p$ for input channel $d$, $b^p$ is the bias, and $f$ is the activation function.

*Example:* `nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5)` on an RGB image means $D = 3$, $P = 32$. There are $32$ kernels of size $5 \times 5 \times 3$, so the number of parameters is $5 \times 5 \times 3 \times 32 + 32 = 2432$.

### 3.4 Pooling Layer

A pooling layer splits each feature map into regions $R_{m,n}^{(d)}$ and represents each region by a single value, which reduces the feature map size.

- **Max pooling:** $\displaystyle y_{m,n}^{(d)} = \max_{i \in R_{m,n}^{(d)}} x_i$
- **Mean pooling:** $\displaystyle y_{m,n}^{(d)} = \frac{1}{|R_{m,n}^{(d)}|} \sum_{i \in R_{m,n}^{(d)}} x_i$

where $x_i$ is the activation of each neuron in the region and $|R_{m,n}^{(d)}|$ is the number of neurons in it.

![pooling](./assets/pooling.png)

### 3.5 Overall Structure

A CNN stacks several convolutional blocks, followed by a small classification module:

$$
\text{Input} \rightarrow \Big[ \left( \text{Conv} \rightarrow \text{ReLU} \right) \times M \rightarrow \text{Pooling} \times b \Big] \times N \rightarrow \text{FC} \times K \rightarrow \text{Softmax}
$$

where FC is a fully connected layer.


## 4 Recurrent Neural Network (RNN)

The inputs of FFNs and CNNs have a **fixed length**, and each input is processed independently. But sequence data such as text and speech has a variable length, and its elements depend on each other. An RNN feeds the **output of the previous time step** back into the neurons, which gives the network a "memory".

### 4.1 Simple Recurrent Network

At time step $t$, the network takes the current input $\mathbf{x}_t$ and the previous hidden state $\mathbf{h}_{t-1}$:

$$
\mathbf{z}_t = \mathbf{U}\mathbf{h}_{t-1} + \mathbf{W}\mathbf{x}_t + \mathbf{b}, \qquad
\mathbf{h}_t = f(\mathbf{z}_t)
$$

where:

- $\mathbf{x}_t$: the input at time step $t$
- $\mathbf{h}_t$: the **hidden state** at time step $t$, i.e. the "memory" of the network, with $\mathbf{h}_0 = \mathbf{0}$
- $\mathbf{U}$: state-to-state weight matrix, $\mathbf{W}$: input-to-state weight matrix, $\mathbf{b}$: bias
- $f$: activation function, usually Tanh

When an output is needed, a classifier is added after the hidden state: $\hat{\mathbf{y}}_t = g(\mathbf{V}\mathbf{h}_t)$.

![rnn](./assets/rnn.png)

All time steps **share the same parameters** $\mathbf{U}, \mathbf{W}, \mathbf{b}$. This is similar to weight sharing in convolution, but across time instead of space.

*Example.* With scalars $U = 0.5$, $W = 1$, $b = 0$, ReLU as $f$, and the input sequence $x = [1, 2, 3]$:

$$
\begin{aligned}
h_1 &= f(0.5 \times 0 + 1 \times 1) = 1 \\
h_2 &= f(0.5 \times 1 + 1 \times 2) = 2.5 \\
h_3 &= f(0.5 \times 2.5 + 1 \times 3) = 4.25
\end{aligned}
$$

$h_3$ depends not only on $x_3$, but also carries information about $x_1$ and $x_2$ through $h_2$ and $h_1$.

### 4.2 Application Patterns

| Pattern | Input → Output | Example |
|:---|:---|:---|
| Sequence to class | Whole sequence → one class, classified with the last $\mathbf{h}_T$ | Sentiment classification |
| Synchronous sequence to sequence | An output at every time step, same length | Part-of-speech tagging |
| Asynchronous sequence to sequence | Encode the whole input first, then decode outputs one by one; lengths can differ | Machine translation |

### 4.3 Backpropagation Through Time (BPTT)

Unrolled over time, an RNN is a deep FFN whose layers share parameters, so its gradients can be computed with backpropagation. Define the error term of the loss at time $t$, $\mathcal{L}_t$, with respect to the net input at time $k$ as $\boldsymbol{\delta}_{t,k} \triangleq \dfrac{\partial \mathcal{L}_t}{\partial \mathbf{z}_k}$. Just like Term (3) in Section 2, the error is passed back one time step at a time:

$$
\boldsymbol{\delta}_{t,k} = f'(\mathbf{z}_k) \odot \left( \mathbf{U}^\top \boldsymbol{\delta}_{t,k+1} \right)
$$

The gradient of $\mathbf{U}$ sums up the contributions from all time steps:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{U}} = \sum_{t=1}^{T} \sum_{k=1}^{t} \boldsymbol{\delta}_{t,k} \, \mathbf{h}_{k-1}^\top
$$

### 4.4 Long-Term Dependency Problem

Unrolling the error term, passing it from time $t$ back to time $k$ multiplies $\operatorname{diag}(f'(\mathbf{z}))\,\mathbf{U}^\top$ for $t-k$ times. Let $\gamma$ be the approximate scaling factor of each multiplication:

$$
\boldsymbol{\delta}_{t,k} \approx \gamma^{\,t-k} \, \boldsymbol{\delta}_{t,t}
$$

- $\gamma > 1$: the longer the gap, the larger the gradient → **gradient explosion**, which can be eased by gradient clipping
- $\gamma < 1$: the longer the gap, the smaller the gradient → **vanishing gradients**

*Example.* With $\gamma = 0.5$ and a gap of $10$ steps, $0.5^{10} \approx 0.001$, so inputs from long ago barely affect the parameter updates. A simple RNN can therefore only learn **short-term** dependencies. This is called the **long-term dependency problem**.

### 4.5 Long Short-Term Memory (LSTM)

LSTM introduces an **internal state** $\mathbf{c}_t$ (the memory cell) to store long-term information, and uses three **gates** to control the information flow. Its computation has three steps:

![lstm](./assets/lstm.png)

**① Compute the three gates and the candidate state** from the previous external state $\mathbf{h}_{t-1}$ and the current input $\mathbf{x}_t$. All gates take values in $(0, 1)$:

$$
\begin{aligned}
\mathbf{i}_t &= \sigma(\mathbf{W}_i \mathbf{x}_t + \mathbf{U}_i \mathbf{h}_{t-1} + \mathbf{b}_i) && \text{input gate: how much new information to write} \\
\mathbf{f}_t &= \sigma(\mathbf{W}_f \mathbf{x}_t + \mathbf{U}_f \mathbf{h}_{t-1} + \mathbf{b}_f) && \text{forget gate: how much old memory to keep} \\
\mathbf{o}_t &= \sigma(\mathbf{W}_o \mathbf{x}_t + \mathbf{U}_o \mathbf{h}_{t-1} + \mathbf{b}_o) && \text{output gate: how much memory to output} \\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_c \mathbf{x}_t + \mathbf{U}_c \mathbf{h}_{t-1} + \mathbf{b}_c) && \text{candidate state}
\end{aligned}
$$

where $\sigma$ is the Logistic function.

**② Update the memory cell** $\mathbf{c}_t$ with the forget gate $\mathbf{f}_t$ and the input gate $\mathbf{i}_t$:

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t
$$

**③ Pass the information of the internal state to the external state** $\mathbf{h}_t$ with the output gate $\mathbf{o}_t$:

$$
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

*Example.* With $f_t = 0.9$, $i_t = 0.1$, $c_{t-1} = 2$, $\tilde{c}_t = 1$:

$$
c_t = 0.9 \times 2 + 0.1 \times 1 = 1.9
$$

Most of the old memory is kept, and only a little new information is written in.

> [!IMPORTANT]
> $\mathbf{c}_t$ and $\mathbf{c}_{t-1}$ are connected by **addition**, instead of being repeatedly multiplied by $\mathbf{U}$ and passed through an activation function as in a simple RNN. When the forget gate $\mathbf{f}_t \approx 1$, the gradient can flow along $\mathbf{c}$ back to much earlier time steps with almost no decay, which eases the vanishing gradient problem.

### 4.6 Gated Recurrent Unit (GRU)

GRU is a simplified LSTM: it removes the internal state $\mathbf{c}_t$ and uses only two gates.

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_z \mathbf{x}_t + \mathbf{U}_z \mathbf{h}_{t-1} + \mathbf{b}_z) && \text{update gate} \\
\mathbf{r}_t &= \sigma(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1} + \mathbf{b}_r) && \text{reset gate} \\
\tilde{\mathbf{h}}_t &= \tanh\left(\mathbf{W}_h \mathbf{x}_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h\right) \\
\mathbf{h}_t &= \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t
\end{aligned}
$$

The update gate $\mathbf{z}_t$ plays the role of both the forget gate and the input gate in LSTM: the more old state is kept, the less new state is written.


## 5 Network Optimization and Regularization
## 6 Transformer and Attention
## 7 Reinforcement Learning
## 8 Sequence Generation Models
