# Field guide: key concepts and good practices

This course teaches you **key concepts** (grouped by theme) and **good practices** when tackling a new data-driven problem (grouped by the stages of the project). Each item ends with the lectures where it is discussed, so you can consult it for details.

This should help you fulfil the last two objectives of the course: *identify appropriate methods based on the application of interest* and *develop data-driven strategies for new problems*.

The list grows with the course. Each lecture notebook ends with a notes cell, "Field guide: what this lecture adds", generated from this file by `Lectures/sync_field_guide.py`: edit this file, not those cells, then run the script.

## Key concepts

### Probability

- **An unknown is treated as a random variable (rv).** Continuous rv's are described by a pdf, i.e. a probability density, from which probability results by integrating the pdf in an interval. Discrete rv's are described by a pmf, i.e. a probability value (e.g. the Bernoulli and Categorical distributions of a class label). (L1, L22, L23, L24)
- **Joint, marginal and conditional distributions.** Marginalizing a variable means integrating it out. (L1, L3, L4)
- **Moments**: the expected value is linear; the variance of a sum of independent variables is the sum of their variances; mean and mode differ for asymmetric distributions. (L3)
- **Change of variables**: how a pdf transforms when its variable is transformed. (L3)
- **Gaussians are closed under the operations of Bayesian inference**: if variables are jointly Gaussian, their marginals and conditionals are Gaussian; the product of two Gaussian pdfs is proportional to a Gaussian pdf; and a linear transformation of a Gaussian is Gaussian. So if the observation distribution is Gaussian with a mean that is linear in the unknowns (and a known noise), a Gaussian prior gives a Gaussian posterior and a Gaussian PPD. Careful: the product of two Gaussian random variables, or a nonlinear transformation of one, is not Gaussian. Covariance and correlation measure only linear dependence. (L4, L6, L7, L13)

### Bayesian inference

- **Bayes' rule**: posterior ∝ likelihood × prior, normalized by the marginal likelihood. The likelihood is not a distribution over the unknowns. (L1, L4, L5)
- **The likelihood of i.i.d. data** is the product of the observation distributions at the data points. (L5, L6)
- **Predictions come from the posterior predictive distribution (PPD)**, which integrates the unknowns out against the posterior. Its variance has the noise of the data (aleatoric uncertainty) plus the uncertainty about the unknowns (epistemic uncertainty), which shrinks as $1/N$. (L5, L6, L7)
- **The prior matters with few data points, and fades away with many.** (L7)
- **A point estimate (MLE, MAP, posterior mean) replaces the posterior by a Dirac delta**: its plug-in PPD drops the epistemic uncertainty, and is overconfident with few data. MLE is MAP with a Uniform prior. (L8)
- **When the posterior has no closed form, sample it**: the PPD becomes an average over samples. Random-walk Metropolis, the simplest sampler, proposes a random step and accepts it with probability min(1, posterior ratio), so only ratios are needed (the normalization cancels); it is the twin of the simplest zeroth-order optimizer, and the gradient-based samplers are the twins of gradient descent (SGLD), momentum (Hamiltonian Monte Carlo) and RMSprop (pSGLD). (L32)
- **Credible, confidence and prediction intervals** answer different questions. (L3, L6, L7, L15)
- **Bayesian model selection applies Bayes' rule level by level**: the parameters $\mathbf{z}$, then the hyperparameters $\boldsymbol{\theta}$, then the model structures $\mathcal{M}_i$; the marginal likelihood of one level is the likelihood of the next. (L17)
- **The marginal likelihood balances data fit and complexity**: its logarithm is a data-fit term plus a complexity penalty, so Occam's razor comes out of the probability calculus, without a penalty added by hand. (L17)

### Models

- **Supervised regression learns $p(\mathbf{y}|\mathbf{x})$ from data**, and when calculated by Bayesian inference also tells how confident the prediction is. (L9)
- **Linear models are linear in the parameters, not in the inputs**: the basis functions can be any fixed nonlinear transformation of the inputs. (L9)
- **Least Squares is the MLE with Gaussian noise**: it has a closed form (the normal equations), its estimate of the noise is biased low, and it is sensitive to outliers. (L9)
- **Most machine learning models are defined by the observation distribution and respective likelihood, prior distribution and the choice between calculating the point estimate or conducting Bayesian inference**: For example, Ridge regression assumed a Gaussian observation distribution, a choice of basis functions to describe the distribution parameters, a Gaussian prior on the weights, and the MAP point estimate. Lasso is the same but considering a Laplace prior. Robust regression considers a different observation distribution (e.g., leading to a Laplace or Student-$t$ likelihood). (L12)
- **The shape of the prior matters**: a Gaussian prior shrinks every weight smoothly; the cusp of a Laplace prior makes the MAP of weakly supported weights exactly zero (a sparse model), although the posterior mean is never zero. (L12)
- **Closed form or numerical optimization**: Few ML models have closed forms for their point estimates. For example, Least Squares and Ridge have closed forms (Ridge is invertible for any $\alpha > 0$), but even Lasso must be solved numerically. Most ML models need numerical optimization to find their point estimates. For example, the NLL of logistic regression has no closed-form minimizer, but it is convex, so a gradient-based optimizer (e.g. L-BFGS) cannot get stuck in a local minimum. (L9, L12, L24)
- **The kernel trick**: the PPD of Bayesian linear regression uses the basis functions only through the inner products $k(\mathbf{x}, \mathbf{x}') = \boldsymbol{\phi}(\mathbf{x})^T\overset{\scriptscriptstyle <}{\boldsymbol{\Sigma}}_w\boldsymbol{\phi}(\mathbf{x}')$. Replacing them by a kernel allows infinitely many basis functions (e.g. the RBF kernel), at the cost of solving an $N\times N$ linear system instead of an $M\times M$ one. (L14)
- **A prior on the weights is a prior on functions, and the kernel is its covariance**: with random weights, $\mu_{y|z}(\mathbf{x}) = \boldsymbol{\phi}(\mathbf{x})^T\mathbf{w}$ (the mean of the observation distribution) is a random function, and its values at any set of inputs are jointly Gaussian with covariance $k(\mathbf{x}, \mathbf{x}') = \boldsymbol{\phi}(\mathbf{x})^T\overset{\scriptscriptstyle <}{\boldsymbol{\Sigma}}_w\boldsymbol{\phi}(\mathbf{x}')$ (the same prior seen from the weights or from the functions). A kernel gives this covariance directly, gathering the basis functions and the prior on their weights into one object, possibly with infinitely many basis functions; with a zero mean it fully specifies the prior (a Gaussian process). Its hyperparameters are fixed numbers that set the prior variances of the weights: $s$ the amplitude of the functions, $l$ the length scale over which they change. (L14, L15)
- **Non-parametric does not mean without coefficients**: the mean prediction of a Gaussian process is a weighted sum of kernels centered at the training points, $\sum_n \alpha_n k(\mathbf{x}^*, \mathbf{x}_n)$, with one coefficient per training point, $\boldsymbol{\alpha} = (\mathbf{K}+\boldsymbol{\Lambda})^{-1}\mathbf{y}$. The model grows with the data, instead of having a fixed number of weights. (L14)
- **Not every function is a kernel**: a kernel must be positive semi-definite (Mercer's theorem). Sums and products of valid kernels are valid kernels: a sum gives the properties of either kernel, a product of both. (L14, L15)
- **Hyperparameter or model structure**: a hyperparameter is one of a fixed set of knobs of a model; a model structure changes the set of knobs (for example an RBF kernel or a periodic one). The mathematics does not distinguish them, so where the line goes is partly our choice. (L17)
- **Classification predicts a category**: a classifier divides the input space into decision regions, one per class. Many regression models have a classification version (basis functions in logistic regression, kernels in support vector machines and Gaussian processes); decision trees ask yes/no questions about one feature at a time. (L22)
- **Logistic regression is built like linear regression, with a different observation distribution**: a Bernoulli (or Categorical) distribution whose parameter is the sigmoid (or softmax) of a linear model $\mathbf{w}^T\boldsymbol{\phi}(\mathbf{x})$, which keeps it between 0 and 1. Its NLL is the (binary) cross entropy, and the predicted class is the mode of the PPD. (L23, L24)
- **In classification the noise is the Bernoulli draw itself**: there is no additive noise term, and $\rho(\mathbf{x})$ sets both the class probabilities and the noise, the variance $\rho(1-\rho)$. A smooth sigmoid encodes classes that overlap (noise); a step encodes no noise. The noise of logistic regression is symmetric around its decision boundary, the true noise need not be. (L24)
- **A generative classifier models the inputs too**: Gaussian discriminant analysis models $p(y,\mathbf{x}|\mathbf{z}) = p(\mathbf{x}|y)\,p(y)$ with one Gaussian per class. It fits in closed form (class fractions, means and covariances), gives the probability of each class by Bayes' rule, and can generate new inputs. With a covariance shared by all classes (LDA) the class probability has exactly the form of logistic regression, fitted differently. (L25)
- **In a convex problem every local minimum is global**: least squares, Ridge, Lasso and logistic regression are convex, so any starting point works; the marginal likelihood of a Gaussian process, neural networks and most design problems are not. (L26)
- **A neural network is a regression or classification model whose basis functions are learned**: linear and logistic regression are networks whose hidden layer is fixed by us; a network learns it too (at the price of a non-convex loss). One hidden layer is a sum of shifted and stretched activations; with many inputs each neuron is a ridge along a learned direction, and a classifier's output layer is a logistic regression on the learned features. Without nonlinear activations any depth collapses to a linear model. One hidden layer can approximate any continuous function. (L29)
- **A neural network is the same Bayesian model as always**: the observation distribution sets the output layer and the loss (linear output and MSE for a Gaussian, softmax and cross-entropy for a categorical), and a Gaussian prior on the weights is weight decay. A prior on the weights is a prior on functions; infinitely wide, it is a Gaussian process. The loss is not convex (permuting the hidden neurons alone gives equivalent minima). (L30)

### Generalization

- **The expected error on unseen data is noise + bias$^2$ + variance**: noise is the aleatoric uncertainty that cannot be reduced, bias results from the model misspecification (if any), and the variance term is the epistemic uncertainty that can be reduced when considering more data. (L11)
- **Underfitting and overfitting; interpolation and extrapolation.** In classification too: as a classifier becomes more flexible, its training accuracy keeps rising and its decision regions turn into islands around single points, while its cross-validated accuracy falls. (L11, L22)
- **Curse of dimensionality**: Training a model with more inputs requires many more points. (L12)
- **Raw polynomial features become ill-conditioned at high degree**: a numerical failure, not only overfitting. Standardize the inputs before the polynomial. (L11, L22)
- **Gaussian processes are expensive** (review): fitting one solves an $N\times N$ linear system, $O(N^3)$ operations and $O(N^2)$ memory, repeated at every step of the hyperparameter optimization. They are excellent with few data, and impractical with many. (L16)

## Good practices

### 1. Frame the problem

- **Write the model down explicitly**: the observation distribution and corresponding likelihood, the prior, point estimate or Bayesian inference of the posterior, and the PPD. (L5, L9)
- **If you know nothing about an unknown, start with a Uniform prior**, then check how much the prior changes the prediction. (L5, L7)
- **What do you know about the noise?**: is the problem noiseless or noisy? Is the noise the same everywhere (homoscedastic) or does it change with the input (heteroscedastic)? Is it given, or must it be estimated? (L12, L13, L14, L15)
- **Interpolation is much easier than extrapolation**: overparameterized models can behave well between the training points (interpolation) but poorly outside their range (extrapolation). Keep the simple picture of the divergence that occurs in Linear Regression for a high-degree polynomial (it is surprisingly descriptive even for the most sophisticated models). (L11, L15)
- **Design the experiments for the dimension and the budget**: in many dimensions a regular grid gives each input only a few values (the points pile up in every projection); space-filling designs (random, Sobol sequence) give every input as many values as there are points. A Sobol sequence fills the domain most evenly (lowest discrepancy) and can be extended. (L18)
- **Find which inputs matter with a sensitivity analysis**: the first-order Sobol' index of an input is the fraction of the output variance it explains alone, the total index the fraction it takes part in (alone or through interactions). It needs many evaluations, so compute it on a surrogate when the data generator is expensive. (L19)
- **Run independent experiments in parallel**: with $p$ processes, $N$ runs of $t$ seconds take about $\lceil N/p \rceil\, t$. The limits are the cores, the licenses, and experiments that depend on each other. (L20)
- **Let one `ExperimentData` travel through the process**: the inputs with their `Domain`, the outputs, and the status of each experiment (open, finished, error), stored to disk. The status says what to run again, and nothing runs twice by accident. (L18, L20)
- **Know how each row of your data was made**: which inputs were designed, which were drawn at random (e.g. an imperfection), and what each label means. A random input that is not a design variable makes the outputs that depend on it random too. (L21)

### 2. Prepare the data

- **Judge a model on data it has not seen**: split into training and test sets before anything else. (L10)
- **Rescale the inputs (before building the basis) and, when useful, the outputs**, with scalers fitted on the training points only. It also puts the weights on comparable scales, which a penalty on the weights needs, and keeps the data near the zero mean that most priors assume (a Gaussian process far from its prior mean fails). (L11, L12, L16)

### 3. Choose the model

- **The model is your decision**: the likelihood, the prior and the basis functions, as well as the decision to use a point estimate or Bayesian inference.  (L10, L12)
- **Choose model structures such as basis functions, kernels or model architecture from what you know about the problem**: for example, a smooth problem benefits from differentiable basis functions or kernels. Image data benefits from convolutions or attention. History-dependent data benefits from recurrent units or attention. (L9, L14)
- **Look at draws from the prior before fitting**: do functions sampled from the prior, through the basis functions or the kernel, look like the functions you expect (smoothness, periodicity, amplitude)? (L14)
- **Many weights for few points**: get more data, or constrain the weights with a prior. (L12)
- **With outliers, change the likelihood, not the prior.** (L9, L12)
- **Generative or discriminative**: a generative classifier must explain every input, so when its assumed $p(\mathbf{x}|y)$ is wrong (e.g. a few far-away points of one class) its boundary moves; a discriminative one models only $p(y|\mathbf{x})$. Inputs generated by a model are only as good as the model: check them against what is physically possible. (L25)

### 4. Fit the model

- **When two unknowns depend on each other** (e.g. the mean and the noise), finding the point estimate may require a staggered scheme (alternating optimization): fix one, solve for the other, and repeat. Solving for both at once can fail. (L13)
- **Read the optimizer's warnings**: a hyperparameter that ends at its bound says that the prior does not match the data (e.g. outputs far from the zero mean of a Gaussian process); rescale the data or reconsider the bounds instead of ignoring it. (L16)
- **Choose hyperparameters by maximizing the marginal likelihood** (MLE-II), or MAP-II with a prior on them: no data are held out, which is why it is the usual choice for Gaussian processes. Cross-validation is the alternative. (L17)
- **With few data, do not trust one optimum of the marginal likelihood**: its landscape is flat or has several local optima. Restart the optimizer from several starting points and compare. (L17)
- **Perfectly separable classes make the MLE weights grow without bound**, turning the sigmoid into a step. A Gaussian prior on the weights keeps them finite (scikit-learn's `C` is the variance of that prior: a larger `C` regularizes less). Separation becomes more likely as the model becomes more flexible. (L24)
- **Judge an optimizer over many repetitions, for a fixed budget of evaluations**: one run can crown the wrong method. A local optimizer restarted $k$ times from random points finds the global minimum with probability $1-(1-p)^k$, where $p$ is the share of the design space that drains into it. Count every evaluation, including the ones spent on finite-difference gradients. (L26)
- **Gradient descent is as slow as the problem is badly scaled**: its step size must suit the steepest direction, so it crawls along the flattest one, and its iterations grow with the condition number of the Hessian ($\kappa = \lambda_{\max}/\lambda_{\min}$). Standardize the inputs first; L-BFGS, momentum and Adam reduce what remains. (L27)
- **Get gradients by automatic differentiation when you have the code of the function**: exact up to rounding, for a small multiple of the cost of one evaluation (reverse mode, whatever the number of parameters). Finite differences cost $D_x + 1$ evaluations per gradient and keep about half the digits (fewer in single precision); keep them for black boxes such as a simulation. (L28)
- **Choose the optimizer by the dimension, the noise and the landscape**: with many parameters use the gradient (L-BFGS when the evaluations are exact, Adam when they are noisy); Newton only for few parameters, since a Hessian costs $D$ gradients and $D^2$ memory; line searches (L-BFGS, Newton) fail with noisy values, and finite differences amplify the noise. Keep gradient-free optimizers (CMA-ES, Nelder-Mead) for black boxes, noisy values and many local minima in few dimensions. (L28)
- **Train a neural network on held-out data and over several seeds**: with few points, a large network interpolates them and the seed decides the function in between. Choose the size, the learning rate, the weight decay and the number of epochs on validation data: stop early at the epoch with the lowest validation loss, and search all of them together with cross-validation (for example with Optuna), keeping the test set for the end. Report the spread over seeds. (L31)
- **Pair a deep network's activation with its initialization**: ReLU with He initialization, or the gradient vanishes before it reaches the first layers. (L31)
- **A network's plug-in PPD has no epistemic uncertainty**: an ensemble adds an approximate one, but only as large as the members' disagreement. Seeds alone can agree even far from the data: make the members diverse (resampled data, different configurations, anchors drawn from a prior) without making them worse, and judge the band by both its width and how often it contains the truth. Every hyperparameter of the members (epochs, weight decay, optimizer, architecture, initialization) changes the ensemble; averaging cancels overfitting only if the members overfit differently (bootstrap resamples, as in random forests). With few points in few dimensions, compare with a Gaussian process. (L32)

### 5. Validate and select

- **Never choose a model on its training error**: it keeps falling as the model grows, and it is biased below the noise. (L11)
- **Overfitting shows as a training error that keeps falling while the error on unseen data grows.** (L11)
- **Choose models and hyperparameters on validation data**, with cross-validation on the training set, reading the means together with their spread. Use the test set once, at the end, to report the chosen model. (L11)
- **Compare many models or methods as one experiment**: each experiment is one candidate (a polynomial degree, or an optimization strategy from one starting design), its outputs are its scores (validation errors, the best value found), and the choice is read from the record. (L20)
- **Judge methods, not runs**: rerun each strategy from many starting designs, with the same budget, and compare the distributions. One run can crown the wrong method, and two agents with the same method can look different by luck. (L20)
- **Report the best experiment you already have**: it is the baseline that a model-based design has to beat, and sometimes nothing beats it. (L21)
- **A test error inside the data says nothing outside it**: models with the same validation error can disagree far from the data. Bring other evidence: what you know about the problem, a test that imitates the question (hold out the edge of the data), and the disagreement between sensible models. (L21)
- **Report error metrics on the test set, and know how to read them**: for example, in supervised regression use MSE and $R^2$ (a negative $R^2$ is worse than simply predicting the mean of the data). (L10, L11)
- **Judge a classifier by more than its accuracy**: read the confusion matrix, and report per class the precision (of the points predicted in the class, how many are in it), the recall (of the points in the class, how many were found) and the F1 score. With a rare class, a classifier that never predicts it can be very accurate. (L22)
- **Know what your test set can resolve**: with $n$ test points an accuracy $p$ is measured to about $\sqrt{p(1-p)/n}$; models closer than that are not ranked by it. Say so, and repeat the split or cross-validate to see the spread. (L22)

### 6. Quantify the uncertainty

- **Disentangling the aleatoric and epistemic uncertainties is difficult but possible**. (L8, L12, L13)
- **The Bayesian PPD is useful for data scarce cases and when you need to estimate the epistemic uncertainty**: a point estimate misses the epistemic uncertainty (we don't know what we don't know). (L8)
- **Check that a sampler has converged before trusting its samples**: run several chains from different seeds, drop a burn-in, and compare them (trace plots of the log posterior and of a prediction, $\hat{R}$ close to 1). Converged chains still reflect the prior: a Bayesian network's band is only as good as its prior. A fast approximate sampler (SGLD with a fixed step) can be checked against a slow exact one (random-walk Metropolis) on a small problem. (L32)
- **When the noise changes with the input, model it and keep the two uncertainties apart**: a variance network for the noise and a Bayesian mean network for the epistemic part, trained alternately (VeBNN); judge the result with metrics that see the noise (test log-likelihood, Wasserstein distance), and compare over several seeds, since one run of a sampler is noisy. (L32)
- **Know whether your band includes the noise**: a credible interval for $\mu_{y|z}(\mathbf{x}^*)$ excludes it, a posterior predictive interval for $y^*$ includes it, and only the latter should contain 95% of new measurements. In scikit-learn, noise given through `alpha` is excluded from the predicted standard deviation, and noise learned with a White kernel is included. (L15)
- **Check the uncertainty locally, not only on average**: a single noise level can be right on average and wrong everywhere, too wide where the data are clean and too narrow where they are noisy. (L13)
- **A residual at a training point underestimates the noise there**, by the epistemic variance at that point: the model was fitted to that point's own noise. (L11, L13)
- **An optimizer goes where the model is least reliable**: with a constraint learned by a classifier, the best design sits on the boundary, where the classifier errs most. Ask for a probability, choose how sure you must be, and check that the probabilities are calibrated on data the classifier has not seen. (L21)
- **When the outcome is random, predict its distribution**: if a design is scored by the median of repeated runs, what matters is the probability that a run fails, not the label of one run. (L21)

### 7. Work with an AI coding agent

- **What is the same for every task goes in the instructions file** (packages, where files go, how to report); **what is specific to the task goes in the prompt** (the model, the data, what to plot). (L10)
- **Read the code the agent writes**: the documentation, and the agent itself, can explain it. (L10)
- **Check against something you know**, not against "the code runs": e.g. the normal equations, or "the training error cannot increase with the degree". (L10, L11, L15, L19, L20)
- **Pin every choice that can change a number you report**, including the randomness of the split. Read the agent's **Assumptions** and **open its files**: they may contain things that your prompt should have defined. (L10)
- **A team of agents is a graph**: each node is an agent with its own prompt, tools and model, and each edge says who may hand work to whom. Give each agent only the tools of its job: a literature reviewer that cannot run code, an analyst that cannot search the web. (L19, L20)
- **Have the agent write its method as code that a tool runs once**: the tool keeps the budget and the record, the agent cannot steer the run by hand, and you can rerun the code to judge it. (L20)
- **Alone or together is a decision**: independent agents keep their ideas apart; a shared record lets them learn, and herd (and agents acting at the same time can duplicate each other's experiments). Agents use the tools the statement asks for, not all the tools they have. (L20)
- **The statement is the specification**: state the objective, the inputs with bounds and units, the budget, and the deliverables. Do not fix a choice before the method that depends on it: a design pinned in the statement can block the method the agents find. (L19)
- **Let an agent find the method in the literature, and check its sources**: ask for the candidate methods, a recommendation and the papers it quoted; check that each quote is in its paper, and predict the result before you read it. (L19)
- **Put the experiment behind a tool**: the tool decides what an evaluation returns, refuses calls past the budget, and records each one. It does not hide its own code: an agent can read every file it reaches, including your notebook. To hide something, keep it where the agent cannot reach it. (L19)
- **The agent's own explanation, or its flag, is not a check.** The math is. (L10)
- **Explore a new method in a cycle**: state the need, try the obvious solution, find the key ideas in the literature (ask an agent for the map, and check that its references exist), understand how the method works, let the agent implement it, then predict the outcome and check it, including what the agent claims it did. (L18)

<!-- BEGIN INDEX (generated by Lectures/sync_field_guide.py: do not edit by hand) -->

## Index by lecture

- **Lecture 1**
    - An unknown is treated as a random variable (rv) *(concept: Probability)*
    - Joint, marginal and conditional distributions *(concept: Probability)*
    - Bayes' rule *(concept: Bayesian inference)*
- **Lecture 3**
    - Joint, marginal and conditional distributions *(concept: Probability)*
    - Moments *(concept: Probability)*
    - Change of variables *(concept: Probability)*
    - Credible, confidence and prediction intervals *(concept: Bayesian inference)*
- **Lecture 4**
    - Joint, marginal and conditional distributions *(concept: Probability)*
    - Gaussians are closed under the operations of Bayesian inference *(concept: Probability)*
    - Bayes' rule *(concept: Bayesian inference)*
- **Lecture 5**
    - Bayes' rule *(concept: Bayesian inference)*
    - The likelihood of i.i.d. data *(concept: Bayesian inference)*
    - Predictions come from the posterior predictive distribution (PPD) *(concept: Bayesian inference)*
    - Write the model down explicitly *(practice: Frame the problem)*
    - If you know nothing about an unknown, start with a Uniform prior *(practice: Frame the problem)*
- **Lecture 6**
    - Gaussians are closed under the operations of Bayesian inference *(concept: Probability)*
    - The likelihood of i.i.d. data *(concept: Bayesian inference)*
    - Predictions come from the posterior predictive distribution (PPD) *(concept: Bayesian inference)*
    - Credible, confidence and prediction intervals *(concept: Bayesian inference)*
- **Lecture 7**
    - Gaussians are closed under the operations of Bayesian inference *(concept: Probability)*
    - Predictions come from the posterior predictive distribution (PPD) *(concept: Bayesian inference)*
    - The prior matters with few data points, and fades away with many *(concept: Bayesian inference)*
    - Credible, confidence and prediction intervals *(concept: Bayesian inference)*
    - If you know nothing about an unknown, start with a Uniform prior *(practice: Frame the problem)*
- **Lecture 8**
    - A point estimate (MLE, MAP, posterior mean) replaces the posterior by a Dirac delta *(concept: Bayesian inference)*
    - Disentangling the aleatoric and epistemic uncertainties is difficult but possible *(practice: Quantify the uncertainty)*
    - The Bayesian PPD is useful for data scarce cases and when you need to estimate the epistemic uncertainty *(practice: Quantify the uncertainty)*
- **Lecture 9**
    - Supervised regression learns $p(\mathbf{y}|\mathbf{x})$ from data *(concept: Models)*
    - Linear models are linear in the parameters, not in the inputs *(concept: Models)*
    - Least Squares is the MLE with Gaussian noise *(concept: Models)*
    - Closed form or numerical optimization *(concept: Models)*
    - Write the model down explicitly *(practice: Frame the problem)*
    - Choose model structures such as basis functions, kernels or model architecture from what you know about the problem *(practice: Choose the model)*
    - With outliers, change the likelihood, not the prior *(practice: Choose the model)*
- **Lecture 10**
    - Judge a model on data it has not seen *(practice: Prepare the data)*
    - The model is your decision *(practice: Choose the model)*
    - Report error metrics on the test set, and know how to read them *(practice: Validate and select)*
    - What is the same for every task goes in the instructions file *(practice: Work with an AI coding agent)*
    - Read the code the agent writes *(practice: Work with an AI coding agent)*
    - Check against something you know *(practice: Work with an AI coding agent)*
    - Pin every choice that can change a number you report *(practice: Work with an AI coding agent)*
    - The agent's own explanation, or its flag, is not a check *(practice: Work with an AI coding agent)*
- **Lecture 11**
    - The expected error on unseen data is noise + bias$^2$ + variance *(concept: Generalization)*
    - Underfitting and overfitting; interpolation and extrapolation *(concept: Generalization)*
    - Raw polynomial features become ill-conditioned at high degree *(concept: Generalization)*
    - Interpolation is much easier than extrapolation *(practice: Frame the problem)*
    - Rescale the inputs (before building the basis) and, when useful, the outputs *(practice: Prepare the data)*
    - Never choose a model on its training error *(practice: Validate and select)*
    - Overfitting shows as a training error that keeps falling while the error on unseen data grows *(practice: Validate and select)*
    - Choose models and hyperparameters on validation data *(practice: Validate and select)*
    - Report error metrics on the test set, and know how to read them *(practice: Validate and select)*
    - A residual at a training point underestimates the noise there *(practice: Quantify the uncertainty)*
    - Check against something you know *(practice: Work with an AI coding agent)*
- **Lecture 12**
    - Most machine learning models are defined by the observation distribution and respective likelihood, prior distribution and the choice between calculating the point estimate or conducting Bayesian inference *(concept: Models)*
    - The shape of the prior matters *(concept: Models)*
    - Closed form or numerical optimization *(concept: Models)*
    - Curse of dimensionality *(concept: Generalization)*
    - What do you know about the noise? *(practice: Frame the problem)*
    - Rescale the inputs (before building the basis) and, when useful, the outputs *(practice: Prepare the data)*
    - The model is your decision *(practice: Choose the model)*
    - Many weights for few points *(practice: Choose the model)*
    - With outliers, change the likelihood, not the prior *(practice: Choose the model)*
    - Disentangling the aleatoric and epistemic uncertainties is difficult but possible *(practice: Quantify the uncertainty)*
- **Lecture 13**
    - Gaussians are closed under the operations of Bayesian inference *(concept: Probability)*
    - What do you know about the noise? *(practice: Frame the problem)*
    - When two unknowns depend on each other *(practice: Fit the model)*
    - Disentangling the aleatoric and epistemic uncertainties is difficult but possible *(practice: Quantify the uncertainty)*
    - Check the uncertainty locally, not only on average *(practice: Quantify the uncertainty)*
    - A residual at a training point underestimates the noise there *(practice: Quantify the uncertainty)*
- **Lecture 14**
    - The kernel trick *(concept: Models)*
    - A prior on the weights is a prior on functions, and the kernel is its covariance *(concept: Models)*
    - Non-parametric does not mean without coefficients *(concept: Models)*
    - Not every function is a kernel *(concept: Models)*
    - What do you know about the noise? *(practice: Frame the problem)*
    - Choose model structures such as basis functions, kernels or model architecture from what you know about the problem *(practice: Choose the model)*
    - Look at draws from the prior before fitting *(practice: Choose the model)*
- **Lecture 15**
    - Credible, confidence and prediction intervals *(concept: Bayesian inference)*
    - A prior on the weights is a prior on functions, and the kernel is its covariance *(concept: Models)*
    - Not every function is a kernel *(concept: Models)*
    - What do you know about the noise? *(practice: Frame the problem)*
    - Interpolation is much easier than extrapolation *(practice: Frame the problem)*
    - Know whether your band includes the noise *(practice: Quantify the uncertainty)*
    - Check against something you know *(practice: Work with an AI coding agent)*
- **Lecture 16**
    - Gaussian processes are expensive *(concept: Generalization)*
    - Rescale the inputs (before building the basis) and, when useful, the outputs *(practice: Prepare the data)*
    - Read the optimizer's warnings *(practice: Fit the model)*
- **Lecture 17**
    - Bayesian model selection applies Bayes' rule level by level *(concept: Bayesian inference)*
    - The marginal likelihood balances data fit and complexity *(concept: Bayesian inference)*
    - Hyperparameter or model structure *(concept: Models)*
    - Choose hyperparameters by maximizing the marginal likelihood *(practice: Fit the model)*
    - With few data, do not trust one optimum of the marginal likelihood *(practice: Fit the model)*
- **Lecture 18**
    - Design the experiments for the dimension and the budget *(practice: Frame the problem)*
    - Let one `ExperimentData` travel through the process *(practice: Frame the problem)*
    - Explore a new method in a cycle *(practice: Work with an AI coding agent)*
- **Lecture 19**
    - Find which inputs matter with a sensitivity analysis *(practice: Frame the problem)*
    - Check against something you know *(practice: Work with an AI coding agent)*
    - A team of agents is a graph *(practice: Work with an AI coding agent)*
    - The statement is the specification *(practice: Work with an AI coding agent)*
    - Let an agent find the method in the literature, and check its sources *(practice: Work with an AI coding agent)*
    - Put the experiment behind a tool *(practice: Work with an AI coding agent)*
- **Lecture 20**
    - Run independent experiments in parallel *(practice: Frame the problem)*
    - Let one `ExperimentData` travel through the process *(practice: Frame the problem)*
    - Compare many models or methods as one experiment *(practice: Validate and select)*
    - Judge methods, not runs *(practice: Validate and select)*
    - Check against something you know *(practice: Work with an AI coding agent)*
    - A team of agents is a graph *(practice: Work with an AI coding agent)*
    - Have the agent write its method as code that a tool runs once *(practice: Work with an AI coding agent)*
    - Alone or together is a decision *(practice: Work with an AI coding agent)*
- **Lecture 21**
    - Know how each row of your data was made *(practice: Frame the problem)*
    - Report the best experiment you already have *(practice: Validate and select)*
    - A test error inside the data says nothing outside it *(practice: Validate and select)*
    - An optimizer goes where the model is least reliable *(practice: Quantify the uncertainty)*
    - When the outcome is random, predict its distribution *(practice: Quantify the uncertainty)*
- **Lecture 22**
    - An unknown is treated as a random variable (rv) *(concept: Probability)*
    - Classification predicts a category *(concept: Models)*
    - Underfitting and overfitting; interpolation and extrapolation *(concept: Generalization)*
    - Raw polynomial features become ill-conditioned at high degree *(concept: Generalization)*
    - Judge a classifier by more than its accuracy *(practice: Validate and select)*
    - Know what your test set can resolve *(practice: Validate and select)*
- **Lecture 23**
    - An unknown is treated as a random variable (rv) *(concept: Probability)*
    - Logistic regression is built like linear regression, with a different observation distribution *(concept: Models)*
- **Lecture 24**
    - An unknown is treated as a random variable (rv) *(concept: Probability)*
    - Closed form or numerical optimization *(concept: Models)*
    - Logistic regression is built like linear regression, with a different observation distribution *(concept: Models)*
    - In classification the noise is the Bernoulli draw itself *(concept: Models)*
    - Perfectly separable classes make the MLE weights grow without bound *(practice: Fit the model)*
- **Lecture 25**
    - A generative classifier models the inputs too *(concept: Models)*
    - Generative or discriminative *(practice: Choose the model)*
- **Lecture 26**
    - In a convex problem every local minimum is global *(concept: Models)*
    - Judge an optimizer over many repetitions, for a fixed budget of evaluations *(practice: Fit the model)*
- **Lecture 27**
    - Gradient descent is as slow as the problem is badly scaled *(practice: Fit the model)*
- **Lecture 28**
    - Get gradients by automatic differentiation when you have the code of the function *(practice: Fit the model)*
    - Choose the optimizer by the dimension, the noise and the landscape *(practice: Fit the model)*
- **Lecture 29**
    - A neural network is a regression or classification model whose basis functions are learned *(concept: Models)*
- **Lecture 30**
    - A neural network is the same Bayesian model as always *(concept: Models)*
- **Lecture 31**
    - Train a neural network on held-out data and over several seeds *(practice: Fit the model)*
    - Pair a deep network's activation with its initialization *(practice: Fit the model)*
- **Lecture 32**
    - When the posterior has no closed form, sample it *(concept: Bayesian inference)*
    - A network's plug-in PPD has no epistemic uncertainty *(practice: Fit the model)*
    - Check that a sampler has converged before trusting its samples *(practice: Quantify the uncertainty)*
    - When the noise changes with the input, model it and keep the two uncertainties apart *(practice: Quantify the uncertainty)*

<!-- END INDEX -->
