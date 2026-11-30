# Reinforcement Learning

## 1#Intro Of Reinfocement Learning

### What makes reinforcement learning different from other machine learning paradigms?

### Why RL is defined as sequential decision making?
- Goal: select actions to maximise total future reward
- Actions may have long term consequences
- Reward may be delayed 
- It may be better to sacrifice immediate reward to gain more long-term reward

#### One shot vs Sequential decision making
- **One shot(Non-Sequential)**
  - In classical ML (say, supervised learning), decisions are one-shot `Ex: Input → Predict → Done`
  - Your prediction does not affect the next image
  - Each sample is independent
- **Sequential Decison Making:**
  - Decision now → changes the future → affects all later rewards.
  - Each action changes the data you will observe next.

### Reward
All goals can be described by the maximisation of expected cumulative reward.
- A reward $R_t$ is a scalar feedback signal
- Indicates how well agent is doing at step t
- The agent’s job is to maximise cumulative reward

### History:
The `History` is the sequence of observations, actions or rewards.
$$H_t=O_1, A_1, R_1, \cdot \cdot \cdot, O_t, A_{t-1}, R_t$$
1. All obserable variables up to time `t`
2. What happens next depend on history:
   1. The agent select action
   2. The environment selects observations/rewards.

### State:
State is the information used to determine what happens next. Generally, state is a function of the history. $S_t= f(H_{t})$

#### Environment State $S^{e}_t$:
The environment State is environment's private representation.
1. Contain all necessary informations that determine what happens next`(observations, rewards)` from the environment perspective.
2. Generally not visible to agent. For example, robots are walking on a road, it does not know the road's building process.
3. If $S^{e}_t$ visible, it may contain irrelevant informations.

#### Agent State $S^{a}_t$:
The agent state is the agent's internal reprentation.
1. We store some information which determines what action the agent will pick.
2. It is our decision what information we will store and this informations use by RL algorithm
3. It can be any function of history and the `Agent` has the full control over this function. $S^{a}_t=f(H_t)$

#### Information State`(Markov State)`:
An information state contains all information from the history. The Markov Property basically says that the probability of next state($S_{t+1}\mid S_t$) conditioned current state is the same of probability of the next state if showed all the previous states ($S_{t+1}\mid S_1,\cdot \cdot \cdot, S_t$).

1. A state $S_t$ is Merkov if and only if $\mathbb {P}[S_{t+1} \mid S_t] = \mathbb {P}[S_{t+1} | S_1, ..., S_t]$
2. Future is `independent` for the past, given the `present`. $H_{1: t}\to S_t \to H_{t+1:\infty}$
3. Once the state is know, the history may be thrown away.
4. The state is sufficient of the future.
5. $S^{e}_{t} \text { and } H_t$ is Markov.

#### Fully Obserable Environements:
Agent directly observes Environent State. Formally, this is a `Markov decision process(MDP)`
- $$O_t=S^{a}_t=S^{e}_t$$
- Agent state = environment state = information state

#### Partially Obserable Environment
Agent indirectly observes environment.Formally, this is a `partially obserable Markov decision process(POMDP)` $S^{a}_t\neq S^{e}_t$.

- A robot with camera vision isn’t told its absolute location
- A trading agent only observes current prices
- A poker playing agent only observes public cards.
1. Agent must constract its own state reprentation.
   1. Keep track complete histoy. $S^{a}_t=H_t$
   2. Beliefs of environmental state. $S^{a}_t=(\mathbb{P}[S^{e}_t=s_1],\cdot \cdot \cdot, [S^{e}_t=s_n])$. This whole `vector` of probabilites defines the state.
   3. Recurrent Neural Network. $S^{a}_t=\sigma(S^{a}_{t-1}W_s+O_t W_0)$


----
#### Questions
##### How to check is it a The Markov Property?
- The future depends only on the present state, not on how we got here.
- Find Two Different Histories that Lead to SAME Current State.
- Check if Future Distribution is the SAME for Both Histories.

##### How do you make a non-Markov process Markov?
##### How to make a POMDP to a Markov?
##### What's the difference between partially observable and non-Markov?
##### Why do we care about Markov property practically?
##### Why environment state and full history markov?

### Major Components of RL Agent:
1. Policy : agent’s behaviour function
2. Value Function : how good is each state and/or action
3. Model: agent’s representation of the environment

#### 1.Policy $\pi$
A strategy used by agent to determine the next action based on the current state. On the other a policy is rule used by an agent to decide what action to take. $a_t=\mu (s_t)$ or $a_t=\pi (.\mid s_t)$
1. A policy fully defines the behaviors of an agent
2. MDP polices depend on the current state(not the history)
3. Policies are stationary(time-independent)
$$A_t\sim \pi(.|S_t), \forall t>0 $$
4. Given an MDP $\mathcal {M} = \langle \mathcal{S,A,P,R,\gamma} \rangle $ and a policy $\pi$
   - The state sequence $S_1, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}} \rangle $
   -  The state and Reward sequence $S_1,R_2, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}, R^{\pi}, \gamma} \rangle $
   -  where
$$\mathcal {P^{\pi}_{ss'}}=\mathcal{\sum_{a \in A} \pi(a|s)P^{a}_{ss'}}$$
$$\mathcal {R^{\pi}_{s}}=\mathcal{\sum_{a \in A} \pi(a|s)R^{a}_{s}}$$

##### Deterministic Policy: $\pi(s)$
maps each state to a single action with certaity. $\pi: S \to A$ and $s\in S \text{ and } a\in A$. 

##### Stochastic Policy: $\pi(a\mid s)$
maps each state to a probability distribution over actions.
$$\pi(a\mid s)=\mathbb P[A_t=a\mid S_t=s]$$
   1. Categorial Policy: Categorical Policy is used in descrete action spaces like the way for a classifier, so there will be a final linear layer that will give us logits for each action, followed by a `softmax` to convert the logit into probabilities. Log-Likelihood the last layer of probabilites as $p_{\theta}(s)$. The log-likelihood for an action `a` can then optinin by the indexing into the vector. $\log \pi_{\theta}(a\mid s)=\log [P_{\theta}(s)]_a$
   1. Gaussian Policy: A multivariate Gaussian distribution(normal distribution) is described by a mean vector $(\mu)$ and covarience matrix $(\sum)$. `In Gaussian distribution matrix has entries on the diagoanl, therby we can reopresent it by a vector.`
      1. First way: There is a single vector of log standard deviations, $\log \sigma$ which is not a function of state, rather a standalone parameter.
      2. Second way: There is a neural network that maps from states to log standard deviations, $\log \sigma_{\theta}(s)$. It may optionally share some layers with the mean network.
      3. **Sampling:**

#### 2.Value function(On policy Value function) 
The value function`(State Value function)` representing the expected culumatiive reward that an agent can acheive starting from a given `state(S)` following a particular policy($\pi$) from `state(S)`.

$$V^{\pi}(s) = \mathbb{E}[\sum_{t\geq 0} \gamma^{t}r_t \mid s_o=s,\pi ]$$
$$V^{\pi}(s) = \mathbb{E_{\pi}}[R_{t+1} + \gamma R_{t+2} +\gamma^{2}R_{t+3}+ \cdot \cdot \mid s_o=s,\pi ]$$
where,
- $\mathbb{E}$ denotes the expected value under the policy $\pi$
- $\sum_{t\geq 0} \gamma^{t}r_t$ is the total discounted reward from tim step `t`
- $\gamma$ is the discounted factor, $0\leq \gamma \le1$
- $r_t$ is the reward received after taking an action at time step `t`
- $s_0$ is the state at time `t`

#### 3#Model
Model isn't the Environment itself, but it predicts what the environment will do next to help make a plan. It can be done by two ways-
1. Transitions: $\mathcal P $ predicts the next state or predicts the dynamics of the environment. For example, a helicapter shifts the right angle and wind comes from the same directions, the helicapter will move towards the oppsotion of winds, this is dynamic environment. So, model should be dynamics. $\mathcal P^{a}_{ss^{\prime}}=\mathbb P[S^{\prime}=s^{\prime}\mid S=s, A=a]$
   
2. Reward $\mathcal R$: Predict the next-immediate return. For example, the helicapter will get rewarded 1 points for staying alive. $\mathcal R^{a}_{s}=\mathbb E[R \mid S=s, A=a]$

### Categorizing RL agents:
1. Value Based:
   1. No policy
   2. Value Function
2. Policy Based
   1. Policy
   2. No value Function
3. Actor Critic
   1. Policy
   2. Valu Function

#### Learning and Planning
There are two fundamental Problem:

1. ***Reinforcement Learning:***
   - The environment is `initially unknown`.
   - The agent interacts with the environment and figure out the best way to behave with this environment and maximize the reward. For example- `Atari` game.


2. ***Planning:***
   - A model of the `environment is known`.
   - The agent performs computations with its model(without external iteractions). For example, we tell all rules of the certain games to Agent.
   - So agent will take times for computation for the best reward.

***Note:*** To work with `RL` first learn how environment is works, then do planning. These two things are linked together but they are seperated by problem setup.

#### Expolration and Exploitation
**Exploration:** Expolaration finds more information about the environment.

**Exploitation:** Exploitation exploits known information to maximize reward.

**Example:** `Resturant Selection`
1. `Expoloration:` Try a new resturant.
2. `Exploitation:` Go to your favourite resturant.


#### Prediction and Control
- **Prediction:** evaluate the future
  - Given a policy
- **Control:**
  - Find the best policy

### Questions:
1. What is the value function for the uniform random policy?
2. What is the optimal value function over all possible policies?
3. What is the optimal policy?

## 2#Markov Decision Process`(MDPs)`
Markove decision process formally describe an environment for reinforcement learning.
- Environment is fully observable- all relevent informations of the environment are presented to `Agent`
- The current state completely characterises the process.
- all problems can be formalized as `MDPs`.
  - Optimal control deals with continuos MDPs- how an octopas will swim in fluid.
  - Partially obserable problems can be converted into MDPs
  - `Bandits(Expoloration Expolitation dilemma in RL-> agents will get set of actions and get some reward for that action)` are MDPs with one state.

### Markov Property:
A state $\mathcal S_t$ is Merkov if and only if $$\mathbb {P}[S_{t+1} \mid S_t] = \mathbb {P}[S_{t+1} | S_1, ..., S_t]$$

1. Future is `independent` for the past, given the `present`. $H_{1: t}\to S_t \to H_{t+1:\infty}$
   - $H_{1:t}$ (The Past): this is the complete history form `1` to upto time `t`
   - $S_t$ (The Present): Current state at time `t`
   - $H_{t+1:\infty}$ (The Future): This represents everything that will happen from the next second until the end of time.
2. Once the state is know, the history may be thrown away.
3. The state is sufficient of the future.
4. $S^{e}_{t} \text { and } H_t$ is Markov.

---

### State Transition Matrix $\mathcal P$
State transition matrix $\mathcal P$ defines transition probabilities from all states `s` to all successor states $s^{\prime}$
- For a Markov state `s` and successor state $S^{\prime}$ , the state transition probability is defined by
- $$\mathcal {P_{{ss^{\prime}}}}= \mathbb{P}[S_{t+1}=s^{\prime}\mid S_t=s]$$
$$\mathcal{p} = \begin{bmatrix} \mathcal{p_{11}} & \ldots& \mathcal{p_{1n}}\\
\vdots & & \\
\mathcal{p_{n1}}& \ldots& \mathcal{p_{nn}}
\end{bmatrix} $$
- `where each row of matrix sums to 1`

---
### Markov Process $\langle \mathcal{S,P} \rangle$
A Markov process is a memoryless random process, i.e. a sequence of random states S1, S2, ... with the Markov property.<br>
A Markov Process (or Markov Chain) is a tuple $\langle \mathcal{S,P} \rangle$
- S is a (finite) set of states
- P is a state transition probability matrix, $ {P}_{ss^{\prime}} = \mathbb {P}[S_{t+1}= s^{\prime} | S_t= s]$

<p align="center"><img width="80%" src="./assets/markov-process.png" /></p>

---
#### Markov Reward Process $\langle \mathcal{S,P, {\color{red}R} , {\color{red}\gamma}} \rangle$
A Markov reward process is a Markov chain with values. <br>
A Markov Reward Process is a tuple $\langle \mathcal{S,P, {\color{red}R} , {\color{red}\gamma}} \rangle$
- S is a (finite) set of states
- P is a state transition probability matrix, $ {P}_{ss^{\prime}} = \mathbb {P}[S_{t+1}= s^{\prime} | S_t= s]$
- R is a reward function, $R_s = E [R_{t+1} | S_t = s]$
- γ is a discount factor, $γ ∈ [0, 1]$

---
#### Return $\mathcal {G_t}$:
Total discounted reward from time-step t is called Return.
$$\mathcal{G_t}=R_{t+1}+ \gamma R_{t+2} + \gamma^{2} R_{t+3}+\cdots = \sum^{\infty}_{k=0} \gamma^{k}R_{t+k+1} $$

- This values immediate reward above delyed reward.
  - $\gamma \text{ close to 0 leads to }$ `myopic` evaluation.
  -  $\gamma \text{ close to 1 leads to }$ `far-sighted` evaluation.

for t=1, k=T-2
$$\mathcal{G_1}=R_{2}+ \gamma R_{3} + \gamma^{2} R_{4}+\cdots = \sum^{\infty}_{T\geq 2} \gamma^{T-2}R_{T} $$

<p align="center"><img width="80%" src="./assets/MRP_1.png" /></p>
<p align="center"><img width="80%" src="./assets/MRP_2.png" /></p>


##### Why discount?
Most Markov reward and decision processs are discounted.
1. Mathematically convenient to discount rewards
2. Avoids infinite returns in cyclic Markov processes
3. Uncertainty about the future may not be fully represented
4. If the reward is financial, immediate rewards may earn more interest than delayed rewards
5. Animal/human behaviour shows preference for immediate reward
6. It is sometimes possible to use undiscounted Markov reward
processes (i.e. **$\gamma = 1$**), e.g. if all sequences terminate.
---

```python
from dataclasses import dataclass
from enum import Enum
import numpy as np

SHAPE = (4, 4)
GAMMA = 1

@dataclass(frozen=True)
class State:
    r: int
    c: int


class Action(Enum):
    NORTH = (-1, 0)
    SOUTH = (1, 0)
    WEST = (0, -1)
    EAST = (0, 1)


TERMINAL_STATES = {State(0, 0), State(3, 3)}

def state_to_index(s: State) -> int:
    return s.r * SHAPE[1] + s.c

def get_next_state(s: State, a: Action) -> State:
    if s in TERMINAL_STATES:
        return s

    dr, dc = a.value

    next_r = s.r + dr
    next_c = s.c + dc

    if 0 <= next_r < SHAPE[0] and 0 <= next_c < SHAPE[1]:
        return State(next_r, next_c)

    return s

# state transition matrix under a policy
def build_transition_matrix():
    n_states = SHAPE[0] * SHAPE[1]   # 16
    P = np.zeros((n_states, n_states))

    for r in range(SHAPE[0]):
        for c in range(SHAPE[1]):
            state = State(r, c)
            i = state_to_index(state)

            # terminal state stays in itself
            if state in TERMINAL_STATES:
                P[i, i] = 1.0
                continue

            # random policy: 0.25 each action
            for action in Action:
                next_state = get_next_state(state, action)
                j = state_to_index(next_state)

                P[i, j] += 1 / len(Action)

    return P
build_transition_matrix()
```

```text
# Output:
array([[1.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.25, 0.25, 0.25, 0.  , 0.  , 0.25, 0.  , 0.  , 0.  , 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.25, 0.25, 0.25, 0.  , 0.  , 0.25, 0.  , 0.  , 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.  , 0.25, 0.5 , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.25, 0.  , 0.  , 0.  , 0.25, 0.25, 0.  , 0.  , 0.25, 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.25, 0.  , 0.  , 0.25, 0.  , 0.25, 0.  , 0.  , 0.25, 0.  ,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.  , 0.25, 0.  , 0.  , 0.25, 0.  , 0.25, 0.  , 0.  , 0.25,
        0.  , 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.25, 0.25, 0.  , 0.  , 0.  ,
        0.25, 0.  , 0.  , 0.  , 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.  , 0.25, 0.25, 0.  ,
        0.  , 0.25, 0.  , 0.  , 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.25, 0.  , 0.25,
        0.  , 0.  , 0.25, 0.  , 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.25, 0.  ,
        0.25, 0.  , 0.  , 0.25, 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  , 0.25,
        0.25, 0.  , 0.  , 0.  , 0.25],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.25, 0.  , 0.  ,
        0.  , 0.5 , 0.25, 0.  , 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.25, 0.  ,
        0.  , 0.25, 0.25, 0.25, 0.  ],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.25,
        0.  , 0.  , 0.25, 0.25, 0.25],
       [0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  , 0.  ,
        0.  , 0.  , 0.  , 0.  , 1.  ]])
```

#### Value Function `V(s)`:
The value function `V(s)` gives the long-term values of state `s`. The state value function V(s) of an MRP is the **expected return $(\mathbb{E})$** starting from state s.
$$\mathcal v(s)=\mathbb {E}[G_t| S_t=s]$$
$$\mathcal{G_1}=R_{2}+ \gamma R_{3} + \gamma^{2} R_{4}+\cdots = \sum^{\infty}_{T\geq 2} \gamma^{T-2}R_{T} $$


<p align="center"><img width="80%" src="./assets/SVF_1.png" /></p>

- v(Sleep) =0+0(1.0×0)=0
- v(Pass) =10+0(1.0×0)=10
- v(Pub) =1+0(0.2×v(C1)+0.4×v(C2)+0.4×v(C3))=1
- v(FB) =−1+0(0.1×v(C1)+0.9×v(FB))=−1
- v(C3) =−2+0(0.6×v(Pass)+0.4×v(Pub))=−2
- v(C2) =−2+0(0.8×v(C3)+0.2×v(Sleep))=−2
- v(C1) =−2+0(0.5×v(C2)+0.5×v(FB))=−2

---
<p align="center"><img width="80%" src="./assets/SVF_2.png" /></p>


- v(Sleep) =0+0.9(1.0×0)=0
- v(Pass) =10+0.9(1.0×0)=10
- v(Pub) =1+0.9(0.2×−5.0+0.4×0.9+0.4×4.1)=1+0.9(1.0)=1.9
- v(FB) =−1+0.9(0.1×−5.0+0.9×−7.6)=−1+0.9(−7.34)=−7.606≈−7.6
- v(C3) =−2+0.9(0.6×10+0.4×1.9)=−2+0.9(6.76)=4.084≈4.1
- v(C2) =−2+0.9(0.8×4.1+0.2×0)=−2+2.952=0.952≈0.9
- v(C1) =−2+0.9(0.5×0.9+0.5×−7.6)=−2+0.9(−3.35)=−5.015≈−5.0
---
<p align="center"><img width="80%" src="./assets/SVF_3.png" /></p>

**Example 3: γ=1 (The Far-Sighted Case)**<br>
When γ=1, future rewards are not discounted at all. This is possible here because the process eventually terminates in the "Sleep" state.
1. v(Sleep) =0+1.0(1.0×0)=0
2. Step 2: Calculate "Pass".
  * v(Pass)=10+1.0(0)=10.
3. v(Pub) =1+1.0(0.2×−13+0.4×1.5+0.4×4.3)=1+(−0.28)=0.72≈0.8
4. Calculate Fb:
   * v(FB)=−1+1.0(0.9×v(FB)+0.1×v(C1))
   * v(FB) =−1+1.0(0.1×−13+0.9×−23)=−1+(−22)=−23
5. Calculate "Class 3":
   * v(C3)=−2+1.0(0.6×v(Pass)+0.4×v(Pub))
   * v(C3)=−2+(0.6×10)+(0.4×0.8)=−2+6+0.32=4.32≈4.3.
6. Calculate "Class 2".
   * v(C2)=−2+1.0(0.8×v(C3)+0.2×v(Sleep))
   * v(C2)=−2+(0.8×4.3+0.2×0)=−2+3.44=1.44≈1.5.
7. v(C1) =−2+1.0(0.5×1.5+0.5×−23)=−2+(−10.75)=−12.75≈−13

### Bellman Equation for MRPs:
The Bellman equation is a fundamental concept in Reinforcement Learning that provides a recursive decomposition of the value function. It states that the value of a state under a particular policy $(\pi)$ can be decomposed into the `immediate reward` $R_{t+1}$  `plus the discounted value of a subsequent state` $\gamma \mathcal{v(S_{t+1})}$.

$$\mathcal v(s)=\mathbb {E}[G_t| S_t=s]$$

$$=\mathbb {E}[R_{t+1}+ \gamma R_{t+2} + \gamma^{2} R_{t+3}+\cdots | S_t=s ]$$

$$=\mathbb {E}[R_{t+1}+ \gamma (R_{t+2} + \gamma R_{t+3}+\cdots) | S_t=s ]$$
$$=\mathbb {E}[R_{t+1}+ \gamma \mathcal{G_{t+1}} | S_t=s ]$$
$$=\mathbb {E}[R_{t+1}+ \gamma \mathcal{v_{(S_{t+1})}} | S_t=s ]$$

$$v(s) = R_s + \gamma \sum_{s' \in S} P_{ss'} v(s')$$

---
<p align="center"><img width="80%" src="./assets/bellman-eqa.png" /></p>

Based on the transition probabilities and state values
- $ v(\text{Sleep}) = 0 + 1.0 \times (1.0 \times 0) = 0 $

- $ v(\text{Pass}) = 10 + 1.0 \times (1.0 \times 0) = 10 $

- $ v(\text{Class 3}) = -2 + 1.0 \times (0.6 \times 10 + 0.4 \times 0.8) = -2 + 6 + 0.32 = 4.32 \approx 4.3 $

- $ v(\text{Class 2}) = -2 + 1.0 \times (0.8 \times 4.3 + 0.2 \times 0) = -2 + 3.44 = 1.44 \approx 1.5 $

- $ v(\text{Class 1}) = -2 + 1.0 \times (0.5 \times 1.5 + 0.5 \times -23) = -2 + (0.75 - 11.5) = -12.75 \approx -13 $

- $ v(\text{Facebook}) = -1 + 1.0 \times (0.9 \times -23 + 0.1 \times -13) = -1 + (-20.7 - 1.3) = -23 $

- $ v(\text{Pub}) = 1 + 1.0 \times (0.2 \times -13 + 0.4 \times 1.5 + 0.4 \times 4.3) = 1 + (-2.6 + 0.6 + 1.72) = 0.72 \approx 0.8 $


#### ***`Bellman Equation Matrix Form:`***
The Bellman equation can be expressed concisely using matrices, $$\mathcal{v}=\mathcal{R+\gamma Pv}$$
- where v is a column vector with one entry per state

$$\begin{bmatrix} v(1)\\\vdots\\v(n)\end{bmatrix} =
\begin{bmatrix} R_1\\\vdots\\R_n\end{bmatrix}
+
\gamma \begin{bmatrix} \mathcal{p_{11}} & \ldots& \mathcal{p_{1n}}\\
\vdots & & \\
\mathcal{p_{n1}}& \ldots& \mathcal{p_{nn}}
\end{bmatrix}
\begin{bmatrix} v(1)\\\vdots\\v(n)\end{bmatrix}
 $$
 - It is linear equation.
 - It can be solved directly:
  $$\mathcal{v}=\mathcal{R+\gamma Pv}$$
  $$\mathcal{R}=\mathcal{(I-\gamma P)v}$$
  $$\mathcal{v}=\mathcal{(I-\gamma P)^{-1}R}$$
- Computational complexity is $O(n^3)\text{ for n states}$
- Dirrect solution only possible for small MRPs
- Iterative methods for large MRPs
  - Dynamic Programming
  - Monte-Carlo evaluation
  - Temporal-Difference learning

---
$\mathbf{R} = \begin{bmatrix} R_{C1} \\ R_{C2} \\ R_{C3} \\ R_{\text{Pass}} \\ R_{\text{Pub}} \\ R_{\text{FB}} \end{bmatrix} = \begin{bmatrix} -2 \\ -2 \\ -2 \\ 10 \\ 1 \\ -1 \end{bmatrix}$

$P = \begin{bmatrix}
0 & 0.5 & 0 & 0 & 0 & 0.5 \\
0 & 0 & 0.8 & 0 & 0 & 0 \\
0 & 0 & 0 & 0.6 & 0.4 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0.2 & 0.4 & 0.4 & 0 & 0 & 0 \\
0.1 & 0 & 0 & 0 & 0 & 0.9
\end{bmatrix}$

$I = \begin{bmatrix}
1 & 0 & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}$

$
I - P = \begin{bmatrix}
1 & -0.5 & 0 & 0 & 0 & -0.5 \\
0 & 1 & -0.8 & 0 & 0 & 0 \\
0 & 0 & 1 & -0.6 & -0.4 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
-0.2 & -0.4 & -0.4 & 0 & 1 & 0 \\
-0.1 & 0 & 0 & 0 & 0 & 0.1
\end{bmatrix}
$

$(I - P)^{-1} \approx 
\begin{bmatrix}
1 & 0.5 & 0.4 & 0.24 & 0.16 & 0.5 \\
0 & 1 & 0.8 & 0.48 & 0.32 & 0 \\
0 & 0 & 1 & 0.6 & 0.4 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0.2 & 0.5 & 0.6 & 0.36 & 1.24 & 0.1 \\
0.1 & 0.05 & 0.04 & 0.024 & 0.016 & 1.1
\end{bmatrix}$

$(I - P)^{-1} \cdot \mathbf{R} \approx 
\begin{bmatrix}
1 & 0.5 & 0.4 & 0.24 & 0.16 & 0.5 \\
0 & 1 & 0.8 & 0.48 & 0.32 & 0 \\
0 & 0 & 1 & 0.6 & 0.4 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0.2 & 0.5 & 0.6 & 0.36 & 1.24 & 0.1 \\
0.1 & 0.05 & 0.04 & 0.024 & 0.016 & 1.1
\end{bmatrix}
\begin{bmatrix}
-2 \\ -2 \\ -2 \\ 10 \\ 1 \\ -1
\end{bmatrix}
= \begin{bmatrix}
-13 \\ 1.5 \\ 4.3 \\ 10 \\ 0.8 \\ -23
\end{bmatrix}$

$\mathbf{v} = \begin{bmatrix} v(C1) \\ v(C2) \\ v(C3) \\ v(\text{Pass}) \\ v(\text{Pub}) \\ v(\text{FB}) \end{bmatrix} = \begin{bmatrix} -13 \\ 1.5 \\ 4.3 \\ 10 \\ 0.8 \\ -23 \end{bmatrix}$

### Markov Decision Process $\mathcal (S, A, R, P, \gamma)$
A `Markov decision process(MDP)` is `Markov Reward Process` with decisions. It is an environment in which all states are Markov.

- `S:` set of possible state

- `A:` a finite set of possible action
  
- `P:` state transition probability matrix $\mathcal (P)$ : distribution over next state given `(state, action)` pair $\mathcal P(s^{\prime}\mid s,a)$  or $\mathcal {P^{a}_{ss^{\prime}}} = \mathbb P [S_{t+1}=s'| S_t=s, A_t=a]$ probablility from `state s` to **$s^{\prime}$**
  - $\mathcal P(s^{\prime}\mid s,a)$ or ${\mathcal P^{a}_{ss^{\prime}}} = \mathbb P [S_{t+1}=s'| S_t=s, A_t=a]$
  
- **`Reward: `** $\mathcal R$ is reward function, $\mathcal {R^{a}_{s}}=\mathbb E [R_{t+1}| S_t = s, A_t=a]$ 
- $\gamma$: discounted factor; $\gamma \in [0,1]$

#### Policy: $\pi$
A strategy used by agent to determine the next action based on the current state. On the other a policy is rule used by an agent to decide what action to take. $a_t=\mu (s_t)$ or $a_t=\pi (.\mid s_t)$
1. A policy fully defines the behaviors of an agent
2. MDP polices depend on the current state(not the history)
3. Policies are stationary(time-independent): $\large A_t\sim \pi(.|S_t), \forall t>0 \large$
   1.  $(A_t)$ : It indicates that the action taken at a specific time $(A_t)$ is not necessarily deterministic; instead, it is chosen based on the probabilities defined by the policy $(\pi)$
   2.  $\pi(⋅∣S_t)$: It represents the probability distribution over all possible actions given the current state $S_t$
   3.  $\forall t > 0$: Whether the agent is at the very first step (t=1) or the millionth step (t=1,000,000), the probability of taking a specific action in a specific state remains exactly the same.
4. Given an MDP $\mathcal {M} = \langle \mathcal{S,A,P,R,\gamma} \rangle $ and a policy $\pi$
   - The state sequence $S_1, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}} \rangle $
   -  The state and Reward sequence $S_1,R_2, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}, R^{\pi}, \gamma} \rangle $
   -  where
      - $\mathcal {P^{\pi}_{ss'}}=\mathcal{\sum_{a \in A} \pi(a|s)P^{a}_{ss'}}$
        - $\pi(a|s)$ is your behavior: What is the chance you actually take action a. $\pi(Facebook∣Class 1)=.5$
        - $P^{a}_{ss'}$ : is the physics of the world- If you take action a, what is the chance you end up in state $s^{\prime}$
      - $\mathcal {R^{\pi}_{s}}=\mathcal{\sum_{a \in A} \pi(a|s)R^{a}_{s}}$
        -  If your policy in Class 3 is a uniform random one (π=0.5) where you either Study (R=+10) or go to the Pub (R=+1), your average immediate reward for that state is $(0.5×10)+(0.5×1)=5.5$

---
<p align="center"><img width="80%" src="./assets/MRP_1.png" /></p>

#### Value Function(State-value function) in MDPs $(v_{\pi}(s))$:
The state-value function $v_{\pi}(s)$ of an `MDP` is the expected return starting from `state s` and then following policy $\pi$
$$\mathcal v_{\pi}(s)=\mathbb {E_{\pi}}[G_t| S_t=s]$$

**Bellman Expectation equation for value function in MDPs**
$$v_{\pi}(s)=\mathbb {E_{\pi}}[R_{t+1}+ \gamma \mathcal{v_{\pi}(S_{t+1})} | S_t=s ]$$

#### Action-value function in MDPs $(q_{\pi}(s,a))$
The action-value function $(q_{\pi}(s,a))$ is the expected return starting from state s, taking action s, and then folowing the policy $\pi$
$$\mathcal q_{\pi}(s,a)=\mathbb {E_{\pi}}[G_t| S_t=s, A_t=a]$$

**Bellman Expectation equation for action-value function in MDPs**
$$q_{\pi}(s,a)=\mathbb {E_{\pi}}[R_{t+1}+ \gamma \mathcal{q_{\pi}(S_{t+1},A_{t+1})} | S_t=s, A_t=a ]$$

#### Relationship between $v_{\pi}(s) \text{ vs } q_{\pi}(s,a)$ :
From s to subsequent state by taking some action the action value
$$v_{\pi}(s)=\sum_{a\in A}\pi(a|s)q_r(s,a)$$
$$q_{\pi}(s,a)=\mathcal {R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_r(s')}$$

$$v_{\pi}(s)=\mathcal{ \sum_{a\in A} \pi(a|s)(R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_r(s'))}$$
$$\gamma \sum_{s'\in S}P^{a}_{ss'}v_r(s') =\gamma {(
    P^{a}_{s's'_1}v_r(s'_1)+ P^{a}_{s'_1 s'_2}v_r(s'_2) 
    )}$$

$$q_{\pi}(s,a)=\mathcal {R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}\sum_{a'\in A}\pi(a'|s')q_r(s',a')}$$


---


**Bellman Equation Matrix Form:**
$$v_r=\mathcal{R^{\pi} +\gamma P^r v_r}$$
$$v_r=\mathcal{(I-\gamma P^r )^{-1} R^{\pi} }$$

---
<p align="center"><img width="80%" src="./assets/qa.png" /></p>

According to beellman equation of $v_{\pi}(s)=\sum_{a\in A}\pi(a|s)q_r(s,a)$
1. Action-Value for "Study" $(q_{\pi}(C3,Study))$
This represents the expected return starting from Class 3 and choosing to study.
   - Values: The immediate reward (R) is +10, and it leads directly to the Sleep state (v=0) with 100% probability.
   - Result: $q_{\pi}(C3,Study)=10+1.0(1.0×0)=10$
2. Action-Value for "Pub" $(q_{\pi}(C3,Pub))$ This represents the expected return starting from Class 3 and choosing to go to the pub.
   - Formula: $q_\pi(\text{C3}, \text{Pub}) = R_s^a + \gamma \left( P_{ss_1'} v(s_1') + P_{ss_2'} v(s_2') + P_{ss_3'} v(s_3') \right)$
   - Values: The immediate reward is +1. The "physics" of the pub transition the student to Class 1 (20%), Class 2 (40%), and Class 3 (40%).
   - Next State Value: Next State Values $(v_\pi)$: Class 1 is −1.3, Class 2 is 2.7, and Class 3 is 7.4
   - Result: $q_\pi(\text{C3}, \text{Pub}) = 1 + 1.0 \left( 0.2 \times (-1.3) + 0.4 \times 2.7 + 0.4 \times 7.4\right)=4.78$

Connecting the Action-Values to the State-Value:
\begin{aligned}
q_\pi(\text{C3}, \text{Study}) &= 10 \\
q_\pi(\text{C3}, \text{Pub}) &= 4.78 \\
\pi(\text{Study} \mid \text{C3}) &= 0.5 \\
\pi(\text{Pub} \mid \text{C3}) &= 0.5 \\
v_\pi(\text{C3}) &= 0.5(10) + 0.5(4.78) = 7.39 \approx 7.4
\end{aligned}


\begin{aligned}
v_\pi(\text{C3}) &= \pi(\text{Study} \mid \text{C3}) \cdot q_\pi(\text{C3}, \text{Study}) + \pi(\text{Pub} \mid \text{C3}) \cdot q_\pi(\text{C3}, \text{Pub}) \\
&= 0.5 \times 10 + 0.5 \times 4.78 \\
&= 5 + 2.39 \\
&= 7.39 \\
&\approx 7.4
\end{aligned}

#### Optimal  State-Value function( $v_{*}(s)$ ) and Action-Value function( $q_{*}(s,a)$ ):
***State-Value function( $v_{*}(s)$ ):*** The optimal state-value function is the maximum value function over all policies.
$$\mathcal{v_{*}(s)=\max_{\pi}v_r(s)}$$

***Action-Value function( $q_{*}(s,a)$ ):*** The optimal action-value function is the maximum action-value function over all policies.
$$\mathcal{q_{*}(s,a)=\max_{\pi}q_r(s,a)}$$
- Optimal valu function specifies the best possible perfomance in the MDP.
- An MDP is solved when we get optimal value function.

<p align="center"><img width="80%" src="./assets/optimal-value.png" /></p>

#### 1. Explicit Calculation of Return ( $(G_t)$ )

The return is the total discounted reward from a specific sequence of states.  
Formula:


$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$


**Example**: Starting from Class 1 (C1) with \(\gamma = 0.5\):

- Episode: C1 → FB → FB → C1 → C2 → Sleep  
- Rewards: C1 (\(-2\)), FB (\(-1\)), FB (\(-1\)), C1 (\(-2\)), C2 (\(-2\)), Sleep (\(0\))

Calculation:

$
\begin{aligned}
G_1 &= (-2) + 0.5(-1) + 0.5^2(-1) + 0.5^3(-2) + 0.5^4(-2) \\
&= -2 - 0.5 - 0.25 - 0.25 - 0.125 \\
&= -3.125
\end{aligned}
$

---

#### 2. Explicit Calculation of State-Value in an MRP ($(v(s))$)

In a Markov Reward Process, the value is the immediate reward plus the discounted sum of successor state values.  
Formula:


$v(s) = R_s + \gamma \sum_{s' \in S} P_{ss'} v(s')$

**Example**: Calculation for Class 3 (C3) with \(\gamma = 1\):

- $(R_{C3} = -2)$  
- Transitions: 60% to Pass (\(v = 10\)), 40% to Pub (\(v = 0.8\))

Calculation:

$
\begin{aligned}
v(C3) &= -2 + 1.0 \times \big(0.6 \times 10 + 0.4 \times 0.8\big) \\
&= -2 + (6 + 0.32) \\
&= -2 + 6.32 = 4.32 \approx 4.3
\end{aligned}
$

---

#### 3. Explicit Calculation of State-Value in an MDP ($(v^\pi(s))$)

Under a fixed policy $(\pi)$, the state-value is the weighted average of the action-values (\(q^\pi\)) for that state.  
Formula:

$
v^\pi(s) = \sum_{a \in A} \pi(a \mid s) \left( R_s^a + \gamma \sum_{s' \in S} P_{ss'}^a v^\pi(s') \right)
$

**Example**: Calculation for Class 3 (C3) with \(\pi(a \mid s) = 0.5\) and \(\gamma = 1\):

- Action **Study**: Reward \(+10\), leads to Sleep (\(v = 0\))  
  $
  q^\pi(\text{C3}, \text{Study}) = 10 + 0 = 10
  $

- Action **Pub**: Reward \(+1\), transitions to C1 (\(v = -1.3\)), C2 (\(v = 2.7\)), C3 (\(v = 7.4\))  
  $
  q^\pi(\text{C3}, \text{Pub}) = 1 + \big(0.2 \times -1.3 + 0.4 \times 2.7 + 0.4 \times 7.4\big) = 1 + 3.78 = 4.78
  $

Final State-Value:

$
v^\pi(\text{C3}) = 0.5 \times 10 + 0.5 \times 4.78 = 5 + 2.39 = 7.39 \approx 7.4
$

---

#### 4. Explicit Calculation of Optimal State-Value ($(v^*(s))$)

The optimal value is the maximum of all possible action-values (\(q^*\)) for that state.  
Formula:

$
v^*(s) = \max_a \left( R_s^a + \gamma \sum_{s' \in S} P_{ss'}^a v^*(s') \right)
$

**Example 1**: Calculation for Class 1 (C1) with \(\gamma = 1\):

- Optimal values: \(v^*(\text{C2}) = 8\), \(v^*(\text{FB}) = 6\)

- Action **Study**: Reward \(-2\), leads to Class 2 (\(v^* = 8\))  
  $
  -2 + 8 = 6
  $

- Action **Facebook**: Reward \(-1\), leads to Facebook (\(v^* = 6\))  
  $
  -1 + 6 = 5
  $

Final Optimal Value:

$
v^*(\text{C1}) = \max(6, 5) = 6
$

**Example 2**: Calculation for Pub action in Class 3:

$
q^*(\text{C3}, \text{Pub}) = R + \gamma \big(0.2 v^*(\text{C1}) + 0.4 v^*(\text{C2}) + 0.4 v^*(\text{C3})\big)
$

Plugging values:

$
\begin{aligned}
q^*(\text{C3}, \text{Pub}) &= 1 + 1.0 \big(0.2 \times 6 + 0.4 \times 8 + 0.4 \times 10\big) \\
&= 1 + (1.2 + 3.2 + 4.0) \\
&= 1 + 8.4 = 9.4
\end{aligned}
$

> Note: While the future expectation is (8.4), the total $(q^*)$ including the $(+1)$ reward is $(9.4)$.  
> However, $(v^*(\text{C3}))$ remains $(10)$ because $(\max(10, 9.4) = 10)$.

### Optimal Policy:
$$\pi\geq\pi^{\prime} \text{ if } v_{\pi}(s)\geq v_{\pi^{\prime}}(s), \forall s$$
For any Markov Decision Process
- There exists an optimal policy $\pi_*$ that is better than or equal to all other policies,$\pi_* \geq \pi, \forall \pi$.
- All optimal policies achieve the optimal value function, $v_{π_∗} (s) = v_{*}(s)$
- All optimal policies achieve the optimal action-value function, $q_{π_∗} (s,a) = q_{*}(s,a)$

***Find an optimal policy:*** An optimal policy can be found by maximising over $q_{*}(s,a)$

$$\pi_{*}(a|s)= \begin{cases}
1 &\quad \text{if } \mathcal{a=\argmax_{a\in A} q_{*}(s,a)}\\
0 &\quad \text{otherwise}
\end{cases}$$
- In Class 3, the optimal action-values are calculated as:

$$
q^*(\text{C3}, \text{Study}) = 10
$$

$$
q^*(\text{C3}, \text{Pub}) = 8.4
$$

- Since \(10 > 8.4\), the **argmax** is "Study":

$$
\arg\max_a q^*(\text{C3}, a) = \text{Study}
$$

- Therefore, the optimal policy $(\pi^*)$ is immediately defined:

$$
\pi^*(\text{Study} \mid \text{C3}) = 1 \quad \text{and} \quad \pi^*(\text{Pub} \mid \text{C3}) = 0
$$

- In words: in Class 3, the student should **always study** and **never go to the pub**.

There is always a deterministic optimal policy for any `MDP`. While there may be multiple optimal policies (including stochastic ones if two actions have the exact same $q^*$ value), the environment's structure ensures that at least one deterministic path exists that achieves the optimal value function $v^*(s)$

#### Bellman Optimality Equation
***Optimal Value Function: $v_{*}(s)$***
$$v_{*}(s)=\max_{a} q_{*}(s,a)$$
$$\mathcal {q_{*}(s,a)=R^{a}_{s}+\gamma\sum_{s'\in S}P^{a}_{ss'}v_{*}(s')}$$

$$\mathcal {v_{*}(s)=\max_{a}R^{a}_{s}+\gamma\sum_{s'\in S}P^{a}_{ss'}v_{*}(s')}$$

***Optimal Value Function: $q_{*}(s,a)$***
$$\mathcal {q_{*}(s,a)=R^{a}_{s}+\gamma\sum_{s'\in S}P^{a}_{ss'}\max_{a'} q_{*}(s',a')}$$

##### Ways to solve Bellman Optimality equation:
- Bellman Optiality equation is non-linear.
- No close form solution
- Iterative Solution Methods:
  - Value Iteration
  - Policy Learning
  - Q-learning
  - Sarsa

### Extention to MDPs
1. Infinite and continuous MDPs
2. Partially obserable MDPs(POMDPs)
   1. Belief State
   2. Reduction of POMDPs
3. undiscounted, average reward MDPs


### Infinite MDPs:
The following extensions are all possible:
1. Countably infinite state and/or action spaces
   - Straightforward
2. Continuous state and/or action spaces
   - Closed form for linear quadratic model (LQR)
3. Continuous time
   - Requires partial differential equations
   - Hamilton-Jacobi-Bellman (HJB) equation
   - Limiting case of Bellman equation as time-step → 0

### POMDPs (Partially Observable Markov Decision Process)
A Partially Observable Markov Decision Process is an MDP with hidden states. It is a hidden Markov model with actions.<br>
A Partially Observable Markov Decision Process (POMDP) is defined as a tuple
$
\langle S, A, {\color{red}O}, P, R, {\color{red}Z}, \gamma \rangle,
$
- where $S$ is a finite set of states
- $A$ is a finite set of actions
- $O$ is a finite set of observations.  
- The state transition probability function $P$ is given by
$$P^{a}_{ss'} = \Pr(S_{t+1} = s' \mid S_t = s, A_t = a).$$
- The reward function $R$ is defined as
$$R^{a}_{s} = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a].$$
-  $Z$ is an observation function
$$Z^{a}_{s'o} = \Pr(O_{t+1} = o \mid S_{t+1} = s', A_t = a).$$
- Finally, $\gamma$ is the discount factor with $\gamma \in [0,1]$.

#### Belief States:
A belief state $b(h)$ is a probability distribution over states, conditioned on the history h. $
b(h) =
\big(
\mathbb P(S_t = s_1 \mid H_t = h),
\ldots,
\mathbb P(S_t = s_n \mid H_t = h)
\big)$


A history $H_t$ is a sequence of actions, observations and rewards,
$H_t = A_0, O_1, R_1, ..., A_{t−1}, O_t, R_t$


#### Reduction in POMDPs:


#### Ergodic Markov Process


### Average Value Function

## 3#Dynamic Programming:
Dynamic Programming is a very general solution method for problems which have two properties:
1. Optimal substructure
   - Principle of optimality applies
   - Optimal solution can be decomposed into subproblems
2. Overlapping subproblems
   - Subproblems recur many times
   - Solutions can be cached and reused
3. Markov decision processes satisfy both properties
    - Bellman equation gives recursive decomposition
    - Value function stores and reuses solutions

### Planning By Dynamic Problems:
1. Dynamic programming assumes full knowledge of the MDP
2. It is used for planning in an MDP
3. For prediction:
   - Input: 
     - MDP $\langle S, A,P, R, \gamma \rangle$ and policy $\pi$
     - or: MRP $\langle S, P^{\pi}, R^{\pi}, \gamma \rangle$ 
     - Output: value function $V_{\pi}$
4. For Control:
   - Input: MDP $\langle S, A,P, R, \gamma \rangle$$
   - Output:
     - optimal value function $V_{*}$
     - and : optimal policy $\pi_{*}$









- The term dynamic programming refers to a collection of algorithoms that can be used to compute optimal policies given a perfect model of the environment as a Markov Decision Process(MDP)
1. Policy Evaluation(Prediction)
2. Policy Improvement
3. Policy Iteration
4. Value Iteration
5. Synchronous  DP Algorithms
6. Asynchronous DP
7. Generalized Policy Iteration
8. Efficiency in Dynamic Programming

### 3.1#Policy Evaluation(Prediction):
The technique to compute value-function $v_{\pi}$ or $q_{\pi}$ for an arbitrary policy $\pi$ is called `Policy Evaluation` according to DP.
$$v_{\pi}(s)=\mathcal{ \sum_{a\in A} \pi(a|s)(R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_r(s'))}$$
- Here everything is known except `v`
- This equation is Linear.
- If there is `n state` there will be `n no of v`.

**Dp approach:**
1. Initialize $v_0(s)=0 \text{ or random for all states (0 for terminal state)}$
2. $$v_{k+1}(s)=\mathcal{ \sum_{a\in A} \pi(a|s)(R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_k(s'))}$$
3. $$v^{k+1}(s)=\mathcal{ R^{\pi}+ \gamma P^{\pi}v^k}$$

#### Why does this works? $v_{\pi}(s)= v_{\infty}(s)$
$$v_{k+1}(s)=\mathcal{ \sum_{a\in A} \pi(a|s)(R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_k(s'))}$$
- $v_{\pi}(s)$ is a fixed point for this update what we are looking for. When update rule $v_{\pi}(s)$ will no longer change is called a fixed point.

#### When do we quit?
- We approach true answer as $k\to \infty$
- How: check how much $v_k(s)$ has changed from $k\to {k+1}$
  - $\delta = \mathcal {\max_{s}|V_{k+1}(s)-v_k(s)|}$
  - Exit when $\delta \lt {threshold}; {threshod=[10^{-3}, 10^{-5}, 10^{-8}]}$

### 3.2#Policy Improvement
Computing value-function for a policy will help to find better policies. Suppose, we have calculated the value-function $V^{\pi}$ for an arbitrary policy $\pi$. For some state`S` we would like to know whether or not we should change the policy deterministically choose an action ***$\mathcal{a\neq} \pi (s)$***

#### Question: We already know how good it is to follow current policy from `S` to $V^r(s)$ would it better or worse to change to the new policy?
One way to answer this question is to select `a` in `s` and thereafter following the `existing policy`, $\pi$ and calculate the q function.
$$\mathcal {q^{r}(s,a)=\mathbb{E}_{\pi}[R_{t+1} + \gamma V^{\pi}(S_{t+1}) | S_t=s, A_t=a]  }$$
$$\mathcal {q^{r}(s,a)=\sum_{s'\in S}P^{a}_{ss'} [R^{a}_{ss'}+\gamma v^{\pi}(s')]}$$

if $q^{r}(s,a)\gt V^{\pi}(s)$ if it is better to select `a` once in `s` and thereafter follow $\pi$ than it would be to follow $\pi$ all the time--then one would expect it to be better still to select `a` every time `s` is encountered, and that the new policy would in fact be a better one overall.

#### Theoream:
1. Consider a deterministic policy, $a=\pi(s)$
2. We can improve this policy by acting greedily
   $$\pi'(s)=\argmax_{a\in A}q_{\pi}(s,a)$$
3. This improve the value from any state `s` over one step,
   $$q_{\pi} (s, \pi'(s))= \max_{a\in A} q_{\pi}(s,a)\geq q_{\pi}(s, \pi(s))=v_{\pi}(s)$$
4. It therefore, It improves the value function $v_{\pi'}(s)\geq v_{\pi}(s)$
$$v_{\pi}(s)\leq q_{\pi} (s, \pi'(s))= \mathbb{E}_{\pi'}[R_{t+1}+ \gamma v_{\pi}(S_{t+1})|S_t=s] $$
$$=> v_{\pi}(s)\leq \mathbb{E}_{\pi'}[R_{t+1}+ \gamma q_{\pi}(S_{t+1}, \pi'(S_{t+1}))|S_t=s] $$
$$=> v_{\pi}(s)\leq \mathbb{E}_{\pi'}[R_{t+1}+ \gamma R_{t+2}+\gamma^{2} q_{\pi}(S_{t+2}, \pi'(S_{t+2}))|S_t=s] $$
$$=> v_{\pi}(s)\leq \mathbb{E}_{\pi'}[R_{t+1}+ \gamma R_{t+2}+\cdots|S_t=s] = v_{\pi'(s)}$$
5. If improvements stop
   $$q_{\pi} (s, \pi'(s))= \max_{a\in A} q_{\pi}(s,a) = q_{\pi}(s, \pi(s))=v_{\pi}(s)$$
6. Then the bellman optimality equation has been satishfied
 $$ v_{\pi}(s)= \max_{a\in A} q_{\pi}(s,a)$$
7. Therefore, $\mathcal{v_{\pi}(S)=v_{*}(s) \text{ for all } s \in S}$

### 3.3#Policy Iteration
Once a policy $\pi$ has been improved using $v_r$ to yeild better policy $\pi'$ we can then compute $v_{\pi'}$ and improve it again to yeild an even better $\pi''$. Therefore, we can obtain a sequence of monotonically improving policies and vlau-function.
$$\pi_0 \to^{E} v_{\pi_0}\to^{I} \pi_1 \to^{E} v_{\pi_1}\to^{I} \pi_2 \to^{E} \cdots \to^{I} \pi^{*}\to^{E} v_{*}$$

1. Each policy is guranteed to be a strict improvement over the previous one unless it is already optimal. Because a finite `MDP` has only a finite number of policies, this process must converse to an optimal policy and value-function in a finite number of iteration.
2. This process is called policy iteration.
3. each policy evaluation, itself an iterative computation, is started with the value function for the previous policy.
4. This typically results in a great increase in the speed of convergence of policy evaluation (presumably
because the value function changes little from one policy to the next)

#### Theorem: Principle of Optimality
An optimal policy can be subdivided into two components:
1. An optimal first action $A_*$
2. Followed by an optimal policy from successor state $S'$

A policy $\pi(a|s)$ achieves the optimal value from state `s`, $ v_{\pi}(s)=v_{*}(s)$ if an only if
1. for any state $s'$ reachable from `s`
2. $\pi$ achieves the optimal value from state $s', v_{\pi}(s')=v_{*}(s')$

#### Algorithm:

#### Drawbacks:
One drawback to policy iteration is that each of its iterations involves policy evaluation, which may itself be a protracted iterative computation requiring multiple sweeps through the state set. If policy evaluation is done iteratively, then convergence exactly to occurs only in the limit.

##### ***Must we wait for exact convergence or can we stop short of that?***
We can truncate policy evaluation. In policy evaluation iterations beyond the first three have no effect on the corresponding `greedy policy`.

***`KeyPoint:`***
- Optimal values are unique, but optimal policies are not unique.
- What if we ran the value evaluation algorithm and kept switching back and forth between 2 or more optimal policies?
  - The loop will never terminate.
  - Sol: we can quit when the policy is stable or when the value is stable.

### 3.4#Value Iteration
The policy evaluation step of policy iteration can be truncated in several ways without losing the convergence guarantees of policy iteration. One important special case is when policy evaluation is stopped after just one sweep (one backup of each state). This algorithm is called `value iteration`. It can be written as a particularly simple backup operation that combines the policy improvement and truncated policy evaluation steps:
- Iterative application of Bellman optimality backup into an update rule.
$$\mathcal {v_{k+1}(s)= \max_{a\in A}(R^{a}_{s}+ \gamma\sum_{s'\in S}P^{a}_{ss'}v_k(s'))}$$
$$\mathcal{v_{k+1}= \max_{a\in A}(R^{a}+ \gamma P^{a}v_k)}$$
- $v_1\to v_2\to \cdots \to v_*$
- Using synchronous backup
  - At each iteration k+1
  - For all states $s\in S$
  - Update $v_{k+1}(s)\text{ from } v_k(s')$
- Converge to $v_*$
- Unlike policy iteration there is no explicit policy
- Intermediate value functions may not correspond to any policy
  -   $$\pi'(s)=\argmax_{a\in A}q_{\pi}(s,a)$$

### 3.5#Synchronous  DP Algorithms:
|Problem|Bellman Equation|Algorithm| Time Complexity| Space Complexity|
|:--|:--|:--|:--|:--|
Prediction|Bellman Expectation Equation|Iterative Policy Evaluation|||
Control|Bellman Expectation Equation + Greedy Policy Improvement|Policy Iteration|||
Control|Bellman Optimality Equation|Value Iteration|||


1. Algorithm are based on state-value function
2. Complexity $O(mn^2)$ per iteration, `for m action and n states`
3. Could also apply to action-value function $q_{\pi}(s,a) \text{ or } q_{*}(s,a)$
4. Complexity $O(m^2n^2)$

### 3.6#Asynchronous DP:
A major drawback to the DP methods that we have discussed so far is that they involve operations over the entire state set of the MDP, that is, they require sweeps of the state set. If the state set is very large, then even a single sweep can be prohibitively expensive. For example, the game of backgammon has over $10^20$ states. Even if we could perform the value iteration backup on a million states per second, it would take over a thousand years to complete a single sweep.

Asynchronous DP algorithms are in-place iterative DP algorithms that are not organized in terms of systematic sweeps of the state set. These algorithms back up the values of states in any order whatsoever, using whatever values of other states happen to be available. The values of some states may be backed up several times before the values of others are backed up once. To converge correctly, however, an asynchronous algorithm must continue to backup the values of all the states: it can't ignore any state after some point in the computation. Asynchronous DP algorithms allow great flexibility in selecting states to which backup operations are applied.

There are Three simple ideas for async dP:
1. In-Place dp
2. Prioritised sweeping
3. Real-time dp

## 4#Monte Carlo Methods
1. Monte Carlo Policy Evaluation
2. Monte Carlo Estimation of action-values
3. Monte Cralo Control
4. Monte Cralo Control without Exploring Star
5. Off-Policy Prediction vai importance sampling
6. Incremental Implementation
7. Off-Policy Monte carlo Control
8. Discounting-aware Importance Sampling
9. Per-Decision Importance Sampling

### 4.1#Monte Carlo Policy Evaluation
Suppose we want to estimate the $V_{\pi} \text{ or } q_{\pi}$, the value of a state `s` under given policy $\pi$, given a set of `episodes` obtained by following $\pi$ and passing through `s`, without environment dynamics or Bellman equation. Each occurrence of `state s` in an episode is called a `visit to s`. The ***every-visit*** MC method estimates $V_{\pi}(s)$ as the average of returns $\mathcal G$ following all the visits to `S` in a set of episodes.

$$v_{\pi}(s)=\mathbb{E}[G_t|S_t=s] \approx \frac{1}{N}\sum^{N}_{i=1}G_{i,s} $$

***First Visit:*** Within a episode, the first time `s` is visited is called the `First Visit to S`. The `first-visit MC` method average just the returns following first visit to s. 
***Every-Visit:***

- Both first visit MC and every-visit MC converge to $V_{\pi}(s)$
- Estimate for each `state s` are independent. The estimate for one state does not build upon the estimate of any other state.
- MC methods do not bootstrap.
- No need for $\mathcal P^{a}_{ss'} \text{ and } R^{a}_{ss'}$
- Transition Probability and expected reward must be computed before dp can be applied, and such computations are often complex and error-prone.
- Monte Carlo methods to work with sample episodes alone can be a significant advantage even when one has complete knowledge of the environment's dynamics.
- MC sampled on the one episodes, whereas DP includes one-step transition.
- `MC method has the ability to learn from actual experience and from simulated experience`

#### Algorithm:

#### What is the value of a state not vissited by our policy?
1. Do not compute any values from those states because we can not visit those states.
2. Manually put the agent into different starting states, for example, in grid-world, do not start from the same position on every episode,  instead we can choose starting position at random to ensure that every state will have corresponing sample returns. That does not violate the policy.
3. If a policy is probabilistic with non-zero probability for every actions for evry states then this would be not a problems, given enough time we will get a great number of samples.

#### Q-1: What if we encounter the same state more than once?
1. Solution number one is to consider the return only for the first time the state was visited.
2. Solution number one is to consider the return only for the first time the state was visited. 
3. It turns out that you can prove theoretically that these will both converge to the true answer.

##### Q-2: Does this problem create an infinite loops?
So now let's consider the problem where our policy leads to an infinite cycle. For example, suppose in one state the policy is to go left, but then in the state to the left, the policy is to go right. Clearly, this will just lead to going left and right forever.

- The greater issue here is what if we have an episode that never ends in this case, Montecarlo methods do not apply because by definition of the Montecarlo method, we can only compute the value once we know the return, but we only know the return after the episode is terminated. 
If the episode does not terminate, then the return cannot be computed and Montecarlo methods cannot be employed. 
- Practically speaking, when it comes to our environment, we will declare our episode complete when it reaches a certain number of steps. For example, we consider a 20 steps or 100 steps to be the end of an episode if we haven't yet reached the terminal state.
-  So even if there is an infinite cycle, the episode will still terminate. For example, in other environments like Cardpool and Mountain CA, which are part of opening IJM, the episodes end after you reach two hundred steps.

### 4.2#Monte Carlo Estimation of action-values
If a model is not available, then it is particularly useful to estimate action values rather than state values. With a model, state values alone are sufficient to determine a policy; one simply looks ahead one step and chooses whichever action leads to the best combination of reward and next state, as we did in the chapter on DP.
- Without a model, however, `state values` alone are `not sufficient to determine a policy`.
- Thus, one of our primary goals for Monte Carlo methods is to estimate $Q_{*}$. To achieve this, we first consider another policy evaluation problem.
- The every-visit MC method estimates the value of a state-action pair as the average of the returns that have followed visits to the state in which the action was selected.
- The first-visit MC method averages the returns following the first time in each episode that the state was visited and the action was selected.

#### Problem-1: Many relevant state-action pairs may never be visited.
- If is a deterministic policy $\pi$, then in following $\pi$ one will observe returns only for one of the actions from each state.
- With no returns to average, `the Monte Carlo estimates of the other actions will not improve with experience`.
- This is a serious problem because the purpose of learning action values is to help in choosing among the actions available in each state. 
- To compare alternatives we need to estimate the value of all the actions from each state, not just the one we currently favor.
- `This is the general problem of maintaining exploration.`

##### Solution:
- For policy evaluation to work for action values, we must assure `continual exploration`.
- the first step of each episode starts at a state-action pair, and that every such pair has a `nonzero probability` of being selected as the start.
- This guarantees that `all state-action pairs` will be visited an `infinite number of times` in the `limit of an infinite number of episodes`.
- This process is called **`Exploring Stars`**
- `But, ` this approach is not helpfull when agent learns directly from the interactions with an environment. The most common alternative approach to assuring that all state-action pairs are encountered is to consider only policies that `are stochastic with
a nonzero probability of selecting all actions`.

### 4.3#Monte Cralo Control
$$\pi_{0}\to^{E} q_{r_{0}}\to^{I}\pi_{1}\to^{E} q_{r_{1}}\to^{I} r_2\to^{E}\cdots\to^{I}r_{*}\to^{E}q_{*}$$
- episodes have exploring starts
- policy evaluation could be done with an infinite number of episodes.
- $\pi(s)=\argmax_{a\in A}Q(s,a)$

## 5#Temporal Difference(TD)
TD learning is a combination of Monte Carlo ideas and dynamic programming (DP) ideas. Like Monte Carlo methods, TD methods can learn directly from raw experience without a model of the environment's dynamics. Like DP, TD methods update estimates based in part on other learned estimates, without waiting for a final outcome (they bootstrap).
1. TD prediction
2. Advantage of TD Prediction Methods
3. Optimality of TD(0)
4. Sarsa: On-policy TD control
5. Q-Learning off-policy TD control
6. Actor-Critic Methods
7. Maximizing Bias and Double Learning
8. Games, Afterstates and other speacial cases

### 5.1#TD prediction $\mathcal{TD(0)}$
$\alpha MC:$ $v(s_t)\to v(s_t)+\alpha[r_t-v(s_t)]$

`DP:`$v_{\pi}(s)= \mathbb{E}_{\pi}[r_{t+1}+\gamma v_{\pi}(S_{t+1})| S_t=s]$<br>

- Temporal difference learning is simply to combine these two things together instead of trying to compute the average of all the samples.
- This means we do not have to wait until the episode is over to make an update.
- This can be helpful in cases where episodes are very long or even infinite.
- the agent can learn as it goes as long as it has one reward, it can perform.
- This update also recognize the use of bootstrapping effectively.
- The target value, which is R plus gamma times V prime depends on the value function estimate at the next state $s'$.
  - the part that we know for sure `r`
  - unknown the future reward, so we have to guess
-  no need to play an entire episode to collect a list of states and rewards.

$$\mathcal TD=v(s_t)+\alpha[r_{t+1}+\gamma v(s_{t+1})-v(s_t)]$$

### 5.4# Sarsa $(s,a,r,s',a')$: On-policy TD control
- The first step is to learn an action-value function
- consider transitions from `state-action(s,a) pair to state-action pair(s,a)`, and learn the value of state-action pairs.
$$q(s_t,a_t)\to q(s_t, a_t)+\alpha[r_{t+1}+\gamma q(s_{t+1}, a_{t+1})-q(s_t,a_t)]$$
- epsilon -greedy or epsilon-soft policies

### 5.5#Q-Learning off-policy TD control
$$q(s_t,a_t)\to q(s_t, a_t)+\alpha[r_{t+1}+\gamma \max_{a\in A}q(s_{t+1}, a_{t+1})-q(s_t,a_t)]$$
- Absylon Greedy is not an optimal policy. It helps us with expolaration but it also means that some percentage of the time we're just going to choose a suboptimal action randomly.
- Q Learning gives us one way of avoiding this.
- instead of using the actual next action in the target, we use the action we would have taken if we had chosen the current optimal action.
- This means that the target will correspond to that suboptimal action with Q Learning you'll always use the maximum.
- SARSA is called an `on-policy` method because the Q function we're learning is the Q function for the policy that we're actually using in the environment.
  - once we complete training, this will be the policy that we consider to be the best policy for the agents
- Q Learning is an off policy method.
  - actions are dictated by an epsilon-gready policy but the Q function we are learning is for a purely greedy policy.
  - `the max of a Q` We can differentiate between the two kinds of policies as follows
    - The policy that we use to play the episode is called the `Behavior Policy`.The behavior policy dictates how we act in the environment. Behavior policy can be completely random, that is uniform, random, and you can still end up with an optimal target policy.

    - the policy that we are learning is called the `target policy`.The target policy may not be the same as the one we are using to determine our actions during training. The target policy enables an agent how to maximize its rward.

## 6#n-step Bootsatrapping
1. n-step TD Prediction
2. n-step Sarsa
3. n-steap off-policy learning
4. per-decision Methods with control variates
5. Off-policy learning without importance: the n-step Tree Backup Algorithm
6. A-unifying Algorithm: n-step Q()

## Reinforcement Learning(RL)
Reinforcement learning is a type of machine learning where an agent learns to take decisions by performing actions in  an environment to maximize cumulative reward.

#### Terms:
1. **Agent:** The learner or decision maker.
2. **Environment:** The external systems with which the agent interacts.
3. **State`(s)`:** A reprentation of the current situation of the agent.
4. **Action`(a)`:** A set of all possible moves the agent can take.
5. **Action Space:** The set of all valid actions in a given environment is often called `Action Space`.
   1. ***Descrete Action Space:*** where only a finite number of moves are available for agents. EX. `Atari and GO`
   2. ***Continuous Action Space:*** In continous action space actions are real-valued matrix- ex. `Robot`. 
6. **Reward`(r)`:** Feedback from the environment based on the action taken by agent. $r_t = R(s_t, a_t, s_{t+1}) \text{ or } r_t = R(s_t), \text{ or state-action pair } r_t = R(s_t,a_t).$
7. **Return:** `Finite Horizontal undiscounted return` $\to R(\tau) = \sum_{t=0}^T r_t.$ `Infinite Horizontal discounted return` $$\to \gamma \in (0,1): R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t.$$ 

8. **Value Function`(V)`:** The expected long-term return with discount, as oppsed to short-term reward.
9.  **Q-Value`(Q)`:** The expected utility of taking a given action in a given state and following a particular policy thereafter. 
10. **Trajectories($\tau$):** A trajectory $\tau$ is a sequence of states and actions in the world. $\tau = (s_0, a_0, s_1, a_1, ...).$
`The very first state of the world`, $s_0$, is randomly sampled from the start-state distribution, sometimes denoted by $\rho_0:s_0 \sim \rho_0(\cdot).$ State transitions are governend by the natural laws of the environment and depend only on the most recent action, $a_t$.
    1. Deterministic: $s_{t+1} = f(s_t, a_t)$
    2. Stochastic: $s_{t+1} \sim P(\cdot|s_t, a_t)$

### Bellman Equation:
The Bellman equation is a fundamental concept in Reinforcement Learning that provides a recursive decomposition of the value function. it states that the value of a state under a particular policy $(\pi)$ can be decomposed into the immediate reward  plus the discounted value of a subsequent state.

***Bellman Equation for Value Function:***
$$V^{\pi}(s) = \mathbb{E}[\sum_{t\geq 0} r+ \gamma^{t}r_t \mid s_o=s,\pi ]$$

***Bellman Equation for Q-value function:***
$$Q^{\pi}(s,a) = \mathbb{E}[\sum_{t\geq 0} r+ \gamma^{t}r_t \mid s_o=s,a_0=a, \pi ]$$

***Example:***
```
[(0,0),(0,1)]
[(1,0),(1,1)]
```
- Start State:`(1,0)`
- Goal State:`(0,1)`
- Action: `Up, Right`
- `r`: +1 for reaching the goal and -.1  for reach each move
- $\gamma$=.9
- $\pi$: always move up if possible otherwise move right

***Value Function:*** $V^{\pi}((1,0)) = \mathbb{E}[\sum_{t\geq 0} r+ \gamma^{t}V^{\pi}((0,0)) \mid s_o=(1,0),\pi ]$
1. $V^{\pi}((0,0)) = [-.1 + .9\times 1]= 0.81$
2. $V^{\pi}((1,0)) = [-.1 + .9\times .81]= 0.629$

The expected cumulative reward starting from state(1,0) = .0629

***Q-Function:*** $Q^{\pi}((1,0),Up) = \mathbb{E}[\sum_{t\geq 0} r+ \gamma^{t}Q^{\pi}(s_t, a_t) \mid s_o=(1,0),a_0=Up, \pi ]$

$Q^{\pi}((1,0),Up) =  -.1 + \gamma^{t}Q^{\pi}((0,0), Right)
   =-.1 + .9\times 1 \text{     }[\text{assueme }  Q^{\pi}((0,0), Right)=1; \text{since it dirrectly reachs the goal}]$

$Q^{\pi}((1,0),Up) =  -.1+.9=.8$

### Optimal Q-Value Function:
The optimal Q-value function $Q^{*}$ is the maximum expected cumulative reward achieveable from a given (state, action) pair.
$$ Q^{*}(s,a) = \max_{\pi}\mathbb{E}[\sum_{t\geq 0} \gamma^{t}r_t \mid s_o=s,a_0=a, \pi ] $$


The bellman equation:
$$Q^{*}(s,a) = \mathbb{E}_{s^{\prime}\sim \infty }[ r+ \gamma \max_{a^{\prime}} Q^{*}(s^{\prime},a^{\prime}) \mid s, a ]$$
If the optimal state-action values for the next time-step $Q^{*}(s^{\prime},a^{\prime})$ are known, then the optimal strategy is to take the action that maximizes the expected value of $r+ \gamma Q^{*}(s^{\prime},a^{\prime})$

The optimal policy $\pi^{*}$ corresponds to taking the best action in any state as specified by $Q^{*}$

### Solving Optimal Policy:
Value Iteration algorithm--> Use bellman equation as an iterative update where $Q_{i}$ will converge to $Q^{*}$ as $i \to \infty$
$$Q_{i+1}(s,a) = \mathbb{E}[ r+ \gamma \max_{a^{\prime}} Q^{*}(s^{\prime},a^{\prime}) \mid s,a ]$$

The problem with approach is not scalable. Must compute $Q(s,a)$ for every state-action pair. If the state is big , computationally infeasible to compute for entire state space.

***`To solve the above problem, use a function estimator to estimate Q(s,a)` for example Neural network.*** We already learnt that if we have some complex function that we don't know but want to estimate a neural network is a good way to estimate it.

#### Q-Learning:
Use a function approximator to estimate the action value function.
$$ Q(s,a,\theta) \approx Q^{*}(s,a)$$
- $\theta$ is the function parameter(weights).

$$Q^{*}(s,a) = \mathbb{E}_{s^{\prime}\sim \infty }[ r+ \gamma \max_{a^{\prime}} Q^{*}(s^{\prime},a^{\prime}) \mid s, a ] \text{ want to find a Q-function that satishfies Bellman equation.} $$

***Forward Pass:***<br>
***`Loss function:`*** $L_i(\theta_{i})=  \mathbb{E}_{s,a\sim p(.)}[(y_i - Q(s,a,\theta_i))^2]$<br>
where, $y_i=Q^{*}(s,a, \theta_{i}) = \mathbb{E}_{s^{\prime}\sim \infty }[ r+ \gamma \max_{a^{\prime}} Q(s^{\prime},a^{\prime}, \theta_{i-1}) \mid s, a ]$<br>
This function will  iteratively try to make the Q-value close to the target value $(y_i)$, if Q-function corresponds to optimal $Q^*$ and optimal policy $r^*$.

***Backward Pass:*** Gradient will update with respect to Q function parameters $\theta$ <br>
$$\bigtriangledown_{\theta_{i}}L_i (\theta_{i}) = \mathbb{E}_{s,a\sim p(.), s^{\prime}\sim \infty }[ r+ \gamma \max_{a^{\prime}} Q(s^{\prime},a^{\prime}, \theta_{i-1}) - Q(s,a, \theta_{i}) \bigtriangledown_{\theta_{i}} Q(s,a,\theta_i)  ]$$
