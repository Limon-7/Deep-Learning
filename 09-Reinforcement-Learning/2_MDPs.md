## 2#Markov Decision Process`(MDPs)`
Markove decision process formally describe an environment for reinforcement learning.
- Environment is fully observable- all relevent informations of the environment are presented to `Agent`
- The current state completely characterises the process.
- all problems can be formalized as `MDPs`.
  - Optimal control deals with continuos MDPs- how an octopas will swim in fluid.
  - Partially obserable problems can be converted into MDPs
  - `Bandits(Expoloration Expolitation dilemma in RL-> agents will get set of actions and get some reward for that action)` are MDPs with one state.

### Markov Property:
A state $\mathcal S_t$ is Merkov if and only if the probability of reaching the next state depends only on the current state, not on the entire history of previous states ($\mathbb {P}[S_{t+1} \mid S_t] = \mathbb {P}[S_{t+1} | S_1, ..., S_t]$).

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
> $\mathcal P\in \mathbb{R}^{s\times s}$

---
### Markov Process $\langle \mathcal{S,P} \rangle$
A Markov process is a memoryless random process, i.e. a sequence of random states S1, S2, ... with the Markov property.<br>
A Markov Process (or Markov Chain) is a tuple $\langle \mathcal{S,P} \rangle$
- S is a (finite) set of states
- P is a state transition probability matrix, ${P}_{ss^{\prime}} = \mathbb {P}[S_{t+1}= s^{\prime} | S_t= s]$

<p align="center"><img width="80%" src="./assets/markov-process.png" /></p>

---
#### Markov Reward Process $\langle \mathcal{S,P, {\color{red}R} , {\color{red}\gamma}} \rangle$
A Markov Reward Process is a Markov chain with rewards and a discount factor. <br>
A Markov Reward Process is a tuple $\langle \mathcal{S,P, {\color{red}R} , {\color{red}\gamma}} \rangle$
- S is a (finite) set of states
- P is a state transition probability matrix, ${P}_{ss^{\prime}} = \mathbb {P}[S_{t+1}= s^{\prime} | S_t= s]$ and $
\sum_{s'\in\mathcal S}P_{ss'}=1$

- R is the reward function: The reward function describes the immediate rewards received during state transitions.
- Discount factor($\gamma$): Determines how much importance is given to future rewards.$\gamma \in [0, 1]$

##### Reward Model
###### 1. Immediate reward function:
$R_{t+1}$ is the actual reward observed at time $t+1$. It may be random because the transition or the reward mechanism may be stochastic. 
- The actual reward received after transitioning from the current state $S_t$ to the next state $S_{t+1}$.
- It represents the immediate reward at the next time step.

###### 2. State Reward Function:
A state reward function is a reward function whose value depends only on the current state occupied by the agent, and not on the particular next state reached or the stochastic outcome of the transition
$$R(s)$$
###### 3. Expected Reward Function: 
The expected reward function is the average reward the agent expects to receive for a transition, averaged over the randomness of the environment. 
$$R_s = E [R_{t+1} | S_t = s]= \sum_{s'}P_{ss'}r(s,s')$$

> If the reward is generated from the state being occupied,
> $R_{t+1} = r(S_t)$  then $R_s = E [R_{t+1} | S_t = s]=r(s)$
>
> >$R_s$ considers only the immediate reward from leaving state s. It does not consider future rewards from B, C, or D.

---
#### Return $\mathcal {G_t}$:
Total discounted reward from time-step t is called Return.
$$\mathcal{G_t}=R_{t+1}+ \gamma R_{t+2} + \gamma^{2} R_{t+3}+\cdots = \sum^{\infty}_{k=0} \gamma^{k}R_{t+k+1} $$
> The return at time $t$ is the immediate next reward, plus the discounted reward from the following time step, plus the twice-discounted reward from the third future time step, and so on.

- This values immediate reward above delyed reward.
  - $\gamma = 0$: Only the immediate reward matters.
  -  $\gamma = 1$: All rewards have equal weight.
  - $\gamma \text{ close to 0 leads to }$ `myopic` evaluation.
  -  $\gamma \text{ close to 1 leads to }$ `far-sighted` evaluation - Future rewards matter more.
-  ***Trajectory-dependent:*** Return is calculated from a particular sequence of rewards. In a stochastic environment, different trajectories can produce different returns.

for t=1, k=T-2
$$\mathcal{G_1}=R_{2}+ \gamma R_{3} + \gamma^{2} R_{4}+\cdots = \sum^{\infty}_{T\geq 2} \gamma^{T-2}R_{T} $$

<p align="center"><img width="80%" src="./assets/MRP_1.png" /></p>
<p align="center"><img width="80%" src="./assets/MRP_2.png" /></p>

> Return tells us how much reward was accumulated along a trajectory, while the value function tells us how much reward we can expect on average from a state.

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
---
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

$\begin{aligned}
v(s)
&=\mathbb E[G_t\mid S_t=s]\\
&=\mathbb E[
R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\mid S_t=s]\\
&=\mathbb E[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s]\\
&=\mathbb E[R_{t+1}\mid S_t=s]
+\gamma\mathbb E[G_{t+1}\mid S_t=s]\\
&=R_s
+\gamma\mathbb E[v(S_{t+1})\mid S_t=s].
\end{aligned}$

Now expand the expectation over all possible next states:

$\begin{aligned}
\mathbb E[v(S_{t+1})\mid S_t=s]
&=
\sum_{s'\in\mathcal S}
\ P(S_{t+1}=s'\mid S_t=s)v(s')\\
&=
\sum_{s'\in\mathcal S}P_{ss'}v(s').
\end{aligned}$

Hence,

$$ v(s) = R_s+\gamma
\sum_{s'\in\mathcal S}P_{ss'}v(s')$$

This is the Bellman expectation equation for an MRP.

<!-- $$\mathcal v(s)=\mathbb {E}[G_t| S_t=s]$$

$$=\mathbb {E}[R_{t+1}+ \gamma R_{t+2} + \gamma^{2} R_{t+3}+\cdots | S_t=s ]$$

$$=\mathbb {E}[R_{t+1}+ \gamma (R_{t+2} + \gamma R_{t+3}+\cdots) | S_t=s ]$$
$$=\mathbb {E}[R_{t+1}+ \gamma \mathcal{G_{t+1}} | S_t=s ]$$
$$=\mathbb {E}[R_{t+1}+ \gamma \mathcal{v_{(S_{t+1})}} | S_t=s ]$$

$$v(s) = R_s + \gamma \sum_{s' \in S} P_{ss'} v(s')$$ -->

---
<p align="center"><img width="80%" src="./assets/BE_MRP.png" /></p>

Based on the transition probabilities and state values
- $v(\text{Sleep}) = 0 + 1.0 \times (1.0 \times 0) = 0$

- $v(\text{Pass}) = 10 + 1.0 \times (1.0 \times 0) = 10$

- $v(\text{Class 3}) = -2 + 1.0 \times (0.6 \times 10 + 0.4 \times 0.8) = -2 + 6 + 0.32 = 4.32 \approx 4.3$

- $v(\text{Class 2}) = -2 + 1.0 \times (0.8 \times 4.3 + 0.2 \times 0) = -2 + 3.44 = 1.44 \approx 1.5$

- $v(\text{Class 1}) = -2 + 1.0 \times (0.5 \times 1.5 + 0.5 \times -23) = -2 + (0.75 - 11.5) = -12.75 \approx -13$

- $v(\text{Facebook}) = -1 + 1.0 \times (0.9 \times -23 + 0.1 \times -13) = -1 + (-20.7 - 1.3) = -23$

- $v(\text{Pub}) = 1 + 1.0 \times (0.2 \times -13 + 0.4 \times 1.5 + 0.4 \times 4.3) = 1 + (-2.6 + 0.6 + 1.72) = 0.72 \approx 0.8$


#### ***`Bellman Equation Matrix Form:`***
The Bellman equation can be expressed concisely using matrices, $\mathcal{v}=\mathcal{R+\gamma Pv}$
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

### $R_s \text{ vs } \mathcal {G_t} \text{ vs } v_s$
| Concept | Name | Scope | What does it mean? |
| --- | --- | --- | --- |
| $R_s$ | Expected Immediate Reward | One transition | How much immediate reward do I expect from state $s$? |
| $\mathcal{G}_t$ | Return | One trajectory | How much discounted reward did I actually accumulate along a trajectory? |
| $v(s)$ | State Value Function | All possible trajectories | How much discounted reward do I expect on average when starting from state $s$? |
---
### Markov Decision Process $\mathcal (S, A, R, P, \gamma)$
A `Markov decision process(MDP)` is `Markov Reward Process` with decisions. It is an environment in which all states are Markov.

- `S:` set of possible state

- `A:` a finite set of possible action
  
- `P:` state transition probability matrix $\mathcal (P)$ : distribution over next state given `(state, action)` pair $\mathcal P(s^{\prime}\mid s,a)$  or $\mathcal {P^{a}_{ss^{\prime}}} = \mathbb P [S_{t+1}=s'| S_t=s, A_t=a]$ probablility from `state s` to **$s^{\prime}$**
  - $\mathcal P(s^{\prime}\mid s,a)$ or ${\mathcal P^{a}_{ss^{\prime}}} = \mathbb P [S_{t+1}=s'| S_t=s, A_t=a]$
  
- **`Reward: `** $\mathcal R$ is reward function -the expected one-step reward before the next state is observed. $\mathcal{R}(s,a)= \mathcal {R^{a}_{s}}=\mathbb E [R_{t+1}| S_t = s, A_t=a]$ 
- $\gamma$: discounted factor; $\gamma \in [0,1]$

###### 3. Expected Reward Function: 
The expected reward function is the average reward the agent expects to receive for a transition, averaged over the randomness of the environment. 
$$\mathcal{R}(s,a)= \mathcal {R^{a}_{s}}=\mathbb E [R_{t+1}| S_t = s, A_t=a]=\sum_{s'\in S}P^a_{ss'}r(s,a,s')$$ 
> if the reward depends on the current state and action 
>>$$R_{t+1} = r(S_t,A_t)$$
>>
>> $$\mathcal{R}(s,a)= \mathcal {R^{a}_{s}}=r(s,a)$$

> If the reward depends only on the next state,
>> $$R_{t+1} = r(S_{t+1})$$
>> $$\mathcal{R}(s,a)= \mathcal {R^{a}_{s}}=\sum_{s'\in S}P^a_{ss'}r(s,a,s')$$

#### Policy: $\pi$
A strategy used by agent to determine the next action based on the current state. On the other a policy is rule used by an agent to decide what action to take. $a_t=\mu (s_t)$ or $a_t=\pi (.\mid s_t)$
1. A policy fully defines the behaviors of an agent
2. MDP polices depend on the current state(not the history)
3. Policies are stationary(time-independent): $\large A_t\sim \pi(.|S_t), \forall t>0 \large$
   1.  $(A_t)$ : It indicates that the action taken at a specific time $(A_t)$ is not necessarily deterministic; instead, it is chosen based on the probabilities defined by the policy $(\pi)$
   2.  $\pi(⋅∣S_t)$: It represents the probability distribution over all possible actions given the current state $S_t$
   3.  $\forall t > 0$: Whether the agent is at the very first step (t=1) or the millionth step (t=1,000,000), the probability of taking a specific action in a specific state remains exactly the same.
4. Given an MDP $\mathcal {M} = \langle \mathcal{S,A,P,R,\gamma} \rangle$ and a policy $\pi$
   - The state sequence $S_1, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}} \rangle$
   -  The state and Reward sequence $S_1,R_2, S_2, \cdots$ is a Markov process $\langle \mathcal{S,P^{\pi}, R^{\pi}, \gamma} \rangle$
   -  where
      - ***Transition probability under a policy***: The transition probability under a policy is the weighted sum of the environment's transition probabilities for all possible actions. $\mathcal {P^{\pi}_{ss'}}=\mathcal{\sum_{a \in A} \pi(a|s)P^{a}_{ss'}}$
        - $\pi(a|s)$ is your behavior: What is the chance you actually take action a. $\pi(Facebook∣Class 1)=.5$
        - $P^{a}_{ss'}$ : is the physics of the world- If you take action a, what is the chance you end up in state $s^{\prime}$
      - ***Reward function under a policy:*** The reward function under a policy is the weighted sum of the expected immediate rewards for all possible actions, weighted by their selection probabilities under that policy. $\mathcal {R^{\pi}_{s}}=\mathcal{\sum_{a \in A} \pi(a|s)R^{a}_{s}}$
        -  If your policy in Class 3 is a uniform random one (π=0.5) where you either Study (R=+10) or go to the Pub (R=+1), your average immediate reward for that state is $(0.5×10)+(0.5×1)=5.5$

#### Transition probability under a policy $\mathcal {P^{\pi}_{ss'}}$
The transition probability under a policy is the weighted average of the transition probabilities for all possible actions.
$$\mathcal {P^{\pi}_{ss'}}=P_{\pi}(S_{t+1}=s'\mid S_t=s)=\mathcal{\sum_{a \in A} \pi(a|s)P^{a}_{ss'}}$$

- $\large{\pi(a|s)}$: probability of choosing action $a$ in state $s$
- $\large{P^{a}_{ss'}}$: probability of moving from 
$s$ to $s^{\prime}$ after taking action $a$

#### Expected Reward under a policy
The expected reward under a policy is the weighted average of the rewards from all possible actions.
$$\mathcal {R^{\pi}_{s}}=\mathbb E_{\pi}[R_{t+1}\mid S_t=s]=\mathcal{\sum_{a \in A} \pi(a|s)R^{a}_{s}}$$
- $\large{R^{a}_{s}}$: expected reward for taking action $a$ in state $s$
>>If your policy in Class 3 is a uniform random one (π=0.5) where you either Study (R=+10) or go to the Pub (R=+1), your average immediate reward for that state is $(0.5×10)+(0.5×1)=5.5$
---
<p align="center"><img width="80%" src="./assets/MRP_1.png" /></p>

#### Value Function(State-value function) in MDPs $(v_{\pi}(s))$:
The state-value function $v_{\pi}(s)$ of an `MDP` is the expected return starting from `state s` and then following policy $\pi$
$$\mathcal v_{\pi}(s)=\mathbb {E_{\pi}}[G_t| S_t=s]$$

**Bellman Expectation equation for value function in MDPs**

$\begin{aligned}
v_{\pi}(s)
&=\mathbb E_{\pi}[G_t\mid S_t=s]\\
&=\mathbb E_{\pi}[
R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\mid S_t=s]\\
&=\mathbb E_{\pi}[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s]\\
&=\mathbb E_{\pi}[R_{t+1}\mid S_t=s]
+\gamma\mathbb E_{\pi}[G_{t+1}\mid S_t=s]\\
&=R^{\pi}_s
+\gamma\mathbb E_{\pi}[v_{\pi}(S_{t+1})\mid S_t=s].
\end{aligned}$

Now expand the expectation over all possible next states:

$\begin{aligned}
\mathbb E_{\pi}[v_{\pi}(S_{t+1})\mid S_t=s]
&=
\sum_{s'\in\mathcal S}
\ P_{\pi}(S_{t+1}=s'\mid S_t=s)v_{\pi}(s')\\
&=
\sum_{s'\in\mathcal S}P^{\pi}_{ss'}v(s').
\end{aligned}$

Hence,

$$ v_{\pi}(s) = R^{\pi}_s+\gamma
\sum_{s'\in\mathcal S}P^{\pi}_{ss'}v_{\pi}(s')$$

This is the Bellman expectation equation for the policy-induced MRP.

#### Action-value function in MDPs $(q_{\pi}(s,a))$
The action-value function $(q_{\pi}(s,a))$ is the expected return starting from state s, taking action s, and then folowing the policy $\pi$
$$\mathcal q_{\pi}(s,a)=\mathbb {E_{\pi}}[G_t \mid S_t=s, A_t=a]$$

**Bellman Expectation equation for action-value function in MDPs**
$\begin{aligned}
\mathcal q_{\pi}(s,a)
&=\mathbb {E_{\pi}}[G_t \mid S_t=s, A_t=a]\\
&=\mathbb E_{\pi}[
R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\mid S_t=s, A_t=a]\\
&=\mathbb E_{\pi}[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s, A_t=a]\\
&=\mathbb E_{\pi}[R_{t+1}\mid S_t=s, A_t=a]
+\gamma\mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a]\\
&=\mathbb E[R_{t+1}\mid S_t=s, A_t=a]
+\gamma\mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a] [\text{Although the current action a is fixed, all future actions after time 
t are selected according to
π. Therefore, the future return depends on}]\\
&=R^{a}_s
+\gamma\mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a].
\end{aligned}$

Now apply the law of iterated expectations over $S_{t+1}$
$\begin{aligned}
\mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a]
&=
\sum_{s'\in\mathcal S}
\ P(S_{t+1}=s'\mid S_t=s, A_t=a)\cdot \mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a, S_{t+1}=s^{\prime}]\\
\end{aligned}$

By the Markov property, once the next state is $s^{\prime}$, the expected future return is

> $\mathbb E_{\pi}[G_{t+1}\mid S_t=s, A_t=a, S_{t+1}=s^{\prime}] = v_{\pi}(s^{\prime})$

Hence,

$$q_{\pi}(s,a) = R^{a}_s+\gamma
\sum_{s'\in\mathcal S}P^{a}_{ss'}v_{\pi}(s^{\prime})$$

This is the Bellman expectation equation for the action-value function. 

$$q_{\pi}(s,a)=\mathbb {E_{\pi}}[R_{t+1}+ \gamma \mathcal{q_{\pi}(S_{t+1},A_{t+1})} | S_t=s, A_t=a ]$$

#### Relationship between $v_{\pi}(s) \text{ vs } q_{\pi}(s,a)$ :
From s to subsequent state by taking some action the action value

$$\begin{align*}
v_\pi(s) &= \mathcal{R}^\pi_s + \gamma \sum_{s'} \mathcal{P}^\pi_{ss'} v_\pi(s') \\
&= \left[ \sum_{a} \pi(a|s) R^a_s \right] + \gamma \sum_{s'} \left[ \sum_{a} \pi(a|s) P^a_{ss'} \right] v_\pi(s') \\
&= \sum_{a} \pi(a|s) \left[ R^a_s + \gamma \sum_{s'} P^a_{ss'} v_\pi(s') \right] \\
&= \sum_{a} \pi(a|s) \, q_\pi(s, a)
\end{align*}$$

$$v_{\pi}(s)=\sum_{a\in A}\pi(a|s)q_{\pi}(s,a)$$
$$q_{\pi}(s,a)=\mathcal {R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_{\pi}(s')}$$

$$v_{\pi}(s)=\mathcal{ \sum_{a\in A} \pi(a|s)(R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}v_{\pi}(s'))}$$
$$\gamma \sum_{s'\in S}P^{a}_{ss'}v_r(s') =\gamma {(
    P^{a}_{s's'_1}v_{\pi}(s'_1)+ P^{a}_{s'_1 s'_2}v_{\pi}(s'_2) 
    )}$$

$$q_{\pi}(s,a)=\mathcal {R^{a}_{s}+ \gamma \sum_{s'\in S}P^{a}_{ss'}\sum_{a'\in A}\pi(a'|s')q_{\pi}(s',a')}$$


---


**Bellman Equation Matrix Form:**
$$v_{\pi}=\mathcal{R^{\pi} +\gamma P^{\pi} v_{\pi}}$$
$$v_{\pi}=\mathcal{(I-\gamma P^{\pi} )^{-1} R^{\pi} }$$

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
$\begin{aligned}
q_\pi(\text{C3}, \text{Study}) &= 10 \\
q_\pi(\text{C3}, \text{Pub}) &= 4.78 \\
\pi(\text{Study} \mid \text{C3}) &= 0.5 \\
\pi(\text{Pub} \mid \text{C3}) &= 0.5 \\
v_\pi(\text{C3}) &= 0.5(10) + 0.5(4.78) = 7.39 \approx 7.4
\end{aligned}$


$\begin{aligned}
v_\pi(\text{C3}) &= \pi(\text{Study} \mid \text{C3}) \cdot q_\pi(\text{C3}, \text{Study}) + \pi(\text{Pub} \mid \text{C3}) \cdot q_\pi(\text{C3}, \text{Pub}) \\
&= 0.5 \times 10 + 0.5 \times 4.78 \\
&= 5 + 2.39 \\
&= 7.39 \\
&\approx 7.4
\end{aligned}$

#### Optimal  State-Value function( $v_{*}(s)$ ) and Action-Value function( $q_{*}(s,a)$ ):
***State-Value function( $v_{*}(s)$ ):*** The optimal state-value function is the maximum value function over all policies.
$$\mathcal{v_{*}(s)=\max_{\pi}v_{\pi}(s)}$$

***Action-Value function( $q_{*}(s,a)$ ):*** The optimal action-value function is the maximum action-value function over all policies.
$$\mathcal{q_{*}(s,a)=\max_{\pi}q_{\pi}(s,a)}$$
- Optimal valu function specifies the best possible perfomance in the MDP.
- An MDP is solved when we get optimal value function.

<p align="center"><img width="80%" src="./assets/optimal-value.png" /></p>

#### 1. Explicit Calculation of Return ( $(G_t)$ )

The return is the total discounted reward from a specific sequence of states.  
Formula:


$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots$


**Example**: Starting from Class 1 (C1) with $\gamma = 0.5$:

- Episode: C1 → FB → FB → C1 → C2 → Sleep  
- Rewards: C1 ($-2$), FB ($-1$), FB ($-1$), C1 ($-2$), C2 ($-2$), Sleep ($0$)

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

**Example**: Calculation for Class 3 (C3) with $\gamma = 1$:

- $(R_{C3} = -2)$  
- Transitions: 60% to Pass ($v = 10$), 40% to Pub ($v = 0.8$)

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

Under a fixed policy $(\pi)$, the state-value is the weighted average of the action-values ($q^\pi$) for that state.  
Formula:

$
v^\pi(s) = \sum_{a \in A} \pi(a \mid s) \left( R_s^a + \gamma \sum_{s' \in S} P_{ss'}^a v^\pi(s') \right)
$

**Example**: Calculation for Class 3 (C3) with $\pi(a \mid s) = 0.5$ and $\gamma = 1$:

- Action **Study**: Reward $+10$, leads to Sleep ($v = 0$)  
  $
  q^\pi(\text{C3}, \text{Study}) = 10 + 0 = 10
  $

- Action **Pub**: Reward $+1$, transitions to C1 ($v = -1.3$), C2 ($v = 2.7$), C3 ($v = 7.4$)  
  $q^\pi(\text{C3}, \text{Pub}) = 1 + \big(0.2 \times -1.3 + 0.4 \times 2.7 + 0.4 \times 7.4\big) = 1 + 3.78 = 4.78$

Final State-Value:

$
v^\pi(\text{C3}) = 0.5 \times 10 + 0.5 \times 4.78 = 5 + 2.39 = 7.39 \approx 7.4
$

---

#### 4. Explicit Calculation of Optimal State-Value ($(v^*(s))$)

The optimal value is the maximum of all possible action-values $(q^*)$ for that state.  
Formula:

$
v^*(s) = \max_a \left( R_s^a + \gamma \sum_{s' \in S} P_{ss'}^a v^*(s') \right)
$

**Example 1**: Calculation for Class 1 (C1) with $\gamma = 1$:

- Optimal values: $v^*(\text{C2}) = 8$, $v^*(\text{FB}) = 6$

- Action **Study**: Reward $-2$, leads to Class 2 ($v^* = 8$)  
  $
  -2 + 8 = 6
  $

- Action **Facebook**: Reward $-1$, leads to Facebook ($v^* = 6$)  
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

- Since $10 > 8.4$, the **argmax** is "Study":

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


>>:
## Extention to MDPs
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
A Partially Observable Markov Decision Process (POMDP) is a mathematical framework for decision-making where an agent cannot directly observe the actual state of the environment. A POMDP can also be viewed as a hidden-state Markov model with actions, rewards, and observations.<br>
A Partially Observable Markov Decision Process (POMDP) is defined as a tuple
$
\langle S, A, {\color{red}\mathcal{O}}, P, R, {\color{red}Z}, \gamma , {\color{red} \mathcal b_0}\rangle,
$
- where $S$ is a finite set of hidden states
- $A$ is a finite set of actions 
  > $$A = \{ A_1, A_2,\cdots,A_n\}$$
  > $$\text{Example:  } A = \{ Search R_1, Search R_2\}$$
- $\mathcal{O}$ is a finite set of observations.
  > $$\mathcal O=\{o_1,o_2,\ldots,o_k\}$$
  > Exaple: $\mathcal O=\{\text{Detected},\text{Not Detected}\}$
- The state transition probability function $P$ is given by
$$P^{a}_{ss'} = P(S_{t+1} = s' \mid S_t = s, A_t = a).$$
- The reward function $R$
  > 1. Expected immediate reward given the actual hidden state and action. 
    > $$R^{a}_{s} = \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a].$$ 
    >>>> Example: $R(R_1,\text{Search }R_1)=100$
  > 2. Expected immediate reward given the agent's belief and action.
      > $$R(b,a)=\sum_s b(s)R(s,a)$$
      > $$R^{\pi}_b=\sum_{a\in A}  \pi(a\mid b)R(b,a)$$
  > Expected reward is the average reward an agent expects to receive when taking an action, considering the probability of being in each possible hidden state.
-  $Z$ is an observation function: Observation probability describes what the agent senses after the transition.
    > the probability of receiving observation $o$ , given that the new state is $s^{\prime}$ and the previous action was $a$
    > $$Z^{a}_{s'o} = P(O_{t+1} = o \mid S_{t+1} = s', A_t = a).$$
    > Example: $Z(R_1,a,\text{Detected})=0.90$
- Finally, $\gamma$ is the discount factor with $\gamma \in [0,1]$.
- $\mathcal b_0$: the initial belief distribution over states.
    > $$b_0(s)=P(S_0=s)$$

#### POMDP interaction sequence
At time $t$:
- The environment is in hidden state $S_t$.
- The agent chooses action $A_t$.
- The environment transitions to $S_{t+1}$.
- The agent receives reward $R_{t+1}$.
- The agent receives observation $O_{t+1}$.

The transition and observation probabilities are:
$$P(S_{t+1} = s' \mid S_t = s, A_t = a) = \mathcal{P}(s' \mid s, a)$$
and
$$P(O_{t+1} = o \mid S_{t+1} = s', A_t = a) = \mathcal{Z}(o \mid s', a).$$

> The agent observes $A_t$, $R_{t+1}$, and $O_{t+1}$, but not $S_t$ or $S_{t+1}$ directly.

#### Action $A$:
  >At time t, the agent chooses an action $A_t$, usually based on its observation history or current belief state.

#### Belief States:
Since the agent cannot see the true state, it maintains a belief state: a probability distribution over possible current states, given the history so far.

$$b_t(s) =
\big(
\mathbb P(S_t = s_1 \mid H_t = h),
\ldots,
\mathbb P(S_t = s_n \mid H_t = h)
\big)$$

if the history before choosing $A_t$ is
> $$H_t = (A_0, O_1, R_1, ..., A_{t−1}, O_t, R_t)$$
> then the believe state: 
> $$b_t(s) = \large {\mathbb P(S_t = s \mid H_t)} \large$$
>>
>After taking an action and receiving a new observation, the agent updates its belief using Bayes’ rule:
>
> $$b_{t+1}(s') = \eta Z(o \mid s', a) \sum_{s \in S} T(s' \mid s, a) b_t(s),$$
>
> Where $\eta$ is a normalizing constant that makes the probabilities sum to 1.


> [**Concreate Example**](./2.1_extention_of_mdps.md)

Value function:
> $$\begin{aligned}
v_\pi(b)
&=\mathbb E_\pi[G_t\mid b_t=b]\\
&=\mathbb E_\pi[
R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\mid b_t=b]\\
&=\mathbb E_\pi[
R_{t+1}+\gamma G_{t+1}
\mid b_t=b]\\
&=\mathbb E_\pi[R_{t+1}\mid b_t=b]
+\gamma\mathbb E_\pi[G_{t+1}\mid b_t=b]\\
&=R(b,\pi)
+\gamma\mathbb E_\pi[v_\pi(b_{t+1})\mid b_t=b].
\end{aligned}$$

We know that
> $$\mathbb E_\pi[v_\pi(b_{t+1})\mid b_t=b]=\sum_{a\in A}\pi(a\mid b) \sum_{o \in O} P(o \mid b, a) v^{\pi}(\tau(b, a, o))$$

> $$\begin{aligned} v_\pi(b)
&=
R^{\pi}_b + \gamma \sum_{a\in A}\pi(a\mid b) \sum_{o \in O} P(o \mid b, a) v^{\pi}(\tau(b, a, o))\\
&=\sum_{a\in A}  \pi(a\mid b)R(b,a) + \gamma \sum_{a\in A}\pi(a\mid b) \sum_{o \in O} P(o \mid b, a) v^{\pi}(\tau(b, a, o))\\
&=\sum_{a\in A}  \pi(a\mid b)\left[ R^a_b+ \gamma \sum_{o \in O} P(o \mid b, a) v^{\pi}(\tau(b, a, o))\right]
\end{aligned}$$

> This is called Bellman equation

Action-value function:
$$q^{\pi}(b, a)=R^a_b+ \gamma \sum_{o \in O} P(o \mid b, a) v^{\pi}(\tau(b, a, o))$$

Optimal Equation:
$$v_{*}(b)=\max_{a} q_{*}(b,a)$$
$$\mathcal {q_{*}(b,a)= R^a_b+ \gamma \sum_{o \in O} P(o \mid b, a) v^{*}(\tau(b, a, o))}$$

$$\mathcal {v_{*}(b)=\max_{a}\left[R^a_b+ \gamma \sum_{o \in O} P(o \mid b, a) v^{*}(\tau(b, a, o))\right]}$$

$$\displaystyle \pi^*(b)=\arg\max_a Q^*(b,a)$$

***Optimal Action Value Function: $q_{*}(s,a)$***
$$\mathcal {q_{*}(b,a)=R^{a}_{b}+\gamma\sum_{o \in O} P(o \mid b, a)\max_{a'} q_{*}(\tau(b, a, o),a')}$$



#### Reduction in POMDPs:


#### Ergodic Markov Process


### Average Value Function
