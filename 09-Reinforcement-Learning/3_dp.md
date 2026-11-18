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


---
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
