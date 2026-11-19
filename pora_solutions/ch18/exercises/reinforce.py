import copy
from tqdm import tqdm
import numpy as np
import torch

from cartpole import Cartpole, Agent

class Reinforce(Agent):
    def __init__(self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int=24
        ) -> None:
        """
        Args:
            state_dim: state dimension for the environment
            action_dim: action dimension for the environment
            hidden_dim: dimension of the hidden layers of the policy network
        """
        super().__init__(state_dim, action_dim, name="reinforce")
        self.hidden_dim = hidden_dim
        self.policy_network = self.build_network()
        self.initial_state_dict = copy.deepcopy(self.policy_network.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_network.parameters())

    def reset(self):
        """Reset model."""
        self.policy_network.load_state_dict(self.initial_state_dict)

    def build_network(self) -> torch.nn.Module:
        """
        Construct a Multi-Layer Perceptron that takes as input the state vector
        and outputs a vector of action probabilities for the state. This network has
        2 layers with ReLU activation and softmax output.

        Returns:
            Network model.
        """
        ##### YOUR CODE STARTS HERE #####
        # The policy network reads the 4 state numbers and returns 2 probabilities:
        # the chance to push left and the chance to push right.
        # The softmax makes the 2 outputs positive with a sum of 1, so they are a
        # valid probability distribution pi_theta(u | x) (Section 18.5.2).
        return torch.nn.Sequential(
            torch.nn.Linear(self.state_dim, self.hidden_dim),   # state (4) -> hidden layer
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, self.action_dim),  # hidden layer -> one score for each action
            torch.nn.Softmax(dim=-1),                           # scores -> probabilities along the action axis
        )
        ###### YOUR CODE ENDS HERE ######

    def policy(self, state: np.ndarray) -> np.ndarray:
        """
        Evaluate learned stochastic policy.

        Args:
            state: state to evaluate policy

        Returns:
            Action to take from the state.
        """
        with torch.no_grad():
            state = torch.tensor(state, dtype=torch.float).unsqueeze(0)
            action_probs = self.policy_network(state)
            action_distribution = torch.distributions.Categorical(action_probs)
            return action_distribution.sample().numpy().reshape(1)

    def policy_train(self, state: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate policy at the given state. This will be used during
        the training process in self.train().

        Args:
            state: state to evaluate policy

        Returns:
            Action sampled from the policy distribution, log probability
            of the sampled action.
        """
        state = torch.tensor(state, dtype=torch.float).unsqueeze(0)

        ##### YOUR CODE STARTS HERE #####
        # The policy is stochastic: the agent draws the action from the probabilities.
        # The draw itself gives the exploration; no epsilon is necessary.
        # The log-probability of the drawn action stays in the autograd graph, because
        # the policy gradient is the gradient of this number (equation 18.32).
        action_probs = self.policy_network(state)                        # shape (1, 2), with gradient
        action_distribution = torch.distributions.Categorical(action_probs)
        action = action_distribution.sample()                            # 0 or 1, shape (1,)
        return action, action_distribution.log_prob(action)              # log pi_theta(u_t | x_t), shape (1,)
        ###### YOUR CODE ENDS HERE ######

    def sample_episode(self, cartpole : Cartpole) -> tuple[list[float], list[float]]:
        """
        Sample an episode from the environment.

        Args:
            cartpole: cartpole environment

        Returns:
            List of rewards at each timestep.
            List of log probabilities of the actions taken at each timestep.
        """
        log_probs = []
        rewards = []
        terminated, truncated = False, False
        state, _ = cartpole.env.reset()
        while not terminated and not truncated:
            action, log_prob = self.policy_train(state)
            state, reward, terminated, truncated, _ = cartpole.env.step(action.item())
            log_probs.append(log_prob)
            rewards.append(reward)
        return rewards, log_probs

    def train(self, 
        cartpole: Cartpole, 
        num_episodes: int=1000, 
        use_causality: bool=False, 
        use_baseline: bool=True,
        ) -> None:
        """
        Train policy network using the REINFORCE algorithm.

        Args:
            cartpole: cartpole environment
            num_episodes: number of episodes to run
            use_causality: whether to use the "causality trick" when defining loss function
            use_baseline: whether to use a baseline when defining the loss function
        """
        self.reset()
        cartpole.env.reset(seed=0)

        reward_history = []
        for episode in tqdm(range(num_episodes)):
            # Sample cartpole episode and get list of rewards and log probabilities
            # of the actions taken
            rewards, log_probs = self.sample_episode(cartpole)
            reward_history.append(sum(rewards))

            returns = []
            ##### YOUR CODE STARTS HERE #####
            # R_t is the discounted sum of all rewards from step t to the end ("reward-to-go").
            # Walk from the last step to the first: R_t = r_t + gamma * R_{t+1}.
            # This gives all R_t in one pass and needs no double loop.
            reward_to_go = 0.0  # R_T = 0: no reward exists after the last step
            for reward in reversed(rewards):
                reward_to_go = reward + self.gamma * reward_to_go
                returns.insert(0, reward_to_go)  # insert at the front, so that returns[t] = R_t
            ###### YOUR CODE ENDS HERE ######
            assert len(returns) == len(rewards)
            returns = torch.tensor(returns)

            loss = []
            if use_causality:
                if use_baseline:
                    ##### YOUR CODE STARTS HERE #####
                    # Baseline b(tau): the mean of the reward-to-go values of this episode.
                    # After the subtraction, a step that is better than the average of the
                    # episode gets a positive weight and a worse step gets a negative weight.
                    # The division by the standard deviation keeps the step size equal for
                    # short and long episodes. The small number prevents a division by zero.
                    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
                    ###### YOUR CODE ENDS HERE ######

                ##### YOUR CODE STARTS HERE #####
                # "Causality trick" (Section 18.8, Problem 2): the weight of the action at
                # step t is R_t, the reward that came after this action. An action cannot
                # change a reward that the agent got before the action.
                # The minus sign is there because the optimizer minimizes, and we maximize.
                loss = [-log_prob * R_t for log_prob, R_t in zip(log_probs, returns)]
                ###### YOUR CODE ENDS HERE ######
            else:
                ##### YOUR CODE STARTS HERE #####
                # Standard REINFORCE (Algorithm 6): each action of the episode gets the same
                # weight, the total discounted return R(tau) = sum_t gamma^t r_t.
                # R(tau) is equal to the reward-to-go from step 0, which is returns[0].
                # The minus sign is there because the optimizer minimizes, and we maximize.
                loss = [-log_prob * returns[0] for log_prob in log_probs]
                ###### YOUR CODE ENDS HERE ######
            loss = torch.stack(loss).sum()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Visualize reward history
        self.plot_rewards(reward_history)