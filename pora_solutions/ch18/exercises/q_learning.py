import copy
from collections import deque
from tqdm import tqdm
import numpy as np
import torch
import random

from cartpole import Cartpole, Agent

class Transition():
    def __init__(self, s, a, r, sp) -> None:
        self.state = s
        self.action = a
        self.reward = r
        self.next_state = sp

class QLearning(Agent):
    def __init__(self, 
        state_dim: int, 
        action_dim: int, 
        hidden_dim: int=24,
        buffer_length: int=1000,
        eps_decay: int=10000,
        use_gpu: bool=False,
        ) -> None:
        """
        Args:
            state_dim: state dimension for the environment
            action_dim: action dimension for the environment
            hidden_dim: dimension of the hidden layers of the policy network
            buffer_length: max number of samples to store in replay buffer
            eps_decay: increase to slow the rate of epsilon decrease for
                       epsilon-greedy exploration
            use_gpu: whether to use GPU
        """
        super().__init__(state_dim, action_dim, name="q_learning", use_gpu=use_gpu)
        self.hidden_dim = hidden_dim
        self.policy_network = self.build_network().to(self.device)
        self.initial_state_dict = copy.deepcopy(self.policy_network.state_dict())
        self.buffer_length = buffer_length
        self.buffer = deque([], maxlen=buffer_length) # empty replay buffer with the 1000 most recent transitions
        self.iteration = 0
        self.eps_decay = eps_decay

    def reset(self):
        """Reset model, buffer, and iteration count."""
        self.policy_network.load_state_dict(self.initial_state_dict)
        self.buffer = deque([], maxlen=self.buffer_length)
        self.iteration = 0

    def eps_threshold(self) -> float:
        """
        Compute epsilon threshold for eps-greedy exploration that decreases
        as the iteration count increases.
        """
        eps_start, eps_end = 0.9, 0.05
        self.iteration += 1
        return eps_end + (eps_start - eps_end) * np.exp(-1 * self.iteration / self.eps_decay)

    def build_network(self) -> torch.nn.Module:
        """
        Construct a Multi-Layer Perceptron that takes as input the state vector
        and outputs the Q-value vector Q(s, a) for the state. This network has
        3 layers (2 hidden layers) with ReLU activation.

        Returns:
            Network model.
        """
        ##### YOUR CODE STARTS HERE #####
        # The Q-network is a function that reads the 4 state numbers and returns one
        # number for each action: "how much total reward do I expect if I push left
        # (output 0) or right (output 1) now and act well afterwards?"
        # Three linear layers with a ReLU after the first two give the 2 hidden layers.
        return torch.nn.Sequential(
            torch.nn.Linear(self.state_dim, self.hidden_dim),   # state (4) -> hidden layer 1
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, self.hidden_dim),  # hidden layer 1 -> hidden layer 2
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, self.action_dim),  # hidden layer 2 -> Q(s, left), Q(s, right)
        )  # no activation at the output: a Q-value can be any real number
        ###### YOUR CODE ENDS HERE ######

    def policy(self, state: np.ndarray) -> np.ndarray:
        """
        Evaluate policy at the given state.

        Args:
            state: state to evaluate policy

        Returns:
            Optimal action to take from the state.
        """
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return torch.argmax(
                self.policy_network(state.to(self.device)), dim=1).numpy()

    def policy_train(self, state: np.ndarray) -> torch.Tensor:
        """
        Evaluate policy at the given state. This will be used during
        the training process in self.train(). Uses an eps-greedy
        approach.

        Args:
            state: state to evaluate policy

        Returns:
            Optimal action to take from the state.
        """
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        ##### YOUR CODE STARTS HERE #####
        # Epsilon-greedy rule (Section 18.5.1, Algorithm 9): throw a biased coin.
        # With probability epsilon the agent takes a random action (it explores).
        # In the other case it takes the action with the largest Q-value (it exploits).
        # self.eps_threshold() makes epsilon smaller in each call, from 0.9 down to 0.05.
        if random.random() < self.eps_threshold():
            # Explore: one uniform random action index, shape (1,)
            return torch.randint(self.action_dim, (1,), device=self.device)
        with torch.no_grad():  # the action choice is not a part of the loss, so no gradient
            # Exploit: the index of the largest Q-value in the row, shape (1,)
            return torch.argmax(self.policy_network(state), dim=1)
        ###### YOUR CODE ENDS HERE ######

    def compute_target(self, reward: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        """
        Compute target Q-value, reward if terminal (next_state is None) or
        reward + gamma * max_a Q(next_state, a) otherwise.
        """
        ##### YOUR CODE STARTS HERE #####
        # The target y is the value that Q(s, a) must move to (Algorithm 9, equation 18.23).
        # If the episode ended in this step, no future reward exists, so y = r.
        # In the other case y = r + gamma * (the best Q-value in the next state).
        if next_state is None:
            return reward  # terminal sample: y = r, shape (1,)
        with torch.no_grad():  # the target is a fixed number, the gradient must not flow through it
            best_next_q = torch.max(self.policy_network(next_state), dim=1).values  # max_a' Q(s', a'), shape (1,)
        return reward + self.gamma * best_next_q
        ###### YOUR CODE ENDS HERE ######

    def add_to_buffer(self, state, action, reward, next_state) -> None:
        """Add a transition to the buffer."""
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        reward = torch.tensor([reward])
        if next_state is not None:
            next_state = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
        self.buffer.append(Transition(state, action, reward, next_state))

    def sample_buffer(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample replay buffer.

        Returns:
            States, actions, and targets for the minibatch.
        """
        assert len(self.buffer) > self.batch_size
        samples = random.sample(self.buffer, self.batch_size)

        states, actions, targets = [], [], []
        for i in range(self.batch_size):
            s = samples[i].state.to(self.device)
            a = samples[i].action.item()
            r = samples[i].reward.to(self.device)
            sp = None if samples[i].next_state is None else samples[i].next_state.to(self.device)
            states.append(s)
            actions.append(a)
            targets.append(self.compute_target(r, sp))
        
        return torch.cat(states), \
               torch.tensor(actions, dtype=torch.int64).to(self.device).unsqueeze(1), \
               torch.cat(targets).unsqueeze(1)

    def train(self, cartpole: Cartpole, num_episodes: int=100) -> None:
        """
        Train action-value network using deep Q-learning approach described in Algorithm 1 
        from "Playing Atari with Deep Reinforcement Learning".

        Args:
            cartpole: cart-pole environment to train in
            num_episodes: number of episodes to run
        """
        self.reset() # reset model params, replay buffer, epsilon-greedy status
        cartpole.env.reset(seed=0)

        # Define optimizer and loss function
        optimizer = torch.optim.AdamW(self.policy_network.parameters(), 
            lr=self.learning_rate)
        loss_function = torch.nn.MSELoss()

        reward_history = []
        avg_q_history = []
        eval_batch = None
        for episode in tqdm(range(num_episodes)):
            # Initialize episode by resetting the environment
            state, _ = cartpole.env.reset()
            total_reward = 0
            terminated, truncated = False, False

            # Run episode
            while not terminated and not truncated:
                ##### YOUR CODE STARTS HERE #####
                # One step of interaction (Algorithm 9): select an action, apply it,
                # and store what happened in the replay buffer.
                # A transition that ends with a fallen pole gets next_state = None.
                # This tells compute_target() that no future reward exists.
                action = self.policy_train(state)  # 1) epsilon-greedy action, tensor of shape (1,)
                next_state, reward, terminated, truncated, _ = cartpole.env.step(action.item())  # 2) the environment wants a Python int
                # 3) `terminated` means failure (pole or cart out of limits): store None.
                #    `truncated` means only that the 500-step time limit ended the episode.
                #    The pole still stands then, so the next state stays in the transition.
                self.add_to_buffer(state, action, reward, None if terminated else next_state)
                ###### YOUR CODE ENDS HERE ######

                state = next_state
                total_reward += reward

                # If the buffer is not yet big enough, skip
                if len(self.buffer) <= self.batch_size:
                    eval_batch = copy.deepcopy(self.buffer)
                    continue

                ##### YOUR CODE STARTS HERE #####
                # Learn from a random mini-batch of old transitions (experience replay).
                # Random old samples are less correlated than the last few steps.
                # The loss is the mean squared difference between Q(s, a) and the target y.
                states, actions, targets = self.sample_buffer()  # shapes (B, 4), (B, 1), (B, 1)
                # The network returns Q for both actions; gather keeps the Q of the action that was taken
                q_values = self.policy_network(states).gather(1, actions)  # shape (B, 1)
                loss = loss_function(q_values, targets)  # mean of (y - Q(s, a))^2 over the mini-batch
                ###### YOUR CODE ENDS HERE ######

                # Run a gradient descent step
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(
                    self.policy_network.parameters(), 
                    100
                )
                optimizer.step()

            # Store reward for the episode
            reward_history.append(total_reward)

            # For training status visualization, we store the average of the max
            # Q-value for a mini batch of states, which we should see steadily
            # increasing over the episodes
            value = 0
            with torch.no_grad():
                for sample in eval_batch:
                    state = sample.state.to(self.device)
                    value += torch.max(self.policy_network(state)) / len(eval_batch)
            avg_q_history.append(value)

        self.plot_rewards(avg_q_history, ylabel='Avg Max Q')
        self.plot_rewards(reward_history)