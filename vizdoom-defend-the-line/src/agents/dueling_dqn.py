from src.agents.dqn import DQNAgent


class DuelingDQNAgent(DQNAgent):
    """DQN agent using a dueling Q-network and the shared DQN update."""
