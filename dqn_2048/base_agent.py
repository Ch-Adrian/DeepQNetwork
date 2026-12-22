from abc import ABC, abstractmethod


class BaseAgent(ABC):
    def __init__(self, gamma) -> None:
        self.gamma = gamma

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def act(self):
        pass
