"""A behavior tree in 120 lines: the same node types that upstream takes from the py_trees library.

A behavior tree is a decision that the robot makes again 10 times each second. Each node
answers a tick with one of three words: SUCCESS, FAILURE or RUNNING. The inner nodes decide
which child gets the tick. Upstream: tutorial 15, `scripts/lime_bt.py` and `scripts/patrol.py`.
"""

from enum import Enum


class Status(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    RUNNING = "running"


class Node:
    def __init__(self, name):
        self.name = name

    def tick(self, board):
        raise NotImplementedError

    def halt(self):
        """The tree takes the tick away from a node that is RUNNING."""


class Condition(Node):
    """A question about the blackboard. `check(board)` gives True or False. Never RUNNING."""

    def __init__(self, name, check):
        super().__init__(name)
        self.check = check

    def tick(self, board):
        return Status.SUCCESS if self.check(board) else Status.FAILURE


class Action(Node):
    """A long action. `start(board)` returns a generator. Each tick runs it to its next `yield`.

    The generator returns True for success and False for failure. When the tree halts the
    action, Python raises GeneratorExit at the `yield`. A `finally` block there stops the robot.
    """

    def __init__(self, name, start):
        super().__init__(name)
        self.start, self.run = start, None

    def tick(self, board):
        if self.run is None:
            self.run = self.start(board)
        board["active"] = self.name
        try:
            next(self.run)
            return Status.RUNNING
        except StopIteration as stop:
            self.run = None
            return Status.FAILURE if stop.value is False else Status.SUCCESS

    def halt(self):
        if self.run is not None:
            self.run.close()
            self.run = None


class Composite(Node):
    def __init__(self, name, children, memory):
        super().__init__(name)
        self.children, self.memory, self.current = list(children), memory, 0

    def halt(self):
        for child in self.children:
            child.halt()
        self.current = 0

    def _tick(self, board, stop_on):
        """Ticks the children in order until one answers RUNNING or `stop_on`."""
        first = self.current if self.memory else 0
        for index in range(first, len(self.children)):
            status = self.children[index].tick(board)
            if status in (Status.RUNNING, stop_on):
                for later in self.children[index + 1:]:  # a child after this one loses its tick
                    later.halt()
                self.current = index if status is Status.RUNNING else 0
                return status
        self.current = 0
        return Status.FAILURE if stop_on is Status.SUCCESS else Status.SUCCESS


class Sequence(Composite):
    """Do all children in order. One FAILURE fails the sequence.

    memory=True   go on with the child that was RUNNING at the last tick
    memory=False  ask each child again from the first one, at each tick
    """

    def __init__(self, name, children, memory=True):
        super().__init__(name, children, memory)

    def tick(self, board):
        return self._tick(board, Status.FAILURE)


class Selector(Composite):
    """Try the children in order of priority. The first one that does not fail wins.

    Without memory, a child with a higher priority can take the tick from a RUNNING child.
    """

    def __init__(self, name, children, memory=False):
        super().__init__(name, children, memory)

    def tick(self, board):
        return self._tick(board, Status.SUCCESS)


class ForEach(Node):
    """Runs the child once for each item of the list `board[source]`. The item is in `board[target]`."""

    def __init__(self, name, child, source, target):
        super().__init__(name)
        self.child, self.source, self.target, self.index = child, source, target, 0

    def tick(self, board):
        while self.index < len(board[self.source]):
            board[self.target] = board[self.source][self.index]
            status = self.child.tick(board)
            if status is Status.RUNNING:
                return status
            if status is Status.FAILURE:
                self.index = 0
                return status
            self.index += 1
        self.index = 0
        return Status.SUCCESS

    def halt(self):
        self.child.halt()
        self.index = 0


class SuccessIsRunning(Node):
    """Turns the SUCCESS of the child into RUNNING. The parent then asks again at the next tick."""

    def __init__(self, name, child):
        super().__init__(name)
        self.child = child

    def tick(self, board):
        status = self.child.tick(board)
        return Status.RUNNING if status is Status.SUCCESS else status

    def halt(self):
        self.child.halt()
