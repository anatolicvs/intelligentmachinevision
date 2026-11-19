import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LineString
from utils import Workspace2D, Node

class RRT(object):
    """ Represents a motion planning problem to be solved using the RRT algorithm."""
    def __init__(self, 
                 workspace: Workspace2D, 
                 x_init: tuple[float], 
                 x_goal: tuple[float]):
        self.workspace = workspace
        self.x_init = np.array(x_init)                  # initial state
        self.x_goal = np.array(x_goal)                  # goal state
        self.V = []             # list of Nodes in the tree
        self.path = None        # the final path as a list of states

    def plot_problem(self) -> None:
        """
        Plot the workspace, start, and goal points.
        """
        self.workspace.plot()
        plt.scatter([self.x_init[0], self.x_goal[0]], [self.x_init[1], self.x_goal[1]], color="green", s=30, zorder=10)
        plt.annotate(r"$x_{init}$", self.x_init[:2] + [.2, 0], fontsize=16)
        plt.annotate(r"$x_{goal}$", self.x_goal[:2] + [.2, 0], fontsize=16)

    def is_free_motion(self, x1: np.ndarray, x2: np.ndarray) -> bool:
        """
        Subject to the robot dynamics, returns whether a point robot moving
        along the shortest path from x1 to x2 would collide with any obstacles
        (implemented as a "black box")

        Args:
            x1: start state of motion
            x2: end state of motion

        Returns:
            Whether the motion from x1 to x2 is collision free.
        """
        raise NotImplementedError("is_free_motion must be overriden by a subclass of RRT")

    def nearest_neighbor(self, x: np.ndarray) -> int:
        """
        Given a query state x, returns the index of self.V such that the steering 
        distance (subject to robot dynamics) from V[i] to x is minimized.

        Args:
            x: query state

        Returns:
            Integer index of nearest point in self.V to x
        """
        raise NotImplementedError("nearest_neighbor must be overriden by a subclass of RRT")

    def neighbors(self, x: np.ndarray, r: float) -> list[Node]:
        """
        Given a query state x, returns the indices of self.V such that the distance
        from the query state to the states is less than r 

        Args:
            x: query state
            r: query radius

        Returns:
            List of Nodes in self.V of nodes with radius r of the query state.
        """
        raise NotImplementedError("neighbors must be overriden by a subclass of RRT")

    def steer_towards(self, x1: np.ndarray, x2: np.ndarray, eps: float) -> np.ndarray:
        """
        Steers from x1 towards x2 along the shortest path (subject to robot
        dynamics). Returns x2 if the length of this shortest path is less than
        eps, otherwise returns the point at distance eps along the path from
        x1 to x2.

        Args:
            x1: start state
            x2: target state
            eps: maximum steering distance

        Returns:
            State resulting from bounded steering
        """
        raise NotImplementedError("steer_towards must be overriden by a subclass of RRT")

    def solve(self, 
              eps: float, 
              max_iters: int=1000, 
              goal_bias: float=0.05, 
              shortcut: bool=False) -> bool:
        """
        Constructs an RRT rooted at self.x_init with the aim of producing a
        dynamically-feasible and obstacle-free trajectory from self.x_init
        to self.x_goal.

        Updates self.V and self.path if successful.

        Args:
            eps: maximum steering distance
            max_iters: maximum number of RRT iterations (early termination
                       is possible when a feasible solution is found)
            goal_bias: probability during each iteration of setting
                       x_rand = self.x_goal (instead of uniformly randly sampling
                       from the state space)

        Returns:
            Whether the solution was found
        """
        self.V = [Node(self.x_init)] # reset the list of nodes

        success = False

        ##### YOUR CODE STARTS HERE #####
        # RRT (Section 4.4.2 and Algorithm 3 of Problem 2): grow a tree from x_init, one short branch
        # per iteration. Each iteration picks a target point, finds the tree node that is nearest to
        # it, and takes one step of length eps at most from that node toward the target.
        # The planner keeps the step only if the straight segment touches no obstacle. It stops
        # when a new node is exactly the goal, and then walks the parent links back to the start.
        self.path = None                                    # forget the path of an earlier call
        for _ in range(max_iters):
            # Goal bias (alpha in Algorithm 3): with probability goal_bias the target is the goal.
            # Without it, a random sample is never exactly the goal and the planner cannot finish.
            if np.random.rand() < goal_bias:
                x_rand = self.x_goal
            else:
                x_rand = self.workspace.random_sample()     # uniform sample of the state space

            nn_idx = self.nearest_neighbor(x_rand)          # index of the nearest tree node
            x_near = self.V[nn_idx].point
            x_new = self.steer_towards(x_near, x_rand, eps) # argument order: from the tree, toward the sample

            # The collision check is for the short edge (x_near, x_new), not for (x_near, x_rand).
            if not self.is_free_motion(x_near, x_new):
                continue                                    # blocked: discard the sample, grow nothing

            self.V.append(Node(x_new, parent=nn_idx))       # new vertex and the edge to its parent

            # steer_towards returns the goal itself when the goal is nearer than eps,
            # so the exact comparison of Algorithm 3 (q' = q_G) is safe here.
            if (x_new == self.x_goal).all():
                success = True
                # Reconstruct the path: follow the parent indices from the goal node to the root.
                self.path = []
                idx = len(self.V) - 1                       # the goal node is the last node added
                while idx is not None:                      # the root has parent None
                    self.path.append(self.V[idx])
                    idx = self.V[idx].parent
                self.path.reverse()                         # the walk gave goal -> start; store start -> goal
                break
        ###### YOUR CODE ENDS HERE ######

        # Plot the results
        self.plot_problem()
        self.plot_tree(color="blue", linewidth=.5, label="RRT tree", alpha=0.5)
        if success:
            if shortcut:
                self.plot_path(color="purple", linewidth=2, label="Original solution path")
                self.shortcut_path()
                self.plot_path(color="green", linewidth=2, label="Shortcut solution path")
            else:
                self.plot_path(color="green", linewidth=2, label="Solution path")
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), fancybox=True, ncol=3)
            plt.scatter([node.point[0] for node in self.V], [node.point[1] for node in self.V])

        else:
            print("Solution not found!")

        return success

    def shortcut_path(self) -> None:
        """
        Iteratively removes nodes from solution path to find a shorter path
        which is still collision-free.

        Modifies self.path.
        """
        ##### YOUR CODE STARTS HERE #####
        # Shortcutting (Problem 2, part 2): an RRT path zigzags because each node came from a random
        # sample. Look at three consecutive path nodes A, B, C. If the straight segment A -> C is
        # collision-free, B is not needed: remove it. The triangle inequality says that
        # |AC| <= |AB| + |BC|, so the path can only get shorter.
        # One pass can open new shortcuts, so repeat the passes until one pass removes nothing.
        changed = True
        while changed:
            changed = False
            i = 1                                           # index 0 (start) and the last index (goal) stay
            while i < len(self.path) - 1:
                if self.is_free_motion(self.path[i - 1].point, self.path[i + 1].point):
                    self.path.pop(i)                        # drop B; the next candidate moves to index i
                    changed = True
                else:
                    i += 1                                  # B is necessary; test the next node
        ###### YOUR CODE ENDS HERE ######

    def solve_optimal(self, 
                      eps: float, 
                      max_iters: int=1000, 
                      goal_bias: float=0.05) -> float:
        """
        Compute a path from a start point to a goal region, avoiding obstacles, 
        using the RRT* algorithm.

        Args:
            eps: maximum steering distance
            max_iters: maximum number of RRT iterations (early termination
                       is possible when a feasible solution is found)
            goal_bias: probability during each iteration of setting
                       x_rand = self.x_goal (instead of uniformly randly sampling
                       from the state space)

        Returns:
            Cost-to-arrive at the goal node from the starting node, or inf if 
            no solution was found.
        """
        self.path = []
        start_node = Node(self.x_init, parent=None, cost=0, idx=0)

        self.V = [start_node]

        # Compute connection radius
        mu = self.workspace.width * self.workspace.height
        for obstacle in self.workspace.obstacles:
            mu -= obstacle.area
        r = lambda N: min(1.1*np.sqrt(3*mu/np.pi*np.log(N)/N), eps)

        # Search
        goal_idx = None
        for k in range(max_iters):
            # Sample a new point randomly, select the goal occasionally
            if np.random.rand() < goal_bias and goal_idx is None:
                x = self.x_goal
            else:
                x = self.workspace.random_sample()

            # Get nearest neighbor in current tree to sampled point, try to steer
            # towards it to define new sample point
            nn_idx = self.nearest_neighbor(x)
            x_near = self.V[nn_idx].point
            x_new = self.steer_towards(x_near, x, eps)

            # Check if the new sample point is in the workspace and there is a free motion to
            # connect to the tree
            if self.workspace.in_statespace(x_new) and self.is_free_motion(x_near, x_new):
                # Create new tree node, default assign parent to the nearest neighbor
                N = len(self.V)
                cost_to_arrive = self.V[nn_idx].cost + np.linalg.norm(x_new - x_near)
                new_node = Node(x_new, parent=nn_idx, cost=cost_to_arrive, idx=N)
                
                # Compute neighbors of the new node, within radius r
                near_nodes = self.neighbors(x_new, r(N))

                # Compute cost to near nodes, which is defined as the distance for this example
                cost_to_near_nodes = [np.linalg.norm(node.point - x_new) for node in near_nodes]

                # Sort the cost-to-arrive from lowest to highest for each nearby node and then
                # figure out the best parent node that is collision free
                sorted_costs = sorted([(cost + node.cost, i) for i, (node, cost) in enumerate(zip(near_nodes, cost_to_near_nodes))], key=lambda x: x[0])
                for cost, i in sorted_costs:
                    if cost < new_node.cost and self.is_free_motion(x_new, near_nodes[i].point):
                        new_node.parent = near_nodes[i].idx
                        new_node.cost = cost
                        break

                # Add new node to the tree
                self.V.append(new_node)
                if (new_node.point == self.x_goal).all():
                    goal_idx = N

                # For each nearby node to the new node, check if going through the new node to get to the
                # nearby node would have lower cost-to-arrive
                nodes_to_rewire = [near_nodes[i] for (i, cost) in enumerate(cost_to_near_nodes) if cost + new_node.cost < near_nodes[i].cost]

                # Rewire nearby nodes to new node as parent
                for near_node in nodes_to_rewire:
                    if not self.is_free_motion(x_new, near_node.point):
                        continue
                    cost = np.linalg.norm(x_new - near_node.point)
                    new_cost_to_arrive = new_node.cost + cost
                    cost_change = new_cost_to_arrive - near_node.cost

                    # Update the nearby node parent and cost
                    near_node.parent = new_node.idx
                    near_node.cost = new_cost_to_arrive

                    descendants_to_process = [near_node.idx]
                    while descendants_to_process:
                        current_node_idx = descendants_to_process.pop()
                        children_indices = [node.idx for node in self.V if node.parent == current_node_idx]
                        descendants_to_process.extend(children_indices)
                        for child_idx in children_indices:
                            self.V[child_idx].cost += cost_change
                                
        self.plot_problem()
        self.plot_tree(color="blue", linewidth=.5, label="RRT tree", alpha=0.5)
        if goal_idx is None:
            print("Solution not found!")
            return np.inf

        # Construct path
        self.path = []
        current_idx = goal_idx
        while current_idx is not None:
            self.path.append(self.V[current_idx])
            current_idx = self.V[current_idx].parent
        self.path.append(start_node)
        self.path.reverse()

        # Plot path
        self.plot_path(color="green", linewidth=2, label="Solution path")
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), fancybox=True, ncol=3)
        plt.scatter([node.point[0] for node in self.V], [node.point[1] for node in self.V])
        return self.V[goal_idx].cost

class GeometricRRT(RRT):
    """
    Represents a geometric planning problem, where the steering solution
    between two points is a straight line (Euclidean metric).
    """
    def nearest_neighbor(self, x: np.ndarray) -> int:
        ##### YOUR CODE STARTS HERE #####
        # The nearest neighbor is the tree node with the smallest Euclidean distance to x
        # (the metric d of Section 4.4.2, step 2). Stack all node points into one array,
        # subtract x from each row, and take the row with the smallest norm.
        points = np.array([node.point for node in self.V])          # shape (number of nodes, 2)
        return int(np.argmin(np.linalg.norm(points - x, axis=1)))   # index into self.V
        ###### YOUR CODE ENDS HERE ######

    def neighbors(self, x: np.ndarray, r: float) -> list[Node]:
        """
        Computes neighbors with Euclidean distance to x that is < r.
        """
        return [node for node in self.V if np.linalg.norm(node.point - x) < r]

    def steer_towards(self, x1: np.ndarray, x2: np.ndarray, eps: float) -> np.ndarray:
        # Consult function specification in parent (RRT) class.
        ##### YOUR CODE STARTS HERE #####
        # Take one bounded step from x1 toward x2 on the straight line (Section 4.4.2, step 3).
        # If x2 is nearer than eps, go all the way and return x2 itself, with no rounding error.
        # If not, move exactly the distance eps in the unit direction (x2 - x1) / |x2 - x1|.
        dist = np.linalg.norm(x2 - x1)                              # length of the straight path
        return x2 if dist < eps else x1 + eps * (x2 - x1) / dist
        ###### YOUR CODE ENDS HERE ######

    def is_free_motion(self, x1: np.ndarray, x2: np.ndarray) -> bool:
        # Consult function specification in parent (RRT) class.
        line = LineString([x1, x2])
        for obstacle in self.workspace.obstacles:
            if line.intersects(obstacle):
                return False
        return True

    def plot_tree(self, **kwargs):
        """Plot the searched tree."""
        for node in self.V:
            if node.parent is not None:
                parent_node = self.V[node.parent]
                x = [node.point[0], parent_node.point[0]]
                y = [node.point[1], parent_node.point[1]]
                plt.plot(x, y, linewidth=1, color="blue", alpha=0.2)

    def plot_path(self, **kwargs):
        """Plot the solution path."""
        if len(self.path) > 1:
            x = [node.point[0] for node in self.path]
            y = [node.point[1] for node in self.path]
            plt.plot(x, y, **kwargs)
