import time
import random
from collections import deque
import heapq
import matplotlib.pyplot as plt
import numpy as np

# ---------------- MAZE GENERATOR ----------------
def generate_maze(rows, cols, obstacle_prob=0.25):
    while True:
        maze = [[0 if random.random() > obstacle_prob else 1 for _ in range(cols)] for _ in range(rows)]

        start = (0, 0)
        goal = (rows-1, cols-1)

        maze[start[0]][start[1]] = 0
        maze[goal[0]][goal[1]] = 0

        # Ensure path exists using BFS
        queue = deque([start])
        visited = set([start])

        while queue:
            x, y = queue.popleft()
            if (x, y) == goal:
                return maze, start, goal

            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = x+dx, y+dy
                if 0 <= nx < rows and 0 <= ny < cols and maze[nx][ny] == 0 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))


# ---------------- INIT ----------------
rows, cols = 15, 15
maze, start, goal = generate_maze(rows, cols)

dirs = [(-1,0),(1,0),(0,-1),(0,1)]

def is_valid(x, y):
    return 0 <= x < rows and 0 <= y < cols and maze[x][y] == 0


# ---------------- TEXT VIEW ----------------
def show_maze(path=None):
    for i in range(rows):
        for j in range(cols):
            if (i, j) == start:
                print("S", end=" ")
            elif (i, j) == goal:
                print("G", end=" ")
            elif path and (i, j) in path:
                print("*", end=" ")
            elif maze[i][j] == 1:
                print("#", end=" ")
            else:
                print(".", end=" ")
        print()
    print()


# ---------------- BFS ----------------
def bfs():
    queue = deque([(start, [start])])
    visited = set([start])
    nodes = 0

    while queue:
        (x, y), path = queue.popleft()
        nodes += 1

        if (x, y) == goal:
            return path, nodes

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny) and (nx, ny) not in visited:
                visited.add((nx, ny))
                queue.append(((nx, ny), path + [(nx, ny)]))

    return None, nodes


# ---------------- DFS ----------------
def dfs():
    stack = [(start, [start])]
    visited = set()
    nodes = 0

    while stack:
        (x, y), path = stack.pop()
        nodes += 1

        if (x, y) == goal:
            return path, nodes

        if (x, y) not in visited:
            visited.add((x, y))

            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if is_valid(nx, ny):
                    stack.append(((nx, ny), path + [(nx, ny)]))

    return None, nodes


# ---------------- A* ----------------
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar():
    pq = []
    heapq.heappush(pq, (0, start, [start]))
    visited = set()
    nodes = 0

    while pq:
        cost, (x, y), path = heapq.heappop(pq)
        nodes += 1

        if (x, y) == goal:
            return path, nodes

        if (x, y) in visited:
            continue
        visited.add((x, y))

        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny):
                new_cost = len(path) + heuristic((nx, ny), goal)
                heapq.heappush(pq, (new_cost, (nx, ny), path + [(nx, ny)]))

    return None, nodes


# ---------------- IMAGE VISUALIZATION ----------------
def plot_maze(path=None, title="Maze"):
    color_grid = np.zeros((rows, cols, 3))

    # Base colors
    for i in range(rows):
        for j in range(cols):
            if maze[i][j] == 1:
                color_grid[i][j] = [0, 0, 0]  # obstacle
            else:
                color_grid[i][j] = [1, 1, 1]  # free

    # Start (green) and Goal (red)
    color_grid[start[0]][start[1]] = [0, 1, 0]
    color_grid[goal[0]][goal[1]] = [1, 0, 0]

    fig, ax = plt.subplots(figsize=(7,7))
    ax.imshow(color_grid)

    # Grid lines
    ax.set_xticks(np.arange(-0.5, cols, 1))
    ax.set_yticks(np.arange(-0.5, rows, 1))
    ax.grid(color='gray', linestyle='-', linewidth=0.5)

    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # Path colors
    color_map = {
        "BFS": "blue",
        "DFS": "orange",
        "A*": "green"
    }

    if path:
        x = [p[1] for p in path]
        y = [p[0] for p in path]
        algo = title.split()[0]
        ax.plot(x, y, color=color_map.get(algo, "blue"), linewidth=3)

    # Labels
    ax.text(start[1], start[0], 'S', ha='center', va='center', color='black', fontsize=10, fontweight='bold')
    ax.text(goal[1], goal[0], 'G', ha='center', va='center', color='white', fontsize=10, fontweight='bold')

    ax.set_title(title)
    plt.show()


# ---------------- RUN ----------------
def run_algo(name, func):
    print(f"\n===== {name} =====")

    start_time = time.time()
    path, nodes = func()
    end_time = time.time()

    time_taken = round((end_time - start_time)*1000, 3)

    print("TEXT OUTPUT:")
    show_maze(path)

    print("Path Length:", len(path))
    print("Nodes Explored:", nodes)
    print("Time:", time_taken, "ms")

    print("IMAGE OUTPUT:")
    plot_maze(path, name + " Path")

    return (name, len(path), nodes, time_taken)


# ---------------- EXECUTION ----------------
results = []
results.append(run_algo("BFS", bfs))
results.append(run_algo("DFS", dfs))
results.append(run_algo("A*", astar))


# ---------------- SUMMARY ----------------
print("\n=== FINAL COMPARISON ===")
print("Algorithm | Path Length | Nodes | Time (ms)")
for r in results:
    print(f"{r[0]:8} | {r[1]:11} | {r[2]:5} | {r[3]}")
