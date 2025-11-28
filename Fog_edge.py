import random
import math
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque

AREA_SIZE = 100
N_NODES = 50
SIM_TIME = 2000

R = 10.0
MOVE_PROB = 0.8
MAX_SPEED = 1.5

TASK_ARRIVAL_PROB = 0.08
MEAN_TASK_CYCLES = 60
PROCESS_RATE = 10.0
SEED = 42

N_FOG_SERVERS = 4
FOG_RANGE = 25.0
FOG_PROCESS_RATE = 100.0
FOG_BANDWIDTH = 10.0

EDGE_BANDWIDTH = 5.0
CLOUD_BANDWIDTH = 2.0

CLOUD_PROCESS_RATE = 1000.0
CLOUD_NETWORK_LATENCY = 10

MEAN_TASK_SIZE_MB = 2.0

random.seed(SEED)
np.random.seed(SEED)


class Node:
    def __init__(self, nid):
        self.id = nid
        self.queue = deque()
        self.current_task = None
        self.processing = False

        self.x = random.uniform(0, AREA_SIZE)
        self.y = random.uniform(0, AREA_SIZE)
        self.speed = random.uniform(0.1, MAX_SPEED)

        self.capacity = random.uniform(5, 20)
        self.is_head = False
        self.cluster_id = None

        self.stats_tasks_generated = 0
        self.stats_tasks_local = 0
        self.stats_tasks_completed_local = 0
        self.stats_tasks_offloaded_head = 0
        self.stats_tasks_offloaded_neighbor = 0
        self.stats_tasks_offloaded_fog = 0
        self.stats_tasks_offloaded_cloud = 0

    def move(self):
        if random.random() < MOVE_PROB:
            angle = random.uniform(0, 2 * math.pi)
            self.x += self.speed * math.cos(angle)
            self.y += self.speed * math.sin(angle)
            self.x = max(0, min(AREA_SIZE, self.x))
            self.y = max(0, min(AREA_SIZE, self.y))

    def distance(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


class FogServer:
    def __init__(self, sid, x, y):
        self.id = sid
        self.x = x
        self.y = y
        self.process_rate = FOG_PROCESS_RATE
        self.queue = deque()
        self.stats_tasks_received = 0

    def distance(self, node):
        return math.hypot(self.x - node.x, self.y - node.y)


class Cloud:
    def __init__(self):
        self.process_rate = CLOUD_PROCESS_RATE
        self.stats_tasks_received = 0


class Task:
    def __init__(self, src_id, cycles, size_mb, birth_time):
        self.src = src_id
        self.cycles = cycles
        self.size_mb = size_mb
        self.birth = birth_time
        self.finish = None
        self.processing_location = None


def form_clusters(nodes, radius):
    G = nx.Graph()
    for n in nodes:
        G.add_node(n.id)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if nodes[i].distance(nodes[j]) <= radius:
                G.add_edge(nodes[i].id, nodes[j].id)
    clusters = list(nx.connected_components(G))
    node_to_cluster = {}
    for idx, comp in enumerate(clusters):
        for nid in comp:
            node_to_cluster[nid] = idx
    return clusters, node_to_cluster


def elect_heads(nodes, clusters):
    cluster_heads = {}
    for cid, comp in enumerate(clusters):
        comp = list(comp)
        if len(comp) == 1:
            nid = comp[0]
            nodes[nid].is_head = False
            nodes[nid].cluster_id = cid
            continue

        best = None
        best_cap = -1
        for nid in comp:
            node = nodes[nid]
            if node.capacity > best_cap:
                best_cap = node.capacity
                best = node

        for nid in comp:
            nodes[nid].is_head = False
            nodes[nid].cluster_id = cid

        if best:
            best.is_head = True
            cluster_heads[cid] = best.id

    return cluster_heads


def simulate():
    nodes = [Node(i) for i in range(N_NODES)]

    fog_servers = []
    grid = int(math.ceil(math.sqrt(N_FOG_SERVERS)))
    margin = AREA_SIZE / (grid + 1)
    sid = 0
    for i in range(grid):
        for j in range(grid):
            if sid >= N_FOG_SERVERS:
                break
            x = (i + 1) * margin
            y = (j + 1) * margin
            fog_servers.append(FogServer(sid, x, y))
            sid += 1

    cloud = Cloud()

    all_tasks = []
    completed_tasks = []

    avg_latencies = []
    offload_ratios = []
    cluster_counts = []

    for t in range(SIM_TIME):
        for n in nodes:
            n.move()

        clusters, node_to_cluster = form_clusters(nodes, R)
        heads_map = elect_heads(nodes, clusters)

        for n in nodes:
            if random.random() < TASK_ARRIVAL_PROB:
                cycles = max(1, int(np.random.exponential(MEAN_TASK_CYCLES)))
                size_mb = max(0.1, np.random.exponential(MEAN_TASK_SIZE_MB))
                task = Task(n.id, cycles, size_mb, t)
                all_tasks.append(task)
                n.stats_tasks_generated += 1

                cid = node_to_cluster.get(n.id)
                head_id = None
                if cid is not None:
                    head_id = heads_map.get(cid)
                    if head_id is not None and n.distance(nodes[head_id]) > R:
                        head_id = None

                if head_id is not None:
                    tx = math.ceil(task.size_mb / EDGE_BANDWIDTH)
                    nodes[head_id].queue.append((task, t + tx))
                    task.processing_location = 'head'
                    n.stats_tasks_offloaded_head += 1
                else:
                    nearest_fog = None
                    nearest_dist = float('inf')
                    for fs in fog_servers:
                        d = fs.distance(n)
                        if d < nearest_dist:
                            nearest_dist = d
                            nearest_fog = fs

                    if nearest_fog and nearest_dist <= FOG_RANGE:
                        tx = math.ceil(task.size_mb / FOG_BANDWIDTH)
                        nearest_fog.queue.append((task, t + tx))
                        task.processing_location = 'fog'
                        nearest_fog.stats_tasks_received += 1
                        n.stats_tasks_offloaded_fog += 1
                    else:
                        tx = math.ceil(task.size_mb / CLOUD_BANDWIDTH)
                        arrival = t + tx + CLOUD_NETWORK_LATENCY
                        proc = math.ceil(task.cycles / CLOUD_PROCESS_RATE)
                        task.finish = arrival + proc
                        task.processing_location = 'cloud'
                        cloud.stats_tasks_received += 1
                        n.stats_tasks_offloaded_cloud += 1
                        completed_tasks.append(task)

        for n in nodes:
            if n.is_head:
                capacity = PROCESS_RATE
                while capacity > 0 and n.queue:
                    task, arrival = n.queue[0]
                    if arrival > t:
                        break
                    if task.cycles <= capacity:
                        capacity -= task.cycles
                        task.finish = t
                        completed_tasks.append(task)
                        n.queue.popleft()
                    else:
                        task.cycles -= capacity
                        capacity = 0

        for fs in fog_servers:
            capacity = fs.process_rate
            while capacity > 0 and fs.queue:
                task, arrival = fs.queue[0]
                if arrival > t:
                    break
                if task.cycles <= capacity:
                    capacity -= task.cycles
                    task.finish = t
                    completed_tasks.append(task)
                    fs.queue.popleft()
                else:
                    task.cycles -= capacity
                    capacity = 0

        if t % 50 == 0 and t > 0:
            latencies = [task.finish - task.birth for task in completed_tasks]
            avg_latencies.append(np.mean(latencies) if latencies else None)

            offloaded = sum(
                n.stats_tasks_offloaded_head +
                n.stats_tasks_offloaded_fog +
                n.stats_tasks_offloaded_cloud
                for n in nodes
            )
            generated = sum(n.stats_tasks_generated for n in nodes)
            offload_ratios.append(offloaded / generated if generated > 0 else None)
            cluster_counts.append(len(clusters))

    latencies = [task.finish - task.birth for task in completed_tasks]
    avg_latency = np.mean(latencies) if latencies else float('nan')

    off_h = sum(n.stats_tasks_offloaded_head for n in nodes)
    off_f = sum(n.stats_tasks_offloaded_fog for n in nodes)
    off_c = sum(n.stats_tasks_offloaded_cloud for n in nodes)
    gen = sum(n.stats_tasks_generated for n in nodes)

    print("=== Simulation summary ===")
    print(f"Avg latency (steps): {avg_latency:.2f}")
    print(f"Generated tasks: {gen}")
    print(f"Offloaded to head: {off_h}")
    print(f"Offloaded to fog: {off_f}")
    print(f"Offloaded to cloud: {off_c}")
    print("==========================")

    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.plot([i*50 for i in range(1, len(avg_latencies)+1)], avg_latencies, marker='o')
    plt.xlabel('Time (steps)')
    plt.ylabel('Avg latency (steps)')
    plt.title('Average latency over time')

    plt.subplot(1,3,2)
    plt.plot([i*50 for i in range(1, len(offload_ratios)+1)], offload_ratios, marker='x')
    plt.xlabel('Time (steps)')
    plt.ylabel('Offload ratio')
    plt.title('Offload ratio over time')

    plt.subplot(1,3,3)
    plt.plot([i*50 for i in range(1, len(cluster_counts)+1)], cluster_counts, marker='s')
    plt.xlabel('Time (steps)')
    plt.ylabel('Number of clusters')
    plt.title('Cluster count over time')

    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(6,6))
    xs = [n.x for n in nodes]
    ys = [n.y for n in nodes]
    colors = ['red' if n.is_head else 'blue' for n in nodes]
    sizes = [80 if n.is_head else 30 for n in nodes]
    plt.scatter(xs, ys, c=colors, s=sizes, alpha=0.7, label='nodes')
    fx = [fs.x for fs in fog_servers]
    fy = [fs.y for fs in fog_servers]
    plt.scatter(fx, fy, c='green', marker='^', s=150, label='fog servers')
    plt.legend()
    plt.title('Final node positions and Fog Servers')
    plt.xlim(0, AREA_SIZE)
    plt.ylim(0, AREA_SIZE)
    plt.show()
if __name__ == "__main__":
    simulate()
