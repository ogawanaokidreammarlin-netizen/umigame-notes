import random
import copy
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
from shapely.geometry import LineString
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from dataclasses import dataclass

IMG_SIZE = 50
SEED = 2026
rng = np.random.default_rng(SEED)

def generate_diverse_shapes(num_samples, img_size, seed, family_type="train"):
    np.random.seed(seed)
    random.seed(seed)
    
    X_coords = [] 
    y = []
    
    for i in range(num_samples):
        label = i % 2  # 0: Closed, 1: Open
        is_closed = (label == 0)
        
        valid_curve_found = False
        attempts = 0
        
        while not valid_curve_found and attempts < 100:
            attempts += 1
            img = np.zeros((img_size, img_size), dtype=np.uint8)
            cx = random.randint(15, img_size - 15)
            cy = random.randint(15, img_size - 15)
            
            pts_list = None
            if family_type == "train":
                shape_type = (i + random.randint(0, 2)) % 5  # 0～4
            else:
                shape_type = (i % 5) + 5                   # 5～9 (テスト用 5ファミリー)
            
            # ---------------------------------------------------------
            # 閉曲線 (Closed: label == 0)
            # ---------------------------------------------------------
            if is_closed:
                if shape_type == 0:
                    a, b = random.uniform(8, 16), random.uniform(6, 14)
                    angle = random.uniform(0, 2 * np.pi)
                    n_pts = random.randint(40, 80)
                    thetas = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
                    x_raw = a * np.cos(thetas) + np.random.normal(0, 0.6, n_pts)
                    y_raw = b * np.sin(thetas) + np.random.normal(0, 0.6, n_pts)
                    x_rot = x_raw * np.cos(angle) - y_raw * np.sin(angle) + cx
                    y_rot = x_raw * np.sin(angle) + y_raw * np.cos(angle) + cy
                    x_pts = np.append(x_rot, x_rot[0])
                    y_pts = np.append(y_rot, y_rot[0])
                    tck, _ = splprep([x_pts, y_pts], s=random.uniform(0.1, 1.0), per=True, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 120), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 1:
                    n_v = random.randint(4, 9)
                    thetas = np.sort(np.random.uniform(0, 2 * np.pi, n_v))
                    radii = np.random.uniform(6, 16, n_v)
                    x_v = cx + radii * np.cos(thetas) + np.random.normal(0, 0.4, n_v)
                    y_v = cy + radii * np.sin(thetas) + np.random.normal(0, 0.4, n_v)
                    x_pts = np.append(x_v, x_v[0])
                    y_pts = np.append(y_v, y_v[0])
                    tck, _ = splprep([x_pts, y_pts], s=0.5, per=True, k=1)
                    x_curve, y_curve = splev(np.linspace(0, 1, 100), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 2:
                    num_teeth = random.randint(3, 8)
                    n_pts = num_teeth * 4
                    thetas = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
                    r_outer, r_inner = random.uniform(10, 16), random.uniform(4, 9)
                    radii = np.where(np.arange(n_pts) % 2 == 0, r_outer, r_inner) + np.random.normal(0, 0.3, n_pts)
                    x_v = cx + radii * np.cos(thetas)
                    y_v = cy + radii * np.sin(thetas)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 3:
                    n_ctrl = random.randint(5, 10)
                    thetas = np.linspace(0, 2 * np.pi, n_ctrl, endpoint=False)
                    radii = np.random.uniform(7, 15, n_ctrl)
                    x_ctrl = cx + radii * np.cos(thetas)
                    y_ctrl = cy + radii * np.sin(thetas)
                    x_pts = np.append(x_ctrl, x_ctrl[0])
                    y_pts = np.append(y_ctrl, y_ctrl[0])
                    tck, _ = splprep([x_pts, y_pts], s=1.0, per=True, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 140), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 4:
                    n_waves = random.randint(3, 6)
                    thetas = np.linspace(0, 2 * np.pi, 80, endpoint=False)
                    r0, amp = random.uniform(8, 12), random.uniform(2, 5)
                    radii = r0 + amp * np.sin(n_waves * thetas) + np.random.normal(0, 0.2, 80)
                    x_ctrl = cx + radii * np.cos(thetas)
                    y_ctrl = cy + radii * np.sin(thetas)
                    x_pts = np.append(x_ctrl, x_ctrl[0])
                    y_pts = np.append(y_ctrl, y_ctrl[0])
                    tck, _ = splprep([x_pts, y_pts], s=0.2, per=True, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 140), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 5:
                    thetas = np.linspace(0, 2 * np.pi, 90, endpoint=False)
                    radii = 11 + 4 * np.sin(random.randint(4, 7) * thetas) * np.cos(2 * thetas)
                    x_v = cx + radii * np.cos(thetas) + np.random.normal(0, 0.5, 90)
                    y_v = cy + radii * np.sin(thetas) + np.random.normal(0, 0.5, 90)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 6:
                    thetas = np.linspace(0, 2 * np.pi, 80, endpoint=False)
                    a_card = random.uniform(6, 10)
                    radii = a_card * (1 - np.cos(thetas)) + random.uniform(0, 3)
                    x_v = cx + radii * np.cos(thetas)
                    y_v = cy + radii * np.sin(thetas)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 7:
                    t = np.linspace(0, 2 * np.pi, 80)
                    scale = random.uniform(10, 15)
                    denom = 1.0 + np.sin(t)**2
                    x_raw = scale * np.cos(t) / denom
                    y_raw = scale * np.sin(t) * np.cos(t) / denom
                    x_v = cx + x_raw + np.random.normal(0, 0.3, 80)
                    y_v = cy + y_raw + np.random.normal(0, 0.3, 80)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 8:
                    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
                    radii = 12 / (np.abs(np.cos(t))**3 + np.abs(np.sin(t))**3)**(1/3)
                    radii = np.clip(radii, 5, 16) + np.random.normal(0, 0.3, 80)
                    x_v = cx + radii * np.cos(t)
                    y_v = cy + radii * np.sin(t)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                else:
                    t = np.linspace(0.5, 2 * np.pi, 80)
                    radii = 4 + 2 * t
                    x_v = cx + radii * np.cos(t * 2)
                    y_v = cy + radii * np.sin(t * 2)
                    pts_list = np.vstack((x_v, y_v)).T
            # ---------------------------------------------------------
            # 開曲線 (Open: label == 1)
            # ---------------------------------------------------------
            else:
                if shape_type == 0:
                    turns = random.uniform(1.2, 2.5)
                    theta_max = turns * 2 * np.pi
                    n_pts = 60
                    thetas = np.linspace(0.2, theta_max, n_pts)
                    r0, b = random.uniform(2, 5), random.uniform(1.0, 2.0)
                    radii = r0 + b * thetas + np.random.normal(0, 0.3, n_pts)
                    x_ctrl = cx + radii * np.cos(thetas)
                    y_ctrl = cy + radii * np.sin(thetas)
                    tck, _ = splprep([x_ctrl, y_ctrl], s=0.5, per=False, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 100), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 1:
                    span = random.uniform(np.pi, 1.8 * np.pi)
                    start_a = random.uniform(0, 2 * np.pi)
                    n_pts = 50
                    thetas = np.linspace(start_a, start_a + span, n_pts)
                    r = random.uniform(8, 15)
                    x_v = cx + r * np.cos(thetas) + np.random.normal(0, 0.3, n_pts)
                    y_v = cy + r * np.sin(thetas) + np.random.normal(0, 0.3, n_pts)
                    tck, _ = splprep([x_v, y_v], s=0.2, per=False, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 90), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 2:
                    n_pts = 50
                    t = np.linspace(-2.0, 2.0, n_pts)
                    x_raw = t * random.uniform(5, 9)
                    y_raw = np.sin(t * random.uniform(1.0, 2.5)) * random.uniform(8, 14)
                    angle = random.uniform(0, 2 * np.pi)
                    x_v = x_raw * np.cos(angle) - y_raw * np.sin(angle) + cx + np.random.normal(0, 0.3, n_pts)
                    y_v = x_raw * np.sin(angle) + y_raw * np.cos(angle) + cy + np.random.normal(0, 0.3, n_pts)
                    tck, _ = splprep([x_v, y_v], s=0.5, per=False, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 90), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 3:
                    n_pts = random.randint(4, 8)
                    x_ctrl = np.linspace(cx - 14, cx + 14, n_pts) + np.random.normal(0, 2.0, n_pts)
                    y_ctrl = cy + np.random.uniform(-12, 12, n_pts)
                    tck, _ = splprep([x_ctrl, y_ctrl], s=1.0, per=False, k=2)
                    x_curve, y_curve = splev(np.linspace(0, 1, 90), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 4:
                    n_pts = random.randint(6, 12)
                    x_v = np.random.uniform(cx - 15, cx + 15, n_pts)
                    y_v = np.random.uniform(cy - 15, cy + 15, n_pts)
                    tck, _ = splprep([x_v, y_v], s=1.5, per=False, k=3)
                    x_curve, y_curve = splev(np.linspace(0, 1, 100), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 5:
                    n_pts = 50
                    t = np.linspace(-np.pi, np.pi, n_pts)
                    x_raw = t * 8
                    y_raw = 10 * np.cos(t) + 4 * np.sin(3 * t)
                    angle = random.uniform(0, np.pi)
                    x_v = x_raw * np.cos(angle) - y_raw * np.sin(angle) + cx
                    y_v = x_raw * np.sin(angle) + y_raw * np.cos(angle) + cy
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 6:
                    t = np.linspace(-3, 3, 50)
                    x_raw = t * 5
                    y_raw = (t**2) * random.uniform(1.5, 3.0) - 10
                    angle = random.uniform(0, 2 * np.pi)
                    x_v = x_raw * np.cos(angle) - y_raw * np.sin(angle) + cx
                    y_v = x_raw * np.sin(angle) + y_raw * np.cos(angle) + cy
                    pts_list = np.vstack((x_v, y_v)).T
                    
                elif shape_type == 7:
                    n_pts = 7
                    x_ctrl = np.linspace(cx - 12, cx + 12, n_pts)
                    y_ctrl = cy + np.array([0, 10, -10, 12, -12, 8, 0]) * random.uniform(0.8, 1.2)
                    tck, _ = splprep([x_ctrl, y_ctrl], s=0.0, per=False, k=1)
                    x_curve, y_curve = splev(np.linspace(0, 1, 80), tck)
                    pts_list = np.vstack((x_curve, y_curve)).T
                    
                elif shape_type == 8:
                    t = np.linspace(0.5, 3.5, 50)
                    r_c = random.uniform(3, 6)
                    x_raw = r_c * (t - np.sin(t)) * 3 - 15
                    y_raw = r_c * (1 - np.cos(t)) * 3 - 5
                    x_v = cx + x_raw + np.random.normal(0, 0.2, 50)
                    y_v = cy + y_raw + np.random.normal(0, 0.2, 50)
                    pts_list = np.vstack((x_v, y_v)).T
                    
                else:
                    t = np.linspace(0, 2*np.pi, 60)
                    x_raw = t * 6 - 18
                    y_raw = 8 * np.sin(t) * np.cos(t * 0.5)
                    x_v = cx + x_raw
                    y_v = cy + y_raw
                    pts_list = np.vstack((x_v, y_v)).T
                    
            if pts_list is not None and len(pts_list) > 2:
                jitter = np.random.normal(0, 0.35, pts_list.shape)
                pts_list += jitter
                line = LineString(pts_list)
                if line.is_simple:
                    valid_curve_found = True
                    pts_cv = pts_list.astype(np.int32).reshape((-1, 1, 2))
                    thickness = random.choice([1, 1, 2])
                    cv2.polylines(img, [pts_cv], isClosed=is_closed, color=255, thickness=thickness)
                    
        py_indices, px_indices = np.where(img > 0)
        current_sample_nodes = [(float(px + 0.5), float(py + 0.5)) for px, py in zip(px_indices, py_indices)]
        
        if len(current_sample_nodes) > 0:
            X_coords.append(current_sample_nodes)
            y.append(label)
            
    return X_coords, np.array(y)




# =========================================================
# Dataset preparation for the Qiita article
# =========================================================

def _generate_class_samples(class_counts, seed, family_type, max_attempts=10):
    """
    Generate the requested number of samples for each class.

    class_counts example: {0: 15, 1: 15}
    The returned list is grouped by class: all Closed samples first, then Open samples.
    """
    if family_type not in ("train", "test"):
        raise ValueError("family_type must be 'train' or 'test'")

    targets = {0: int(class_counts.get(0, 0)), 1: int(class_counts.get(1, 0))}
    if targets[0] < 0 or targets[1] < 0 or (targets[0] + targets[1] == 0):
        raise ValueError("class_counts must contain at least one requested sample")

    collected = {0: [], 1: []}
    attempt = 0

    while any(len(collected[c]) < targets[c] for c in (0, 1)):
        missing = max(targets[c] - len(collected[c]) for c in (0, 1))
        # A small buffer absorbs occasional invalid curves rejected by the generator.
        raw_n = max(40, 2 * missing + max(20, int(0.02 * 2 * missing)))
        X_batch, y_batch = generate_diverse_shapes(
            num_samples=raw_n,
            img_size=IMG_SIZE,
            seed=seed + attempt * 3571,
            family_type=family_type,
        )

        for points, label in zip(X_batch, y_batch):
            label = int(label)
            if len(collected[label]) < targets[label]:
                collected[label].append(points)

        attempt += 1
        if attempt >= max_attempts and any(
            len(collected[c]) < targets[c] for c in (0, 1)
        ):
            counts = {c: len(collected[c]) for c in (0, 1)}
            raise RuntimeError(
                f"Could not generate enough {family_type} samples. "
                f"Requested={targets}, generated={counts}"
            )

    X = collected[0] + collected[1]
    y = np.asarray([0] * targets[0] + [1] * targets[1], dtype=int)
    return X, y


def _shuffle_dataset(X, y, seed):
    """Shuffle sample order and point order without changing labels."""
    rng_local = np.random.default_rng(seed)
    order = rng_local.permutation(len(X))
    X_out = []
    y_out = np.asarray(y, dtype=int)[order]

    for index in order:
        points = np.asarray(X[index], dtype=float).copy()
        rng_local.shuffle(points)
        X_out.append(points)

    return X_out, y_out


def generate_candidate_pool(n_per_class=15, seed=SEED):
    """
    Create the 30-image pool used in the article.

    IDs 0..14  : Closed (label 0)
    IDs 15..29 : Open   (label 1)
    """
    if n_per_class <= 0:
        raise ValueError("n_per_class must be a positive integer")

    X_pool, y_pool = _generate_class_samples(
        {0: n_per_class, 1: n_per_class}, seed, "train"
    )
    return X_pool, y_pool


def _points_to_image(points):
    """Convert the generator's (x+0.5, y+0.5) points back to a display image."""
    image = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    if len(points):
        arr = np.asarray(points, dtype=float)
        px = np.clip(arr[:, 0].astype(int), 0, IMG_SIZE - 1)
        py = np.clip(arr[:, 1].astype(int), 0, IMG_SIZE - 1)
        image[py, px] = 255
    return image


def show_candidate_pool(X_pool, y_pool):
    """Display candidate images with their fixed IDs and class labels."""
    if len(X_pool) != len(y_pool):
        raise ValueError("X_pool and y_pool must have the same length")

    cols = 6
    rows = int(np.ceil(len(X_pool) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.2 * rows))
    axes = np.asarray(axes).reshape(-1)

    for sample_id, (points, label) in enumerate(zip(X_pool, y_pool)):
        ax = axes[sample_id]
        ax.imshow(_points_to_image(points), cmap="gray", vmin=0, vmax=255)
        class_name = "Closed" if int(label) == 0 else "Open"
        ax.set_title(f"ID {sample_id}: {class_name}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[len(X_pool):]:
        ax.axis("off")

    fig.suptitle("Candidate pool: choose 6 Closed + 6 Open", fontsize=14)
    plt.tight_layout()
    plt.show()


def make_dataset(n_train=12, n_test=10_000, seed=SEED):
    """
    Backward-compatible automatic dataset creation.
    The train and test sets use disjoint shape families (0..4 vs. 5..9).
    """
    if n_train < 2 or n_test < 2:
        raise ValueError("n_train and n_test must each be at least 2")

    train_counts = {0: (n_train + 1) // 2, 1: n_train // 2}
    test_counts = {0: (n_test + 1) // 2, 1: n_test // 2}
    X_train, y_train = _generate_class_samples(train_counts, seed, "train")
    X_test, y_test = _generate_class_samples(test_counts, seed + 1, "test")
    X_train, y_train = _shuffle_dataset(X_train, y_train, seed + 2)
    X_test, y_test = _shuffle_dataset(X_test, y_test, seed + 3)
    return X_train, y_train, X_test, y_test

@dataclass
class LivingCell:
    cell_id: int
    x: float
    y: float
    angle: float
    radius: float
    threshold: float
    energy: float
    class_affinity: np.ndarray
    utility: float = 0.5
    age: int = 0
    activation: float = 0.0
    memory_trace: np.ndarray = None


class SelfOrganizingCellLife:
    def __init__(
        self,
        n_cells=60,
        max_cells=84,
        seed=2026,
        competition_radius=10.0,
        memory_decay=0.94,
    ):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.max_cells = max_cells
        self.competition_radius = competition_radius
        self.memory_decay = memory_decay
        self.cells = []
        self.next_id = 0
        self.memory_keys = []
        self.memory_labels = []
        self.memory_strengths = []
        self.fitted = False
        for _ in range(n_cells):
            self._spawn_cell()
        self._update_neighbors()

    def _spawn_cell(self, parent=None):
        if parent is None:
            cell = LivingCell(
                cell_id=self.next_id,
                x=float(self.rng.uniform(3, IMG_SIZE - 3)),
                y=float(self.rng.uniform(3, IMG_SIZE - 3)),
                angle=float(self.rng.uniform(0, np.pi)),
                radius=float(self.rng.uniform(4.5, 9.0)),
                threshold=float(self.rng.uniform(0.18, 0.55)),
                energy=float(self.rng.uniform(0.6, 1.0)),
                class_affinity=np.array([0.5, 0.5], dtype=float),
                memory_trace=np.zeros(2, dtype=float),
            )
        else:
            cell = copy.deepcopy(parent)
            cell.cell_id = self.next_id
            cell.x = float(np.clip(parent.x + self.rng.normal(0, 3.0), 1, IMG_SIZE - 1))
            cell.y = float(np.clip(parent.y + self.rng.normal(0, 3.0), 1, IMG_SIZE - 1))
            cell.angle = float((parent.angle + self.rng.normal(0, 0.2)) % np.pi)
            cell.radius = float(np.clip(parent.radius + self.rng.normal(0, 0.6), 3.5, 11.0))
            cell.threshold = float(np.clip(parent.threshold + self.rng.normal(0, 0.04), 0.05, 0.8))
            cell.class_affinity = np.clip(
                parent.class_affinity + self.rng.normal(0, 0.06, size=2), 0.02, 0.98
            )
            cell.class_affinity /= cell.class_affinity.sum()
            cell.memory_trace = parent.memory_trace.copy() * 0.8
            cell.utility *= 0.8
            cell.energy = 0.6
            cell.age = 0
            cell.activation = 0.0
        self.next_id += 1
        self.cells.append(cell)

    def _update_neighbors(self):
        """Build a symmetric spatial graph; neighbor weights sum to one."""
        n = len(self.cells)
        if n == 0:
            self.W = np.zeros((0, 0), dtype=float)
            return
        coords = np.array([[c.x, c.y] for c in self.cells])
        dist = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=2))
        W = np.exp(-dist / 9.0)
        W[dist > 16.0] = 0.0
        np.fill_diagonal(W, 0.0)
        W = np.maximum(W, W.T)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-9)
        self.W = W

    @staticmethod
    def _descriptor(points):
        """Compact spatial memory key: 4x4 occupancy + global shape statistics."""
        grid = np.zeros((4, 4), dtype=float)
        if len(points):
            gx = np.clip((points[:, 0] / IMG_SIZE * 4).astype(int), 0, 3)
            gy = np.clip((points[:, 1] / IMG_SIZE * 4).astype(int), 0, 3)
            for x, y in zip(gx, gy):
                grid[y, x] += 1.0
            grid /= max(grid.sum(), 1.0)
            centered = points - points.mean(axis=0)
            cov = centered.T @ centered / max(len(points), 1)
            vals = np.linalg.eigvalsh(cov)
            vals = np.sort(np.maximum(vals, 0))
            anisotropy = float((vals[-1] - vals[0]) / (vals[-1] + vals[0] + 1e-9))
            density = float(len(points) / (IMG_SIZE * IMG_SIZE))
            centroid = points.mean(axis=0) / IMG_SIZE
        else:
            anisotropy, density = 0.0, 0.0
            centroid = np.zeros(2)
        return np.concatenate([grid.ravel(), centroid, [anisotropy, density]])

    @staticmethod
    def _local_geometry(points, cell):
        delta = points - np.array([cell.x, cell.y])
        dist = np.sqrt((delta ** 2).sum(axis=1))
        near = delta[dist < cell.radius]
        if len(near) < 3:
            return 0.0, 0.0, 0.0, None
        density = min(1.0, len(near) / (np.pi * cell.radius ** 2 * 0.18))
        centered = near - near.mean(axis=0)
        cov = centered.T @ centered / max(len(near) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-9)
        direction = vecs[:, np.argmax(vals)]
        angle = float(np.arctan2(direction[1], direction[0]) % np.pi)
        coherence = float((vals.max() - vals.min()) / (vals.max() + vals.min()))
        return density, angle, coherence, near

    @staticmethod
    def _angle_match(a, b):
        d = abs(a - b) % np.pi
        d = min(d, np.pi - d)
        return float(np.cos(d) ** 2)

    def _sensory_field(self, points):
        sensory = np.zeros(len(self.cells), dtype=float)
        geometry = []
        for i, cell in enumerate(self.cells):
            density, angle, coherence, near = self._local_geometry(points, cell)
            orientation = self._angle_match(angle, cell.angle)
            sensory[i] = density * (0.25 + 0.75 * (0.5 * coherence + 0.5 * orientation))
            geometry.append((density, angle, coherence, near))
        return np.clip(sensory, 0, 1), geometry

    def _compete(self, raw):
        """Neighborhood competition: strong cells suppress nearby cells."""
        if len(raw) == 0:
            return raw
        inhibition = self.W @ raw
        competed = np.maximum(raw - 0.38 * inhibition, 0.0)
        # A mild winner-take-most effect, without forcing only one global winner.
        local_max = np.maximum(raw, self.W @ raw)
        competed *= 0.65 + 0.35 * (raw / (local_max + 1e-9))
        return np.clip(competed, 0, 1)

    def _dynamics(self, points, steps=8):
        sensory, geometry = self._sensory_field(points)
        state = np.zeros(len(self.cells), dtype=float)
        thresholds = np.array([c.threshold for c in self.cells])
        affinities = np.array([c.class_affinity for c in self.cells])
        for _ in range(steps):
            neighbor_signal = self.W @ state
            raw = 1.0 / (1.0 + np.exp(-np.clip(
                5.0 * (1.1 * sensory + 0.32 * neighbor_signal - thresholds), -30, 30
            )))
            state = 0.55 * state + 0.45 * self._compete(raw)
        return state, sensory, geometry

    def _move_and_repel(self, points, activation, geometry):
        """Cells move toward active line patches and repel overcrowded neighbors."""
        coords = np.array([[c.x, c.y] for c in self.cells])
        for i, cell in enumerate(self.cells):
            cell.age += 1
            if activation[i] > 0.15 and len(points):
                delta = points - coords[i]
                d2 = (delta ** 2).sum(axis=1)
                nearest = points[np.argmin(d2)]
                rate = 0.025 * activation[i]
                cell.x += rate * (nearest[0] - cell.x)
                cell.y += rate * (nearest[1] - cell.y)

            # Repulsion prevents all cells from collapsing onto one line segment.
            if len(coords) > 1:
                delta = coords[i] - coords
                dist = np.sqrt((delta ** 2).sum(axis=1)) + 1e-9
                mask = (dist < 5.5) & (dist > 0)
                if np.any(mask):
                    repulse = (delta[mask] / dist[mask, None]).mean(axis=0)
                    cell.x += 0.18 * repulse[0]
                    cell.y += 0.18 * repulse[1]

            cell.x = float(np.clip(cell.x, 1, IMG_SIZE - 1))
            cell.y = float(np.clip(cell.y, 1, IMG_SIZE - 1))

            density, angle, coherence, _ = geometry[i]
            if density > 0.08 and coherence > 0.1 and activation[i] > 0.2:
                rate = 0.015 * activation[i]
                vx = (1 - rate) * np.cos(2 * cell.angle) + rate * np.cos(2 * angle)
                vy = (1 - rate) * np.sin(2 * cell.angle) + rate * np.sin(2 * angle)
                cell.angle = float((0.5 * np.arctan2(vy, vx)) % np.pi)

    def _reinforce(self, label, activation, sensory):
        """Cells that respond usefully strengthen their class affinity."""
        for i, cell in enumerate(self.cells):
            a = float(activation[i])
            reward = a * (0.35 + 0.65 * sensory[i])
            cell.utility = 0.97 * cell.utility + 0.03 * reward
            cell.energy = min(1.5, cell.energy + 0.04 * reward)
            # Soft class reinforcement; inactive cells change very little.
            lr = 0.035 * reward
            cell.class_affinity *= (1.0 - lr)
            cell.class_affinity[int(label)] += lr
            cell.class_affinity = np.clip(cell.class_affinity, 0.01, 0.99)
            cell.class_affinity /= cell.class_affinity.sum()
            cell.memory_trace *= self.memory_decay
            cell.memory_trace[int(label)] += (1.0 - self.memory_decay) * reward

    def _remember(self, points, label):
        """Store and consolidate associative spatial memories."""
        key = self._descriptor(points)
        if self.memory_keys:
            similarities = [
                float(np.dot(key, old) / (np.linalg.norm(key) * np.linalg.norm(old) + 1e-9))
                for old in self.memory_keys
            ]
            best = int(np.argmax(similarities))
            if similarities[best] > 0.92 and self.memory_labels[best] == int(label):
                self.memory_keys[best] = 0.85 * self.memory_keys[best] + 0.15 * key
                self.memory_strengths[best] = min(2.0, self.memory_strengths[best] + 0.05)
                return
        self.memory_keys.append(key)
        self.memory_labels.append(int(label))
        self.memory_strengths.append(0.5)
        # Keep memory bounded to prevent unbounded growth.
        if len(self.memory_keys) > 500:
            weakest = int(np.argmin(self.memory_strengths))
            for arr in (self.memory_keys, self.memory_labels, self.memory_strengths):
                arr.pop(weakest)

    def _evolve(self):
        """Utility-based death and mutation-based division."""
        for cell in self.cells:
            cell.energy *= 0.985
        if len(self.cells) > 12:
            weak = min(self.cells, key=lambda c: c.utility + 0.08 * c.energy)
            if weak.energy < 0.12 and weak.age > 12:
                self.cells.remove(weak)
        if len(self.cells) < self.max_cells and len(self.cells) >= 4:
            parent = max(self.cells, key=lambda c: c.utility * c.energy)
            if parent.utility > 0.48 and parent.energy > 0.72 and parent.age % 7 == 0:
                self._spawn_cell(parent)
        self._update_neighbors()

    def fit(self, X, y, epochs=5, steps=8, evolve=True, verbose=True):
        order_rng = np.random.default_rng(self.seed + 11)
        for epoch in range(epochs):
            for idx in order_rng.permutation(len(X)):
                points = np.asarray(X[idx], dtype=float)
                activation, sensory, geometry = self._dynamics(points, steps)
                self._reinforce(int(y[idx]), activation, sensory)
                self._move_and_repel(points, activation, geometry)
                self._remember(points, int(y[idx]))
                if evolve:
                    self._evolve()
            if verbose:
                avg_u = np.mean([c.utility for c in self.cells])
                print(f"Epoch {epoch+1}/{epochs} | cells={len(self.cells)} | memories={len(self.memory_keys)} | utility={avg_u:.3f}")
        self.fitted = True
        return self

    def _memory_vote(self, points):
        if not self.memory_keys:
            return np.array([0.5, 0.5]), 0.0
        key = self._descriptor(points)
        sims = np.array([
            np.dot(key, m) / (np.linalg.norm(key) * np.linalg.norm(m) + 1e-9)
            for m in self.memory_keys
        ])
        sims = np.clip(sims, 0, 1)
        # Soft nearest-memory retrieval, weighted by memory strength.
        top = np.argsort(sims)[-min(5, len(sims)):]
        weights = sims[top] ** 4 * np.asarray(self.memory_strengths)[top]
        votes = np.zeros(2, dtype=float)
        for idx, w in zip(top, weights):
            votes[self.memory_labels[idx]] += w
        votes /= votes.sum() + 1e-9
        confidence = float(np.max(sims[top]))
        return votes, confidence

    def predict_proba(self, X, steps=8, verbose=False, progress_every=500):
        """Direct population decision; no external LogisticRegression."""
        output = []

        # These values do not change during prediction, so calculate them once.
        if len(self.cells):
            affinities = np.array([c.class_affinity for c in self.cells])
            utility = np.array([max(c.utility, 0.05) for c in self.cells])
            energy = np.array([max(c.energy, 0.05) for c in self.cells])
        else:
            affinities = np.zeros((0, 2), dtype=float)
            utility = np.zeros(0, dtype=float)
            energy = np.zeros(0, dtype=float)

        total = len(X)
        for sample_index, sample in enumerate(X, start=1):
            points = np.asarray(sample, dtype=float)
            activation, sensory, _ = self._dynamics(points, steps)

            if len(self.cells):
                weights = activation * (0.35 + 0.65 * sensory) * utility * energy
                cell_votes = (weights[:, None] * affinities).sum(axis=0)
                cell_votes /= cell_votes.sum() + 1e-9
            else:
                cell_votes = np.array([0.5, 0.5])

            memory_votes, memory_conf = self._memory_vote(points)
            # Let the cell population decide primarily; associative memory is bounded support.
            memory_mix = 0.12 + 0.28 * memory_conf
            final = (1.0 - memory_mix) * cell_votes + memory_mix * memory_votes
            final = np.maximum(final, 1e-9)
            final /= final.sum()
            output.append(final)

            if verbose and progress_every and (
                sample_index % progress_every == 0 or sample_index == total
            ):
                print(f"Prediction: {sample_index:,}/{total:,}")

        return np.asarray(output)

    def predict(self, X, steps=8):
        return np.argmax(self.predict_proba(X, steps), axis=1)



# =========================================================
# Training, evaluation, and Colab selection UI
# =========================================================

def _evaluate_model(
    X_train, y_train, X_test, y_test,
    n_cells=20, epochs=5, steps=18, seed=SEED,
    show_plots=True, verbose=True, selected_ids=None,
):
    if verbose:
        print("=" * 70)
        print("BP017 | Self-Organizing Artificial Life")
        print("Cell competition + associative memory + self-organization")
        print("=" * 70)
        print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
        print("Train class counts:", np.bincount(y_train, minlength=2))
        print("Test class counts :", np.bincount(y_test, minlength=2))
        if selected_ids is not None:
            print("Selected IDs:", list(selected_ids))

    life = SelfOrganizingCellLife(
        n_cells=n_cells,
        max_cells=n_cells + 24,
        seed=seed,
    )
    life.fit(X_train, y_train, epochs=epochs, steps=steps, evolve=True, verbose=verbose)

    # No conventional classifier is fitted. Cells + associative memory make the decision.
    probabilities = life.predict_proba(
        X_test, steps=steps, verbose=verbose, progress_every=500
    )
    predictions = np.argmax(probabilities, axis=1)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    if verbose:
        print("\n--- Test metrics ---")
        for name, value in metrics.items():
            print(f"{name:10s}: {value:.4f}")
        print("\nConfusion matrix:\n", confusion_matrix(y_test, predictions, labels=[0, 1]))
        print("\n", classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Closed", "Open"], zero_division=0
        ))

    if show_plots:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for cls, color, name in [(0, "navy", "Closed"), (1, "crimson", "Open")]:
            selected = [c for c in life.cells if np.argmax(c.class_affinity) == cls]
            axes[0].scatter(
                [c.x for c in selected], [c.y for c in selected],
                c=color, label=name, alpha=0.8
            )
        axes[0].set_xlim(0, IMG_SIZE)
        axes[0].set_ylim(IMG_SIZE, 0)
        axes[0].set_aspect("equal")
        axes[0].set_title("Self-organized cells")
        axes[0].legend()

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        axes[1].imshow(cm, interpolation="nearest")
        axes[1].set_title("Confusion matrix")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("True")
        axes[1].set_xticks([0, 1], ["Closed", "Open"])
        axes[1].set_yticks([0, 1], ["Closed", "Open"])
        for (i, j), value in np.ndenumerate(cm):
            axes[1].text(j, i, str(value), ha="center", va="center")

        example = np.asarray(X_test[0], dtype=float)
        if len(example):
            axes[2].scatter(example[:, 0], example[:, 1], s=3)
        axes[2].set_title("Example test point cloud")
        axes[2].set_xlim(0, IMG_SIZE)
        axes[2].set_ylim(IMG_SIZE, 0)
        axes[2].set_aspect("equal")
        axes[2].set_xlabel("x coordinate")
        axes[2].set_ylabel("y coordinate")

        plt.tight_layout()
        plt.show()

    return {
        "life": life,
        "metrics": metrics,
        "probabilities": probabilities,
        "predictions": predictions,
        "y_test": y_test,
        "selected_ids": list(selected_ids) if selected_ids is not None else None,
        "y_train": y_train,
    }


def run_experiment_with_manual_selection(
    selected_ids, X_pool, y_pool,
    n_test=10_000, n_cells=20, epochs=5, steps=18,
    seed=SEED, show_plots=True, verbose=True,
):
    """Train on exactly 12 user-selected images and evaluate on 10,000 test images."""
    selected_ids = [int(i) for i in selected_ids]

    if len(X_pool) != len(y_pool):
        raise ValueError("X_pool and y_pool must have the same length")
    if len(selected_ids) != 12:
        raise ValueError("Select exactly 12 IDs: 6 Closed and 6 Open")
    if len(set(selected_ids)) != 12:
        raise ValueError("The selected IDs contain duplicates")
    if any(i < 0 or i >= len(X_pool) for i in selected_ids):
        raise ValueError(f"Every selected ID must be between 0 and {len(X_pool) - 1}")
    if n_test <= 0 or n_test % 2 != 0:
        raise ValueError("n_test must be a positive even number (for a balanced test set)")

    selected_labels = np.asarray([y_pool[i] for i in selected_ids], dtype=int)
    counts = np.bincount(selected_labels, minlength=2)
    if not np.array_equal(counts, np.array([6, 6])):
        raise ValueError(
            "Please select 6 Closed images (label 0) and 6 Open images (label 1). "
            f"Current selection: Closed={counts[0]}, Open={counts[1]}"
        )

    X_train = [np.asarray(X_pool[i], dtype=float).copy() for i in selected_ids]
    y_train = selected_labels.copy()
    X_train, y_train = _shuffle_dataset(X_train, y_train, seed + 10)

    # Test images come only from test families 5..9, never from train families 0..4.
    X_test, y_test = _generate_class_samples(
        {0: n_test // 2, 1: n_test // 2}, seed + 1, "test"
    )
    X_test, y_test = _shuffle_dataset(X_test, y_test, seed + 2)

    return _evaluate_model(
        X_train, y_train, X_test, y_test,
        n_cells=n_cells, epochs=epochs, steps=steps, seed=seed,
        show_plots=show_plots, verbose=verbose, selected_ids=selected_ids,
    )


def run_experiment(
    n_train=12, n_test=10_000, n_cells=20, epochs=5, steps=18,
    seed=SEED, show_plots=True, verbose=True,
):
    """Automatic-sampling version retained for comparison with manual selection."""
    X_train, y_train, X_test, y_test = make_dataset(n_train, n_test, seed)
    return _evaluate_model(
        X_train, y_train, X_test, y_test,
        n_cells=n_cells, epochs=epochs, steps=steps, seed=seed,
        show_plots=show_plots, verbose=verbose,
    )


def launch_colab_selector(
    X_pool, y_pool, default_ids=None, n_test=10_000,
    n_cells=20, epochs=5, steps=18, seed=SEED, show_plots=True,
):
    """Display image cards with live 6+6 selection controls in Colab/Jupyter."""
    try:
        # Enable the Colab widget manager when this code runs in Google Colab.
        try:
            from google.colab import output as colab_output
            colab_output.enable_custom_widget_manager()
        except (ImportError, AttributeError):
            pass

        import ipywidgets as widgets
        from IPython.display import display, clear_output
    except ImportError as exc:
        raise ImportError(
            "The image-selection UI requires ipywidgets and IPython. "
            "In Colab, run: %pip install ipywidgets"
        ) from exc

    if len(X_pool) != len(y_pool):
        raise ValueError("X_pool and y_pool must have the same length")

    # The article's candidate pool is expected to contain 15 Closed + 15 Open.
    class_ids = {
        0: [i for i, label in enumerate(y_pool) if int(label) == 0],
        1: [i for i, label in enumerate(y_pool) if int(label) == 1],
    }
    if len(class_ids[0]) != 15 or len(class_ids[1]) != 15:
        raise ValueError(
            "The selector expects 30 candidates: 15 Closed and 15 Open. "
            f"Received Closed={len(class_ids[0])}, Open={len(class_ids[1])}."
        )

    default_ids = {int(i) for i in (default_ids or [])}
    valid_ids = set(class_ids[0] + class_ids[1])
    unknown_ids = default_ids - valid_ids
    if unknown_ids:
        raise ValueError(f"Unknown default IDs: {sorted(unknown_ids)}")

    # Keep checkbox widgets by sample ID so the selected IDs remain unambiguous.
    boxes = {0: {}, 1: {}}
    cards = {0: [], 1: []}

    for label in (0, 1):
        for sample_id in class_ids[label]:
            # Render each point set as a small PNG (black curve on white background).
            image_array = 255 - _points_to_image(X_pool[sample_id])
            ok, encoded = cv2.imencode(".png", image_array)
            if not ok:
                raise RuntimeError(f"Could not render candidate image ID {sample_id}")

            image_widget = widgets.Image(
                value=encoded.tobytes(),
                format="png",
                width=116,
                height=116,
                layout=widgets.Layout(width="116px", height="116px"),
            )
            checkbox = widgets.Checkbox(
                value=(sample_id in default_ids),
                description=f"ID {sample_id} を選択",
                indent=False,
                layout=widgets.Layout(width="140px", margin="2px 0 0 0"),
            )
            boxes[label][sample_id] = checkbox
            card = widgets.VBox(
                [image_widget, checkbox],
                layout=widgets.Layout(
                    width="146px",
                    min_width="146px",
                    padding="7px",
                    border="1px solid #d0d7de",
                    align_items="center",
                ),
            )
            cards[label].append(card)

    closed_count = widgets.HTML()
    open_count = widgets.HTML()
    total_count = widgets.HTML()
    selection_message = widgets.HTML()
    output = widgets.Output()

    run_button = widgets.Button(
        description="選んだ12枚で実験を開始",
        button_style="primary",
        icon="play",
        disabled=True,
        layout=widgets.Layout(width="260px", height="42px"),
    )
    clear_button = widgets.Button(
        description="選択をすべて解除",
        button_style="",
        icon="refresh",
        layout=widgets.Layout(width="180px", height="42px"),
    )

    def selected_count(label):
        return sum(box.value for box in boxes[label].values())

    def update_selection_state(_change=None):
        n_closed = selected_count(0)
        n_open = selected_count(1)

        closed_count.value = (
            f"<b>Closed：</b> {n_closed}/6 枚選択"
        )
        open_count.value = (
            f"<b>Open：</b> {n_open}/6 枚選択"
        )
        total_count.value = (
            f"<b>合計：</b> {n_closed + n_open}/12 枚選択"
        )

        # Once six in a class are checked, prevent selecting a seventh.
        # Already-selected boxes remain enabled so users can uncheck them.
        for label, count in ((0, n_closed), (1, n_open)):
            for checkbox in boxes[label].values():
                checkbox.disabled = (count >= 6 and not checkbox.value)

        ready = (n_closed == 6 and n_open == 6)
        run_button.disabled = not ready
        if ready:
            selection_message.value = (
                "<span style='color:green'><b>12枚選択できました。実験を開始できます。</b></span>"
            )
        else:
            selection_message.value = (
                "<span style='color:#555'>Closed と Open をそれぞれ6枚選んでください。</span>"
            )

    def on_clear(_):
        for class_boxes in boxes.values():
            for checkbox in class_boxes.values():
                checkbox.value = False
        update_selection_state()
        with output:
            clear_output(wait=True)

    def on_run(_):
        selected = [
            sample_id
            for label in (0, 1)
            for sample_id, checkbox in boxes[label].items()
            if checkbox.value
        ]
        n_closed = selected_count(0)
        n_open = selected_count(1)
        if n_closed != 6 or n_open != 6 or len(selected) != 12:
            update_selection_state()
            return

        run_button.disabled = True
        run_button.description = "実験を実行中..."
        with output:
            clear_output(wait=True)
            print("選択されたID:", selected)
            print(f"テスト画像: {n_test:,}枚")
            try:
                run_experiment_with_manual_selection(
                    selected_ids=selected,
                    X_pool=X_pool,
                    y_pool=y_pool,
                    n_test=n_test,
                    n_cells=n_cells,
                    epochs=epochs,
                    steps=steps,
                    seed=seed,
                    show_plots=show_plots,
                    verbose=True,
                )
            finally:
                run_button.description = "選んだ12枚で実験を開始"
                update_selection_state()

    for class_boxes in boxes.values():
        for checkbox in class_boxes.values():
            checkbox.observe(update_selection_state, names="value")

    run_button.on_click(on_run)
    clear_button.on_click(on_clear)

    def make_image_grid(class_cards):
        return widgets.GridBox(
            children=class_cards,
            layout=widgets.Layout(
                grid_template_columns="repeat(5, 146px)",
                grid_gap="10px",
                justify_content="flex-start",,
            ),
        )

    ui = widgets.VBox([
        widgets.HTML(
            "<h2>あなたならどの12枚を選びますか？</h2>"
            "<p>図形を見比べて、Closed と Open からそれぞれ6枚選んでください。"
            "各クラスは6枚選ぶと、残りのチェック欄が一時的に選べなくなります。</p>"
        ),
        widgets.HTML("<h3>Closed（閉曲線）</h3>"),
        closed_count,
        make_image_grid(cards[0]),
        widgets.HTML("<h3>Open（開曲線）</h3>"),
        open_count,
        make_image_grid(cards[1]),
        total_count,
        selection_message,
        widgets.HBox([run_button, clear_button]),
        output,
    ], layout=widgets.Layout(gap="8px"))

    update_selection_state()
    display(ui)
    return ui


if __name__ == "__main__":
    # Running main.py first displays the 30 candidate images.
    # In a notebook, the same steps can be run cell by cell as shown in the article.
    X_pool, y_pool = generate_candidate_pool(n_per_class=15, seed=SEED)
    show_candidate_pool(X_pool, y_pool)
    print("候補30枚を表示しました。Closedから6枚、Openから6枚を選んでください。")
    print("次に run_experiment_with_manual_selection(...) または launch_colab_selector(...) を実行します。")
