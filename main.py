"""
SeamGPT Data Processing Assignment - Full Implementation
Author: Madhumithaa Prasad
Description:
This script handles loading 3D mesh files, applying normalization,
quantization, reconstructing them, and checking the errors.
It also includes the bonus adaptive quantization task.
"""

import os
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation


#  HELPER FUNCTIONS 

def load_mesh(file_path):
    #Loads the .obj file and gets vertex and face data.
    mesh = trimesh.load(file_path)
    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)
    return mesh, vertices, faces


def save_mesh(vertices, faces, file_path):
    #Saves the mesh (vertices + faces) as a new .obj file.
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export(file_path)


def min_max_normalize(vertices):
    #Normalizes mesh vertices to the [0,1] range using Min-Max.
    v_min, v_max = vertices.min(axis=0), vertices.max(axis=0)
    range_vals = v_max - v_min
    range_vals[range_vals == 0] = 1.0  # just to avoid divide-by-zero
    normalized = (vertices - v_min) / range_vals
    return normalized, v_min, v_max


def unit_sphere_normalize(vertices):
    #Centers the mesh and scales it to fit inside a unit sphere.
    centroid = vertices.mean(axis=0)
    centered = vertices - centroid
    scale = np.linalg.norm(centered, axis=1).max()
    if scale == 0:
        scale = 1.0
    normalized = centered / scale
    return normalized, centroid, scale


def quantize(vertices, bins=1024):
    #Converts normalized float values into discrete integer bins.
    vertices_clipped = np.clip(vertices, 0, 1)
    quantized = np.floor(vertices_clipped * (bins - 1)).astype(int)
    return np.clip(quantized, 0, bins - 1)


def dequantize(quantized, bins=1024):
    #Brings quantized values back into the [0,1] range.
    return quantized.astype(float) / (bins - 1)


def denormalize_minmax(vertices, v_min, v_max):
    #Restores Min-Max normalized mesh back to original scale.
    return vertices * (v_max - v_min) + v_min


def denormalize_unitsphere(vertices, centroid, scale):
    #Restores Unit Sphere normalized mesh to original size and position.
    return vertices * scale + centroid


def compute_mse_mae(original, reconstructed):
    #Calculates both MSE and MAE between original and reconstructed vertices.
    diff = original - reconstructed
    mse_axis = np.mean(diff ** 2, axis=0)
    mae_axis = np.mean(np.abs(diff), axis=0)
    mse_total = mse_axis.mean()
    mae_total = mae_axis.mean()
    return mse_axis, mse_total, mae_axis, mae_total


def plot_error(mse_axis, mesh_name, save_dir):
    #Plots reconstruction error (MSE) for X, Y, and Z axes.
    plt.figure(figsize=(8, 6))
    plt.bar(['X', 'Y', 'Z'], mse_axis, color=['red', 'green', 'blue'])
    plt.title(f"Reconstruction Error per Axis - {mesh_name}")
    plt.ylabel("Mean Squared Error")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{mesh_name}_error_plot.png"), dpi=150)
    plt.close()


# MAIN PROCESSING

def process_mesh(file_path, output_dir, bins=1024):
    # Main function that runs normalization → quantization → reconstruction.
    mesh_name = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n{'='*60}\nProcessing Mesh: {mesh_name}\n{'='*60}")

    mesh, vertices, faces = load_mesh(file_path)

    # Basic info just to understand the mesh structure
    print(f"Vertices: {vertices.shape[0]} | Faces: {faces.shape[0]}")
    print("Min:", vertices.min(axis=0))
    print("Max:", vertices.max(axis=0))
    print("Mean:", vertices.mean(axis=0))

    results = {"mesh": mesh_name}

    # Min–Max Normalization 
    print("\n[Min–Max Normalization]")
    norm_minmax, v_min, v_max = min_max_normalize(vertices)
    save_mesh(norm_minmax, faces, os.path.join(output_dir, f"{mesh_name}_normalized_minmax.obj"))

    quant_minmax = quantize(norm_minmax, bins)
    quant_minmax_visual = quant_minmax.astype(float) / (bins - 1)
    save_mesh(quant_minmax_visual, faces, os.path.join(output_dir, f"{mesh_name}_quantized_minmax.obj"))

    # Dequantize + Denormalize back to original range
    deq_minmax = dequantize(quant_minmax, bins)
    recon_minmax = denormalize_minmax(deq_minmax, v_min, v_max)

    mse_axis_mm, mse_total_mm, mae_axis_mm, mae_total_mm = compute_mse_mae(vertices, recon_minmax)
    plot_error(mse_axis_mm, f"{mesh_name}_minmax", output_dir)

    print(f"Min–Max → MSE: {mse_total_mm:.8f}, MAE: {mae_total_mm:.8f}")
    save_mesh(recon_minmax, faces, os.path.join(output_dir, f"{mesh_name}_reconstructed_minmax.obj"))

    results["mse_minmax"], results["mae_minmax"] = mse_total_mm, mae_total_mm

    # Unit Sphere Normalization 
    print("\n[Unit Sphere Normalization]")
    norm_us, centroid, scale = unit_sphere_normalize(vertices)
    save_mesh(norm_us, faces, os.path.join(output_dir, f"{mesh_name}_normalized_unitsphere.obj"))

    # Map [-1,1] → [0,1] before quantization
    norm_us_01 = (norm_us + 1) / 2
    quant_us = quantize(norm_us_01, bins)
    quant_us_visual = quant_us.astype(float) / (bins - 1)
    save_mesh(quant_us_visual, faces, os.path.join(output_dir, f"{mesh_name}_quantized_unitsphere.obj"))

    # Reverse quantization and normalization
    deq_us = dequantize(quant_us, bins)
    norm_us_recovered = deq_us * 2 - 1
    recon_us = denormalize_unitsphere(norm_us_recovered, centroid, scale)

    mse_axis_us, mse_total_us, mae_axis_us, mae_total_us = compute_mse_mae(vertices, recon_us)
    plot_error(mse_axis_us, f"{mesh_name}_unitsphere", output_dir)

    print(f"Unit Sphere → MSE: {mse_total_us:.8f}, MAE: {mae_total_us:.8f}")
    save_mesh(recon_us, faces, os.path.join(output_dir, f"{mesh_name}_reconstructed_unitsphere.obj"))

    results["mse_unitsphere"], results["mae_unitsphere"] = mse_total_us, mae_total_us

    return results


# Bonus Task (Rotation + Adaptive Quantization) 

def generate_random_transform():
    """Generates a random rotation and translation for testing invariance."""
    rotation = Rotation.random().as_matrix()
    translation = np.random.uniform(-5, 5, size=3)
    return rotation, translation


def apply_transform(vertices, rotation, translation):
    """Applies the random rotation and translation to mesh vertices."""
    return vertices @ rotation.T + translation


def compute_vertex_density(vertices, k_neighbors=10):
    """Calculates how dense each vertex region is (for adaptive quantization)."""
    from scipy.spatial import KDTree
    tree = KDTree(vertices)
    distances, _ = tree.query(vertices, k=k_neighbors + 1)
    avg_distances = distances[:, 1:].mean(axis=1)
    density = 1.0 / (avg_distances + 1e-8)
    return density


def adaptive_quantize(vertices, density, bins=1024, density_threshold=0.5):
    """Applies adaptive quantization (more bins where vertices are dense)."""
    density_norm = (density - density.min()) / (density.max() - density.min() + 1e-8)
    min_bins = bins // 4
    adaptive_bins = np.where(
        density_norm > density_threshold,
        bins,
        (min_bins + (bins - min_bins) * density_norm / density_threshold).astype(int)
    )
    quantized = np.zeros_like(vertices, dtype=int)
    for i in range(len(vertices)):
        quantized[i] = np.floor(vertices[i] * (adaptive_bins[i] - 1)).astype(int)
    return quantized, adaptive_bins


def adaptive_dequantize(quantized, adaptive_bins):
    """Reverses the adaptive quantization step."""
    dequantized = np.zeros_like(quantized, dtype=float)
    for i in range(len(quantized)):
        dequantized[i] = quantized[i].astype(float) / (adaptive_bins[i] - 1)
    return dequantized


def bonus_task_rotation_invariance(file_path, output_dir, n_transforms=5, bins=1024):
    """Tests if normalization and quantization stay stable under transformations."""
    mesh_name = os.path.splitext(os.path.basename(file_path))[0]
    bonus_dir = os.path.join(output_dir, f"bonus_{mesh_name}")
    os.makedirs(bonus_dir, exist_ok=True)

    mesh, vertices, faces = load_mesh(file_path)
    uniform_errors, adaptive_errors = [], []

    for i in range(n_transforms):
        print(f"\n[Transform {i+1}] Applying random rotation + translation...")
        rotation, translation = generate_random_transform()
        transformed = apply_transform(vertices, rotation, translation)

        # Normalize and quantize
        norm_vertices, centroid, scale = unit_sphere_normalize(transformed)
        norm_vertices_01 = (norm_vertices + 1) / 2

        # Regular quantization
        q_uniform = quantize(norm_vertices_01, bins)
        d_uniform = dequantize(q_uniform, bins)
        recon_uniform = denormalize_unitsphere((d_uniform * 2 - 1), centroid, scale)
        _, mse_uniform, _, _ = compute_mse_mae(transformed, recon_uniform)
        uniform_errors.append(mse_uniform)

        # Adaptive quantization
        density = compute_vertex_density(norm_vertices_01)
        q_adaptive, a_bins = adaptive_quantize(norm_vertices_01, density, bins)
        d_adaptive = adaptive_dequantize(q_adaptive, a_bins)
        recon_adaptive = denormalize_unitsphere((d_adaptive * 2 - 1), centroid, scale)
        _, mse_adaptive, _, _ = compute_mse_mae(transformed, recon_adaptive)
        adaptive_errors.append(mse_adaptive)

    print(f"\nAverage Uniform MSE: {np.mean(uniform_errors):.8f}")
    print(f"Average Adaptive MSE: {np.mean(adaptive_errors):.8f}")


#  MAIN SCRIPT

def main():
    input_folder = "8samples"
    output_folder = "outputs"
    os.makedirs(output_folder, exist_ok=True)

    print("\n====== SeamGPT Mesh Preprocessing Project ======\n")

    obj_files = [f for f in os.listdir(input_folder) if f.endswith(".obj")]
    summary = []

    for file in obj_files:
        result = process_mesh(os.path.join(input_folder, file), output_folder)
        summary.append(result)

    print("\n======= Summary of Errors =======")
    for res in summary:
        print(f"{res['mesh']:<20} MinMax MSE: {res['mse_minmax']:.8f} | UnitSphere MSE: {res['mse_unitsphere']:.8f}")

    # Bonus task on first 2 meshes
    for file in obj_files[:2]:
        bonus_task_rotation_invariance(os.path.join(input_folder, file), output_folder)


if __name__ == "__main__":
    main()
