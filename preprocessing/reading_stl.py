import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Tuple, Optional, List
import os
import struct


class STLReader:
    """
    A class to read and process STL files (both ASCII and binary formats).
    """

    def __init__(self, stl_file_path: str):
        """
        Initialize the STL reader with a file path.

        Args:
            stl_file_path (str): Path to the STL file
        """
        self.stl_file_path = stl_file_path
        self.vertices = None
        self.normals = None
        self.triangles = None
        self.is_binary = None

    def _is_binary_stl(self) -> bool:
        """
        Determine if the STL file is binary or ASCII format.

        Returns:
            bool: True if binary, False if ASCII
        """
        try:
            with open(self.stl_file_path, 'rb') as f:
                # Read first 80 bytes (header)
                header = f.read(80)

                # Try to decode as ASCII
                try:
                    header_str = header.decode('ascii').lower()
                    if header_str.startswith('solid'):
                        # Could be ASCII, but let's check further
                        # Read next 4 bytes (triangle count in binary)
                        triangle_count_bytes = f.read(4)
                        if len(triangle_count_bytes) < 4:
                            return False  # Too short for binary

                        triangle_count = struct.unpack('<I', triangle_count_bytes)[0]

                        # Check if file size matches binary format
                        file_size = os.path.getsize(self.stl_file_path)
                        expected_size = 80 + 4 + (triangle_count * 50)  # header + count + triangles

                        if file_size == expected_size:
                            return True  # Binary format
                        else:
                            return False  # ASCII format
                    else:
                        return True  # Binary (doesn't start with 'solid')
                except UnicodeDecodeError:
                    return True  # Can't decode as ASCII, must be binary

        except Exception:
            return False  # Default to ASCII if unsure

    def _read_binary_stl(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read binary STL file.

        Returns:
            Tuple[np.ndarray, np.ndarray]: vertices and normals arrays
        """
        with open(self.stl_file_path, 'rb') as f:
            # Skip 80-byte header
            f.read(80)

            # Read number of triangles
            triangle_count = struct.unpack('<I', f.read(4))[0]

            vertices = []
            normals = []

            for _ in range(triangle_count):
                # Read normal vector (3 floats)
                normal = struct.unpack('<fff', f.read(12))
                normals.append(normal)

                # Read 3 vertices (9 floats total)
                triangle_vertices = []
                for _ in range(3):
                    vertex = struct.unpack('<fff', f.read(12))
                    triangle_vertices.append(vertex)

                vertices.extend(triangle_vertices)

                # Skip 2-byte attribute (unused)
                f.read(2)

        return np.array(vertices), np.array(normals)

    def _read_ascii_stl(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read ASCII STL file.

        Returns:
            Tuple[np.ndarray, np.ndarray]: vertices and normals arrays
        """
        vertices = []
        normals = []

        with open(self.stl_file_path, 'r') as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i].strip().lower()

            if line.startswith('facet normal'):
                # Parse normal vector
                normal_parts = line.split()[2:5]
                normal = [float(x) for x in normal_parts]
                normals.append(normal)

                # Skip "outer loop" line
                i += 2

                # Read 3 vertices
                triangle_vertices = []
                for _ in range(3):
                    vertex_line = lines[i].strip().lower()
                    if vertex_line.startswith('vertex'):
                        vertex_parts = vertex_line.split()[1:4]
                        vertex = [float(x) for x in vertex_parts]
                        triangle_vertices.append(vertex)
                    i += 1

                vertices.extend(triangle_vertices)

                # Skip "endloop" and "endfacet" lines
                i += 1
            else:
                i += 1

        return np.array(vertices), np.array(normals)

    def read_stl(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read STL file (automatically detects binary vs ASCII format).

        Returns:
            Tuple[np.ndarray, np.ndarray]: vertices and normals arrays
        """
        if not os.path.exists(self.stl_file_path):
            raise FileNotFoundError(f"STL file not found: {self.stl_file_path}")

        self.is_binary = self._is_binary_stl()

        if self.is_binary:
            print(f"Reading binary STL file: {self.stl_file_path}")
            self.vertices, self.normals = self._read_binary_stl()
        else:
            print(f"Reading ASCII STL file: {self.stl_file_path}")
            self.vertices, self.normals = self._read_ascii_stl()

        # Create triangles array (indices for each triangle)
        num_triangles = len(self.vertices) // 3
        self.triangles = np.arange(len(self.vertices)).reshape(num_triangles, 3)

        return self.vertices, self.normals

    def get_unique_vertices(self) -> np.ndarray:
        """
        Get unique vertices (removes duplicates).

        Returns:
            np.ndarray: Array of unique vertices
        """
        if self.vertices is None:
            self.read_stl()

        # Find unique vertices
        unique_vertices = np.unique(self.vertices, axis=0)
        return unique_vertices

    def get_mesh_properties(self) -> dict:
        """
        Get basic properties of the mesh.

        Returns:
            dict: Dictionary containing mesh properties
        """
        if self.vertices is None:
            self.read_stl()

        unique_vertices = self.get_unique_vertices()

        properties = {
            'total_vertices': len(self.vertices),
            'unique_vertices': len(unique_vertices),
            'num_triangles': len(self.triangles),
            'bounding_box_min': np.min(unique_vertices, axis=0),
            'bounding_box_max': np.max(unique_vertices, axis=0),
            'center': np.mean(unique_vertices, axis=0),
            'file_format': 'binary' if self.is_binary else 'ascii'
        }

        # Calculate bounding box dimensions
        bbox_size = properties['bounding_box_max'] - properties['bounding_box_min']
        properties['bounding_box_size'] = bbox_size
        properties['volume_estimate'] = np.prod(bbox_size)  # Rough estimate

        return properties

    def visualize_mesh(self, show_wireframe: bool = False, show_normals: bool = False,
                       sample_normals: int = 100):
        """
        Visualize the STL mesh using matplotlib with correct proportions.

        Args:
            show_wireframe (bool): Whether to show wireframe
            show_normals (bool): Whether to show normal vectors
            sample_normals (int): Number of normals to sample for visualization
        """
        if self.vertices is None:
            self.read_stl()

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Get unique vertices for proper scaling
        unique_vertices = self.get_unique_vertices()

        # Calculate the range for each axis
        x_range = np.ptp(unique_vertices[:, 0])  # peak-to-peak (max - min)
        y_range = np.ptp(unique_vertices[:, 1])
        z_range = np.ptp(unique_vertices[:, 2])

        # Find the maximum range to use as reference
        max_range = max(x_range, y_range, z_range)

        # Calculate centers for each axis
        x_center = np.mean(unique_vertices[:, 0])
        y_center = np.mean(unique_vertices[:, 1])
        z_center = np.mean(unique_vertices[:, 2])

        # Plot the mesh
        if show_wireframe:
            # Plot as wireframe
            for triangle in self.triangles:
                triangle_vertices = self.vertices[triangle]
                # Close the triangle by adding the first vertex at the end
                triangle_closed = np.vstack([triangle_vertices, triangle_vertices[0]])
                ax.plot(triangle_closed[:, 0], triangle_closed[:, 1], triangle_closed[:, 2], 'b-', alpha=0.6)
        else:
            # Plot as surface
            ax.scatter(self.vertices[:, 0], self.vertices[:, 1], self.vertices[:, 2],
                       c='blue', s=1, alpha=0.6)

        # Plot normals if requested
        if show_normals and self.normals is not None:
            # Sample some triangle centers and normals
            indices = np.random.choice(len(self.triangles), min(sample_normals, len(self.triangles)), replace=False)

            for idx in indices:
                triangle = self.triangles[idx]
                triangle_vertices = self.vertices[triangle]
                center = np.mean(triangle_vertices, axis=0)
                normal = self.normals[idx]

                # Scale normal for visualization (relative to mesh size)
                normal_scale = max_range * 0.1  # 10% of the largest dimension
                normal_scaled = normal * normal_scale

                ax.quiver(center[0], center[1], center[2],
                          normal_scaled[0], normal_scaled[1], normal_scaled[2],
                          color='red', alpha=0.8, length=1, normalize=False)

        # Set equal axis limits to maintain true proportions
        half_range = max_range / 2
        ax.set_xlim(x_center - half_range, x_center + half_range)
        ax.set_ylim(y_center - half_range, y_center + half_range)
        ax.set_zlim(z_center - half_range, z_center + half_range)

        # Set labels and title
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(f'STL Mesh: {os.path.basename(self.stl_file_path)}')

        # Set equal aspect ratio - this is crucial for maintaining proportions
        ax.set_box_aspect([1, 1, 1])

        # Add grid for better depth perception
        ax.grid(True, alpha=0.3)

        # Print dimension info
        print(f"Model dimensions:")
        print(
            f"  X: {x_range:.2f} mm (range: {np.min(unique_vertices[:, 0]):.2f} to {np.max(unique_vertices[:, 0]):.2f})")
        print(
            f"  Y: {y_range:.2f} mm (range: {np.min(unique_vertices[:, 1]):.2f} to {np.max(unique_vertices[:, 1]):.2f})")
        print(
            f"  Z: {z_range:.2f} mm (range: {np.min(unique_vertices[:, 2]):.2f} to {np.max(unique_vertices[:, 2]):.2f})")
        print(f"  Largest dimension: {max_range:.2f} mm")

        plt.show()

    def export_vertices_csv(self, output_path: str):
        """
        Export vertices to CSV file.

        Args:
            output_path (str): Path for output CSV file
        """
        if self.vertices is None:
            self.read_stl()

        unique_vertices = self.get_unique_vertices()
        np.savetxt(output_path, unique_vertices, delimiter=',',
                   header='x,y,z', fmt='%.6f', comments='')
        print(f"Vertices exported to: {output_path}")

    def find_vertices_near_point(self, point: np.ndarray, radius: float) -> np.ndarray:
        """
        Find vertices within a specified radius of a given point.

        Args:
            point (np.ndarray): 3D point [x, y, z]
            radius (float): Search radius

        Returns:
            np.ndarray: Vertices within the radius
        """
        if self.vertices is None:
            self.read_stl()

        unique_vertices = self.get_unique_vertices()
        distances = np.linalg.norm(unique_vertices - point, axis=1)
        nearby_vertices = unique_vertices[distances <= radius]

        return nearby_vertices


def main():
    """
    Example usage of the STLReader class.
    """
    # Example usage - replace with your STL file path
    stl_file = "stl_models/Segment_1.stl"  # Replace with your STL file path

    try:
        # Create STL reader instance
        reader = STLReader(stl_file)

        # Read the STL file
        vertices, normals = reader.read_stl()

        print(f"Successfully read STL file: {stl_file}")
        print(f"Vertices shape: {vertices.shape}")
        print(f"Normals shape: {normals.shape}")

        # Get mesh properties
        properties = reader.get_mesh_properties()
        print("\nMesh Properties:")
        print("-" * 30)
        for key, value in properties.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: {value}")
            else:
                print(f"{key}: {value}")

        # Export unique vertices
        # reader.export_vertices_csv("mesh_vertices.csv")

        # Find vertices near origin
        origin = np.array([0, 0, 0])
        nearby_vertices = reader.find_vertices_near_point(origin, radius=10.0)
        print(f"\nFound {len(nearby_vertices)} vertices within 10 units of origin")

        # Uncomment to visualize (requires matplotlib)
        reader.visualize_mesh(show_wireframe=True, show_normals=False)

    except FileNotFoundError:
        print(f"STL file not found: {stl_file}")
        print("Please replace 'example.stl' with the path to your actual STL file")
    except Exception as e:
        print(f"Error reading STL file: {e}")


if __name__ == "__main__":
    main()