import json
import os

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm

class LandmarkExtractor:
    """
    A class to extract landmark points from 3D Slicer markup JSON files.
    """
    
    def __init__(self, json_file_path: str):
        """
        Initialize the extractor with a JSON file path.
        
        Args:
            json_file_path (str): Path to the markup JSON file
        """
        self.json_file_path = json_file_path
        self.data = None
        self.landmarks = None
        
    def load_json(self) -> Dict:
        """
        Load the JSON file and return the data.
        
        Returns:
            Dict: The loaded JSON data
        """
        try:
            with open(self.json_file_path, 'r') as f:
                self.data = json.load(f)
            return self.data
        except FileNotFoundError:
            raise FileNotFoundError(f"JSON file not found: {self.json_file_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in file: {self.json_file_path}")
    
    def extract_landmarks(self) -> np.ndarray:
        """
        Extract landmark coordinates from the JSON data.
        
        Returns:
            np.ndarray: Array of shape (n_landmarks, 3) containing [x, y, z] coordinates
        """
        if self.data is None:
            self.load_json()
        
        # Find the fiducial markup (assuming first markup is fiducial)
        fiducial_markup = None
        for markup in self.data['markups']:
            if markup['type'] == 'Fiducial':
                fiducial_markup = markup
                break
        
        if fiducial_markup is None:
            raise ValueError("No fiducial markup found in JSON file")
        
        # Extract control points
        control_points = fiducial_markup['controlPoints']
        
        # Extract positions and labels
        landmarks = []
        for point in control_points:
            position = point['position']  # [x, y, z]
            label = point['label']
            landmarks.append({
                'label': label,
                'id': point['id'],
                'x': position[0],
                'y': position[1], 
                'z': position[2],
                'visibility': point['visibility'],
                'selected': point['selected']
            })
        
        self.landmarks = landmarks
        
        # Return as numpy array of coordinates
        coordinates = np.array([[lm['x'], lm['y'], lm['z']] for lm in landmarks])
        return coordinates
    
    def get_landmarks_dataframe(self) -> pd.DataFrame:
        """
        Get landmarks as a pandas DataFrame.
        
        Returns:
            pd.DataFrame: DataFrame with columns [label, id, x, y, z, visibility, selected]
        """
        if self.landmarks is None:
            self.extract_landmarks()
        
        return pd.DataFrame(self.landmarks)
    
    def get_landmark_by_label(self, label: str) -> Optional[Dict]:
        """
        Get a specific landmark by its label.
        
        Args:
            label (str): The label of the landmark (e.g., 'F-1')
            
        Returns:
            Dict or None: Landmark data or None if not found
        """
        if self.landmarks is None:
            self.extract_landmarks()
        
        for landmark in self.landmarks:
            if landmark['label'] == label:
                return landmark
        return None
    
    def get_landmarks_array(self, include_labels: bool = False) -> np.ndarray:
        """
        Get landmarks as a structured numpy array.
        
        Args:
            include_labels (bool): Whether to include labels in the output
            
        Returns:
            np.ndarray: Coordinates array, optionally with labels
        """
        if self.landmarks is None:
            self.extract_landmarks()
        
        if include_labels:
            # Return structured array with labels and coordinates
            dtype = [('label', 'U10'), ('x', 'f8'), ('y', 'f8'), ('z', 'f8')]
            structured_array = np.array(
                [(lm['label'], lm['x'], lm['y'], lm['z']) for lm in self.landmarks],
                dtype=dtype
            )
            return structured_array
        else:
            # Return just coordinates
            return np.array([[lm['x'], lm['y'], lm['z']] for lm in self.landmarks])
    
    def save_landmarks_csv(self, output_path: str):
        """
        Save landmarks to a CSV file.
        
        Args:
            output_path (str): Path for the output CSV file
        """
        df = self.get_landmarks_dataframe()
        df.to_csv(output_path, index=False)
        print(f"Landmarks saved to: {output_path}")
    
    def print_landmark_summary(self):
        """
        Print a summary of the extracted landmarks.
        """
        if self.landmarks is None:
            self.extract_landmarks()
        
        print(f"Total landmarks: {len(self.landmarks)}")
        print(f"Coordinate system: {self.data['markups'][0]['coordinateSystem']}")
        print(f"Units: {self.data['markups'][0]['coordinateUnits']}")
        print("\nLandmark positions:")
        print("-" * 50)
        
        for landmark in self.landmarks:
            print(f"{landmark['label']:>6}: ({landmark['x']:8.2f}, {landmark['y']:8.2f}, {landmark['z']:8.2f})")


def main():
    """
    Example usage of the LandmarkExtractor class.
    """
    path = r'D:\Kfir\test_data_point_detection'
    samples = os.listdir(path)
    samples = [sample for sample in samples if os.path.exists(os.path.join(path, sample, 'F.mrk.json'))]
    for sample in tqdm(samples):
        json_file = os.path.join(path, sample, "F.mrk.json")  # Replace with your JSON file path

        # Create extractor instance
        extractor = LandmarkExtractor(json_file)

        # Extract landmarks
        coordinates = extractor.extract_landmarks()
        np.save(os.path.join(path, sample, "landmarks.npy"), coordinates)


if __name__ == "__main__":
    main()