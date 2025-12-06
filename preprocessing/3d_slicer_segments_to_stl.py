import slicer
import os

# --- CONFIGURATION ---
# input_nii_path = r"D:\Kfir\data_for_point_detection_larger\__vs-77_MR_998-7_2022_06_30\auto_segmentation_registered.nii"
# base_output_folder = r"D:\Kfir\VS_code_projects\point detection"


def convert_segments_to_stl(input_nii_path, base_output_folder):
    try:
        # 1. Prepare Directory Structure
        # We need to extract "auto_segmentation_registered" from the filename
        filename = os.path.basename(input_nii_path)
        
        # Handle both .nii and .nii.gz extensions cleanly
        if filename.endswith(".nii.gz"):
            file_stem = filename[:-7]
        elif filename.endswith(".nii"):
            file_stem = filename[:-4]
        else:
            file_stem = os.path.splitext(filename)[0]

        # Create the specific subfolder name: "filename-models"
        final_output_dir = os.path.join(base_output_folder, f"{file_stem}-models")
        os.makedirs(final_output_dir, exist_ok=True)
        
        print(f"Processing: {filename}")
        print(f"Output Directory: {final_output_dir}")

        # 2. Load and Mesh
        # Slicer automatically ignores Label 0 (Background), so you should only see the 5 actual segments.
        segmentation_node = slicer.util.loadSegmentation(input_nii_path)
        segmentation_node.CreateClosedSurfaceRepresentation()
        
        # Get the underlying segmentation object
        segmentation = segmentation_node.GetSegmentation()
        n_segments = segmentation.GetNumberOfSegments()
        print(f"Found {n_segments} segments.")

        # 3. Iterate and Export
        for i in range(n_segments):
            # Get the Segment ID (internal Slicer ID)
            segment_id = segmentation.GetNthSegmentID(i)
            
            # Extract the mesh (PolyData) for this specific segment
            polydata = segmentation_node.GetClosedSurfaceInternalRepresentation(segment_id)
            
            if polydata is None:
                print(f"Warning: Segment {i+1} has no mesh data. Skipping.")
                continue

            # Create a temporary model node to hold the data for saving
            # We name the node just for clarity in the scene, though the filename matters most
            temp_model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode")
            temp_model_node.SetAndObservePolyData(polydata)
            
            # Define the EXACT filename: Segment_1.stl, Segment_2.stl, etc.
            # We use i+1 because the loop is 0-indexed but you want 1-based naming.
            output_filename = f"Segment_{i+1}.stl"
            output_path = os.path.join(final_output_dir, output_filename)
            
            # Save
            slicer.util.saveNode(temp_model_node, output_path)
            print(f"Saved: {output_filename}")
            
            # Clean up the temp node immediately to keep memory usage low
            slicer.mrmlScene.RemoveNode(temp_model_node)

        # 4. Final Cleanup
        # Remove the main segmentation node
        slicer.mrmlScene.RemoveNode(segmentation_node)
        print("Batch export complete.")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error: {e}")

if __name__ == "__main__":
    DIR_PATH = r"D:\Kfir\automatic_samples"
    folders = [folder for folder in os.listdir(DIR_PATH) if os.path.exists(os.path.join(DIR_PATH, folder, "auto_segmentation_registered.nii"))]
    for folder in folders:
        input_nii_path = os.path.join(DIR_PATH, folder, "auto_segmentation_registered.nii")
        base_output_folder = os.path.join(DIR_PATH, folder)
        convert_segments_to_stl(input_nii_path, base_output_folder)