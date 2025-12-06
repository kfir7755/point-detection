import slicer
import os

# --- CONFIGURATION ---
# input_nii_path = r"D:\Kfir\data_for_point_detection_larger\__vs-77_MR_998-7_2022_06_30\binary_segmentation.nii"
# output_path = r"D:\Kfir\VS_code_projects\point detection\binary_segmentation1.stl"


def convert_binary_seg_to_stl(input_nii_path, output_path):
    try:
        # 1. Load the Segmentation
        # We use a unique name for the node to avoid clutter if you run this multiple times in one session
        print("Loading NIfTI...")
        segmentation_node = slicer.util.loadSegmentation(input_nii_path)
        
        # 2. Create the Mesh (Surface Representation)
        print("Meshing...")
        segmentation_node.CreateClosedSurfaceRepresentation()
        
        # 3. Extract the raw mesh data (PolyData)
        # Get the underlying segmentation object
        segmentation = segmentation_node.GetSegmentation()
        
        # Get the ID of the first segment
        segment_id = segmentation.GetNthSegmentID(0)
        
        # Extract the vtkPolyData (the actual geometric mesh)
        # This grabs the mesh directly from memory
        polydata = segmentation_node.GetClosedSurfaceInternalRepresentation(segment_id)
        
        if polydata is None:
            raise ValueError("Mesh creation failed. The segment might be empty.")

        # 4. Create a temporary Model Node
        # Slicer saves 'ModelNodes' as STL/PLY/OBJ. 
        # We create a container node and put our mesh data inside it.
        model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode")
        model_node.SetAndObservePolyData(polydata)
        
        # 5. Save exactly where we want
        # slicer.util.saveNode will overwrite if the file exists.
        print(f"Saving to {output_path}...")
        success = slicer.util.saveNode(model_node, output_path)
        
        if success:
            print("Success! File saved exactly as requested.")
        else:
            print("Failed to save file.")

        # 6. Cleanup (Optional but recommended)
        # Remove the nodes we created to keep the scene clean
        slicer.mrmlScene.RemoveNode(segmentation_node)
        slicer.mrmlScene.RemoveNode(model_node)

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error: {e}")

if __name__ == "__main__":
    DIR_PATH = r"D:\Kfir\automatic_samples"
    folders = [folder for folder in os.listdir(DIR_PATH) if os.path.exists(os.path.join(DIR_PATH, folder, "binary_segmentation.nii"))]
    for folder in folders:
        input_nii_path = os.path.join(DIR_PATH, folder, "binary_segmentation.nii")
        output_path = os.path.join(DIR_PATH, folder, "binary_segmentation.stl")
        convert_binary_seg_to_stl(input_nii_path, output_path)