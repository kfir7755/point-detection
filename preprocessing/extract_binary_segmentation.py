import os
import SimpleITK as sitk

path = r"D:\Kfir\automatic_samples"
def binarize_segmentation(input_path):
	img = sitk.ReadImage(input_path)
	arr = sitk.GetArrayFromImage(img)
	binary_arr = (arr > 0).astype(arr.dtype)
	binary_img = sitk.GetImageFromArray(binary_arr)
	binary_img.CopyInformation(img)
	output_path = os.path.join(os.path.dirname(input_path), "binary_segmentation.nii")
	sitk.WriteImage(binary_img, output_path)

for root, dirs, files in os.walk(path):
	for file in files:
		if file == "auto_segmentation_registered.nii":
			full_path = os.path.join(root, file)
			print(full_path)
			binarize_segmentation(full_path)
