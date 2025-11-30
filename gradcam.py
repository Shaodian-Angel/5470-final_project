import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import os
import csv

def runGradCam(model, images_scores, target_class, results_path='./'):
    """
    Utilizes the 'pytorch-grad-cam' package to generate Grad-CAM visualizations
    for a series of scored images.
    This function creates a separate directory for each image, saving its
    original version, its score, and heatmaps for various convolutional/activation
    layers within the model.
    
    Requires installation: "pip install grad-cam"
    """
    cnn_model = model
    scored_image_batch = images_scores
    class_index_to_explain = target_class
    output_directory = results_path

    for rank_counter, image_entry in enumerate(scored_image_batch, start=1):
        
        probability, base_image_tensor = image_entry

        # --- 1. Set up output directory and save original info ---
        # 1a. Create the directory
        image_result_dir = os.path.join(output_directory, f'top{rank_counter}')
        os.makedirs(image_result_dir, exist_ok=True)
        
        # 1b. Save the probability score
        prob_file_path = os.path.join(image_result_dir, 'probability.csv')
        with open(prob_file_path, mode='w', newline='') as score_file:
            csv_writer = csv.writer(score_file)
            csv_writer.writerow([probability])
        
        # 1c. Save the original grayscale image
        original_img_path = os.path.join(image_result_dir, 'origin_image.png')

        plt.imshow(base_image_tensor.squeeze().cpu(), cmap='gray')
        plt.axis('off')
        plt.savefig(original_img_path, bbox_inches='tight', pad_inches=0)
        plt.close()

        # --- 2. Prepare image inputs ---
        # 2a. Create a batch tensor for model inference
        input_tensor_batch = base_image_tensor.unsqueeze(0)
        
        # 2b. Prepare the image for visualization (Grayscale to RGB, normalize)
        image_grayscale_numpy = base_image_tensor.squeeze().cpu().numpy()
        image_rgb_numpy = np.stack([image_grayscale_numpy] * 3, axis=-1)
        normalized_rgb_image = np.float32(image_rgb_numpy) / 255

        # --- 3. Iterate through layers and generate Grad-CAM ---

        # Define the target class for Grad-CAM
        cam_targets_list = [ClassifierOutputTarget(class_index_to_explain)]

        # Iterate over all relevant layers in the model's 'features'
        for layer_name_str, layer_module_obj in cnn_model.features.named_children():
            
            # Check if it's a layer type we are interested in
            if isinstance(layer_module_obj, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d)):
                
                # 3a. Initialize the GradCAM extractor
                gradcam_extractor = GradCAM(model=cnn_model, target_layers=[layer_module_obj])
                
                # 3b. Generate the activation heatmap
                activation_map_tensor = gradcam_extractor(input_tensor=input_tensor_batch, targets=cam_targets_list)[0, :]
                
                # 3c. Generate and save the overlay image (heatmap + original)
                overlay_visualization = show_cam_on_image(normalized_rgb_image, activation_map_tensor, use_rgb=True)
                overlay_save_path = os.path.join(image_result_dir, f'gradcam_{layer_name_str}_with_origin_image.png')

                plt.imshow(overlay_visualization)
                plt.axis('off')
                plt.savefig(overlay_save_path, bbox_inches='tight', pad_inches=0)
                plt.close()
                
                # 3d. Generate and save the heatmap only (by setting image_weight=0.0)
                heatmap_visualization = show_cam_on_image(normalized_rgb_image, activation_map_tensor, use_rgb=True, image_weight=0.0)
                heatmap_save_path = os.path.join(image_result_dir, f'gradcam_{layer_name_str}.png')

                plt.imshow(heatmap_visualization)
                plt.axis('off')
                plt.savefig(heatmap_save_path, bbox_inches='tight', pad_inches=0)
                plt.close()
