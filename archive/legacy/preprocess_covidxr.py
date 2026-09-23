#!/usr/bin/env python3
"""
Preprocess FL-COVID-XR dataset into federated learning format.
Each client keeps its native label space (no unified mapping).
"""

import os
import shutil
import numpy as np
from pathlib import Path
import csv
from PIL import Image

# Source paths
BASE_DIR = '/share/public/qky/datasets'
OUTPUT_DIR = os.path.join(BASE_DIR, 'fed_covidxr')

# Client configurations
CLIENTS = {
    0: {
        'name': 'GZ',
        'path': os.path.join(BASE_DIR, 'FL-COVID-XR/GZ/chest_xray/chest_xray'),
        'classes': ['normal', 'pneumonia'],
        'num_classes': 2,
    },
    1: {
        'name': 'Pakistani',
        'path': os.path.join(BASE_DIR, 'FL-COVID-XR/Pakistani/COVID-19_Radiography_Dataset'),
        'classes': ['normal', 'covid', 'lung_opacity', 'viral_pneumonia'],
        'num_classes': 4,
    },
    2: {
        'name': 'QU',
        'path': os.path.join(BASE_DIR, 'FL-COVID-XR/QU/Infection Segmentation Data/Infection Segmentation Data'),
        'classes': ['normal', 'covid19', 'non_covid'],
        'num_classes': 3,
    },
    3: {
        'name': 'UMontreal',
        'path': os.path.join(BASE_DIR, 'FL-COVID-XR/UMontreal'),
        'classes': ['normal', 'covid19', 'pneumonia'],
        'num_classes': 3,
    },
    4: {
        'name': 'RSNA',
        'path': os.path.join(BASE_DIR, 'RSNA'),
        'classes': ['normal', 'lung_opacity'],
        'num_classes': 2,
    },
}


def create_dir_structure(client_id, client_info):
    """Create output directory structure for a client."""
    client_dir = os.path.join(OUTPUT_DIR, f'client_{client_id}_{client_info["name"]}')
    
    for split in ['train', 'val', 'test']:
        for cls_idx, cls_name in enumerate(client_info['classes']):
            cls_dir = os.path.join(client_dir, split, f'{cls_idx}_{cls_name}')
            os.makedirs(cls_dir, exist_ok=True)
    
    return client_dir


def collect_gz_data(client_info):
    """Collect GZ (Kermany) data - has predefined train/test split."""
    base_path = client_info['path']
    data = {'train': [], 'test': []}
    
    # Map folder names to class indices
    class_map = {'NORMAL': 0, 'PNEUMONIA': 1}
    
    for split in ['train', 'test']:
        for cls_folder, cls_idx in class_map.items():
            folder_path = os.path.join(base_path, split, cls_folder)
            if os.path.exists(folder_path):
                for img_file in os.listdir(folder_path):
                    if img_file.lower().endswith(('.jpeg', '.jpg', '.png')):
                        img_path = os.path.join(folder_path, img_file)
                        data[split].append((img_path, cls_idx))
    
    # GZ also has val split
    val_path = os.path.join(base_path, 'val')
    if os.path.exists(val_path):
        data['val'] = []
        for cls_folder, cls_idx in class_map.items():
            folder_path = os.path.join(val_path, cls_folder)
            if os.path.exists(folder_path):
                for img_file in os.listdir(folder_path):
                    if img_file.lower().endswith(('.jpeg', '.jpg', '.png')):
                        img_path = os.path.join(folder_path, img_file)
                        data['val'].append((img_path, cls_idx))
    
    return data


def collect_pakistani_data(client_info):
    """Collect Pakistani COVID-19 Radiography data."""
    base_path = client_info['path']
    data = {'all': []}
    
    # Map folder names to class indices
    class_map = {
        'Normal': 0,
        'COVID': 1,
        'Lung_Opacity': 2,
        'Viral Pneumonia': 3,
    }
    
    for cls_folder, cls_idx in class_map.items():
        img_folder = os.path.join(base_path, cls_folder, 'images')
        if os.path.exists(img_folder):
            for img_file in os.listdir(img_folder):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(img_folder, img_file)
                    data['all'].append((img_path, cls_idx))
    
    return data


def collect_qu_data(client_info):
    """Collect QU COVID-QU-Ex data (Infection Segmentation subset)."""
    base_path = client_info['path']
    data = {'all': []}
    
    # Map folder names to class indices
    class_map = {
        'Normal': 0,
        'COVID-19': 1,
        'Non-COVID': 2,
    }
    
    for split in ['Train', 'Test']:
        for cls_folder, cls_idx in class_map.items():
            img_folder = os.path.join(base_path, split, cls_folder, 'images')
            if os.path.exists(img_folder):
                for img_file in os.listdir(img_folder):
                    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(img_folder, img_file)
                        data['all'].append((img_path, cls_idx))
    
    return data


def collect_umontreal_data(client_info):
    """Collect UMontreal covid-chestxray data."""
    base_path = client_info['path']
    metadata_path = os.path.join(base_path, 'metadata.csv')
    data = {'all': []}
    
    # Read metadata
    with open(metadata_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            finding = row.get('finding', '')
            filename = row.get('filename', '')
            
            if not filename:
                continue
            
            img_path = os.path.join(base_path, 'images', filename)
            if not os.path.exists(img_path):
                continue
            
            # Map finding to class
            if 'No Finding' in finding or finding == '':
                cls_idx = 0  # normal
            elif 'COVID' in finding:
                cls_idx = 1  # COVID-19
            elif 'Pneumonia' in finding or 'pneumonia' in finding:
                cls_idx = 2  # pneumonia
            else:
                # Skip other findings
                continue
            
            data['all'].append((img_path, cls_idx))
    
    return data


def collect_rsna_data(client_info):
    """Collect RSNA Pneumonia data."""
    base_path = client_info['path']
    metadata_path = os.path.join(base_path, 'stage2_train_metadata.csv')
    data = {'all': []}
    
    # Read metadata
    with open(metadata_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row['patientId']
            target = int(row['Target'])
            
            img_path = os.path.join(base_path, 'Training', 'Images', f'{patient_id}.png')
            if not os.path.exists(img_path):
                continue
            
            # Target 0 = Normal, Target 1 = Lung Opacity
            cls_idx = 0 if target == 0 else 1
            data['all'].append((img_path, cls_idx))
    
    return data


def split_data(data_list, seed=0):
    """Split data into train/val/test (70/10/20) with stratification."""
    np.random.seed(seed)
    
    # Group by class
    class_data = {}
    for img_path, cls_idx in data_list:
        if cls_idx not in class_data:
            class_data[cls_idx] = []
        class_data[cls_idx].append((img_path, cls_idx))
    
    train_data, val_data, test_data = [], [], []
    
    for cls_idx in sorted(class_data.keys()):
        cls_items = class_data[cls_idx]
        np.random.shuffle(cls_items)
        
        n_total = len(cls_items)
        n_train = int(n_total * 0.7)
        n_val = int(n_total * 0.1)
        
        train_data.extend(cls_items[:n_train])
        val_data.extend(cls_items[n_train:n_train + n_val])
        test_data.extend(cls_items[n_train + n_val:])
    
    return train_data, val_data, test_data


def copy_images(data_list, output_dir, split):
    """Copy images to output directory."""
    for img_path, cls_idx in data_list:
        # Get class folder name
        cls_folder = [d for d in os.listdir(os.path.join(output_dir, split))
                     if d.startswith(f'{cls_idx}_')][0]
        dst_path = os.path.join(output_dir, split, cls_folder, os.path.basename(img_path))
        
        # Handle duplicate filenames
        if os.path.exists(dst_path):
            base, ext = os.path.splitext(os.path.basename(img_path))
            counter = 1
            while os.path.exists(dst_path):
                dst_path = os.path.join(output_dir, split, cls_folder, f'{base}_{counter}{ext}')
                counter += 1
        
        # Copy or convert image
        try:
            img = Image.open(img_path).convert('RGB')
            img.save(dst_path, 'PNG')
        except Exception as e:
            print(f"Error processing {img_path}: {e}")


def process_client(client_id, client_info):
    """Process a single client."""
    print(f"\n{'='*60}")
    print(f"Processing Client {client_id}: {client_info['name']}")
    print(f"{'='*60}")
    
    # Create directory structure
    client_dir = create_dir_structure(client_id, client_info)
    print(f"Output directory: {client_dir}")
    
    # Collect data based on client
    if client_id == 0:
        data = collect_gz_data(client_info)
        # GZ has predefined splits
        train_data = data['train']
        test_data = data['test']
        val_data = data.get('val', [])
        
        # If no val split, create from train
        if not val_data:
            train_data, val_data, _ = split_data(train_data)
        
        print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
        
    else:
        # Other clients need splitting
        if client_id == 1:
            data = collect_pakistani_data(client_info)
        elif client_id == 2:
            data = collect_qu_data(client_info)
        elif client_id == 3:
            data = collect_umontreal_data(client_info)
        elif client_id == 4:
            data = collect_rsna_data(client_info)
        
        all_data = data['all']
        print(f"Total images: {len(all_data)}")
        
        # Split data
        train_data, val_data, test_data = split_data(all_data)
        print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    # Copy images
    print("Copying train images...")
    copy_images(train_data, client_dir, 'train')
    print("Copying val images...")
    copy_images(val_data, client_dir, 'val')
    print("Copying test images...")
    copy_images(test_data, client_dir, 'test')
    
    print(f"Client {client_id} ({client_info['name']}) completed!")
    
    # Save client info
    info_path = os.path.join(client_dir, 'client_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"Client ID: {client_id}\n")
        f.write(f"Name: {client_info['name']}\n")
        f.write(f"Num Classes: {client_info['num_classes']}\n")
        f.write(f"Classes: {', '.join(client_info['classes'])}\n")
        f.write(f"Train: {len(train_data)}\n")
        f.write(f"Val: {len(val_data)}\n")
        f.write(f"Test: {len(test_data)}\n")


def main():
    print("FL-COVID-XR Data Preprocessing")
    print("="*60)
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Process each client
    for client_id, client_info in CLIENTS.items():
        process_client(client_id, client_info)
    
    print("\n" + "="*60)
    print("All clients processed successfully!")
    print("="*60)
    
    # Print summary
    print("\nSummary:")
    for client_id, client_info in CLIENTS.items():
        client_dir = os.path.join(OUTPUT_DIR, f'client_{client_id}_{client_info["name"]}')
        print(f"  Client {client_id} ({client_info['name']}): {client_info['num_classes']} classes")


if __name__ == '__main__':
    main()
