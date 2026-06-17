import os

import nibabel as nib
import numpy as np
from tqdm import tqdm


def get_mask_paths(mask_folder, subj):
    mask_folder = os.path.join(mask_folder, subj)
    # masks = [mask for mask in os.listdir(mask_folder) if mask.endswith('nsdgeneral.nii')]
    masks = [mask for mask in os.listdir(mask_folder) if mask.endswith('lowlevel.nii')]
    mask_paths = [os.path.join(mask_folder, mask) for mask in masks]
    return mask_paths


def get_whole_brain_data_paths(dataset_subj_path: str = None):
    dataset_subj_data_paths = [
        os.path.join(dataset_subj_path, data)
        for data in os.listdir(dataset_subj_path)
        if data.endswith('wholebrain_3d.npy')
    ]
    return dataset_subj_data_paths


def extract_voxels(data_paths: list = None, mask_paths: list = None, target_subj_path: str = None, rois: dict = None):
    for mask_path in mask_paths:
        mask_name = mask_path.split('/')[-1].split('.')[0]
        mask = nib.load(mask_path).get_fdata()

        for data_path in tqdm(data_paths, total = len(data_paths)):
            data_name = data_path.split('/')[-1].split('.')[0]
            target_subj_path_tosave = os.path.join(target_subj_path, f"{data_name}.{mask_name}.npy")
            wholebrain_3d_data = np.load(data_path).astype(np.float32)
            # wholebrain_3d_data = np.mean(wholebrain_3d_data, axis = 0)
            masked_data = wholebrain_3d_data[:, mask > 0]
            
            np.save(target_subj_path_tosave, masked_data)


def main(
    data_folder: str = None, mask_folder: str = None, datasets: list = None, subjs: list = None, rois: dict = None
):
    for dataset in datasets:
        dataset_path = os.path.join(data_folder, dataset)
        for subj in subjs:
            # set target path
            target_subj_path = os.path.join(data_folder, dataset, subj)

            # get whole brain data paths
            dataset_subj_path = os.path.join(dataset_path, subj)
            dataset_subj_data_paths = get_whole_brain_data_paths(dataset_subj_path)

            # get mask paths
            mask_paths = get_mask_paths(mask_folder, subj)

            # extract voxels
            extract_voxels(dataset_subj_data_paths, mask_paths, target_subj_path, rois)


if __name__ == '__main__':
    data_folder = '/media/SSD_1_2T/xt/data/natural-scenes-dataset/webdataset_avg_split/'
    mask_folder = '/media/HDD_5_15T/xt/nsd_roi_mask_1.8mm/'

    subjs = ['subj01', 'subj02', 'subj05', 'subj07']
    datasets = ['train', 'val', 'test']

    rois = {'prf-visualrois': [1, 2, 3, 4, 5, 6, 7], }
    main(data_folder, mask_folder, datasets, subjs, rois)
