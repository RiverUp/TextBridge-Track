import os
import shutil

def list_zero_groundtruth_folders(dataset_root):
    zero_gt_folders = []
    img_folders_path = os.path.join(dataset_root, 'test_subset')
    entries = os.listdir(img_folders_path)
    subdirectories = [entry for entry in entries if os.path.isdir(os.path.join(img_folders_path, entry))]
    
    for subdirectory in subdirectories:
        gt_file_path = os.path.join(img_folders_path, subdirectory, "groundtruth.txt")
        if os.path.exists(gt_file_path):
            with open(gt_file_path, 'r') as f:
                first_line = f.readline().strip()
                if first_line:
                    first_rect = list(map(float, first_line.split(',')))
                    if all(value == 0 for value in first_rect):
                        zero_gt_folders.append(subdirectory)
    
    return zero_gt_folders

def list_folders_missing_file(dataset_root, filename):
    missing_file_folders = []
    entries = os.listdir(dataset_root)
    subdirectories = [entry for entry in entries if os.path.isdir(os.path.join(dataset_root, entry))]
    
    for subdirectory in subdirectories:
        file_path = os.path.join(dataset_root, subdirectory, filename)
        if not os.path.exists(file_path):
            missing_file_folders.append(subdirectory)
    
    return missing_file_folders

def copy_start_end_index_files(source_root, destination_root):
    # 获取 source_root 路径下的所有子文件夹
    entries = os.listdir(source_root)
    subdirectories = [entry for entry in entries if os.path.isdir(os.path.join(source_root, entry))]
    
    for subdirectory in subdirectories:
        source_file_path = os.path.join(source_root, subdirectory, 'start_end_index.txt')
        destination_dir_path = os.path.join(destination_root, subdirectory)
        destination_file_path = os.path.join(destination_dir_path, 'start_end_index.txt')
        
        # 检查源文件是否存在
        if os.path.exists(source_file_path):
            # 确保目标文件夹存在
            if not os.path.exists(destination_dir_path):
                os.makedirs(destination_dir_path)
            
            # 复制文件
            shutil.copyfile(source_file_path, destination_file_path)
            print(f"Copied {source_file_path} to {destination_file_path}")
        else:
            print(f"Source file {source_file_path} does not exist")


def main():
    dataset_root = '/media/zmcv/hza/DATA/event/CoeSOT/testing_subset'
    filename = 'start_end_index.txt'
    missing_file_folders = list_folders_missing_file(dataset_root, filename)
    print(f"以下文件夹中不存在 {filename} 文件:")
    for folder in missing_file_folders:
        print(folder)

if __name__ == "__main__":
    main()