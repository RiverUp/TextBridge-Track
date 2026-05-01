import json
import os

from tqdm import tqdm

from .dataset import Dataset
from .video import Video

class VisEventVideo(Video):
    def __init__(self, name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img=False):
        super(VisEventVideo, self).__init__(name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
        self.load_img = load_img

class VisEventDataset(Dataset):
    def __init__(self, name, dataset_root, load_img=False):
        super(VisEventDataset, self).__init__(name, dataset_root)
        self.videos = {}
        img_folders_path = os.path.join(dataset_root, 'test_subset')
        # 获取路径下的所有条目
        with open(os.path.join(img_folders_path, 'pair.txt'), 'r') as f:
            subdirectories = [line.strip() for line in f.readlines()]
        for subdirectory in subdirectories:
            # subdirectory = 'dvSave-2021_12_21_12_42_16'
            # print(subdirectory)
            rgb_video_dir = os.path.join(img_folders_path, subdirectory, 'vis_imgs')
            event_video_dir = os.path.join(img_folders_path, subdirectory, 'event_histograms')
            rgb_img_names = [f for f in os.listdir(rgb_video_dir)]
            rgb_img_names.sort()
            event_img_names = [f for f in os.listdir(event_video_dir)]
            event_img_names.sort()
            
            # if os.path.exists(os.path.join(img_folders_path, subdirectory, "start_end_index.txt")):
            #     with open(os.path.join(img_folders_path, subdirectory, "start_end_index.txt"), 'r') as f:
            #         line = f.readline().strip().split(',')
            #         start_index = int(line[0])
            #         end_index = int(line[1])
            # else:
            with open(os.path.join(img_folders_path, subdirectory, "absent_label.txt"), 'r') as f:
                absent = f.readlines()
                absent = [int(x.strip()) for x in absent]
                
            with open(os.path.join(img_folders_path, subdirectory, "groundtruth.txt"), 'r') as f:
                lines = f.readlines()
                gt_rect = [list(map(float, x.strip().split(','))) for x in lines]
            
            first_one_index = absent.index(1)
            start_index = 1 + first_one_index
            end_index = len(rgb_img_names)
            rgb_img_names = rgb_img_names[start_index-1:end_index]
            event_img_names = event_img_names[start_index-1:end_index]
            
            gt_rect = gt_rect[start_index-1:end_index]
            init_rect = gt_rect[0]
            attr = None
            video = VisEventVideo(subdirectory, dataset_root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
            self.videos[subdirectory] = video