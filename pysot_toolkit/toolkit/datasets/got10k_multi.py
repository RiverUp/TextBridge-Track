import json
import os

from tqdm import tqdm

from .dataset import Dataset
from .video import Video

class Got10kMultiVideo(Video):
    def __init__(self, name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img=False):
        super(Got10kMultiVideo, self).__init__(name, root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
        self.load_img = load_img

class Got10kMultiDataset(Dataset):
    def __init__(self, name, dataset_root, load_img=False):
        super(Got10kMultiDataset, self).__init__(name, dataset_root)
        self.videos = {}
        img_folders_path = os.path.join(dataset_root, 'val')
        # 获取路径下的所有条目
        subdirectories = [d for d in os.listdir(img_folders_path) if os.path.isdir(os.path.join(img_folders_path, d))]
        for subdirectory in subdirectories:
            # subdirectory = 'dvSave-2021_07_30_11_04_12'
            # print(subdirectory)
            rgb_video_dir = os.path.join(img_folders_path, subdirectory, 'rgb')
            event_video_dir = os.path.join(img_folders_path, subdirectory, 'event1')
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
            # with open(os.path.join(img_folders_path, subdirectory, "absent.txt"), 'r') as f:
            #     absent = f.readlines()
            #     absent = [int(x.strip()) for x in absent]
            #     first_one_index = absent.index(1)
            rgb_img_names = rgb_img_names[1:]
            # event_img_names = event_img_names[1:]
            with open(os.path.join(img_folders_path, subdirectory, "groundtruth.txt"), 'r') as f:
                lines = f.readlines()
                gt_rect = [list(map(float, x.strip().split(','))) for x in lines]
            gt_rect = gt_rect[1:]
            init_rect = gt_rect[0]
            attr = None
            video = Got10kMultiVideo(subdirectory, dataset_root, rgb_video_dir,event_video_dir, init_rect, rgb_img_names,event_img_names, gt_rect, attr, load_img)
            self.videos[subdirectory] = video