import json
import os

from tqdm import tqdm

from .dataset import Dataset
from .video import Video

class FE240Video(Video):
    def __init__(self, name, root, rgb_video_dir,event_video_dir, init_rect, img_names, gt_rect, attr, load_img=False):
        super(FE240Video, self).__init__(name, root, rgb_video_dir,event_video_dir, init_rect, img_names, gt_rect, attr, load_img)
        self.load_img = load_img

class FE240Dataset(Dataset):
    def __init__(self, name, dataset_root, load_img=False):
        super(FE240Dataset, self).__init__(name, dataset_root)
        self.videos = {}
        img_folders_path = os.path.join(dataset_root, 'test')
        # 获取路径下的所有条目
        subdirectories = [d for d in os.listdir(img_folders_path) if os.path.isdir(os.path.join(img_folders_path, d))]
        for subdirectory in subdirectories:
            # print(subdirectory)
            rgb_video_dir = os.path.join(img_folders_path, subdirectory, 'img')
            event_video_dir = os.path.join(img_folders_path, subdirectory, 'event_img')
            img_names = [f for f in os.listdir(rgb_video_dir)]
            img_names.sort()
            with open(os.path.join(img_folders_path, subdirectory, "groundtruth_rect.txt"), 'r') as f:
                lines = f.readlines()
                gt_rect = [list(map(float, x.strip().split(','))) for x in lines]
            init_rect = gt_rect[0]
            attr = None
            video = FE240Video(subdirectory, dataset_root, rgb_video_dir,event_video_dir, init_rect, img_names, gt_rect, attr, load_img)
            self.videos[subdirectory] = video